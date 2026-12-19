"""Autonomous Resilient Runner: Signal trapping, auto-resume, and continuous execution."""

import signal
import sys
import time
from typing import Callable, Dict, Any, Optional

from stateroute.daemon.checkpoint_manager import ResilientCheckpointManager
from stateroute.daemon.sleep_inhibitor import MacOSSleepInhibitor


class AutonomousResilientRunner:
    """
    Orchestrates continuous training execution:
      - Traps SIGINT, SIGTERM, SIGHUP to flush atomic checkpoints before dying.
      - Keeps macOS awake using caffeinate.
      - Automatically detects past checkpoints and resumes seamlessly.
    """

    def __init__(
        self,
        model_scale: str = "9b",
        checkpoint_dir: str = "checkpoints",
        weight_save_interval: int = 200,
    ):
        self.model_scale = model_scale
        self.ckpt_manager = ResilientCheckpointManager(
            checkpoint_dir=checkpoint_dir,
            model_scale=model_scale,
            weight_save_interval=weight_save_interval,
        )
        self.sleep_inhibitor = MacOSSleepInhibitor(
            description=f"StateRoute ({model_scale})"
        )
        self.stop_requested = False

        # Register signal handlers
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, self._handle_signal)

    def _handle_signal(self, signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n[Runner] Intercepted {sig_name}! Requesting graceful shutdown...")
        self.stop_requested = True

    def run_training_loop(
        self,
        step_fn: Callable[[int], Dict[str, Any]],
        model: Any,
        optimizer: Any,
        total_steps: int = 1000,
        fresh: bool = False,
    ):
        """
        Executes training loop with sleep inhibition, atomic logging, and signal handling.
        """
        start_step = 0
        if not fresh:
            latest = self.ckpt_manager.load_latest()
            if latest and "telemetry" in latest:
                start_step = latest["telemetry"].get("step", 0) + 1
                if start_step >= total_steps:
                    print(
                        f"\n[Runner Notice] Checkpoint already reached step {start_step} >= requested {total_steps}.\n"
                        f"  -> To train further, increase --steps (e.g. --steps {start_step + 300})\n"
                        f"  -> To restart from step 0, pass the --fresh flag.\n"
                    )
                    return
                print(f"[Runner] Resuming from previous checkpoint at step {start_step} / {total_steps}")
                if latest.get("checkpoint") and "trainable_weights" in latest["checkpoint"]:
                    try:
                        model.load_state_dict(latest["checkpoint"]["trainable_weights"], strict=False)
                        print("[Runner] Successfully restored adapter weights.")
                    except Exception as e:
                        print(f"[Runner] Note on restoring weights: {e}")

        with self.sleep_inhibitor:
            print(f"[Runner] Launching execution loop: steps {start_step} to {total_steps}...")
            for step_idx in range(start_step, total_steps):
                if self.stop_requested:
                    print(f"[Runner] Stopping requested at step {step_idx}. Saving emergency checkpoint...")
                    self.ckpt_manager.save_adapters(model, optimizer, extra_meta={"step": step_idx, "status": "INTERRUPTED"})
                    print("[Runner] Emergency checkpoint saved cleanly. Exiting.")
                    sys.exit(0)

                t0 = time.time()
                metrics = step_fn(step_idx)
                dt = time.time() - t0

                metrics["step_time_ms"] = dt * 1000.0
                metrics["wall_time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

                # Step checkpointing (JSON every step, weights every N steps)
                self.ckpt_manager.step(
                    step_idx=step_idx,
                    telemetry=metrics,
                    model=model,
                    optimizer=optimizer,
                )

                if step_idx % 20 == 0 or step_idx == total_steps - 1:
                    print(
                        f"Step {step_idx:4d}/{total_steps} | "
                        f"Loss: {metrics.get('loss', 0.0):.4f} | "
                        f"RelL2: {metrics.get('rel_l2', 0.0):.4f} | "
                        f"Router activation: {metrics.get('router_activation_rate', 0.0)*100:.1f}% | "
                        f"Tau: {metrics.get('tau', 0.0):.3f} | "
                        f"Time: {metrics['step_time_ms']:.1f}ms"
                    )

            # Final save at completion
            print("[Runner] Training run completed successfully! Saving final weights...")
            self.ckpt_manager.save_adapters(
                model, optimizer, extra_meta={"step": total_steps - 1, "status": "COMPLETED"}
            )
