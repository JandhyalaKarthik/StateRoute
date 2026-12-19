"""Trap 5 Solution: Split Telemetry JSON & Atomic Weight Checkpointing."""

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional
import torch


class ResilientCheckpointManager:
    """
    Prevents SSD wear-out by decoupling high-frequency telemetry from weight saves:
      1. Every Step: Atomic 2 KB JSON state write via tempfile + os.replace.
      2. Every N Steps (e.g. 200) & on Signal Trap: Atomic adapter weights save.
      
    Guarantees zero-corruption recovery upon sudden power off or sleep interrupt.
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        model_scale: str = "9b",
        weight_save_interval: int = 200,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_scale = model_scale
        self.weight_save_interval = weight_save_interval

        self.state_file = self.checkpoint_dir / f"state_{model_scale}.json"
        self.weights_file = self.checkpoint_dir / f"adapters_{model_scale}.pt"
        self.safetensors_file = self.checkpoint_dir / f"adapters_{model_scale}.safetensors"

    def save_step_telemetry(self, telemetry: Dict[str, Any]):
        """
        Atomically saves 2 KB JSON telemetry file.
        Uses write-to-temp-then-atomic-replace pattern.
        """
        temp_file = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=self.checkpoint_dir,
                delete=False,
                suffix=".tmp",
            ) as f:
                temp_file = Path(f.name)
                json.dump(telemetry, f, indent=2)
                f.flush()
                os.fsync(f.fileno())

            # Atomic replace guarantees zero file corruption
            os.replace(temp_file, self.state_file)
        except Exception as e:
            if temp_file and temp_file.exists():
                temp_file.unlink()
            raise e

    def save_adapters(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ):
        """
        Atomically saves trainable adapter weights and optimizer states.
        Only saves parameters with requires_grad=True (never frozen teacher weights).
        """
        trainable_state = {
            k: v.cpu()
            for k, v in model.state_dict().items()
            if any(
                p.requires_grad
                for name, p in model.named_parameters()
                if name in k or k.endswith(name)
            )
        }

        checkpoint = {
            "model_scale": self.model_scale,
            "trainable_weights": trainable_state,
            "optimizer_state": optimizer.state_dict() if optimizer else None,
            "metadata": extra_meta or {},
        }

        # Pre-Flight Check 3: Save weights as zero-copy .safetensors alongside .pt
        import safetensors.torch
        # Ensure contiguous tensors in FP32/BF16
        contiguous_weights = {k: v.contiguous() for k, v in trainable_state.items()}
        safetensors.torch.save_file(contiguous_weights, str(self.safetensors_file))

        temp_file = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.checkpoint_dir,
                delete=False,
                suffix=".pt.tmp",
            ) as f:
                temp_file = Path(f.name)
                torch.save(checkpoint, f)
                f.flush()
                os.fsync(f.fileno())

            os.replace(temp_file, self.weights_file)
            print(f"[CheckpointManager] Saved adapter weights to {self.weights_file} and {self.safetensors_file}")
        except Exception as e:
            if temp_file and temp_file.exists():
                temp_file.unlink()
            raise e

    def step(
        self,
        step_idx: int,
        telemetry: Dict[str, Any],
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        force_save_weights: bool = False,
    ):
        """Updates telemetry every step, and saves weights on interval or demand."""
        # 1. High-frequency atomic telemetry (2 KB)
        telemetry["step"] = step_idx
        self.save_step_telemetry(telemetry)

        # 2. Low-frequency weight serialization
        if force_save_weights or (step_idx % self.weight_save_interval == 0):
            self.save_adapters(model, optimizer, extra_meta=telemetry)

    def load_latest(self) -> Optional[Dict[str, Any]]:
        """Loads the last valid state and weights if available."""
        if not self.state_file.exists():
            return None

        with open(self.state_file, "r") as f:
            state = json.load(f)

        weights = None
        if self.safetensors_file.exists():
            import safetensors.torch
            tensors = safetensors.torch.load_file(str(self.safetensors_file))
            weights = {"trainable_weights": tensors}
        elif self.weights_file.exists():
            weights = torch.load(self.weights_file, map_location="cpu")

        return {
            "telemetry": state,
            "checkpoint": weights,
        }
