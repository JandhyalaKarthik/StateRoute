"""Training loop for the StateRoute-130M PyTorch prototype.

Supports PyTorch CPU, MPS, or CUDA execution where available and uses a
projected dual update with an upper-budget density penalty. Throughput and
exact target density depend on hardware, sequence length, and training state;
the code does not guarantee either value.

Implements ML Best Practices & Rigorous Memory Leak Prevention:
  - Fixed validation splits for associative recall accuracy and continuous regression
  - Best model checkpointing based on validation loss
  - Metric history JSON tracking (train/val loss, router activation rate, tau, lambda, throughput)
  - Strict tensor lifecycle management (del tensors, periodic torch.mps.empty_cache() & gc.collect())
  - Deterministic random seed controls
"""

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.data.mqar_dataset import MQARTaskConfig, generate_mqar_batch
from from_scratch_130m.src.data.telemetry_6dof import PhysicalAI6DOFConfig, generate_6dof_trajectory_batch
from from_scratch_130m.src.data.real_embodied_dataset import (
    RealEmbodiedConfig,
    generate_real_embodied_batch,
    stream_lerobot_kinematics_frames,
)


def set_seed(seed: int = 42) -> None:
    """Enforces deterministic seeding across all random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_optimal_device(requested_device: str = "auto") -> torch.device:
    """Selects highest-performance available accelerator (MPS > CUDA > CPU)."""
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
):
    """Cosine learning rate schedule with linear warmup."""
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_validation(
    model: StateRoute130MCausalLM,
    dataset_type: str,
    val_data: Tuple,
    target_density: float,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluates model on a fixed validation batch in torch.no_grad().
    Returns:
        val_loss: float
        val_metric: associative recall accuracy % (for MQAR) or 0.0 (for telemetry)
    """
    model.eval()
    with torch.no_grad():
        if dataset_type == "mqar":
            val_input_ids, val_labels, val_meta = val_data
            logits, loss = model(
                val_input_ids.to(device),
                labels=val_labels.to(device),
                target_density=target_density,
                use_exact_inference=True,
            )
            # Compute query accuracy
            preds = torch.argmax(logits, dim=-1)
            total_queries = 0
            correct_queries = 0
            batch_size = val_input_ids.shape[0]
            for b in range(batch_size):
                queries = val_meta["batch_meta"][b]["queries"]
                for k, target_val, query_pos in queries:
                    total_queries += 1
                    if preds[b, query_pos].item() == target_val:
                        correct_queries += 1
            metric = (correct_queries / max(1, total_queries)) * 100.0
            val_loss = loss.item()
            del logits, loss, preds
        else:
            val_trajectories = val_data[0].to(device)
            logits, loss = model(
                inputs_embeds=val_trajectories,
                labels=val_trajectories,
                target_density=target_density,
                use_exact_inference=True,
            )
            val_loss = loss.item()
            metric = 0.0
            del logits, loss

    model.train()
    return val_loss, metric


def train(
    dataset_type: str = "mqar",
    max_steps: int = 2000,
    batch_size: int = 4,
    seq_len: int = 1024,
    lr: float = 6e-4,
    target_density: float = 0.10,
    device_name: str = "auto",
    checkpoint_dir: str = "checkpoints",
    save_interval: int = 500,
    log_interval: int = 20,
    eval_interval: int = 200,
    seed: int = 42,
) -> StateRoute130MCausalLM:
    """
    Executes high-throughput from-scratch training loop with ML best practices.
    """
    set_seed(seed)
    device = get_optimal_device(device_name)
    use_mps = device.type == "mps"
    use_cuda = device.type == "cuda"
    print(f"[StateRoute-130M] Target Accelerator: {device} (MPS={use_mps}, CUDA={use_cuda})")

    # 1. Initialize 130M Model Architecture
    config = StateRoute130MConfig(
        target_density=target_density,
        intermediate_size=704,  # Exactly 129.91M parameters
    )
    model = StateRoute130MCausalLM(config).to(device)
    total_params = model.num_parameters()
    print(f"[StateRoute-130M] Model Initialized: {total_params:,} parameters ({total_params/1e6:.2f}M)")

    # 2. Optimizer & Cosine Schedule
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "tau" in name:
            decay_params.append(param)
        elif param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optimizer = AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    scheduler = get_lr_scheduler(
        optimizer,
        warmup_steps=min(200, max_steps // 10),
        max_steps=max_steps,
    )

    # 3. Setup Dataset Configuration & Fixed Validation Split (ML Best Practice)
    real_stream = None
    if dataset_type == "mqar":
        mqar_cfg = MQARTaskConfig(
            vocab_size=config.vocab_size,
            seq_len=seq_len,
            num_kv_pairs=32,
            num_queries=4,
            device="cpu",
        )
        # Create fixed validation set with offset seed
        set_seed(seed + 9999)
        val_data = generate_mqar_batch(mqar_cfg, batch_size=min(8, batch_size * 2), device="cpu")
        set_seed(seed)
    elif dataset_type == "real_embodied":
        real_cfg = RealEmbodiedConfig(
            total_timesteps=seq_len,
            d_model=config.d_model,
            device="cpu",
        )
        real_stream = stream_lerobot_kinematics_frames(repo_id=real_cfg.repo_id)
        val_trajectories, _, _ = generate_real_embodied_batch(
            real_cfg, batch_size=min(4, batch_size * 2), device="cpu", stream_iterator=real_stream
        )
        val_data = (val_trajectories,)
    else:
        telemetry_cfg = PhysicalAI6DOFConfig(
            total_timesteps=seq_len,
            d_model=config.d_model,
            device="cpu",
        )
        set_seed(seed + 9999)
        val_data = generate_6dof_trajectory_batch(telemetry_cfg, batch_size=min(8, batch_size * 2), device="cpu")
        set_seed(seed)

    # 4. Checkpoint Directory & Metric History
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    history: Dict[str, List] = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "val_metric": [],
        "router_activation_rate": [],
        "tau": [],
        "lambda_dual": [],
        "throughput": [],
    }

    use_autocast = use_mps and hasattr(torch, "amp") and hasattr(torch.amp, "autocast")

    print(f"[StateRoute-130M] Starting Training: max_steps={max_steps}, batch_size={batch_size}, seq_len={seq_len}")
    start_time = time.time()
    tokens_processed = 0
    best_val_loss = float("inf")

    model.train()
    for step in range(1, max_steps + 1):
        step_start = time.time()

        # Generate Training Batch
        if dataset_type == "mqar":
            input_ids, labels, _ = generate_mqar_batch(
                mqar_cfg, batch_size=batch_size, device=device
            )
            if use_autocast:
                with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits, loss, aux_info = model(
                        input_ids,
                        labels=labels,
                        target_density=target_density,
                        return_aux_info=True,
                    )
            else:
                logits, loss, aux_info = model(
                    input_ids,
                    labels=labels,
                    target_density=target_density,
                    return_aux_info=True,
                )
        elif dataset_type == "real_embodied":
            trajectories, _, _ = generate_real_embodied_batch(
                real_cfg, batch_size=batch_size, device=device, stream_iterator=real_stream
            )
            if use_autocast:
                with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits, loss, aux_info = model(
                        inputs_embeds=trajectories,
                        labels=trajectories,
                        target_density=target_density,
                        return_aux_info=True,
                    )
            else:
                logits, loss, aux_info = model(
                    inputs_embeds=trajectories,
                    labels=trajectories,
                    target_density=target_density,
                    return_aux_info=True,
                )
        else:
            trajectories, _, _ = generate_6dof_trajectory_batch(
                telemetry_cfg, batch_size=batch_size, device=device
            )
            if use_autocast:
                with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits, loss, aux_info = model(
                        inputs_embeds=trajectories,
                        labels=trajectories,
                        target_density=target_density,
                        return_aux_info=True,
                    )
            else:
                logits, loss, aux_info = model(
                    inputs_embeds=trajectories,
                    labels=trajectories,
                    target_density=target_density,
                    return_aux_info=True,
                )

        # Backward & Optimize
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        # Projected Lagrangian Dual Ascent for router activation-rate regulation
        with torch.no_grad():
            activation_rates = [
                a["router_activation_rate"]
                for a in aux_info
                if "router_activation_rate" in a
            ]
            if activation_rates:
                mean_router_activation_rate = sum(activation_rates) / len(activation_rates)
                activation_rate_delta = mean_router_activation_rate - target_density
                for layer in model.layers:
                    new_lambda = torch.clamp(
                        layer.lambda_dual + config.alpha_dual * activation_rate_delta,
                        min=0.001,
                        max=10.0,
                    )
                    layer.lambda_dual.copy_(new_lambda)
            else:
                mean_router_activation_rate = 0.0

        current_loss_val = loss.item()
        step_elapsed = time.time() - step_start
        batch_tokens = batch_size * seq_len
        tokens_processed += batch_tokens
        throughput = batch_tokens / max(step_elapsed, 1e-4)

        # Explicit deletion of heavy tensors to prevent autograd graph accumulation
        del logits, loss, aux_info

        # Periodic cache cleanup & garbage collection to avoid memory fragmentation (Memory Leak Prevention)
        if step % 100 == 0:
            if use_mps:
                torch.mps.empty_cache()
            elif use_cuda:
                torch.cuda.empty_cache()
            gc.collect()

        # Logging
        if step % log_interval == 0 or step == 1 or step == max_steps:
            current_lr = scheduler.get_last_lr()[0]
            avg_tau = sum(layer.tau.item() for layer in model.layers) / len(model.layers)
            avg_lambda = sum(layer.lambda_dual.item() for layer in model.layers) / len(model.layers)
            total_elapsed = time.time() - start_time
            overall_tok_per_sec = tokens_processed / max(total_elapsed, 1e-4)

            print(
                f"[Step {step:05d}/{max_steps:05d}] "
                f"Loss: {current_loss_val:.4f} | "
                f"Router activation: {mean_router_activation_rate * 100:.1f}% "
                f"(target: {target_density * 100:.0f}%) | "
                f"Tau: {avg_tau:.3f} | "
                f"Lambda: {avg_lambda:.3f} | "
                f"LR: {current_lr:.2e} | "
                f"Throughput: {throughput:,.0f} tok/s (Avg: {overall_tok_per_sec:,.0f} tok/s)"
            )

            history["step"].append(step)
            history["train_loss"].append(current_loss_val)
            history["router_activation_rate"].append(mean_router_activation_rate)
            history["tau"].append(avg_tau)
            history["lambda_dual"].append(avg_lambda)
            history["throughput"].append(throughput)

        # Periodic Validation Evaluation (ML Best Practice)
        if step % eval_interval == 0 or step == max_steps:
            val_loss, val_metric = evaluate_validation(
                model, dataset_type, val_data, target_density, device
            )
            metric_label = "Recall" if dataset_type == "mqar" else "Score"
            print(
                f"  --> [Validation @ Step {step:05d}] "
                f"Val Loss: {val_loss:.4f} | {metric_label}: {val_metric:.1f}%"
            )
            history["val_loss"].append((step, val_loss))
            history["val_metric"].append((step, val_metric))

            # Best model tracking
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = ckpt_path / "stateroute_130m_best.pt"
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "val_loss": val_loss,
                        "val_metric": val_metric,
                    },
                    best_path,
                )
                print(f"  --> [Best Model Saved] Val Loss improved to {best_val_loss:.4f} -> {best_path}")

        # Checkpointing
        if step % save_interval == 0 or step == max_steps:
            save_path = ckpt_path / f"stateroute_130m_step_{step}.pt"
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "loss": current_loss_val,
                },
                save_path,
            )
            # Save metrics history JSON
            history_file = ckpt_path / "metrics_history.json"
            with open(history_file, "w") as f:
                json.dump(history, f, indent=2)
            print(f"[StateRoute-130M] Checkpoint & Metrics saved: {save_path}")

    total_time = time.time() - start_time
    print(
        f"[StateRoute-130M] Training Completed in {total_time/3600:.2f} hours. "
        f"Total tokens: {tokens_processed:,} | Average Throughput: {tokens_processed/total_time:,.0f} tok/s"
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train StateRoute-130M from scratch")
    parser.add_argument("--dataset", type=str, default="mqar", choices=["mqar", "telemetry", "real_embodied"])
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--target_density", type=float, default=0.10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        dataset_type=args.dataset,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        target_density=args.target_density,
        device_name=args.device,
        checkpoint_dir=args.checkpoint_dir,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        seed=args.seed,
    )
