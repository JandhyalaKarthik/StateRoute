#!/usr/bin/env python3
"""Resumable dense GPT-2-tokenized real-text training on PyTorch MPS/CPU/CUDA.

The current pilot is intentionally dense: k_max=0, a full-context nursery,
and target_density=1.0. This establishes a real-text LM baseline before any
Zone-3 distillation. Checkpoints include model, AdamW, scheduler, step, and RNG
state. Window selection is deterministic from the global step, so a resumed
run consumes the same next batch as an uninterrupted run.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_real_text_4k import batch_window, make_config


DEFAULT_MANIFEST = Path(
    "from_scratch_130m/metrics/real_text_pilot/data/"
    "fineweb_edu_sample10bt_gpt2_87f09149/manifest.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--run-dir", type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/dense_run"),
    )
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=2442)
    parser.add_argument(
        "--stop-after-steps", type=int, default=None,
        help="pause and checkpoint at this step while retaining the full --steps schedule",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument(
        "--schedule", choices=("cosine", "wsd"), default="cosine",
        help="cosine decays throughout; wsd warms up, holds peak LR, then cosine-cools",
    )
    parser.add_argument(
        "--decay-fraction", type=float, default=0.1,
        help="fraction of total steps used for the final WSD cooldown",
    )
    parser.add_argument(
        "--checkpoint-steps", type=int, nargs="*", default=[],
        help="also save full-state named snapshots at these optimizer steps",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path, default=None)
    initialization.add_argument(
        "--init-from-model", type=Path, default=None,
        help="load model weights only and start a fresh optimizer/schedule",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 2:
        parser.error("steps and batch size must be positive; sequence length must be >= 2")
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= args.steps:
        parser.error("stop-after-steps must be between 1 and steps")
    if args.learning_rate <= 0 or not 0 < args.min_lr_ratio <= 1:
        parser.error("learning rate must be positive and min-lr-ratio in (0, 1]")
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("warmup-steps must be in [0, steps)")
    if not 0 < args.decay_fraction <= 1:
        parser.error("decay-fraction must be in (0, 1]")
    if len(set(args.checkpoint_steps)) != len(args.checkpoint_steps):
        parser.error("checkpoint-steps must not contain duplicates")
    if any(step < 1 or step > args.steps for step in args.checkpoint_steps):
        parser.error("checkpoint-steps must be between 1 and steps")
    args.checkpoint_steps = sorted(args.checkpoint_steps)
    if args.schedule == "wsd":
        decay_steps = max(1, math.ceil(args.steps * args.decay_fraction))
        decay_start = args.steps - decay_steps
        if args.warmup_steps >= decay_start:
            parser.error("WSD warmup must finish before its cooldown begins")
    if min(args.eval_interval, args.eval_batches, args.save_interval, args.log_interval) < 1:
        parser.error("eval/save/log intervals and eval-batches must be positive")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(manifest_path: Path, split: str) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split not in manifest["splits"]:
        raise KeyError(f"split {split!r} is missing from {manifest_path}")
    arrays = []
    for shard in manifest["splits"][split]["shards"]:
        path = manifest_path.parent / shard["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        expected_tokens = int(shard["tokens"])
        expected_bytes = expected_tokens * np.dtype(np.uint16).itemsize
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"unexpected uint16 shard size: {path}")
        if sha256_file(path) != shard["sha256"]:
            raise ValueError(f"SHA-256 mismatch in token shard: {path}")
        ids = np.fromfile(path, dtype=np.uint16)
        if ids.size != expected_tokens:
            raise ValueError(f"truncated token shard: {path}")
        arrays.append(ids)
    tokens = np.concatenate(arrays) if arrays else np.empty((0,), dtype=np.uint16)
    expected = int(manifest["splits"][split]["tokens"])
    if tokens.size != expected:
        raise ValueError(f"manifest declares {expected} {split} tokens, found {tokens.size}")
    return tokens, manifest


def choose_device(torch, name: str):
    if name != "auto":
        device = torch.device(name)
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return device
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(torch, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def build_scheduler(torch, optimizer, args):
    decay_steps = max(1, math.ceil(args.steps * args.decay_fraction))
    decay_start = args.steps - decay_steps

    def lr_scale(step: int) -> float:
        if args.warmup_steps and step < args.warmup_steps:
            return max(1, step) / args.warmup_steps
        if args.schedule == "wsd":
            if step <= decay_start:
                return 1.0
            progress = (step - decay_start) / max(1, args.steps - decay_start)
        else:
            progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)


def evaluate(
    torch,
    model,
    tokens: np.ndarray,
    *,
    device,
    sequence_length: int,
    batch_count: int,
) -> dict[str, Any]:
    import torch.nn.functional as F

    model.eval()
    total_nll = 0.0
    total_count = 0
    total_correct = 0
    early_nll = 0.0
    early_count = 0
    early_correct = 0
    late_nll = 0.0
    late_count = 0
    late_correct = 0
    max_start = len(tokens) - sequence_length
    if max_start < 0:
        raise ValueError("validation split is shorter than sequence length")
    window_count = min(batch_count, max_start + 1)
    starts = np.linspace(0, max_start, num=window_count, dtype=np.int64)
    target_positions = torch.arange(1, sequence_length, device=device)
    boundary = min(256, sequence_length)
    early_mask = target_positions < boundary
    late_mask = target_positions >= boundary
    with torch.no_grad():
        for start in starts:
            window = tokens[int(start) : int(start) + sequence_length]
            batch = torch.from_numpy(window.astype(np.int32, copy=True)).to(
                device=device, dtype=torch.long
            ).unsqueeze(0)
            logits = model(input_ids=batch, target_density=1.0)
            shift_logits = logits[:, :-1, :].float()
            shift_labels = batch[:, 1:]
            losses = F.cross_entropy(
                shift_logits.reshape(-1, model.config.vocab_size),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(1, sequence_length - 1)
            correct = shift_logits.argmax(dim=-1) == shift_labels
            total_nll += float(losses.sum().item())
            total_count += losses.numel()
            total_correct += int(correct.sum().item())
            if early_mask.any():
                early_nll += float(losses[:, early_mask].sum().item())
                early_count += int(early_mask.sum().item())
                early_correct += int(correct[:, early_mask].sum().item())
            if late_mask.any():
                late_nll += float(losses[:, late_mask].sum().item())
                late_count += int(late_mask.sum().item())
                late_correct += int(correct[:, late_mask].sum().item())
            del logits, shift_logits, shift_labels, losses, correct, batch
    model.train()
    mean_nll = total_nll / max(1, total_count)
    early_ce = early_nll / max(1, early_count)
    late_ce = late_nll / max(1, late_count)
    return {
        "validation_ce": mean_nll,
        "validation_perplexity": math.exp(mean_nll),
        "validation_top1_accuracy": total_correct / max(1, total_count),
        "early_ce_targets_lt_256": early_ce,
        "early_perplexity_targets_lt_256": math.exp(early_ce),
        "early_top1_accuracy_targets_lt_256": early_correct / max(1, early_count),
        "post_nursery_ce_targets_ge_256": late_ce,
        "post_nursery_perplexity_targets_ge_256": math.exp(late_ce),
        "post_nursery_top1_accuracy_targets_ge_256": late_correct / max(1, late_count),
        "validation_targets": float(total_count),
        "validation_windows": float(window_count),
        "validation_window_start_min": float(starts[0]),
        "validation_window_start_max": float(starts[-1]),
    }


def atomic_torch_save(torch, payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def rng_state(torch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(torch, state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "torch_mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"])


def main() -> None:
    args = parse_args()
    import torch
    from torch.optim import AdamW

    train_tokens, manifest = load_split(args.manifest, "train")
    validation_tokens, val_manifest = load_split(args.manifest, "validation")
    if manifest["tokenizer"] != val_manifest["tokenizer"]:
        raise ValueError("training and validation tokenizers differ")
    if int(manifest["tokenizer"]["vocab_size"]) != 50_257:
        raise ValueError("this pilot expects the GPT-2 50,257-token vocabulary")
    if min(len(train_tokens), len(validation_tokens)) < args.sequence_length + 1:
        raise ValueError("train and validation splits must exceed sequence length")

    device = choose_device(torch, args.device)
    seed_everything(torch, args.seed)
    config = make_config()
    config.max_position_embeddings = args.sequence_length
    config.w_nursery = args.sequence_length
    config.k_max = 0
    config.target_density = 1.0

    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM

    model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        attention_query_chunk_size=64,
    ).to(device)
    if args.init_from_model is not None:
        initial_state = torch.load(
            args.init_from_model, map_location="cpu", weights_only=False
        )
        if isinstance(initial_state, dict) and "model" in initial_state:
            initial_state = initial_state["model"]
        model.load_state_dict(initial_state)
    if model.num_parameters() != 39_039_896:
        raise RuntimeError(f"unexpected pilot model size: {model.num_parameters():,}")
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(torch, optimizer, args)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest_digest = sha256_file(args.manifest)
    metadata = {
        "manifest_sha256": manifest_digest,
        "dataset_revision": manifest["source"]["revision"],
        "tokenizer_revision": manifest["tokenizer"]["revision"],
        "model_parameters": model.num_parameters(),
        "device": str(device),
        "sequence_length": args.sequence_length,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "min_lr_ratio": args.min_lr_ratio,
        "warmup_steps": args.warmup_steps,
        "schedule": args.schedule,
        "decay_fraction": args.decay_fraction,
        "decay_start_step": (
            args.steps - max(1, math.ceil(args.steps * args.decay_fraction))
            if args.schedule == "wsd" else None
        ),
        "checkpoint_steps": args.checkpoint_steps,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "initialized_from": (
            str(args.init_from_model.resolve())
            if args.init_from_model is not None else None
        ),
        "eval_interval": args.eval_interval,
        "eval_batches": args.eval_batches,
        "save_interval": args.save_interval,
        "log_interval": args.log_interval,
        "dtype": "float32",
        "model_config": dataclasses.asdict(config),
        "model_options": {
            "use_rope": True,
            "ssm_scale_init": 0.1,
            "attention_gate_mode": "identity_tanh",
            "predictive_router_scores": True,
            "attention_query_chunk_size": 64,
        },
        "routing": {"k_max": 0, "target_density": 1.0},
    }
    # Normalize tuples and scalar types so JSON metadata and checkpoint
    # metadata compare identically after a save/load cycle.
    metadata = json.loads(json.dumps(metadata))
    metadata_path = args.run_dir / "run_metadata.json"
    if metadata_path.exists():
        old_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old_metadata != metadata:
            differences = sorted(
                key for key in set(old_metadata) | set(metadata)
                if old_metadata.get(key) != metadata.get(key)
            )
            raise ValueError(
                "run metadata differs in " + ", ".join(differences)
                + "; use a new run directory or resume matching config"
            )
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    global_step = 0
    best_validation_ce = float("inf")
    latest_checkpoint_path = args.run_dir / "latest.pt"
    if args.resume is None and latest_checkpoint_path.exists():
        raise FileExistsError(
            f"{latest_checkpoint_path} already exists; resume it or choose a new run directory"
        )
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["metadata"] != metadata:
            raise ValueError("checkpoint metadata does not match this run configuration")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = int(checkpoint["step"])
        best_validation_ce = float(checkpoint["best_validation_ce"])
        restore_rng(torch, checkpoint["rng"])
        if global_step >= args.steps:
            raise ValueError(f"checkpoint step {global_step} already reached --steps={args.steps}")
        print(f"resumed checkpoint={args.resume} step={global_step}", flush=True)

    run_until_step = (
        args.steps if args.stop_after_steps is None
        else min(args.steps, args.stop_after_steps)
    )
    if run_until_step <= global_step:
        raise ValueError(
            f"stop point {run_until_step} must be greater than current step {global_step}"
        )

    metrics_path = args.run_dir / "metrics.jsonl"
    mode = "a" if global_step else "w"
    metrics_file = metrics_path.open(mode, encoding="utf-8", buffering=1)

    def save_checkpoint() -> None:
        state = {
            "step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_validation_ce": best_validation_ce,
            "metadata": metadata,
            "rng": rng_state(torch),
        }
        atomic_torch_save(torch, state, args.run_dir / "latest.pt")
        if global_step in args.checkpoint_steps:
            snapshot_path = args.run_dir / f"checkpoint_step_{global_step:08d}.pt"
            atomic_torch_save(torch, state, snapshot_path)
            print(f"saved named checkpoint: {snapshot_path}", flush=True)

    def record(row: dict[str, Any]) -> None:
        row["created_utc"] = datetime.now(timezone.utc).isoformat()
        metrics_file.write(json.dumps(row, sort_keys=True) + "\n")

    try:
        if global_step == 0:
            baseline = evaluate(
                torch, model, validation_tokens, device=device,
                sequence_length=args.sequence_length, batch_count=args.eval_batches,
            )
            best_validation_ce = baseline["validation_ce"]
            record({"step": 0, "kind": "validation", **baseline})
            atomic_torch_save(
                torch, model.state_dict(), args.run_dir / "best_model.pt"
            )
            print(f"step=0 validation_ce={baseline['validation_ce']:.4f} "
                  f"ppl={baseline['validation_perplexity']:.2f}", flush=True)
            save_checkpoint()

        step_times: list[float] = []
        while global_step < run_until_step:
            model.train()
            window = batch_window(
                train_tokens, global_step, args.batch_size, args.sequence_length
            )
            batch = torch.from_numpy(window.copy()).to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            if device.type == "mps":
                torch.mps.synchronize()
            started = time.perf_counter()
            _, loss = model(
                input_ids=batch,
                labels=batch,
                target_density=1.0,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {global_step + 1}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.perf_counter() - started)
            loss_value = float(loss.detach().item())
            global_step += 1
            del batch, loss

            if global_step % args.log_interval == 0 or global_step == run_until_step:
                recent = step_times[-args.log_interval :]
                mean_step = statistics.mean(recent)
                tok_s = args.batch_size * args.sequence_length / mean_step
                print(
                    f"step={global_step}/{args.steps} loss={loss_value:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.3g} tok_s={tok_s:.1f}",
                    flush=True,
                )
                record({
                    "step": global_step,
                    "kind": "train",
                    "train_loss": loss_value,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "mean_step_seconds": mean_step,
                    "input_tokens_per_second": tok_s,
                })

            if global_step % args.eval_interval == 0 or global_step == run_until_step:
                validation = evaluate(
                    torch, model, validation_tokens, device=device,
                    sequence_length=args.sequence_length,
                    batch_count=args.eval_batches,
                )
                improved = validation["validation_ce"] < best_validation_ce
                if improved:
                    best_validation_ce = validation["validation_ce"]
                    atomic_torch_save(
                        torch, model.state_dict(), args.run_dir / "best_model.pt"
                    )
                record({
                    "step": global_step,
                    "kind": "validation",
                    "best_validation_ce": best_validation_ce,
                    **validation,
                })
                print(
                    f"step={global_step} validation_ce={validation['validation_ce']:.4f} "
                    f"ppl={validation['validation_perplexity']:.2f} "
                    f"early_ce={validation['early_ce_targets_lt_256']:.4f} "
                    f"post256_ce={validation['post_nursery_ce_targets_ge_256']:.4f}",
                    flush=True,
                )

            if (
                global_step % args.save_interval == 0
                or global_step == run_until_step
                or global_step in args.checkpoint_steps
            ):
                save_checkpoint()

        if global_step == args.steps:
            print(f"training complete; latest checkpoint: {args.run_dir / 'latest.pt'}")
        else:
            print(f"paused at step={global_step}; latest checkpoint: {args.run_dir / 'latest.pt'}")
    finally:
        metrics_file.close()


if __name__ == "__main__":
    main()
