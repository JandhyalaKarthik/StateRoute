#!/usr/bin/env python3
"""20-step 4K real-text training throughput check for PyTorch MPS and MLX.

This is a systems smoke benchmark, not a convergence or model-quality run.  It
uses the same packed uint16 token windows and model dimensions in each backend.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MANIFEST = Path(
    "from_scratch_130m/metrics/real_text_pilot/data/"
    "fineweb_edu_sample10bt_gpt2_87f09149/manifest.json"
)
DEFAULT_RESULTS = Path("from_scratch_130m/metrics/real_text_pilot")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--backend", choices=("both", "torch", "mlx"), default="both")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=4096)
    parser.add_argument("--k-max", type=int, default=0)
    parser.add_argument("--target-density", type=float, default=1.0)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.warmup_steps < args.steps:
        parser.error("steps must be positive and warmup-steps must be in [0, steps)")
    if args.batch_size < 1 or args.sequence_length < 2:
        parser.error("batch-size must be positive and sequence-length at least 2")
    if args.w_sink < 0 or args.w_nursery < 1 or args.k_max < 0:
        parser.error("require w-sink >= 0, w-nursery >= 1, and k-max >= 0")
    if not 0.0 <= args.target_density <= 1.0:
        parser.error("target-density must be between 0 and 1")
    return args


def load_training_tokens(manifest_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_dir = manifest_path.parent
    shards = manifest["splits"]["train"]["shards"]
    arrays = []
    for shard in shards:
        path = data_dir / shard["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if hashlib_sha256(path) != shard["sha256"]:
            raise ValueError(f"SHA-256 mismatch in token shard: {path}")
        if path.stat().st_size != int(shard["tokens"]) * np.dtype(np.uint16).itemsize:
            raise ValueError(f"unexpected uint16 shard size: {path}")
        ids = np.fromfile(path, dtype=np.uint16)
        if ids.size != int(shard["tokens"]):
            raise ValueError(f"truncated token shard: {path}")
        arrays.append(ids)
    if not arrays:
        raise ValueError("manifest contains no training shards")
    tokens = np.concatenate(arrays)
    expected = int(manifest["splits"]["train"]["tokens"])
    if tokens.size != expected:
        raise ValueError(f"manifest has {expected} tokens but shards contain {tokens.size}")
    return tokens, manifest


def batch_window(tokens: np.ndarray, step: int, batch_size: int, seq_len: int) -> np.ndarray:
    width = seq_len
    max_start = len(tokens) - width
    if max_start < 0:
        raise ValueError(f"need at least {width} train tokens, found {len(tokens)}")
    base = (step * batch_size * width) % (max_start + 1)
    starts = [(base + i * width) % (max_start + 1) for i in range(batch_size)]
    return np.stack([tokens[start : start + width] for start in starts]).astype(np.int32)


def make_config(
    w_sink: int = 4,
    w_nursery: int = 4096,
    k_max: int = 0,
    target_density: float = 1.0,
):
    from from_scratch_130m.src.config import StateRoute130MConfig

    return StateRoute130MConfig(
        vocab_size=50_257,
        d_model=384,
        num_hidden_layers=8,
        num_heads=6,
        num_kv_heads=6,
        d_head=64,
        d_state=64,
        d_conv=4,
        expand=2,
        intermediate_size=704,
        max_position_embeddings=4096,
        w_sink=w_sink,
        w_nursery=w_nursery,
        k_max=k_max,
        target_density=target_density,
        tie_word_embeddings=True,
    )


def run_torch(args: argparse.Namespace, tokens: np.ndarray) -> dict[str, Any]:
    import torch
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    torch.manual_seed(args.seed)
    device = torch.device("mps")
    config = make_config(
        w_sink=args.w_sink,
        w_nursery=args.w_nursery,
        k_max=args.k_max,
        target_density=args.target_density,
    )
    model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        attention_query_chunk_size=64,
    ).to(device)
    model.train()
    parameter_count = model.num_parameters()
    if parameter_count != 39_039_896:
        raise RuntimeError(f"unexpected PyTorch parameter count: {parameter_count:,}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
        eps=1e-8, weight_decay=0.01,
    )
    torch.mps.empty_cache()
    torch.mps.synchronize()
    baseline_driver = int(torch.mps.driver_allocated_memory())
    times: list[float] = []
    losses: list[float] = []
    sampled_driver: list[int] = []
    sampled_tensor: list[int] = []

    for step in range(args.steps):
        window = batch_window(tokens, step, args.batch_size, args.sequence_length)
        batch = torch.from_numpy(window.copy()).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        logits, loss = model(
            input_ids=batch,
            labels=batch,
            target_density=args.target_density,
        )
        loss.backward()
        optimizer.step()
        torch.mps.synchronize()
        times.append(time.perf_counter() - started)
        losses.append(float(loss.detach().item()))
        sampled_driver.append(int(torch.mps.driver_allocated_memory()))
        sampled_tensor.append(int(torch.mps.current_allocated_memory()))
        phase = "warmup" if step < args.warmup_steps else "measure"
        print(
            f"pytorch_mps step={step + 1:02d}/{args.steps} phase={phase} "
            f"step_s={times[-1]:.3f} loss={losses[-1]:.4f} "
            f"driver_mib={sampled_driver[-1] / (1024 ** 2):.1f}",
            flush=True,
        )
        del logits, loss, batch

    measured = times[args.warmup_steps :]
    measured_tokens = args.batch_size * args.sequence_length * len(measured)
    elapsed = sum(measured)
    return {
        "backend": "pytorch_mps",
        "device": str(device),
        "dtype": "float32",
        "parameters": parameter_count,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "w_sink": args.w_sink,
        "w_nursery": args.w_nursery,
        "k_max": args.k_max,
        "target_density": args.target_density,
        "measured_steps": len(measured),
        "measured_step_seconds_mean": statistics.mean(measured),
        "measured_step_seconds_median": statistics.median(measured),
        "measured_step_seconds_p95": float(np.percentile(measured, 95)),
        "input_tokens_per_second": measured_tokens / elapsed,
        "next_token_targets_per_second": (
            args.batch_size * (args.sequence_length - 1) * len(measured) / elapsed
        ),
        "train_loss_first": losses[0],
        "train_loss_last": losses[-1],
        "memory_baseline_driver_bytes": baseline_driver,
        "memory_max_sampled_driver_bytes": max(sampled_driver, default=0),
        "memory_max_sampled_tensor_bytes": max(sampled_tensor, default=0),
        "memory_note": (
            "PyTorch MPS exposes current allocation counters here, not a peak counter; "
            "maximum sampled at optimizer-step boundaries, not a true transient peak."
        ),
        "step_seconds": times,
        "losses": losses,
    }


def run_mlx(args: argparse.Namespace, tokens: np.ndarray) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX

    mx.random.seed(args.seed)
    model = StateRoute130MCausalLMMLX(
        make_config(
            w_sink=args.w_sink,
            w_nursery=args.w_nursery,
            k_max=args.k_max,
            target_density=args.target_density,
        ),
        query_chunk_size=64,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
    )
    model_count = model.num_parameters()
    if model_count != 39_039_896:
        raise RuntimeError(
            f"unexpected MLX parameter count: {model_count:,} (expected 39,039,896)"
        )
    model.train()
    optimizer = optim.AdamW(
        learning_rate=args.learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.01,
        bias_correction=True,
    )

    def loss_fn(current_model, input_ids):
        _, loss = current_model(
            input_ids=input_ids,
            labels=input_ids,
            target_density=args.target_density,
        )
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    mx.reset_peak_memory()
    times: list[float] = []
    losses: list[float] = []
    active_samples: list[int] = []
    cache_samples: list[int] = []

    for step in range(args.steps):
        window = batch_window(tokens, step, args.batch_size, args.sequence_length)
        batch = mx.array(window.astype(np.int32, copy=False), dtype=mx.int32)
        started = time.perf_counter()
        loss, gradients = loss_and_grad(model, batch)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        times.append(time.perf_counter() - started)
        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"non-finite MLX loss at step {step + 1}")
        losses.append(loss_value)
        active_samples.append(int(mx.get_active_memory()))
        cache_samples.append(int(mx.get_cache_memory()))
        phase = "warmup" if step < args.warmup_steps else "measure"
        print(
            f"mlx step={step + 1:02d}/{args.steps} phase={phase} "
            f"step_s={times[-1]:.3f} loss={loss_value:.4f} "
            f"active_mib={active_samples[-1] / (1024 ** 2):.1f}",
            flush=True,
        )

    measured = times[args.warmup_steps :]
    measured_tokens = args.batch_size * args.sequence_length * len(measured)
    elapsed = sum(measured)
    return {
        "backend": "mlx",
        "device": str(mx.default_device()),
        "dtype": "float32",
        "parameters": model_count,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "w_sink": args.w_sink,
        "w_nursery": args.w_nursery,
        "k_max": args.k_max,
        "target_density": args.target_density,
        "measured_steps": len(measured),
        "measured_step_seconds_mean": statistics.mean(measured),
        "measured_step_seconds_median": statistics.median(measured),
        "measured_step_seconds_p95": float(np.percentile(measured, 95)),
        "input_tokens_per_second": measured_tokens / elapsed,
        "next_token_targets_per_second": (
            args.batch_size * (args.sequence_length - 1) * len(measured) / elapsed
        ),
        "train_loss_first": losses[0],
        "train_loss_last": losses[-1],
        "memory_peak_active_bytes": int(mx.get_peak_memory()),
        "memory_max_sampled_active_bytes": max(active_samples, default=0),
        "memory_max_sampled_cache_bytes": max(cache_samples, default=0),
        "memory_note": "MLX peak reports allocator-tracked peak active bytes since reset.",
        "step_seconds": times,
        "losses": losses,
    }


def main() -> None:
    args = parse_args()
    tokens, manifest = load_training_tokens(args.manifest)
    if int(manifest["tokenizer"]["vocab_size"]) != 50_257:
        raise ValueError("the pilot benchmark requires the GPT-2 50,257-token vocabulary")
    if len(tokens) < args.sequence_length + 1:
        raise ValueError("training shard is shorter than the requested context")

    runners = []
    if args.backend in ("both", "torch"):
        runners.append(run_torch)
    if args.backend in ("both", "mlx"):
        runners.append(run_mlx)
    results = []
    for runner in runners:
        print(f"starting {runner.__name__}", flush=True)
        result = runner(args, tokens)
        result["dataset_revision"] = manifest["source"]["revision"]
        result["tokenizer_revision"] = manifest["tokenizer"]["revision"]
        results.append(result)
        print(
            f"{result['backend']}: params={result['parameters']:,} "
            f"measured_tok_s={result['input_tokens_per_second']:.1f} "
            f"step_median={result['measured_step_seconds_median']:.3f}s "
            f"loss={result['train_loss_first']:.4f}->{result['train_loss_last']:.4f}",
            flush=True,
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    result_name = (
        "throughput_4k_20step.json"
        if args.k_max == 0 and args.w_nursery == args.sequence_length
        else f"throughput_4k_k{args.k_max}_n{args.w_nursery}_rho{args.target_density:g}.json"
    )
    result_path = args.results_dir / result_name
    payload = {
        "benchmark": "FineWeb-Edu sample-10BT GPT-2 BPE 4K StateRoute training throughput smoke",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_manifest": str(args.manifest),
        "data_tokens_available": int(tokens.size),
        "data_manifest_sha256": hashlib_sha256(args.manifest),
        "model": {
            "vocab_size": 50_257,
            "d_model": 384,
            "layers": 8,
            "heads": 6,
            "head_dim": 64,
            "d_state": 64,
            "intermediate_size": 704,
            "tied_embeddings": True,
            "use_rope": True,
            "attention_gate_mode": "identity_tanh",
            "ssm_scale_init": 0.1,
            "predictive_router_scores": True,
            "attention_budget": {
                "w_sink": args.w_sink,
                "w_nursery": args.w_nursery,
                "k_max": args.k_max,
            },
            "target_density_for_loss": args.target_density,
        },
        "results": results,
        "interpretation": (
            "Throughput-only smoke: these optimizer updates do not establish "
            "convergence, held-out perplexity, retrieval quality, or parity with "
            "a trained dense teacher. Sparse attention prefill remains query-tiled."
        ),
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"saved={result_path}")


def hashlib_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
