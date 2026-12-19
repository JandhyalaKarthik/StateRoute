"""Train the full 130M StateRoute causal LM with MLX on Apple Silicon.

This entrypoint uses the repository's synthetic MQAR data generator. It is a
local architecture/training path, not a pretrained model or a language-model
pretraining recipe. Checkpoints are MLX safetensors files.
"""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch

from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.data.mqar_dataset import MQARTaskConfig, generate_mqar_batch
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX


def _batch(
    config: StateRoute130MConfig,
    seq_len: int,
    batch_size: int,
    num_kv_pairs: int = 32,
    num_queries: int = 4,
):
    task = MQARTaskConfig(
        vocab_size=config.vocab_size,
        seq_len=seq_len,
        num_kv_pairs=num_kv_pairs,
        num_queries=num_queries,
        device="cpu",
    )
    input_ids, labels, _ = generate_mqar_batch(task, batch_size=batch_size, device="cpu")
    return (
        mx.array(input_ids.numpy().astype(np.int32), dtype=mx.int32),
        mx.array(labels.numpy().astype(np.int32), dtype=mx.int32),
    )


def _fixed_validation_batch(
    config: StateRoute130MConfig,
    seq_len: int,
    batch_size: int,
    seed: int,
    num_kv_pairs: int = 32,
    num_queries: int = 4,
):
    """Build a reproducible held-out batch without advancing training RNGs."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return _batch(config, seq_len, batch_size, num_kv_pairs, num_queries)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def _validate(model, input_ids, labels, target_density: float):
    """Measure CE, retrieval accuracy, exact match, and router activation rate."""
    logits, _, aux_list = model(
        input_ids=input_ids,
        labels=labels,
        target_density=target_density,
        return_aux_info=True,
    )
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    safe_labels = mx.maximum(shift_labels, 0)
    target_logits = mx.take_along_axis(
        shift_logits, mx.stop_gradient(safe_labels[..., None]), axis=-1
    ).squeeze(-1)
    token_nll = mx.logsumexp(shift_logits, axis=-1) - target_logits
    token_nll = mx.where(valid, token_nll, 0.0)
    predictions = mx.argmax(shift_logits, axis=-1)
    correct = (predictions == shift_labels) & valid
    query_counts = mx.sum(valid.astype(mx.int32), axis=-1)
    sequence_exact = mx.all((predictions == shift_labels) | ~valid, axis=-1)
    total_targets = mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)
    activation_rates = [aux["router_activation_rate"] for aux in aux_list]
    router_activation_rate = (
        mx.mean(mx.stack(activation_rates)) if activation_rates else mx.array(0.0)
    )
    values = (
        mx.sum(token_nll) / total_targets,
        mx.sum(correct.astype(mx.float32)) / total_targets,
        mx.sum((sequence_exact & (query_counts > 0)).astype(mx.float32))
        / mx.maximum(mx.sum((query_counts > 0).astype(mx.float32)), 1.0),
        router_activation_rate,
    )
    mx.eval(*values)
    return {
        "val_loss": float(values[0].item()),
        "val_accuracy_pct": 100.0 * float(values[1].item()),
        "val_exact_match_pct": 100.0 * float(values[2].item()),
        "val_targets": int(mx.sum(valid.astype(mx.int32)).item()),
        "val_router_activation_rate": float(values[3].item()),
    }
def train(
    steps: int = 20,
    seq_len: int = 128,
    batch_size: int = 1,
    learning_rate: float = 1e-4,
    target_density: float = 0.10,
    seed: int = 42,
    checkpoint: str | None = None,
    log_every: int = 1,
    eval_every: int = 10,
    val_batch_size: int = 16,
    metrics_file: str | None = None,
    init_weights: str | None = None,
    data_skip_batches: int = 0,
    step_offset: int = 0,
    num_kv_pairs: int = 32,
    num_queries: int = 4,
):
    if steps < 1 or seq_len < 2 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive; seq_len must be at least 2")
    if log_every < 1:
        raise ValueError("log_every must be positive")
    if eval_every < 1 or val_batch_size < 1:
        raise ValueError("eval_every and val_batch_size must be positive")
    if data_skip_batches < 0:
        raise ValueError("data_skip_batches must be non-negative")
    if step_offset < 0:
        raise ValueError("step_offset must be non-negative")
    if num_kv_pairs < 1 or not 1 <= num_queries <= num_kv_pairs:
        raise ValueError("require num_kv_pairs >= 1 and 1 <= num_queries <= num_kv_pairs")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mx.random.seed(seed)

    # This is the canonical complete configuration (129,906,876 trainable
    # parameters with tied token embeddings), not a reduced-width test model.
    config = StateRoute130MConfig(target_density=target_density, intermediate_size=704)
    model = StateRoute130MCausalLMMLX(config, query_chunk_size=32)
    reference_count = StateRoute130MCausalLM(config).num_parameters()
    model_count = model.num_parameters()
    if model_count != reference_count:
        raise RuntimeError(
            f"MLX/PyTorch parameter-count mismatch: MLX={model_count:,}, "
            f"PyTorch={reference_count:,}"
        )
    if init_weights:
        model.load_weights(str(Path(init_weights).expanduser()))
        print(
            f"initialized_from_weights={Path(init_weights).expanduser()} "
            "optimizer_state=reset"
        )
    model.train()

    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.01,
        bias_correction=True,
    )

    def loss_fn(current_model, input_ids, labels):
        _, loss = current_model(
            input_ids=input_ids,
            labels=labels,
            target_density=target_density,
        )
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    start_time = time.perf_counter()
    last_loss = math.nan
    supervised_tokens = 0
    val_input_ids, val_labels = _fixed_validation_batch(
        config,
        seq_len,
        val_batch_size,
        seed + 100_003,
        num_kv_pairs,
        num_queries,
    )
    metrics_path = Path(metrics_file).expanduser() if metrics_file else None
    metrics_writer = None
    metrics_handle = None
    if metrics_path:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_handle = metrics_path.open("w", newline="")
        metrics_writer = csv.DictWriter(
            metrics_handle,
            fieldnames=(
                "step",
                "phase_step",
                "train_loss",
                "train_batch_ce",
                "train_batch_accuracy_pct",
                "train_batch_exact_match_pct",
                "val_loss",
                "val_accuracy_pct",
                "val_exact_match_pct",
                "val_targets",
                "elapsed_seconds",
                "tokens_per_second",
            ),
        )
        metrics_writer.writeheader()

    print(
        f"MLX device={mx.default_device()} params={model_count:,} "
        f"steps={step_offset + steps} phase_steps={steps} "
        f"batch={batch_size} seq_len={seq_len} "
        f"kv_pairs={num_kv_pairs} queries={num_queries} "
        f"fixed_val_batch={val_batch_size} eval_every={eval_every} "
        f"data_skip_batches={data_skip_batches}"
    )
    try:
        # Step zero is the honest initialization baseline for the fixed held-out
        # set. This makes progress comparisons independent of noisy train loss.
        model.eval()
        initial_validation = _validate(model, val_input_ids, val_labels, target_density)
        print(
            f"step={step_offset:04d}/{step_offset + steps} "
            f"val_loss={initial_validation['val_loss']:.6f} "
            f"val_accuracy={initial_validation['val_accuracy_pct']:.2f}% "
            f"val_exact_match={initial_validation['val_exact_match_pct']:.2f}%"
        )
        if metrics_writer:
            metrics_writer.writerow(
                {
                    "step": step_offset,
                    "phase_step": 0,
                    "train_loss": "",
                    "train_batch_ce": "",
                    "train_batch_accuracy_pct": "",
                    "train_batch_exact_match_pct": "",
                    **initial_validation,
                    "elapsed_seconds": 0.0,
                    "tokens_per_second": 0.0,
                }
            )
            metrics_handle.flush()
        model.train()

        # Advance the seeded synthetic-data stream when continuing from a
        # weights-only checkpoint, so a staged run sees the same batches that
        # one uninterrupted run would have used after this offset.
        for _ in range(data_skip_batches):
            _batch(config, seq_len, batch_size, num_kv_pairs, num_queries)

        for step in range(1, steps + 1):
            input_ids, labels = _batch(
                config, seq_len, batch_size, num_kv_pairs, num_queries
            )
            supervised_tokens += int(mx.sum((labels[:, 1:] != -100).astype(mx.int32)).item())
            loss, gradients = loss_and_grad(model, input_ids, labels)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
            last_loss = float(loss.item())
            if not math.isfinite(last_loss):
                raise FloatingPointError(
                    f"non-finite loss at step {step_offset + step}: {last_loss}"
                )
            train_batch_metrics = None
            if metrics_writer:
                model.eval()
                train_batch_metrics = _validate(
                    model, input_ids, labels, target_density
                )
                model.train()
            if step == 1 or step % log_every == 0 or step == steps:
                elapsed = time.perf_counter() - start_time
                tokens_per_second = batch_size * seq_len * step / max(elapsed, 1e-9)
                print(
                    f"step={step_offset + step:04d}/{step_offset + steps} "
                    f"train_loss={last_loss:.6f} "
                    + (
                        f"train_ce={train_batch_metrics['val_loss']:.6f} "
                        f"train_accuracy={train_batch_metrics['val_accuracy_pct']:.2f}% "
                        f"train_router_activation_rate="
                        f"{train_batch_metrics['val_router_activation_rate']:.3f} "
                        if train_batch_metrics
                        else ""
                    )
                    + f"elapsed_s={elapsed:.2f} tokens_per_s={tokens_per_second:.1f}"
                )

            global_step = step_offset + step
            validation = None
            if global_step % eval_every == 0 or step == steps:
                model.eval()
                validation = _validate(model, val_input_ids, val_labels, target_density)
                elapsed = time.perf_counter() - start_time
                tokens_per_second = batch_size * seq_len * step / max(elapsed, 1e-9)
                print(
                    f"  validation step={global_step:04d} loss={validation['val_loss']:.6f} "
                    f"accuracy={validation['val_accuracy_pct']:.2f}% "
                    f"exact_match={validation['val_exact_match_pct']:.2f}% "
                    f"router_activation_rate="
                    f"{validation['val_router_activation_rate']:.3f} "
                    f"targets={validation['val_targets']}"
                )
                if metrics_writer:
                    metrics_writer.writerow(
                        {
                            "step": global_step,
                            "phase_step": step,
                            "train_loss": last_loss,
                            "train_batch_ce": train_batch_metrics["val_loss"],
                            "train_batch_accuracy_pct": train_batch_metrics[
                                "val_accuracy_pct"
                            ],
                            "train_batch_exact_match_pct": train_batch_metrics[
                                "val_exact_match_pct"
                            ],
                            "train_batch_router_activation_rate": train_batch_metrics[
                                "val_router_activation_rate"
                            ],
                            **{
                                key: value
                                for key, value in validation.items()
                                if key.startswith("val_")
                            },
                            "elapsed_seconds": elapsed,
                            "tokens_per_second": tokens_per_second,
                        }
                    )
                    metrics_handle.flush()
                model.train()
            elif metrics_writer:
                elapsed = time.perf_counter() - start_time
                tokens_per_second = batch_size * seq_len * step / max(elapsed, 1e-9)
                metrics_writer.writerow(
                    {
                        "step": global_step,
                        "phase_step": step,
                        "train_loss": last_loss,
                        "train_batch_ce": train_batch_metrics["val_loss"],
                        "train_batch_accuracy_pct": train_batch_metrics[
                            "val_accuracy_pct"
                        ],
                        "train_batch_exact_match_pct": train_batch_metrics[
                            "val_exact_match_pct"
                        ],
                        "train_batch_router_activation_rate": train_batch_metrics[
                            "val_router_activation_rate"
                        ],
                        "elapsed_seconds": elapsed,
                        "tokens_per_second": tokens_per_second,
                    }
                )
                metrics_handle.flush()
    finally:
        if metrics_handle:
            metrics_handle.close()

    elapsed = time.perf_counter() - start_time
    if checkpoint:
        checkpoint_path = Path(checkpoint).expanduser()
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(checkpoint_path))
        print(f"checkpoint={checkpoint_path}")
    model.eval()
    final_validation = _validate(model, val_input_ids, val_labels, target_density)
    if metrics_path:
        print(f"metrics_csv={metrics_path}")
    return {
        "steps": steps,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "parameters": model_count,
        "final_loss": last_loss,
        **final_validation,
        "initial_val_loss": initial_validation["val_loss"],
        "initial_val_accuracy_pct": initial_validation["val_accuracy_pct"],
        "initial_val_exact_match_pct": initial_validation["val_exact_match_pct"],
        "supervised_tokens": supervised_tokens,
        "elapsed_seconds": elapsed,
        "checkpoint": checkpoint,
        "metrics_file": str(metrics_path) if metrics_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--target-density", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--num-kv-pairs", type=int, default=32)
    parser.add_argument("--num-queries", type=int, default=4)
    parser.add_argument(
        "--metrics-file",
        type=str,
        default=None,
        help="Optional CSV path for fixed-validation loss/accuracy/exact-match metrics.",
    )
    parser.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Initialize model weights from a checkpoint; AdamW state starts fresh.",
    )
    parser.add_argument(
        "--data-skip-batches",
        type=int,
        default=0,
        help="Advance the seeded synthetic data stream before training (for staged runs).",
    )
    parser.add_argument(
        "--step-offset",
        type=int,
        default=0,
        help="Label this phase as continuing after prior optimizer updates.",
    )
    args = parser.parse_args()
    train(
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        target_density=args.target_density,
        seed=args.seed,
        checkpoint=args.checkpoint,
        log_every=args.log_every,
        eval_every=args.eval_every,
        val_batch_size=args.val_batch_size,
        metrics_file=args.metrics_file,
        init_weights=args.init_weights,
        data_skip_batches=args.data_skip_batches,
        step_offset=args.step_offset,
        num_kv_pairs=args.num_kv_pairs,
        num_queries=args.num_queries,
    )


if __name__ == "__main__":
    main()
