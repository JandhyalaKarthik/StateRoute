"""Adapt matched Qwen3 write-time routers with sampled-row output KL on Metal.

The frozen Qwen3 model supplies dense-teacher logits. Each span arm starts from
the same saved scorer checkpoint and gets a fresh AdamW optimizer. The router
student uses the hard production cache in the forward pass and a differentiable
soft top-k surrogate in the backward pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnose_qwen3_output_kl_ste_mlx import (  # noqa: E402
    _logits_from_hidden,
    _ste_chunked_forward,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--router-checkpoint", type=Path, required=True)
    parser.add_argument("--fineweb-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--train-windows", type=int, default=8)
    parser.add_argument("--heldout-windows", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--source-gpt2-tokens", type=int, default=8192)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=256)
    parser.add_argument("--k-max", type=int, default=256)
    parser.add_argument("--spans", type=int, nargs="+", default=[0, 7])
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--ste-temperature-ratio", type=float, default=0.5)
    parser.add_argument("--logit-temperature", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument(
        "--restart-every",
        type=int,
        default=10,
        help="Restart the MLX process at this interval after saving model and AdamW state.",
    )
    parser.add_argument("--seed", type=int, default=42042)
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 1 or args.train_windows < 1 or args.heldout_windows < 1:
        parser.error("steps and train/heldout window counts must be positive")
    if args.chunk_size > args.w_nursery:
        parser.error("chunk-size must not exceed w-nursery")
    if args.sequence_length < args.chunk_size * 4:
        parser.error("sequence-length must include the first post-pruning chunk")
    if args.sequence_length % args.chunk_size:
        parser.error("sequence-length must be divisible by chunk-size")
    first_pruned_position = args.chunk_size * 3
    if not 1 <= args.sample_count <= args.sequence_length - first_pruned_position:
        parser.error("sample-count must fit in post-pruning positions")
    if args.source_gpt2_tokens < args.sequence_length:
        parser.error("source-gpt2-tokens must be >= sequence-length")
    if args.learning_rate <= 0 or args.ste_temperature_ratio <= 0:
        parser.error("learning rate and STE temperature ratio must be positive")
    if args.logit_temperature <= 0 or args.eval_interval < 1:
        parser.error("logit temperature and eval interval must be positive")
    if args.restart_every < 1:
        parser.error("restart-every must be positive")
    if not args.spans or any(span < 0 or span > args.w_nursery for span in args.spans):
        parser.error("spans must be in [0, w-nursery]")
    if len(set(args.spans)) != len(args.spans):
        parser.error("span values must be unique")
    return args


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sample_positions(length: int, chunk_size: int, count: int) -> np.ndarray:
    start = chunk_size * 3
    positions = np.linspace(start, length - 1, num=count, dtype=np.int32)
    if np.unique(positions).size != count:
        raise ValueError("sample position generation produced duplicates")
    return positions


def _teacher_logits(mx, model, inputs, sample_positions):
    hidden = model.model(inputs)
    rows = mx.take(hidden, mx.array(sample_positions, dtype=mx.int32), axis=1)
    logits = _logits_from_hidden(model, rows).astype(mx.float32)
    mx.eval(logits)
    result = np.asarray(logits, dtype=np.float32).copy()
    del hidden, rows, logits
    return result


def _output_kl(mx, student_logits, teacher_logits, temperature):
    teacher_scaled = teacher_logits.astype(mx.float32) / temperature
    student_scaled = student_logits.astype(mx.float32) / temperature
    teacher_logp = teacher_scaled - mx.logsumexp(
        teacher_scaled, axis=-1, keepdims=True
    )
    student_logp = student_scaled - mx.logsumexp(
        student_scaled, axis=-1, keepdims=True
    )
    return mx.mean(
        mx.sum(mx.exp(teacher_logp) * (teacher_logp - student_logp), axis=-1)
    ) * (temperature**2)


def _layer_norms(tree_items, num_layers: int) -> list[float]:
    by_layer = []
    for layer_index in range(num_layers):
        values = [
            np.asarray(value, dtype=np.float64)
            for name, value in tree_items
            if f"scorers.{layer_index}." in name
        ]
        by_layer.append(
            math.sqrt(sum(float(np.sum(value * value)) for value in values))
        )
    return by_layer


def _relative_updates(before, after, num_layers: int) -> list[float]:
    values = []
    for layer_index in range(num_layers):
        old = [
            np.asarray(value, dtype=np.float64)
            for name, value in before.items()
            if f"scorers.{layer_index}." in name
        ]
        new = [
            np.asarray(value, dtype=np.float64)
            for name, value in after
            if f"scorers.{layer_index}." in name
        ]
        numerator = math.sqrt(
            sum(float(np.sum((right - left) ** 2)) for left, right in zip(old, new))
        )
        denominator = math.sqrt(sum(float(np.sum(value * value)) for value in old))
        values.append(numerator / max(denominator, 1e-30))
    return values


def _save_optimizer_state(mx, tree_flatten, optimizer, path: Path) -> None:
    mx.eval(optimizer.state)
    mx.save_safetensors(str(path), dict(tree_flatten(optimizer.state)))


def _truncate_jsonl_after_step(path: Path, completed_step: int) -> None:
    if not path.is_file():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if int(record["step"]) <= completed_step:
            kept.append(json.dumps(record))
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


def _restart_process() -> None:
    argv = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    if "--resume" not in argv:
        argv.append("--resume")
    print("restarting MLX process with saved model and AdamW state", flush=True)
    os.execv(sys.executable, argv)


def _forward_logits(
    mx,
    model,
    scorers,
    input_ids,
    sample_positions,
    *,
    args,
    span_ahead,
):
    rows, _ = _ste_chunked_forward(
        mx,
        model,
        scorers,
        input_ids,
        chunk_size=args.chunk_size,
        sample_positions=sample_positions,
        w_sink=args.w_sink,
        w_nursery=args.w_nursery,
        k_max=args.k_max,
        span_ahead=span_ahead,
        ste_temperature_ratio=args.ste_temperature_ratio,
    )
    logits = _logits_from_hidden(model, rows).astype(mx.float32)
    mx.eval(logits)
    return logits


def main() -> None:
    args = _parse_args()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm import load
    from qwen3_routing_mlx import ScorerBank, install_qwen3_routing
    from train_qwen3_router_mlx import _load_train_shards, _sample_qwen_window
    from transformers import AutoTokenizer

    if mx.default_device() != mx.gpu:
        raise RuntimeError(f"MLX Metal GPU required, got {mx.default_device()}")
    mx.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.fineweb_manifest.read_text(encoding="utf-8"))
    tokenizer_info = manifest["tokenizer"]
    gpt2_tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_info["name"],
        revision=tokenizer_info["revision"],
        local_files_only=True,
    )
    shards = _load_train_shards(args.fineweb_manifest, manifest)
    model, qwen_tokenizer, model_config = load(str(args.model), return_config=True)
    if model_config.get("model_type") != "qwen3":
        raise ValueError(f"expected Qwen3 model, got {model_config.get('model_type')}")
    model.eval()
    original_attentions = [layer.self_attn for layer in model.layers]
    num_layers = int(model.args.num_hidden_layers)
    if num_layers != 28:
        raise ValueError(f"expected the Qwen3-1.7B 28-layer scorer, got {num_layers}")

    # Freeze the exact train and validation windows once so both arms see the
    # same Qwen-tokenized FineWeb examples, in the same order.
    all_tokens = []
    for index in range(args.train_windows + args.heldout_windows):
        sample_seed = args.seed + index if index < args.train_windows else (
            args.seed + 100_000 + index - args.train_windows
        )
        np.random.seed(sample_seed)
        import random

        random.seed(sample_seed)
        qwen_window = _sample_qwen_window(
            shards=shards,
            gpt2_tokenizer=gpt2_tokenizer,
            qwen_tokenizer=qwen_tokenizer,
            sequence_length=args.sequence_length,
            source_length=args.source_gpt2_tokens,
        )
        all_tokens.append(qwen_window)
    token_array = np.stack(all_tokens)
    token_path = args.output_dir / "fineweb_windows_uint32.npy"
    np.save(token_path, token_array)
    token_digest = _sha256_bytes(token_array.tobytes())
    sample_positions = _sample_positions(
        args.sequence_length, args.chunk_size, args.sample_count
    )
    np.save(args.output_dir / "sample_positions.npy", sample_positions)

    # Precompute each teacher target once and reuse it for both span arms.
    # The temporary memmap keeps vocab-sized logits off Metal memory.
    vocab = int(model.args.vocab_size)
    temp_path = None
    teacher_targets = None
    try:
        with tempfile.NamedTemporaryFile(prefix="qwen3_output_kl_", suffix=".f32", delete=False) as handle:
            temp_path = Path(handle.name)
        teacher_targets = np.memmap(
            temp_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(token_array), args.sample_count, vocab),
        )
        for index, tokens in enumerate(token_array):
            inputs = mx.array(tokens[None], dtype=mx.uint32)
            teacher_targets[index] = _teacher_logits(
                mx, model, inputs, sample_positions
            )
            teacher_targets.flush()
            del inputs
            mx.clear_cache()
            print(
                f"teacher_window={index + 1}/{len(token_array)} "
                f"rows={args.sample_count} positions="
                f"{int(sample_positions.min())}:{int(sample_positions.max())}",
                flush=True,
            )

        metadata = {
            "model_path": str(args.model.resolve()),
            "model_type": model_config.get("model_type"),
            "model_config": model_config,
            "router_checkpoint": str(args.router_checkpoint.resolve()),
            "fineweb_manifest": str(args.fineweb_manifest.resolve()),
            "fineweb_manifest_sha256": hashlib.sha256(
                args.fineweb_manifest.read_bytes()
            ).hexdigest(),
            "fineweb_split": "train only; windows decoded from GPT-2 tokens and retokenized with Qwen3",
            "ruler_used_for_training": False,
            "sequence_length": args.sequence_length,
            "chunk_size": args.chunk_size,
            "sample_count": args.sample_count,
            "sampled_absolute_positions": sample_positions.tolist(),
            "sampled_chunks": sorted(
                set((sample_positions // args.chunk_size).astype(int).tolist())
            ),
            "train_windows": args.train_windows,
            "heldout_windows": args.heldout_windows,
            "token_windows_sha256": token_digest,
            "w_sink": args.w_sink,
            "w_nursery": args.w_nursery,
            "k_max": args.k_max,
            "spans": args.spans,
            "steps_per_span": args.steps,
            "process_restart_interval_steps": args.restart_every,
            "learning_rate": args.learning_rate,
            "optimizer": "fresh AdamW per span, betas=(0.9,0.95), eps=1e-8, weight_decay=0",
            "ste_temperature_ratio": args.ste_temperature_ratio,
            "logit_temperature": args.logit_temperature,
            "seed": args.seed,
            "device": str(mx.default_device()),
        }
        (args.output_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

        heldout_indices = range(args.train_windows, len(token_array))
        progress_path = args.output_dir / "resume_state.json"
        progress = None
        if args.resume:
            if not progress_path.is_file():
                raise FileNotFoundError(
                    f"--resume needs saved state at {progress_path}"
                )
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        elif progress_path.exists():
            progress_path.unlink()

        for span_index, span in enumerate(args.spans):
            if progress is not None and span_index < int(progress["span_index"]):
                continue
            # Reinstall from the original unwrapped Qwen attention modules so
            # each matched arm has exactly one routing wrapper.
            for layer, base_attention in zip(model.layers, original_attentions):
                layer.self_attn = base_attention
            scorers = ScorerBank(num_layers, model.args.hidden_size)
            scorers.load_weights(str(args.router_checkpoint))
            scorers.train()
            install_qwen3_routing(
                model,
                arm="learned_zone3",
                w_sink=args.w_sink,
                w_nursery=args.w_nursery,
                k_max=args.k_max,
                span_ahead=span,
                scorers=scorers,
            )
            optimizer = optim.AdamW(
                learning_rate=args.learning_rate,
                betas=[0.9, 0.95],
                eps=1e-8,
                weight_decay=0.0,
            )
            start_step = 0
            arm_dir = args.output_dir / f"span_ahead_{span}"
            arm_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = arm_dir / "metrics.jsonl"
            heldout_path = arm_dir / "heldout.jsonl"
            optimizer_path = arm_dir / "optimizer.safetensors"
            if progress is not None and span_index == int(progress["span_index"]):
                start_step = int(progress["completed_steps"])
                if start_step > 0:
                    scorers.load_weights(str(arm_dir / "router.safetensors"))
                    optimizer.state = tree_unflatten(mx.load(str(optimizer_path)))
                    restored_step = int(optimizer.step.item())
                    if restored_step != start_step:
                        raise ValueError(
                            f"optimizer resume step {restored_step} != saved step {start_step}"
                        )
                    # A process may have died after logging updates beyond its
                    # last durable checkpoint. Drop those entries so the
                    # restarted trajectory cannot duplicate or mislabel steps.
                    _truncate_jsonl_after_step(metrics_path, start_step)
                    _truncate_jsonl_after_step(heldout_path, start_step)
                else:
                    if metrics_path.exists():
                        metrics_path.unlink()
                    if heldout_path.exists():
                        heldout_path.unlink()
            else:
                if metrics_path.exists():
                    metrics_path.unlink()
                if heldout_path.exists():
                    heldout_path.unlink()
            arm_started = time.perf_counter()
            elapsed_before_resume = (
                float(progress.get("elapsed_seconds", 0.0))
                if progress is not None and span_index == int(progress["span_index"])
                else 0.0
            )

            def evaluate(step):
                heldout_losses = []
                for index in heldout_indices:
                    input_ids = mx.array(token_array[index][None], dtype=mx.uint32)
                    teacher_logits = mx.array(
                        np.asarray(teacher_targets[index]), dtype=mx.float32
                    )
                    student_logits = _forward_logits(
                        mx,
                        model,
                        scorers,
                        input_ids,
                        sample_positions,
                        args=args,
                        span_ahead=span,
                    )
                    value = _output_kl(
                        mx,
                        student_logits,
                        teacher_logits,
                        args.logit_temperature,
                    )
                    mx.eval(value)
                    heldout_losses.append(float(value.item()))
                    del input_ids, teacher_logits, student_logits, value
                    mx.clear_cache()
                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "heldout_output_kl_mean": float(np.mean(heldout_losses)),
                    "heldout_output_kl_by_window": heldout_losses,
                }
                with (arm_dir / "heldout.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(
                    f"span={span} heldout step={step} "
                    f"output_kl={record['heldout_output_kl_mean']:.6f}",
                    flush=True,
                )
                mx.clear_cache()

            if start_step == 0:
                evaluate(0)
            for step in range(start_step + 1, args.steps + 1):
                index = (step - 1) % args.train_windows
                input_ids = mx.array(token_array[index][None], dtype=mx.uint32)
                teacher_logits = mx.array(
                    np.asarray(teacher_targets[index]), dtype=mx.float32
                )
                mx.clear_cache()
                # Match the already-passing diagnostic's differentiation
                # signature: only the scorer bank is a value_and_grad
                # argument; token IDs and frozen teacher targets are closed
                # over as constants.
                def step_loss(current_scorers):
                    student_logits = _forward_logits(
                        mx,
                        model,
                        current_scorers,
                        input_ids,
                        sample_positions,
                        args=args,
                        span_ahead=span,
                    )
                    return _output_kl(
                        mx,
                        student_logits,
                        mx.stop_gradient(teacher_logits),
                        args.logit_temperature,
                    )

                step_loss_and_grad = nn.value_and_grad(scorers, step_loss)
                loss, gradients = step_loss_and_grad(scorers)
                gradient_items = tree_flatten(gradients)
                mx.eval(loss, *[value for _, value in gradient_items])
                grad_norms = _layer_norms(gradient_items, num_layers)

                before_items = tree_flatten(scorers.parameters())
                before = {
                    name: np.asarray(value, dtype=np.float64).copy()
                    for name, value in before_items
                }
                optimizer.update(scorers, gradients)
                after_items = tree_flatten(scorers.parameters())
                mx.eval(scorers.parameters(), optimizer.state)
                relative_updates = _relative_updates(before, after_items, num_layers)

                row = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "train_window_index": index,
                    "train_output_kl_pre_update": float(loss.item()),
                    "learning_rate": args.learning_rate,
                    "gradient_norm_by_layer": grad_norms,
                    "relative_parameter_update_by_layer": relative_updates,
                    "finite_gradients": bool(np.isfinite(grad_norms).all()),
                    "nonzero_gradient_layers": int(sum(value > 0 for value in grad_norms)),
                    "elapsed_seconds": elapsed_before_resume
                    + time.perf_counter()
                    - arm_started,
                }
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                if step == 1 or step % 5 == 0 or step == args.steps:
                    print(
                        f"span={span} step={step}/{args.steps} "
                        f"train_kl={row['train_output_kl_pre_update']:.6f} "
                        f"grad_layers={row['nonzero_gradient_layers']}/{num_layers} "
                        f"rel_update_mean={np.mean(relative_updates):.3e} "
                        f"elapsed={row['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
                if step % args.eval_interval == 0 or step == args.steps:
                    scorers.save_weights(str(arm_dir / "router.safetensors"))
                    _save_optimizer_state(mx, tree_flatten, optimizer, optimizer_path)
                    evaluate(step)
                elif step % args.restart_every == 0:
                    scorers.save_weights(str(arm_dir / "router.safetensors"))
                    _save_optimizer_state(mx, tree_flatten, optimizer, optimizer_path)
                del input_ids, teacher_logits, loss, gradients, step_loss_and_grad
                if step % 2 == 0:
                    mx.clear_cache()

                if step < args.steps and step % args.restart_every == 0:
                    progress_path.write_text(
                        json.dumps(
                            {
                                "span_index": span_index,
                                "completed_steps": step,
                                "elapsed_seconds": row["elapsed_seconds"],
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    _restart_process()

            scorers.save_weights(str(arm_dir / "router.safetensors"))
            print(
                f"completed span={span} checkpoint={arm_dir / 'router.safetensors'}",
                flush=True,
            )
            del optimizer, scorers
            mx.clear_cache()
            if span_index + 1 < len(args.spans):
                progress_path.write_text(
                    json.dumps(
                        {
                            "span_index": span_index + 1,
                            "completed_steps": 0,
                            "elapsed_seconds": 0.0,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                _restart_process()

        progress_path.unlink(missing_ok=True)
        print(f"training artifacts saved under {args.output_dir}", flush=True)
    finally:
        if teacher_targets is not None:
            del teacher_targets
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
