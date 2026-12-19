"""Train Qwen3 write-time KV scorers from dense-attention importance targets.

The Qwen3 weights stay frozen. Training text comes only from the FineWeb-Edu
train token shards; the GPT-2 decoded text is retokenized with Qwen3's tokenizer.
RULER prompts are never used for scorer training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fineweb-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--source-gpt2-tokens", type=int, default=8192)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=256)
    parser.add_argument("--query-stride", type=int, default=32)
    parser.add_argument("--teacher-query-chunk-size", type=int, default=32)
    parser.add_argument("--student-temperature", type=float, default=0.5)
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1 or args.sequence_length <= args.w_sink + args.w_nursery:
        parser.error("steps must be positive and sequence length must exceed sink + nursery")
    if args.source_gpt2_tokens < args.sequence_length:
        parser.error("source-gpt2-tokens must be >= sequence-length")
    if args.w_sink < 0 or args.w_nursery < 1:
        parser.error("require w-sink >= 0 and w-nursery >= 1")
    if args.query_stride < 1 or args.teacher_query_chunk_size < 1:
        parser.error("query stride and teacher query chunk size must be positive")
    if args.learning_rate <= 0 or args.student_temperature <= 0 or args.teacher_temperature <= 0:
        parser.error("learning rate and temperatures must be positive")
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("warmup-steps must be in [0, steps)")
    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_train_shards(manifest_path: Path, manifest: dict):
    shard_info = manifest["splits"]["train"]["shards"]
    shards = []
    for item in shard_info:
        path = manifest_path.parent / item["path"]
        if not path.is_file():
            raise FileNotFoundError(f"FineWeb training shard missing: {path}")
        shards.append(np.memmap(path, dtype=np.uint16, mode="r"))
    if not shards:
        raise ValueError("FineWeb manifest has no training shards")
    return shards


def _sample_qwen_window(
    *,
    shards,
    gpt2_tokenizer,
    qwen_tokenizer,
    sequence_length: int,
    source_length: int,
) -> np.ndarray:
    for _ in range(8):
        shard = random.choice(shards)
        if len(shard) <= source_length:
            continue
        start = random.randrange(0, len(shard) - source_length + 1)
        gpt2_ids = np.asarray(shard[start : start + source_length], dtype=np.int64)
        text = gpt2_tokenizer.decode(
            gpt2_ids.tolist(),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        qwen_ids = qwen_tokenizer.encode(text, add_special_tokens=False)
        if len(qwen_ids) >= sequence_length:
            offset = random.randrange(0, len(qwen_ids) - sequence_length + 1)
            return np.asarray(
                qwen_ids[offset : offset + sequence_length], dtype=np.uint32
            )
    raise RuntimeError(
        "Could not obtain a full Qwen-tokenized training window. Increase "
        "--source-gpt2-tokens and retry."
    )


def _teacher_importance(mx, attention, normalized, *, sequence_length, w_sink,
                        w_nursery, query_stride, query_chunk_size):
    batch = normalized.shape[0]
    if batch != 1:
        raise ValueError("router distillation currently uses batch size one")
    length = sequence_length
    q = attention.q_proj(normalized).reshape(
        batch, length, attention.n_heads, -1
    ).transpose(0, 2, 1, 3)
    k = attention.k_proj(normalized).reshape(
        batch, length, attention.n_kv_heads, -1
    ).transpose(0, 2, 1, 3)
    q = attention.q_norm(q)
    k = attention.k_norm(k)
    q = attention.rope(q)
    k = attention.rope(k)
    repeats = attention.n_heads // attention.n_kv_heads
    if repeats > 1:
        k = mx.repeat(k, repeats, axis=1)

    sampled_positions = list(range(w_sink + w_nursery, length, query_stride))
    if not sampled_positions or sampled_positions[-1] != length - 1:
        sampled_positions.append(length - 1)
    key_positions = mx.arange(length, dtype=mx.int32)
    target = mx.zeros((length,), dtype=mx.float32)
    q_float = q.astype(mx.float32)
    k_float = k.astype(mx.float32)

    for start in range(0, len(sampled_positions), query_chunk_size):
        positions = sampled_positions[start : start + query_chunk_size]
        query_indices = mx.array(positions, dtype=mx.int32)
        q_chunk = mx.take(q_float, query_indices, axis=-2)
        logits = mx.matmul(q_chunk, k_float.transpose(0, 1, 3, 2))
        logits = logits * attention.scale
        query_positions = mx.array(positions, dtype=mx.int32)
        causal = key_positions[None, :] <= query_positions[:, None]
        logits = mx.where(causal[None, None, :, :], logits, -1e9)
        probabilities = mx.softmax(logits, axis=-1)
        graduated = (
            key_positions[None, :] + w_nursery <= query_positions[:, None]
        )
        probabilities = mx.where(
            graduated[None, None, :, :], probabilities, 0.0
        )
        by_query = mx.max(probabilities, axis=1)
        by_key = mx.max(by_query, axis=1)[0]
        target = mx.maximum(target, by_key)

    eligible = (
        (key_positions >= w_sink)
        & (key_positions + w_nursery <= length - 1)
    )
    target = mx.where(eligible, target, 0.0)
    return target, eligible


def _extract_features_and_targets(
    mx,
    model,
    input_ids,
    *,
    sequence_length,
    w_sink,
    w_nursery,
    query_stride,
    query_chunk_size,
):
    hidden = model.model.embed_tokens(input_ids[None])
    features = []
    targets = []
    eligible = None
    for layer in model.layers:
        normalized = layer.input_layernorm(hidden)
        target, eligible = _teacher_importance(
            mx,
            layer.self_attn,
            normalized,
            sequence_length=sequence_length,
            w_sink=w_sink,
            w_nursery=w_nursery,
            query_stride=query_stride,
            query_chunk_size=query_chunk_size,
        )
        features.append(mx.stop_gradient(normalized[0].astype(mx.float32)))
        targets.append(mx.stop_gradient(target))
        hidden = layer(hidden, "causal", None)
        mx.eval(hidden, features[-1], targets[-1])
    return features, targets, eligible


def _learning_rate(args, step: int) -> float:
    if args.warmup_steps and step <= args.warmup_steps:
        return args.learning_rate * step / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    return args.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def main() -> None:
    args = parse_args()
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx_lm import load
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        if exc.name == "mlx_lm":
            raise SystemExit(
                "Use /opt/homebrew/opt/mlx-lm/libexec/bin/python for MLX-LM."
            ) from exc
        raise

    if mx.default_device() != mx.gpu:
        raise RuntimeError("MLX Metal GPU is required for this training script")

    manifest = json.loads(args.fineweb_manifest.read_text(encoding="utf-8"))
    train_shards = _load_train_shards(args.fineweb_manifest, manifest)
    tokenizer_info = manifest["tokenizer"]
    gpt2_tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_info["name"],
        revision=tokenizer_info["revision"],
        local_files_only=True,
    )
    model, qwen_tokenizer, model_config = load(str(args.model), return_config=True)
    if model_config.get("model_type") != "qwen3":
        raise ValueError(f"expected Qwen3 model, got {model_config.get('model_type')}")
    if args.sequence_length > int(model_config.get("max_position_embeddings", 4096)):
        raise ValueError("sequence length exceeds Qwen3 max_position_embeddings")
    model.eval()

    from qwen3_routing_mlx import ScorerBank

    scorer_bank = ScorerBank(model.args.num_hidden_layers, model.args.hidden_size)
    scorer_bank.train()
    optimizer = optim.AdamW(
        learning_rate=args.learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
    )
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    metadata = {
        "model_path": str(args.model.resolve()),
        "model_type": model_config.get("model_type"),
        "model_config": model_config,
        "source_fineweb_manifest": str(args.fineweb_manifest.resolve()),
        "source_fineweb_manifest_sha256": _sha256(args.fineweb_manifest),
        "source_fineweb_split": "train only",
        "source_tokenizer": tokenizer_info,
        "source_retokenization": "decode GPT-2 train windows, then encode with Qwen tokenizer",
        "ruler_used_for_training": False,
        "steps": args.steps,
        "sequence_length": args.sequence_length,
        "source_gpt2_tokens": args.source_gpt2_tokens,
        "w_sink": args.w_sink,
        "w_nursery": args.w_nursery,
        "query_stride": args.query_stride,
        "teacher_query_chunk_size": args.teacher_query_chunk_size,
        "teacher_targets": "max dense attention weight over sampled causal queries and heads",
        "teacher_temperature": args.teacher_temperature,
        "student_temperature": args.student_temperature,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "seed": args.seed,
        "device": str(mx.default_device()),
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    def loss_fn(scorer, features, targets, eligible):
        scores = scorer(features)
        losses = []
        mask = eligible[None, :]
        for logits, target in zip(scores, targets):
            teacher_logits = (target[None, :] / args.teacher_temperature)
            student_logits = logits / args.student_temperature
            teacher_logits = mx.where(mask, teacher_logits, -1e9)
            student_logits = mx.where(mask, student_logits, -1e9)
            teacher_logp = teacher_logits - mx.logsumexp(
                teacher_logits, axis=-1, keepdims=True
            )
            student_logp = student_logits - mx.logsumexp(
                student_logits, axis=-1, keepdims=True
            )
            teacher_prob = mx.exp(teacher_logp)
            losses.append(
                mx.sum(teacher_prob * (teacher_logp - student_logp), axis=-1).mean()
            )
        return mx.stack(losses).mean()

    loss_and_grad = nn.value_and_grad(scorer_bank, loss_fn)
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    for step in range(1, args.steps + 1):
        optimizer.learning_rate = _learning_rate(args, step)
        qwen_window = _sample_qwen_window(
            shards=train_shards,
            gpt2_tokenizer=gpt2_tokenizer,
            qwen_tokenizer=qwen_tokenizer,
            sequence_length=args.sequence_length,
            source_length=args.source_gpt2_tokens,
        )
        inputs = mx.array(qwen_window, dtype=mx.uint32)
        features, targets, eligible = _extract_features_and_targets(
            mx,
            model,
            inputs,
            sequence_length=args.sequence_length,
            w_sink=args.w_sink,
            w_nursery=args.w_nursery,
            query_stride=args.query_stride,
            query_chunk_size=args.teacher_query_chunk_size,
        )
        loss, gradients = loss_and_grad(scorer_bank, features, targets, eligible)
        optimizer.update(scorer_bank, gradients)
        mx.eval(loss, scorer_bank.parameters(), optimizer.state)
        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"non-finite router loss at step {step}")

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "step": step,
                "router_soft_kl": loss_value,
                "learning_rate": float(optimizer.learning_rate),
                "eligible_key_count": int(mx.sum(eligible).item()),
                "elapsed_seconds": time.perf_counter() - started,
            }
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(
                f"step={step}/{args.steps} soft_kl={loss_value:.5f} "
                f"eligible={row['eligible_key_count']} "
                f"elapsed={row['elapsed_seconds']:.1f}s",
                flush=True,
            )

        if step % args.save_interval == 0 or step == args.steps:
            scorer_bank.save_weights(str(run_dir / "router.safetensors"))
        del inputs, features, targets, eligible, loss, gradients
        if step % 10 == 0:
            mx.clear_cache()

    print(f"saved={run_dir / 'router.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
