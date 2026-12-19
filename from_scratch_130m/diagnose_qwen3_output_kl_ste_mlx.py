"""One-step MLX smoke for hard-forward, straight-through Qwen3 cache routing.

Uses a 1,024-token FineWeb window and the production 256-token prefill chunks.
With w_nursery=256 and k_max=256, chunk four is the first chunk whose output
can observe an eviction from chunk three. Only the router is differentiated.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _logits_from_hidden(model, hidden):
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(hidden)
    return model.lm_head(hidden)


def _build_next_gate(
    mx,
    raw_scores,
    available,
    hard_positions,
    *,
    w_sink,
    w_nursery,
    k_max,
    span_ahead,
    ste_temperature_ratio,
):
    """Build an STE mask around the exact positions selected by production cache."""
    total = int(raw_scores.shape[0])
    final_position = total - 1
    positions = mx.arange(total, dtype=mx.int32)
    sink = positions < w_sink
    nursery = positions > final_position - w_nursery
    fixed = available & (sink | nursery)
    graduated = (
        available
        & (positions >= w_sink)
        & (positions + w_nursery <= final_position)
    )
    candidate_count = int(mx.sum(graduated.astype(mx.int32)).item())
    candidates = (
        mx.argsort(graduated.astype(mx.int32))[-candidate_count:]
        if candidate_count
        else mx.array([], dtype=mx.int32)
    )

    if span_ahead:
        from qwen3_routing_mlx import causal_forward_max_scores

        available_scores = mx.where(available, raw_scores, -1e9)
        selection_scores = causal_forward_max_scores(
            available_scores, positions, span_ahead
        )
    else:
        selection_scores = raw_scores

    keep_count = min(k_max, candidate_count)
    if keep_count and candidate_count:
        candidate_scores = mx.take(selection_scores, candidates, axis=0)
        ranked = mx.argsort(candidate_scores)
        if candidate_count > k_max:
            cutoff = mx.stop_gradient(
                mx.take(candidate_scores, ranked[-keep_count], axis=0)
            )
            temperature = mx.maximum(
                mx.std(candidate_scores) * ste_temperature_ratio, 1e-5
            )
            soft_candidates = mx.sigmoid(
                (selection_scores - cutoff) / temperature
            )
            soft = mx.where(
                graduated,
                soft_candidates,
                fixed.astype(mx.float32),
            )
        else:
            soft = (fixed | graduated).astype(mx.float32)
    else:
        soft = fixed.astype(mx.float32)

    if hard_positions is not None and hard_positions.size:
        hard = mx.any(positions[:, None] == hard_positions[None, :], axis=1)
    else:
        hard = mx.zeros((total,), dtype=mx.bool_)
    straight_through = soft + mx.stop_gradient(hard.astype(mx.float32) - soft)
    return straight_through


def _ste_chunked_forward(
    mx,
    model,
    scorer_bank,
    input_ids,
    *,
    chunk_size,
    sample_positions,
    w_sink,
    w_nursery,
    k_max,
    span_ahead,
    ste_temperature_ratio,
):
    """Run exact cache forward plus a differentiable dense shadow surrogate."""
    from qwen3_routing_mlx import BoundedRouterKVCache

    states = [
        {"keys": None, "values": None, "scores": None, "gate": None,
         "cache": BoundedRouterKVCache(
             w_sink=w_sink,
             w_nursery=w_nursery,
             k_max=k_max,
             span_ahead=span_ahead,
         )}
        for _ in model.layers
    ]
    length = int(input_ids.shape[1])
    sampled_hidden_chunks = []
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        token_chunk = input_ids[:, start:stop]
        hidden = model.model.embed_tokens(token_chunk)
        for layer_index, layer in enumerate(model.layers):
            state = states[layer_index]
            attention = layer.self_attn
            base = getattr(attention, "base", attention)
            normalized = layer.input_layernorm(hidden)
            batch, query_length, _ = normalized.shape

            queries = base.q_proj(normalized).reshape(
                batch, query_length, base.n_heads, -1
            ).transpose(0, 2, 1, 3)
            keys = base.k_proj(normalized).reshape(
                batch, query_length, base.n_kv_heads, -1
            ).transpose(0, 2, 1, 3)
            values = base.v_proj(normalized).reshape(
                batch, query_length, base.n_kv_heads, -1
            ).transpose(0, 2, 1, 3)
            queries = base.q_norm(queries)
            keys = base.k_norm(keys)
            queries = base.rope(queries, offset=start)
            keys = base.rope(keys, offset=start)
            scores = scorer_bank(layer_index, normalized)[0].astype(mx.float32)

            route_cache = state["cache"]
            old_positions = route_cache.positions
            hard_keys, hard_values, hard_positions = route_cache.update_and_fetch(
                keys, values, mx.stop_gradient(scores[None, :])
            )

            if state["keys"] is None:
                shadow_keys, shadow_values = keys, values
                all_scores = scores
                old_gate = None
            else:
                shadow_keys = mx.concatenate((state["keys"], keys), axis=-2)
                shadow_values = mx.concatenate((state["values"], values), axis=-2)
                all_scores = mx.concatenate((state["scores"], scores), axis=0)
                old_gate = state["gate"]

            if old_gate is None:
                attention_gate = mx.ones((stop,), dtype=mx.float32)
            else:
                attention_gate = mx.concatenate(
                    (old_gate.astype(mx.float32),
                     mx.ones((query_length,), dtype=mx.float32))
                )

            query_positions = mx.arange(start, stop, dtype=mx.int32)
            hard_causal = hard_positions[None, :] <= query_positions[:, None]
            hard_output = mx.fast.scaled_dot_product_attention(
                queries,
                hard_keys,
                hard_values,
                scale=base.scale,
                mask=hard_causal[None, None, :, :],
            )

            repeats = base.n_heads // base.n_kv_heads
            if repeats > 1:
                shadow_keys = mx.repeat(shadow_keys, repeats, axis=1)
                shadow_values = mx.repeat(shadow_values, repeats, axis=1)
            key_positions = mx.arange(stop, dtype=mx.int32)
            causal = key_positions[None, :] <= query_positions[:, None]
            attention_scores = mx.matmul(
                queries.astype(mx.float32),
                shadow_keys.astype(mx.float32).transpose(0, 1, 3, 2),
            ) * base.scale
            attention_scores = mx.where(
                causal[None, None, :, :], attention_scores, -1e9
            )
            dense_weights = mx.softmax(attention_scores, axis=-1)
            gated_weights = dense_weights * attention_gate[None, None, None, :]
            normalizer = mx.maximum(
                mx.sum(gated_weights, axis=-1, keepdims=True), 1e-30
            )
            soft_output = mx.matmul(
                gated_weights / normalizer, shadow_values.astype(mx.float32)
            ).astype(normalized.dtype)
            soft_output = soft_output.transpose(0, 2, 1, 3).reshape(
                batch, query_length, -1
            )
            hard_output = hard_output.transpose(0, 2, 1, 3).reshape(
                batch, query_length, -1
            )
            attention_output = soft_output + mx.stop_gradient(
                hard_output - soft_output
            )
            hidden = hidden + base.o_proj(attention_output)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

            state["keys"] = keys if state["keys"] is None else mx.concatenate(
                (state["keys"], keys), axis=-2
            )
            state["values"] = values if state["values"] is None else mx.concatenate(
                (state["values"], values), axis=-2
            )
            state["scores"] = scores if state["scores"] is None else mx.concatenate(
                (state["scores"], scores), axis=0
            )
            positions = mx.arange(stop, dtype=mx.int32)
            current_available = positions >= start
            if old_positions is None:
                available = current_available
            else:
                old_available = mx.any(
                    positions[:, None] == old_positions[None, :], axis=1
                )
                available = old_available | current_available
            next_gate = _build_next_gate(
                mx,
                state["scores"],
                available,
                route_cache.positions,
                w_sink=w_sink,
                w_nursery=w_nursery,
                k_max=k_max,
                span_ahead=span_ahead,
                ste_temperature_ratio=ste_temperature_ratio,
            )
            state["gate"] = next_gate
        selected = sample_positions[
            (sample_positions >= start) & (sample_positions < stop)
        ]
        if selected.size:
            local_positions = mx.array(selected - start, dtype=mx.int32)
            normalized_chunk = model.model.norm(hidden)
            sampled_hidden_chunks.append(
                mx.take(normalized_chunk, local_positions, axis=1)
            )

    if not sampled_hidden_chunks:
        raise ValueError("empty input")
    sampled_hidden = mx.concatenate(sampled_hidden_chunks, axis=1)
    return sampled_hidden, [state["cache"].positions for state in states]


def _load_fineweb_window(mx, model, manifest_path, *, length, source_length, seed):
    import numpy as np
    from transformers import AutoTokenizer
    from train_qwen3_router_mlx import _load_train_shards, _sample_qwen_window

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    info = manifest["tokenizer"]
    gpt2 = AutoTokenizer.from_pretrained(
        info["name"], revision=info["revision"], local_files_only=True
    )
    shards = _load_train_shards(manifest_path, manifest)
    random.seed(seed)
    np.random.seed(seed)
    tokens = _sample_qwen_window(
        shards=shards,
        gpt2_tokenizer=gpt2,
        qwen_tokenizer=model.tokenizer,
        sequence_length=length,
        source_length=source_length,
    )
    return mx.array(tokens[None], dtype=mx.uint32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--router-checkpoint", type=Path, required=True)
    parser.add_argument("--fineweb-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--source-gpt2-tokens", type=int, default=8192)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=256)
    parser.add_argument("--k-max", type=int, default=256)
    parser.add_argument("--span-ahead", type=int, default=0)
    parser.add_argument("--ste-temperature-ratio", type=float, default=0.1)
    parser.add_argument("--logit-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.chunk_size > args.w_nursery:
        parser.error("chunk-size must not exceed w-nursery")
    if args.sequence_length < args.chunk_size * 4:
        parser.error("sequence-length must include the first routed chunk")
    first_pruned_position = args.chunk_size * 3
    if args.sample_count < 1 or args.sample_count > args.sequence_length - first_pruned_position:
        parser.error("sample-count must fit in the post-pruning positions")
    if args.ste_temperature_ratio <= 0 or args.logit_temperature <= 0:
        parser.error("temperatures must be positive")

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from qwen3_routing_mlx import ScorerBank, install_qwen3_routing

    if mx.default_device() != mx.gpu:
        raise RuntimeError("MLX Metal GPU is required")
    mx.random.seed(args.seed)
    started = time.perf_counter()
    model, tokenizer, model_config = load(str(args.model), return_config=True)
    if model_config.get("model_type") != "qwen3":
        raise ValueError(f"expected Qwen3, got {model_config.get('model_type')}")
    model.eval()
    input_ids = _load_fineweb_window(
        mx,
        type("TokenizerHolder", (), {"tokenizer": tokenizer})(),
        args.fineweb_manifest,
        length=args.sequence_length,
        source_length=args.source_gpt2_tokens,
        seed=args.seed,
    )
    sample_start = first_pruned_position
    sample_positions = np.linspace(
        sample_start,
        args.sequence_length - 1,
        num=args.sample_count,
        dtype=np.int32,
    )
    if np.unique(sample_positions).size != args.sample_count:
        raise ValueError("sample position generation produced duplicate positions")

    # Dense teacher output; only sampled final hidden rows pass through lm_head.
    teacher_hidden = model.model(input_ids)
    teacher_rows = mx.take(teacher_hidden, mx.array(sample_positions, dtype=mx.int32), axis=1)
    teacher_logits = mx.stop_gradient(_logits_from_hidden(model, teacher_rows))
    mx.eval(teacher_logits)
    del teacher_hidden, teacher_rows

    scorer_bank = ScorerBank(model.args.num_hidden_layers, model.args.hidden_size)
    scorer_bank.load_weights(str(args.router_checkpoint))
    install_qwen3_routing(
        model,
        arm="learned_zone3",
        w_sink=args.w_sink,
        w_nursery=args.w_nursery,
        k_max=args.k_max,
        span_ahead=args.span_ahead,
        scorers=scorer_bank,
    )

    # Reference: production cache, same chunk boundaries and hard selection.
    reference_cache = model.make_cache()
    reference_logit_chunks = []
    for start in range(0, args.sequence_length, args.chunk_size):
        stop = min(start + args.chunk_size, args.sequence_length)
        chunk_logits = model(input_ids[:, start:stop], cache=reference_cache)
        selected = sample_positions[
            (sample_positions >= start) & (sample_positions < stop)
        ]
        if selected.size:
            local_positions = mx.array(selected - start, dtype=mx.int32)
            reference_logit_chunks.append(
                mx.take(chunk_logits, local_positions, axis=1)
            )
        mx.eval(chunk_logits)
        del chunk_logits
    if not reference_logit_chunks:
        raise RuntimeError("sample positions did not intersect any prefill chunk")
    reference_logits = mx.concatenate(reference_logit_chunks, axis=1)
    reference_active = [
        np.asarray(cache.positions.tolist(), dtype=np.int32)
        for cache in model._stateroute_last_caches
    ]
    mx.eval(reference_logits)

    def loss_fn(current_scorers):
        student_rows, active_positions = _ste_chunked_forward(
            mx,
            model,
            current_scorers,
            input_ids,
            chunk_size=args.chunk_size,
            sample_positions=sample_positions,
            w_sink=args.w_sink,
            w_nursery=args.w_nursery,
            k_max=args.k_max,
            span_ahead=args.span_ahead,
            ste_temperature_ratio=args.ste_temperature_ratio,
        )
        student_logits = _logits_from_hidden(model, student_rows).astype(mx.float32)
        teacher_scaled = teacher_logits.astype(mx.float32) / args.logit_temperature
        student_scaled = student_logits / args.logit_temperature
        teacher_logp = teacher_scaled - mx.logsumexp(
            teacher_scaled, axis=-1, keepdims=True
        )
        student_logp = student_scaled - mx.logsumexp(
            student_scaled, axis=-1, keepdims=True
        )
        teacher_prob = mx.exp(teacher_logp)
        loss = mx.mean(
            mx.sum(teacher_prob * (teacher_logp - student_logp), axis=-1)
        ) * (args.logit_temperature ** 2)
        return loss

    loss_and_grad = nn.value_and_grad(scorer_bank, loss_fn)
    loss, gradients = loss_and_grad(scorer_bank)
    student_rows, active_positions = _ste_chunked_forward(
        mx,
        model,
        scorer_bank,
        input_ids,
        chunk_size=args.chunk_size,
        sample_positions=sample_positions,
        w_sink=args.w_sink,
        w_nursery=args.w_nursery,
        k_max=args.k_max,
        span_ahead=args.span_ahead,
        ste_temperature_ratio=args.ste_temperature_ratio,
    )
    student_logits = _logits_from_hidden(model, student_rows).astype(mx.float32)
    gradient_items = tree_flatten(gradients)
    mx.eval(loss, student_logits, *[item for _, item in gradient_items])
    student_np = np.asarray(student_logits, dtype=np.float32)
    reference_np = np.asarray(reference_logits.astype(mx.float32))
    active_custom = [np.asarray(item.tolist(), dtype=np.int32) for item in active_positions]
    mask_matches = [
        bool(np.array_equal(left, right))
        for left, right in zip(reference_active, active_custom)
    ]
    per_layer_grad = []
    for layer_index in range(model.args.num_hidden_layers):
        values = [
            np.asarray(gradient, dtype=np.float64)
            for name, gradient in gradient_items
            if f"scorers.{layer_index}." in name
        ]
        norm = math.sqrt(sum(float(np.sum(value * value)) for value in values))
        per_layer_grad.append(norm)

    result = {
        "model": str(args.model),
        "device": str(mx.default_device()),
        "sequence_length": args.sequence_length,
        "chunk_size": args.chunk_size,
        "sample_position_range": [int(sample_positions.min()), int(sample_positions.max())],
        "sample_positions": [int(position) for position in sample_positions],
        "sampled_rows_per_chunk": {
            str(chunk_index): int(
                np.sum(
                    (sample_positions // args.chunk_size) == chunk_index
                )
            )
            for chunk_index in range(args.sequence_length // args.chunk_size)
            if np.any((sample_positions // args.chunk_size) == chunk_index)
        },
        "sample_count": args.sample_count,
        "w_sink": args.w_sink,
        "w_nursery": args.w_nursery,
        "k_max": args.k_max,
        "span_ahead": args.span_ahead,
        "ste_temperature_ratio_of_candidate_std": args.ste_temperature_ratio,
        "logit_temperature": args.logit_temperature,
        "output_kl": float(loss.item()),
        "hard_cache_positions_match_per_layer": mask_matches,
        "hard_cache_positions_match_all_layers": all(mask_matches),
        "hard_forward_logit_max_abs_diff": float(np.max(np.abs(student_np - reference_np))),
        "hard_forward_logit_mean_abs_diff": float(np.mean(np.abs(student_np - reference_np))),
        "scorer_gradient_norms_by_layer": per_layer_grad,
        "all_gradient_norms_finite": bool(np.isfinite(per_layer_grad).all()),
        "nonzero_gradient_layers": int(sum(norm > 0 for norm in per_layer_grad)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
