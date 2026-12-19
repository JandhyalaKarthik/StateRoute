"""Inspect metadata-free Dense-teacher attention targets for Stage 2B.

This diagnostic uses MQAR metadata only to score how the frozen Dense teacher's
attention targets overlap query-relevant keys. The returned target scores are
computed only from the input and the teacher's attention weights.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import generate_zoology_batch
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _make_model,
    DEFAULT_DENSE_DIR,
)


def dense_attention_importance(
    attention_weights,
    key_order,
    *,
    w_sink,
    w_nursery,
    query_positions=None,
):
    """Return per-original-key max downstream query/head attention, [B, L].

    The model computes attention over score-sorted KV columns. ``key_order``
    maps those columns back to original token positions, so invert it before
    applying positional graduation rules.
    """
    batch, heads, query_len, key_len = attention_weights.shape
    if query_positions is None:
        if query_len != key_len:
            raise ValueError("query_positions is required for a subset of query rows")
        query_positions = mx.arange(query_len)
    else:
        query_positions = mx.array(query_positions).reshape(-1)
        if int(query_positions.shape[0]) != query_len:
            raise ValueError("query_positions must match the number of attention rows")
    inverse_order = mx.argsort(key_order, axis=1)
    gather_indices = mx.broadcast_to(
        inverse_order[:, None, None, :], (batch, heads, query_len, key_len)
    )
    attention_weights = mx.take_along_axis(
        attention_weights, gather_indices, axis=-1
    )
    query_pos = query_positions.reshape(1, 1, query_len, 1)
    key_pos = mx.arange(key_len).reshape(1, 1, 1, key_len)
    graduate = (key_pos >= w_sink) & (query_pos >= key_pos + w_nursery)
    eligible_weights = mx.where(graduate, attention_weights, 0.0)
    max_by_head = mx.max(eligible_weights, axis=1)  # [B, Q, K]
    importance = mx.max(max_by_head, axis=1)  # max over qualifying downstream Q
    eligible_key = (mx.arange(key_len) >= w_sink) & mx.any(
        query_positions.reshape(-1, 1)
        >= mx.arange(key_len).reshape(1, -1) + w_nursery,
        axis=0,
    )
    return mx.where(eligible_key.reshape(1, key_len), importance, 0.0)


def _teacher_checkpoint(seed, dense_dir):
    candidates = sorted(
        Path(dense_dir).glob(
            f"*model{seed}_data{seed}*_gatemodeidentity_tanh.safetensors"
        )
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected one Dense checkpoint for seed {seed} in {dense_dir}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _one_layer_report(scores, metadata, *, w_sink, w_nursery, thresholds):
    host_scores = np.asarray(scores, dtype=np.float64)
    batch, length = host_scores.shape
    eligible = np.zeros((batch, length), dtype=bool)
    relevant = np.zeros((batch, length), dtype=bool)
    eligible[:, w_sink : max(w_sink, length - w_nursery)] = True
    for row, item in enumerate(metadata):
        for key_pos, _value_pos in item["query_context_positions"]:
            if w_sink <= int(key_pos) < length - w_nursery:
                relevant[row, int(key_pos)] = True

    eligible_scores = host_scores[eligible]
    report = {
        "eligible_position_count": int(eligible.sum()),
        "query_relevant_key_count": int(relevant.sum()),
        "score_quantiles": {
            str(q): float(np.quantile(eligible_scores, q))
            for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
        },
        "thresholds": {},
    }
    for threshold in thresholds:
        selected = (host_scores >= float(threshold)) & eligible
        tp = int((selected & relevant).sum())
        selected_count = int(selected.sum())
        relevant_count = int(relevant.sum())
        report["thresholds"][str(threshold)] = {
            "selected_per_example_mean": float(selected.sum(axis=1).mean()),
            "selected_positions": selected_count,
            "precision_for_query_relevant_keys_pct": (
                100.0 * tp / selected_count if selected_count else None
            ),
            "recall_for_query_relevant_keys_pct": (
                100.0 * tp / relevant_count if relevant_count else None
            ),
        }
    return report


def diagnose(*, seeds, dense_dir, output, batch_size, eval_seed, thresholds):
    results = []
    for seed in seeds:
        checkpoint = _teacher_checkpoint(seed, dense_dir)
        config = _config("dense", w_sink=1)
        teacher = _make_model(
            "dense", config, seed=seed, capture_attention_weights=True
        )
        teacher.load_weights(str(checkpoint))
        teacher.eval()
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=256,
            input_seq_len=128,
            num_kv_pairs=16,
            batch_size=batch_size,
            seed=eval_seed,
            random_non_queries=True,
        )
        logits, aux = teacher(input_ids=inputs, return_aux_info=True)
        mx.eval(logits, *(layer["attention_weights"] for layer in aux))
        by_layer = []
        for layer_idx, layer_aux in enumerate(aux):
            scores = dense_attention_importance(
                layer_aux["attention_weights"],
                layer_aux["final_key_order"],
                w_sink=1,
                w_nursery=16,
            )
            mx.eval(scores)
            by_layer.append(
                _one_layer_report(
                    scores,
                    metadata,
                    w_sink=1,
                    w_nursery=16,
                    thresholds=thresholds,
                )
            )
        results.append(
            {
                "seed": seed,
                "checkpoint": str(checkpoint),
                "validation_data_seed": eval_seed,
                "examples": batch_size,
                "w_sink": 1,
                "w_nursery": 16,
                "layer_targets": by_layer,
            }
        )
        del teacher, logits, aux, inputs
        mx.clear_cache()
    result = {
        "diagnostic": "metadata-free Dense attention target distribution",
        "target_definition": "max over heads and downstream queries q >= j + w_nursery",
        "metadata_use": "only for held-out query-relevant-key overlap metrics; not used to form scores",
        "results": results,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    print(f"saved={output}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--dense-dir", default=str(DEFAULT_DENSE_DIR))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.25, 0.35, 0.50]
    )
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/zoology_mqar_stage2b/teacher_target_diagnostic.json",
    )
    args = parser.parse_args()
    diagnose(
        seeds=args.seeds,
        dense_dir=args.dense_dir,
        output=args.output,
        batch_size=args.batch_size,
        eval_seed=args.eval_seed,
        thresholds=args.thresholds,
    )


if __name__ == "__main__":
    main()
