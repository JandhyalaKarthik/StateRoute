"""Compare sequence-wide router margins with the actual per-query candidate pool."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import generate_zoology_batch
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _active_masks_original,
    _config,
    _make_model,
    _router_supervision_masks,
)


def diagnose(checkpoint, *, model_seed, eval_seed, examples, w_sink):
    config = _config("learned", w_sink=w_sink)
    model = _make_model("learned", config, seed=model_seed)
    model.load_weights(str(checkpoint))
    model.eval()
    inputs, _labels, metadata = generate_zoology_batch(
        vocab_size=256,
        input_seq_len=128,
        num_kv_pairs=16,
        batch_size=examples,
        seed=eval_seed,
        random_non_queries=True,
    )
    _logits, aux = model(input_ids=inputs, return_aux_info=True)
    mx.eval(aux[0]["router_scores"])
    scores = np.asarray(aux[0]["router_scores"], dtype=np.float64)
    active = _active_masks_original(aux, config, seq_len=int(inputs.shape[1]))
    positive, negative, _pos_count, _neg_count = _router_supervision_masks(
        inputs, metadata, config
    )
    positive = np.asarray(positive) > 0
    negative = np.asarray(negative) > 0

    global_margins = []
    per_query_margins = []
    per_query_ranks = []
    actual_key_kept = []
    actual_value_kept = []
    queries_scored = 0
    for row, item in enumerate(metadata):
        if positive[row].any() and negative[row].any():
            global_margins.append(
                float(np.min(scores[row][positive[row]]) - np.max(scores[row][negative[row]]))
            )
        for (query_pos, _key, _value), (key_pos, value_pos) in zip(
            item["queries"], item["query_context_positions"]
        ):
            query_pos, key_pos, value_pos = (
                int(query_pos), int(key_pos), int(value_pos)
            )
            nursery_start = max(w_sink, query_pos - config.w_nursery + 1)
            graduated_end = query_pos - config.w_nursery
            if value_pos < w_sink or value_pos >= nursery_start:
                continue
            if not (w_sink <= key_pos <= graduated_end):
                continue
            pool = np.arange(w_sink, graduated_end + 1, dtype=np.int64)
            negatives = pool[pool != key_pos]
            if negatives.size == 0:
                continue
            target_score = scores[row, key_pos]
            per_query_margins.append(
                float(target_score - np.max(scores[row, negatives]))
            )
            per_query_ranks.append(
                int(1 + np.count_nonzero(scores[row, pool] > target_score))
            )
            actual_key_kept.append(bool(active[0][row, query_pos, key_pos]))
            actual_value_kept.append(bool(active[0][row, query_pos, value_pos]))
            queries_scored += 1

    margins = np.asarray(per_query_margins, dtype=np.float64)
    ranks = np.asarray(per_query_ranks, dtype=np.int64)
    result = {
        "checkpoint": str(checkpoint),
        "model_seed": model_seed,
        "eval_seed": eval_seed,
        "examples": examples,
        "w_sink": w_sink,
        "w_nursery": config.w_nursery,
        "k_max": config.k_max,
        "zone3_anchor_budget": config.k_max // (config.zone3_admission_span + 1),
        "global_sequence_margin": {
            "rows": len(global_margins),
            "mean": float(np.mean(global_margins)),
            "median": float(np.median(global_margins)),
            "positive_fraction": float(np.mean(np.asarray(global_margins) > 0)),
        },
        "query_specific_target_vs_max_other_margin": {
            "queries": queries_scored,
            "mean": float(np.mean(margins)),
            "median": float(np.median(margins)),
            "p05": float(np.quantile(margins, 0.05)),
            "p95": float(np.quantile(margins, 0.95)),
            "positive_fraction": float(np.mean(margins > 0)),
        },
        "query_target_rank_within_eligible_pool": {
            "median": float(np.median(ranks)),
            "p95": float(np.quantile(ranks, 0.95)),
            "fraction_within_anchor_budget": float(
                np.mean(ranks <= result_anchor_budget(config))
            ),
        },
        "actual_zone3_key_retention_pct": 100.0 * float(np.mean(actual_key_kept)),
        "actual_zone3_value_retention_pct": 100.0 * float(np.mean(actual_value_kept)),
        "note": "Global margins compare positives and negatives across a whole sequence; query margins use only positions eligible for that query. Actual retention uses the implementation's hard mask.",
    }
    return result


def result_anchor_budget(config):
    return config.k_max // (config.zone3_admission_span + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--eval-seed", type=int, default=700045)
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--w-sink", type=int, choices=(0, 1), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint,
        model_seed=args.model_seed,
        eval_seed=args.eval_seed,
        examples=args.examples,
        w_sink=args.w_sink,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
