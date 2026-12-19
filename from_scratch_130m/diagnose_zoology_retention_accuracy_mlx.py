"""Measure graduated-query accuracy conditioned on target-key retention.

This is a read-only evaluation diagnostic for the matched Stage 2A learned
checkpoint. It uses the same held-out seed, candidate set, graduated-query
definition, and hard active masks as the Stage 2A evaluator.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _active_masks_original,
    _config,
    _generate_stage2a_batch,
    _make_model,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / (
    "metrics/zoology_mqar_dense_warmstart_ramp_seed42_lr2e4/"
    "zoology_mqar_stage2a_learned_model42_data42.safetensors"
)
DEFAULT_OUTPUT = ROOT / (
    "metrics/zoology_mqar_dense_warmstart_ramp_seed42_lr2e4/"
    "learned_accuracy_by_key_retention.json"
)


def _bucket():
    return {"queries": 0, "correct": 0}


def _finalize(bucket):
    return {
        **bucket,
        "accuracy_pct": 100.0 * bucket["correct"] / max(1, bucket["queries"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    args = parser.parse_args()

    config = _config("learned", prepend_bos=True, w_sink=1)
    model = _make_model(
        "learned", config, seed=42, mask_bos_attention=True
    )
    model.load_weights(str(args.checkpoint))
    model.eval()

    buckets = {
        "layer0_key_kept": _bucket(),
        "layer0_key_missed": _bucket(),
        "any_layer_key_kept": _bucket(),
        "any_layer_key_missed": _bucket(),
    }
    graduated_queries = 0
    graduated_correct = 0
    graduated_exact_sequences = 0
    graduated_sequences = 0

    for start in range(0, args.examples, args.batch_size):
        size = min(args.batch_size, args.examples - start)
        inputs, _labels, metadata = _generate_stage2a_batch(
            batch_size=size,
            seed=args.eval_seed + start,
            prepend_bos=True,
        )
        logits, aux = model(input_ids=inputs, return_aux_info=True)
        mx.eval(logits)
        active = _active_masks_original(aux, config, seq_len=128)
        logits_np = np.asarray(logits)
        active_np = [np.asarray(mask) for mask in active]

        for row, item in enumerate(metadata):
            row_hits = []
            for query_index, (query_pos, _key, target) in enumerate(item["queries"]):
                key_pos, value_pos = item["query_context_positions"][query_index]
                nursery_start = int(query_pos) - 16 + 1
                if int(value_pos) < config.w_sink or int(value_pos) >= nursery_start:
                    continue

                candidates = np.asarray(item["candidate_values"], dtype=np.int64)
                prediction = int(
                    candidates[
                        np.argmax(logits_np[row, int(query_pos), candidates])
                    ]
                )
                hit = int(prediction == int(target))
                row_hits.append(hit)
                graduated_queries += 1
                graduated_correct += hit

                layer0_kept = bool(
                    active_np[0][row, int(query_pos), int(key_pos)]
                )
                any_layer_kept = any(
                    bool(mask[row, int(query_pos), int(key_pos)])
                    for mask in active_np
                )
                for name, kept in (
                    ("layer0", layer0_kept),
                    ("any_layer", any_layer_kept),
                ):
                    bucket = buckets[f"{name}_key_{'kept' if kept else 'missed'}"]
                    bucket["queries"] += 1
                    bucket["correct"] += hit

            if row_hits:
                graduated_sequences += 1
                graduated_exact_sequences += int(all(row_hits))

    layer0_kept = buckets["layer0_key_kept"]
    layer0_missed = buckets["layer0_key_missed"]
    keep_fraction = layer0_kept["queries"] / max(1, graduated_queries)
    keep_acc = layer0_kept["correct"] / max(1, layer0_kept["queries"])
    miss_acc = layer0_missed["correct"] / max(1, layer0_missed["queries"])
    conditional_weighted_accuracy = 100.0 * (
        keep_fraction * keep_acc + (1.0 - keep_fraction) * miss_acc
    )

    result = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "checkpoint": str(args.checkpoint),
        "holdout": {
            "examples": args.examples,
            "seed": args.eval_seed,
            "graduated_queries": graduated_queries,
            "graduated_correct": graduated_correct,
            "graduated_candidate_accuracy_pct": (
                100.0 * graduated_correct / max(1, graduated_queries)
            ),
            "graduated_sequence_exact_match_pct": (
                100.0 * graduated_exact_sequences / max(1, graduated_sequences)
            ),
        },
        "target_key_retention_conditioned_accuracy": {
            name: _finalize(bucket) for name, bucket in buckets.items()
        },
        "layer0_decomposition": {
            "key_retention_pct": 100.0 * keep_fraction,
            "weighted_conditional_accuracy_pct": conditional_weighted_accuracy,
            "accuracy_if_all_queries_matched_retained_group_pct": 100.0 * keep_acc,
            "interpretation": (
                "Descriptive conditioning on the trained sparse checkpoint. "
                "The all-retained accuracy is not a causal counterfactual: "
                "training and predictions may change if routing retains more keys."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
