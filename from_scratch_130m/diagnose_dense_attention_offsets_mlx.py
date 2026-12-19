"""Profile per-layer/head attention offsets in the frozen Dense MQAR reader.

This is a read-only diagnostic: it loads the Dense BOS-masked checkpoint and
uses the same dense-context, BOS-key-masked holdout condition as the context
ablation. Attention mass is descriptive and does not establish causal
importance of a position.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import _metrics
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _generate_stage2a_batch,
    _make_model,
)


DEFAULT_CHECKPOINT = Path(
    "from_scratch_130m/metrics/zoology_mqar_dense_bos_attn_masked/"
    "zoology_mqar_stage2a_dense_model42_data42.safetensors"
)
BUCKETS = (
    "target_key",
    "target_value",
    "target_value_plus_1",
    "target_value_plus_2",
    "other_kv_prefix",
    "other_post_prefix_query_keys",
    "post_prefix_random_fillers",
    "current_query_key",
    "bos",
)


def diagnose(checkpoint, *, seed=42, examples=1024, batch_size=32, holdout_seed=700042):
    inputs, labels, metadata = _generate_stage2a_batch(
        batch_size=examples, seed=holdout_seed, prepend_bos=True
    )
    # Match diagnose_zoology_context_ablation_mlx.py: load the Dense weights
    # into the common Learned-config model, then expose the full dense prefix.
    config = _config("learned", prepend_bos=True, w_sink=0)
    model = _make_model(
        "learned",
        config,
        seed=seed,
        capture_attention_weights=True,
        mask_bos_attention=True,
    )
    model.load_weights(str(checkpoint))
    model.eval()
    for layer in model.layers:
        layer.config.w_sink = 0
        layer.config.w_nursery = 128
        layer.config.k_max = 0

    n_layers = len(model.layers)
    n_heads = config.num_heads
    sums = {
        split: np.zeros((n_layers, n_heads, len(BUCKETS)), dtype=np.float64)
        for split in ("all", "correct", "incorrect")
    }
    counts = {split: 0 for split in sums}
    graduated_total = 0
    graduated_correct = 0
    graduated_nll_sum = 0.0
    dense_metrics_correct = 0
    dense_metrics_targets = 0
    dense_metrics_nll_sum = 0.0

    for start in range(0, examples, batch_size):
        end = min(examples, start + batch_size)
        batch_inputs = inputs[start:end]
        batch_labels = labels[start:end]
        batch_meta = metadata[start:end]
        logits, aux = model(input_ids=batch_inputs, return_aux_info=True)
        mx.eval(logits, *[entry["attention_weights"] for entry in aux])
        logits_np = np.asarray(logits, dtype=np.float32)
        label_np = np.asarray(batch_labels)
        metrics = _metrics(
            logits,
            batch_labels,
            batch_meta,
            graduated_w_sink=0,
            graduated_w_nursery=16,
        )
        dense_metrics_correct += metrics["candidate_correct_count"]
        dense_metrics_targets += metrics["target_count"]
        dense_metrics_nll_sum += metrics["candidate_ce"] * metrics["target_count"]

        weights_by_layer = [
            np.asarray(entry["attention_weights"], dtype=np.float32) for entry in aux
        ]
        order_by_layer = [
            np.asarray(entry["final_key_order"], dtype=np.int32) for entry in aux
        ]
        for row, item in enumerate(batch_meta):
            pair_positions = [
                (int(kpos), int(vpos))
                for kpos, vpos in item["query_context_positions"]
            ]
            all_query_positions = {int(q[0]) for q in item["queries"]}
            kv_positions = {p for pair in pair_positions for p in pair}
            for query_index, ((qpos, _key, target), (key_pos, value_pos)) in enumerate(
                zip(item["queries"], pair_positions)
            ):
                qpos, key_pos, value_pos = int(qpos), int(key_pos), int(value_pos)
                nursery_start = max(0, qpos - 16 + 1)
                if value_pos >= nursery_start:
                    continue

                candidate_values = np.asarray(item["candidate_values"], dtype=np.int64)
                candidate_logits = logits_np[row, qpos, candidate_values]
                target_slot = int(np.flatnonzero(candidate_values == int(target))[0])
                hit = bool(int(candidate_values[int(candidate_logits.argmax())]) == int(target))
                nll = float(np.logaddexp.reduce(candidate_logits) - candidate_logits[target_slot])
                graduated_total += 1
                graduated_correct += int(hit)
                graduated_nll_sum += nll
                split = "correct" if hit else "incorrect"
                offset_positions = {value_pos + 1, value_pos + 2}
                bucket_positions = {
                    "target_key": [key_pos],
                    "target_value": [value_pos],
                    "target_value_plus_1": [value_pos + 1],
                    "target_value_plus_2": [value_pos + 2],
                    # Keep the requested value-relative offsets disjoint from
                    # the broad prefix/filler buckets below.
                    "other_kv_prefix": sorted(
                        kv_positions - {key_pos, value_pos} - offset_positions
                    ),
                    "other_post_prefix_query_keys": sorted(
                        p for p in all_query_positions
                        if 33 <= p < qpos and p not in offset_positions
                    ),
                    "post_prefix_random_fillers": sorted(
                        p for p in range(33, qpos)
                        if p not in all_query_positions and p not in offset_positions
                    ),
                    "current_query_key": [qpos],
                    "bos": [0],
                }
                # The requested offsets are kept separate even when a future
                # position is beyond q; those positions receive zero causal
                # attention and make no contribution to the sums.
                for layer_idx in range(n_layers):
                    order = order_by_layer[layer_idx][row]
                    inverse_order = np.argsort(order)
                    # Shape [heads, sorted-key positions] -> original positions.
                    original_weights = weights_by_layer[layer_idx][row, :, qpos, :][
                        :, inverse_order
                    ]
                    for bucket_idx, bucket_name in enumerate(BUCKETS):
                        positions = bucket_positions[bucket_name]
                        positions = [p for p in positions if 0 <= p < qpos + 1]
                        if positions:
                            mass = original_weights[:, positions].sum(axis=-1)
                            sums["all"][layer_idx, :, bucket_idx] += mass
                            sums[split][layer_idx, :, bucket_idx] += mass
                counts["all"] += 1
                counts[split] += 1

    def split_summary(split):
        denom = max(1, counts[split])
        matrix = sums[split] / denom
        return {
            "query_count": counts[split],
            "per_layer_head": [
                {
                    "layer": layer,
                    "head": head,
                    "bucket_attention_mass": {
                        name: float(matrix[layer, head, idx])
                        for idx, name in enumerate(BUCKETS)
                    },
                }
                for layer in range(n_layers)
                for head in range(n_heads)
            ],
            "mean_by_bucket_across_layers_heads": {
                name: float(matrix[:, :, idx].mean())
                for idx, name in enumerate(BUCKETS)
            },
        }

    return {
        "checkpoint": str(checkpoint),
        "seed": seed,
        "holdout_seed": holdout_seed,
        "holdout_examples": examples,
        "dense_context": {"w_sink": 0, "w_nursery": 128, "k_max": 0},
        "attention_mask": "BOS at position 0 is masked as a key for all later queries; causal mask remains active.",
        "bucket_definitions": {
            "target_key/value": "The associated context key and value positions for this query.",
            "target_value_plus_1/plus_2": "Positions one and two after the associated value token.",
            "other_kv_prefix": "All other key/value context positions among positions 1..32.",
            "other_post_prefix_query_keys": "Earlier query-key positions among positions 33..query_pos-1.",
            "post_prefix_random_fillers": "Other positions among 33..query_pos-1 (the generator's randomized non-query tokens).",
            "current_query_key": "The current query token at query_pos (the attention query's own key token).",
            "bos": "Position 0; included to verify BOS-key masking numerically.",
        },
        "candidate_metrics": {
            "all_query_accuracy_pct": 100.0 * dense_metrics_correct / max(1, dense_metrics_targets),
            "all_query_candidate_ce": dense_metrics_nll_sum / max(1, dense_metrics_targets),
            "graduated_query_count": graduated_total,
            "graduated_accuracy_pct": 100.0 * graduated_correct / max(1, graduated_total),
            "graduated_candidate_ce": graduated_nll_sum / max(1, graduated_total),
        },
        "attention_mass": {
            "all_graduated_queries": split_summary("all"),
            "correct_graduated_queries": split_summary("correct"),
            "incorrect_graduated_queries": split_summary("incorrect"),
        },
        "interpretation_limit": (
            "Attention mass is correlational. It does not show that a position is causally required: "
            "the SSM/residual stream may carry the relevant feature, and changing attention weights "
            "can alter downstream computation. Use targeted position ablations or interventions to test causality."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--holdout-seed", type=int, default=700042)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("from_scratch_130m/metrics/zoology_mqar_attention_use_mlx/dense_attention_offsets.json"),
    )
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint,
        seed=args.seed,
        examples=args.examples,
        batch_size=args.batch_size,
        holdout_seed=args.holdout_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["candidate_metrics"], indent=2))
    for split in ("all_graduated_queries", "correct_graduated_queries", "incorrect_graduated_queries"):
        data = result["attention_mass"][split]
        print(f"\n{split}: n={data['query_count']}")
        print(json.dumps(data["mean_by_bucket_across_layers_heads"], indent=2))
        for row in data["per_layer_head"]:
            print(f"L{row['layer']}H{row['head']}: {row['bucket_attention_mass']}")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
