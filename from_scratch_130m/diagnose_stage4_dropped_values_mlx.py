"""Explain Layer-1 target-value evictions in a trained Stage 4 MQAR checkpoint."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import (
    K_MAX,
    LENGTH,
    NURSERY,
    PAIRS,
    VOCAB,
    _active_masks_original,
    _make_model,
)
from from_scratch_130m.run_zoology_mqar_mlx import (
    _query_positions_and_targets,
    generate_zoology_batch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    args = parser.parse_args()

    model, cfg = _make_model(args.checkpoint, 5.0, "ssm")
    dropped = {
        "queries": 0, "correct": 0,
        "threshold_fail": 0, "budget_displaced": 0,
        "target_anchor_selected": 0, "predecessor_anchor_selected": 0,
        "target_score_gt_tau": 0, "predecessor_score_gt_tau": 0,
        "target_value_score": [], "predecessor_key_score": [],
        "selected_zone3_slots": 0,
        "zone3_token_type_counts": {k: 0 for k in ("context_key", "context_value", "query_key", "filler")},
        "zone3_query_rows": 0,
        "zone3_l1_target_key_retained": 0,
        "selected_anchor_role_counts": {k: 0 for k in (
            "context_key", "context_value", "query_key", "filler"
        )},
        "filler_slot_source_counts": {k: 0 for k in (
            "successor_of_context_key_anchor",
            "successor_of_context_value_anchor",
            "successor_of_query_key_anchor",
            "successor_of_filler_anchor",
            "direct_filler_anchor",
        )},
        "filler_direct_anchor_slots": 0,
        "filler_value_successor_slots": 0,
        "filler_slots_both_direct_and_value_successor": 0,
    }
    total = {"queries": 0, "dropped_values": 0, "correct_dropped": 0}
    position = np.arange(LENGTH)

    for data_start in range(0, args.examples, 250):
        data_size = min(250, args.examples - data_start)
        inputs, _, metadata = generate_zoology_batch(
            vocab_size=VOCAB, task_vocab_size=VOCAB, filler_vocab_size=VOCAB,
            input_seq_len=LENGTH, num_kv_pairs=PAIRS, batch_size=data_size,
            seed=args.eval_seed + data_start, power_a=1.0,
            random_non_queries=True,
        )
        for offset in range(0, data_size, args.batch_size):
            size = min(args.batch_size, data_size - offset)
            batch = inputs[offset:offset + size]
            batch_meta = metadata[offset:offset + size]
            query_positions, targets = _query_positions_and_targets(batch_meta)
            logits, aux = model(input_ids=batch, logits_positions=query_positions, return_aux_info=True)
            mx.eval(logits, *[
                item[key] for item in aux for key in (
                    "router_scores", "sorted_router_scores", "final_key_order", "active_threshold"
                )
            ])
            active = _active_masks_original(aux, cfg, seq_len=LENGTH)
            score = np.asarray(aux[1]["router_scores"], dtype=np.float64)
            sorted_score = np.asarray(aux[1]["sorted_router_scores"], dtype=np.float64)
            order = np.asarray(aux[1]["final_key_order"], dtype=np.int64)
            tau = float(np.asarray(aux[1]["active_threshold"]))
            logits_np = np.asarray(logits, dtype=np.float32)
            target_np = np.asarray(targets, dtype=np.int64)

            for row, item in enumerate(batch_meta):
                key_positions = {int(pair[0]) for pair in item["query_context_positions"]}
                value_positions = {int(pair[1]) for pair in item["query_context_positions"]}
                query_set = {int(q[0]) for q in item["queries"]}
                role = np.full(LENGTH, "filler", dtype=object)
                role[list(key_positions)] = "context_key"
                role[list(value_positions)] = "context_value"
                role[list(query_set)] = "query_key"
                # Candidate set has 16 unique value IDs; exact-match prediction
                # is computed from each query's candidate logits.
                candidates = np.asarray(item["candidate_values"], dtype=np.int64)
                cand_logits = logits_np[row][:, candidates]
                target_slots = np.asarray([
                    int(np.flatnonzero(candidates == int(t))[0]) for t in target_np[row]
                ])
                is_correct = np.argmax(cand_logits, axis=-1) == target_slots

                for qi, (qpos, _key, _value) in enumerate(item["queries"]):
                    total["queries"] += 1
                    val_pos = int(item["query_context_positions"][qi][1])
                    if active[1][row, int(qpos), val_pos]:
                        continue
                    total["dropped_values"] += 1
                    total["correct_dropped"] += int(is_correct[qi])
                    dropped["queries"] += 1
                    dropped["correct"] += int(is_correct[qi])

                    scores = score[row]
                    graduated_end = int(qpos) - NURSERY
                    eligible_in_sorted_order = [
                        int(pos) for pos in order[row]
                        if int(pos) <= graduated_end and scores[int(pos)] > tau
                    ]
                    chosen_anchors = set(eligible_in_sorted_order[: K_MAX // 2])
                    target_selected = val_pos in chosen_anchors
                    predecessor_selected = val_pos - 1 in chosen_anchors
                    target_above = scores[val_pos] > tau
                    predecessor_above = scores[val_pos - 1] > tau
                    for anchor_pos in chosen_anchors:
                        dropped["selected_anchor_role_counts"][role[anchor_pos]] += 1
                    dropped["target_anchor_selected"] += int(target_selected)
                    dropped["predecessor_anchor_selected"] += int(predecessor_selected)
                    dropped["target_score_gt_tau"] += int(target_above)
                    dropped["predecessor_score_gt_tau"] += int(predecessor_above)
                    dropped["target_value_score"].append(float(scores[val_pos]))
                    dropped["predecessor_key_score"].append(float(scores[val_pos - 1]))
                    if not target_above and not predecessor_above:
                        dropped["threshold_fail"] += 1
                    else:
                        dropped["budget_displaced"] += 1

                    q_active = active[1][row, int(qpos)]
                    z3 = q_active & (position <= graduated_end)
                    occupied = np.flatnonzero(z3)
                    dropped["selected_zone3_slots"] += int(len(occupied))
                    dropped["zone3_query_rows"] += 1
                    for pos in occupied:
                        dropped["zone3_token_type_counts"][role[pos]] += 1
                        if role[pos] != "filler":
                            continue
                        direct_filler = pos in chosen_anchors
                        value_successor = (
                            pos - 1 in chosen_anchors
                            and role[pos - 1] == "context_value"
                        )
                        previous_anchor = pos - 1 in chosen_anchors
                        dropped["filler_direct_anchor_slots"] += int(direct_filler)
                        dropped["filler_value_successor_slots"] += int(value_successor)
                        dropped["filler_slots_both_direct_and_value_successor"] += int(
                            direct_filler and value_successor
                        )
                        # Exclusive source categories are ordered so every
                        # unique filler slot has exactly one attribution.
                        if previous_anchor:
                            source = f"successor_of_{role[pos - 1]}_anchor"
                        elif direct_filler:
                            source = "direct_filler_anchor"
                        else:
                            raise AssertionError(
                                f"active Zone-3 filler slot {pos} has no selected anchor source"
                            )
                        dropped["filler_slot_source_counts"][source] += 1
                    key_pos = int(item["query_context_positions"][qi][0])
                    dropped["zone3_l1_target_key_retained"] += int(bool(q_active[key_pos]))

        print(f"processed {data_start + data_size}/{args.examples}", flush=True)

    score_array = np.asarray(dropped.pop("target_value_score"), dtype=np.float64)
    key_score_array = np.asarray(dropped.pop("predecessor_key_score"), dtype=np.float64)
    n = max(1, dropped["queries"])
    z3q = max(1, dropped["zone3_query_rows"])
    dropped["rates_pct"] = {
        key: 100.0 * dropped[key] / n for key in (
            "correct", "threshold_fail", "budget_displaced",
            "target_anchor_selected", "predecessor_anchor_selected",
            "target_score_gt_tau", "predecessor_score_gt_tau",
            "zone3_l1_target_key_retained",
        )
    }
    dropped["mean_zone3_slots_per_dropped_target"] = dropped["selected_zone3_slots"] / z3q
    slots = max(1, dropped["selected_zone3_slots"])
    dropped["zone3_token_type_fraction_pct"] = {
        k: 100.0 * v / slots for k, v in dropped["zone3_token_type_counts"].items()
    }
    if sum(dropped["filler_slot_source_counts"].values()) != dropped["zone3_token_type_counts"]["filler"]:
        raise AssertionError("filler slot source attribution does not partition filler slots")
    filler_slots = max(1, dropped["zone3_token_type_counts"]["filler"])
    dropped["filler_slot_source_fraction_pct"] = {
        k: 100.0 * v / filler_slots
        for k, v in dropped["filler_slot_source_counts"].items()
    }
    dropped["router_score_quantiles"] = {
        "target_value": {str(q): float(np.quantile(score_array, q)) for q in (0.5, 0.9, 0.99)},
        "predecessor_key": {str(q): float(np.quantile(key_score_array, q)) for q in (0.5, 0.9, 0.99)},
        "tau": tau,
    }
    result = {
        "checkpoint": str(args.checkpoint),
        "protocol": {"examples": args.examples, "queries_per_sequence": PAIRS, "holdout_seed": args.eval_seed,
                     "seq_len": LENGTH, "w_nursery": NURSERY, "k_max": K_MAX, "span": 1,
                     "zone3_anchor_budget": K_MAX // 2},
        "all_queries": total,
        "dropped_layer1_target_value_queries": dropped,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
