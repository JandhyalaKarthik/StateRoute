"""Oracle intervention: retain each dropped Layer-1 target value by slot swap."""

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


def _query_scores(logits, targets, metadata):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    bsz, qcount = targets.shape
    correct = np.zeros((bsz, qcount), dtype=bool)
    nll = np.zeros((bsz, qcount), dtype=np.float64)
    for row, item in enumerate(metadata):
        candidates = np.asarray(item["candidate_values"], dtype=np.int64)
        slot_by_token = {int(token): i for i, token in enumerate(candidates)}
        target_slots = np.asarray([slot_by_token[int(t)] for t in targets[row]])
        cand_logits = logits[row][:, candidates]
        target_logits = cand_logits[np.arange(qcount), target_slots]
        nll[row] = np.logaddexp.reduce(cand_logits, axis=-1) - target_logits
        correct[row] = np.argmax(cand_logits, axis=-1) == target_slots
    return correct, nll


def _bootstrap_delta(base_correct, base_nll, int_correct, int_nll, *, seed, reps=10_000):
    rng = np.random.default_rng(seed)
    d_acc, d_em, d_ce = [], [], []
    n = len(base_correct)
    base_exact = np.all(base_correct, axis=1)
    int_exact = np.all(int_correct, axis=1)
    for start in range(0, reps, 100):
        take = rng.integers(0, n, size=(min(100, reps - start), n))
        d_acc.extend((100 * (int_correct[take].mean(axis=(1, 2)) - base_correct[take].mean(axis=(1, 2)))).tolist())
        d_em.extend((100 * (int_exact[take].mean(axis=1) - base_exact[take].mean(axis=1))).tolist())
        d_ce.extend((int_nll[take].mean(axis=(1, 2)) - base_nll[take].mean(axis=(1, 2))).tolist())
    return {
        "candidate_accuracy_pp": [float(x) for x in np.quantile(d_acc, [0.025, 0.975])],
        "exact_match_pp": [float(x) for x in np.quantile(d_em, [0.025, 0.975])],
        "candidate_ce_nats": [float(x) for x in np.quantile(d_ce, [0.025, 0.975])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    args = parser.parse_args()

    model, cfg = _make_model(args.checkpoint, 5.0, "ssm")
    base_correct_parts, base_nll_parts = [], []
    int_correct_parts, int_nll_parts = [], []
    forced_count = replacement_count = 0
    removed_roles = {k: 0 for k in ("context_key", "context_value", "query_key", "filler")}
    forced_subset_base_correct = forced_subset_int_correct = 0
    forced_budget_max = 0
    subgroup = {
        name: {"queries": 0, "baseline_correct": 0, "intervention_correct": 0,
               "baseline_nll_sum": 0.0, "intervention_nll_sum": 0.0}
        for name in ("baseline_retained", "baseline_dropped")
    }
    positions = np.arange(LENGTH)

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
            qpos_mx, targets = _query_positions_and_targets(batch_meta)
            base_logits, aux = model(
                input_ids=batch, logits_positions=qpos_mx, return_aux_info=True,
            )
            mx.eval(base_logits, *[
                item[key] for item in aux for key in (
                    "router_scores", "sorted_router_scores", "final_key_order", "active_threshold"
                )
            ])
            active_by_layer = _active_masks_original(aux, cfg, seq_len=LENGTH)
            base_correct, base_nll = _query_scores(base_logits, targets, batch_meta)

            # These per-query masks start neutral. Layer 0 is unchanged. At
            # Layer 1, each dropped target value is forced in; if the Zone-3
            # allocation is already full, one lowest-score filler slot is
            # removed (falling back to the lowest-score non-target slot).
            allow = np.ones((2, size, LENGTH, LENGTH), dtype=bool)
            force = np.zeros((2, size, LENGTH, LENGTH), dtype=bool)
            target_dropped = np.zeros((size, PAIRS), dtype=bool)
            scores_l1 = np.asarray(aux[1]["router_scores"], dtype=np.float64)

            for row, item in enumerate(batch_meta):
                key_positions = {int(pair[0]) for pair in item["query_context_positions"]}
                value_positions = {int(pair[1]) for pair in item["query_context_positions"]}
                query_positions = {int(q[0]) for q in item["queries"]}
                role = np.full(LENGTH, "filler", dtype=object)
                role[list(key_positions)] = "context_key"
                role[list(value_positions)] = "context_value"
                role[list(query_positions)] = "query_key"

                for qi, (query_pos, _key, _value) in enumerate(item["queries"]):
                    q = int(query_pos)
                    value_pos = int(item["query_context_positions"][qi][1])
                    if active_by_layer[1][row, q, value_pos]:
                        continue
                    target_dropped[row, qi] = True
                    forced_count += 1
                    force[1, row, q, value_pos] = True

                    graduated_end = q - cfg.w_nursery
                    active_row = active_by_layer[1][row, q]
                    selected_zone3 = np.flatnonzero(active_row & (positions <= graduated_end))
                    if len(selected_zone3) >= cfg.k_max:
                        filler = [int(p) for p in selected_zone3 if role[int(p)] == "filler"]
                        candidates = filler or [int(p) for p in selected_zone3 if int(p) != value_pos]
                        if not candidates:
                            raise AssertionError("no slot available for forced-value replacement")
                        evict = min(candidates, key=lambda p: scores_l1[row, p])
                        allow[1, row, q, evict] = False
                        removed_roles[role[evict]] += 1
                        replacement_count += 1
                    forced_budget_max = max(
                        forced_budget_max,
                        len(selected_zone3) + 1 - int(len(selected_zone3) >= cfg.k_max),
                    )

            allowed_mx = mx.array(allow)
            forced_mx = mx.array(force)
            intervention_logits = model(
                input_ids=batch,
                logits_positions=qpos_mx,
                attention_allow_mask=allowed_mx,
                attention_force_mask=forced_mx,
            )
            mx.eval(intervention_logits)
            int_correct, int_nll = _query_scores(intervention_logits, targets, batch_meta)
            base_correct_parts.append(base_correct)
            base_nll_parts.append(base_nll)
            int_correct_parts.append(int_correct)
            int_nll_parts.append(int_nll)
            forced_subset_base_correct += int(base_correct[target_dropped].sum())
            forced_subset_int_correct += int(int_correct[target_dropped].sum())
            for name, selected in (
                ("baseline_retained", ~target_dropped),
                ("baseline_dropped", target_dropped),
            ):
                stats = subgroup[name]
                stats["queries"] += int(selected.sum())
                stats["baseline_correct"] += int(base_correct[selected].sum())
                stats["intervention_correct"] += int(int_correct[selected].sum())
                stats["baseline_nll_sum"] += float(base_nll[selected].sum())
                stats["intervention_nll_sum"] += float(int_nll[selected].sum())

        print(f"processed {data_start + data_size}/{args.examples}", flush=True)

    base_correct = np.concatenate(base_correct_parts, axis=0)
    base_nll = np.concatenate(base_nll_parts, axis=0)
    int_correct = np.concatenate(int_correct_parts, axis=0)
    int_nll = np.concatenate(int_nll_parts, axis=0)
    base_acc = 100.0 * float(base_correct.mean())
    int_acc = 100.0 * float(int_correct.mean())
    base_ce = float(base_nll.mean())
    int_ce = float(int_nll.mean())
    base_em = 100.0 * float(np.all(base_correct, axis=1).mean())
    int_em = 100.0 * float(np.all(int_correct, axis=1).mean())
    subgroup_metrics = {}
    for name, stats in subgroup.items():
        n = max(1, stats["queries"])
        base_group_acc = 100.0 * stats["baseline_correct"] / n
        int_group_acc = 100.0 * stats["intervention_correct"] / n
        base_group_ce = stats["baseline_nll_sum"] / n
        int_group_ce = stats["intervention_nll_sum"] / n
        subgroup_metrics[name] = {
            "queries": stats["queries"],
            "baseline_accuracy_pct": base_group_acc,
            "intervention_accuracy_pct": int_group_acc,
            "accuracy_delta_pp": int_group_acc - base_group_acc,
            "baseline_candidate_ce": base_group_ce,
            "intervention_candidate_ce": int_group_ce,
            "candidate_ce_delta_nats": int_group_ce - base_group_ce,
        }
    result = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "intervention": "For each dropped Layer-1 target value, force it into that query's attention set; if Zone 3 is full, evict the lowest-score filler slot, falling back to the lowest-score non-target slot.",
        "budget": {"w_sink": 0, "w_nursery": cfg.w_nursery, "k_max": cfg.k_max,
                   "span": cfg.zone3_admission_span, "slots": cfg.w_sink + cfg.w_nursery + cfg.k_max},
        "protocol": {"examples": args.examples, "queries": args.examples * PAIRS,
                     "sequence_length": LENGTH, "holdout_seed": args.eval_seed,
                     "batch_size": args.batch_size, "student_dt_cap": 5.0,
                     "bootstrap_replicates": 10_000, "bootstrap_unit": "sequence"},
        "baseline": {"candidate_accuracy_pct": base_acc, "candidate_ce": base_ce,
                     "sequence_exact_match_pct": base_em},
        "forced_retention": {"candidate_accuracy_pct": int_acc, "candidate_ce": int_ce,
                             "sequence_exact_match_pct": int_em},
        "paired_delta": {"candidate_accuracy_pp": int_acc - base_acc,
                         "candidate_ce_nats": int_ce - base_ce,
                         "sequence_exact_match_pp": int_em - base_em,
                         "sequence_bootstrap_95pct_ci": _bootstrap_delta(
                             base_correct, base_nll, int_correct, int_nll,
                             seed=args.eval_seed,
                         )},
        "intervention_diagnostics": {
            "forced_target_values": forced_count,
            "slot_replacements": replacement_count,
            "evicted_slot_roles": removed_roles,
            "max_zone3_slots_after_swap": forced_budget_max,
            "forced_subset_baseline_correct": forced_subset_base_correct,
            "forced_subset_intervention_correct": forced_subset_int_correct,
            "query_metrics_by_baseline_l1_value_retention": subgroup_metrics,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
