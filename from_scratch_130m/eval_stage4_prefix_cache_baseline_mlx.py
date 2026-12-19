"""Evaluate a metadata-free fixed-prefix cache baseline on Zoology MQAR."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.eval_stage4_forced_value_retention_mlx import _query_scores
from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import (
    LENGTH, PAIRS, VOCAB, _make_model,
)
from from_scratch_130m.run_zoology_mqar_mlx import (
    _query_positions_and_targets, generate_zoology_batch,
)


def _stats(correct_parts, nll_parts):
    correct = np.concatenate(correct_parts)
    nll = np.concatenate(nll_parts)
    per_seq_acc = correct.mean(axis=1)
    per_seq_exact = correct.all(axis=1)
    per_seq_ce = nll.mean(axis=1)
    return {
        "candidate_accuracy_pct": 100.0 * float(correct.mean()),
        "candidate_ce": float(nll.mean()),
        "sequence_exact_match_pct": 100.0 * float(per_seq_exact.mean()),
        "_per_sequence_accuracy": per_seq_acc,
        "_per_sequence_exact": per_seq_exact.astype(np.float64),
        "_per_sequence_ce": per_seq_ce,
    }


def _paired_ci(a, b, *, seed=700045, reps=10_000):
    rng = np.random.default_rng(seed)
    n = len(a["_per_sequence_accuracy"])
    draws = {k: [] for k in ("candidate_accuracy_pp", "exact_match_pp", "candidate_ce_nats")}
    for start in range(0, reps, 100):
        take = rng.integers(0, n, size=(min(100, reps - start), n))
        draws["candidate_accuracy_pp"].extend((100 * (a["_per_sequence_accuracy"][take].mean(axis=1) - b["_per_sequence_accuracy"][take].mean(axis=1))).tolist())
        draws["exact_match_pp"].extend((100 * (a["_per_sequence_exact"][take].mean(axis=1) - b["_per_sequence_exact"][take].mean(axis=1))).tolist())
        draws["candidate_ce_nats"].extend((a["_per_sequence_ce"][take].mean(axis=1) - b["_per_sequence_ce"][take].mean(axis=1)).tolist())
    return {k: [float(x) for x in np.quantile(v, [0.025, 0.975])] for k, v in draws.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="The adapted 4K Seed-42 dt_cap=5 checkpoint.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--examples", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-seed", type=int, default=700_042)
    args = p.parse_args()

    models = {
        "dense": _make_model(args.checkpoint, 5.0, "dense")[0],
        "ssm_b_norm": _make_model(args.checkpoint, 5.0, "ssm")[0],
        "fixed_prefix_0_63": _make_model(args.checkpoint, 5.0, "ssm")[0],
    }
    for model in models.values():
        model.eval()
    parts = {name: ([], []) for name in models}
    target_retained = target_count = 0
    max_zone3 = 0
    query_positions_all = np.arange(LENGTH)[:, None]
    key_positions_all = np.arange(LENGTH)[None, :]
    causal = key_positions_all <= query_positions_all
    local_start = np.maximum(0, np.arange(LENGTH) - 64 + 1)[:, None]
    local = (key_positions_all >= local_start) & causal
    prefix = (key_positions_all < 64) & causal
    desired = causal & (local | prefix)
    for q in range(LENGTH):
        max_zone3 = max(max_zone3, int(np.sum(desired[q] & (key_positions_all[0] <= q - 64))))

    for data_start in range(0, args.examples, 250):
        n_data = min(250, args.examples - data_start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=VOCAB, task_vocab_size=VOCAB, filler_vocab_size=VOCAB,
            input_seq_len=LENGTH, num_kv_pairs=PAIRS, batch_size=n_data,
            seed=args.eval_seed + data_start, power_a=1.0,
            random_non_queries=True,
        )
        for off in range(0, n_data, args.batch_size):
            n = min(args.batch_size, n_data - off)
            batch, meta = inputs[off:off+n], metadata[off:off+n]
            qpos, targets = _query_positions_and_targets(meta)
            for name in ("dense", "ssm_b_norm"):
                logits = models[name](input_ids=batch, logits_positions=qpos)
                mx.eval(logits)
                correct, nll = _query_scores(logits, targets, meta)
                parts[name][0].append(correct)
                parts[name][1].append(nll)

            allow_np = np.broadcast_to(desired[None, None, :, :], (2, n, LENGTH, LENGTH))
            force_np = allow_np
            logits = models["fixed_prefix_0_63"](
                input_ids=batch, logits_positions=qpos,
                attention_allow_mask=mx.array(allow_np),
                attention_force_mask=mx.array(force_np),
            )
            mx.eval(logits)
            correct, nll = _query_scores(logits, targets, meta)
            parts["fixed_prefix_0_63"][0].append(correct)
            parts["fixed_prefix_0_63"][1].append(nll)
            for row, item in enumerate(meta):
                for qi, (q, _key, _value) in enumerate(item["queries"]):
                    value_pos = int(item["query_context_positions"][qi][1])
                    target_count += 1
                    target_retained += int(desired[int(q), value_pos])
        print(f"processed {data_start+n_data}/{args.examples}", flush=True)

    results = {name: _stats(*vals) for name, vals in parts.items()}
    comparisons = {
        f"fixed_prefix_minus_{other}": _paired_ci(results["fixed_prefix_0_63"], results[other])
        for other in ("dense", "ssm_b_norm")
    }
    for result in results.values():
        for key in ("_per_sequence_accuracy", "_per_sequence_exact", "_per_sequence_ce"):
            result.pop(key)
    output = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "policy": "Keep positions 0..63 plus the 64-token causal local window at each layer; no content scores or KV metadata.",
        "protocol": {"checkpoint": str(args.checkpoint), "examples": args.examples,
                     "queries": args.examples * PAIRS, "holdout_seed": args.eval_seed,
                     "sequence_length": LENGTH, "budget": {"local_window": 64,
                     "prefix_slots_max": 64, "total_slots_max": 128},
                     "paired_bootstrap_replicates": 10_000, "bootstrap_unit": "sequence"},
        "arms": results,
        "fixed_prefix_target_value_retention_pct": 100.0 * target_retained / max(1, target_count),
        "max_additional_prefix_slots_outside_local_window": max_zone3,
        "paired_95pct_bootstrap_ci": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
