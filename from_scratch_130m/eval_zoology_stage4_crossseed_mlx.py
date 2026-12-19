"""Evaluate sparse Stage 4 checkpoints on their matching 10K dense holdouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import _run_arm


ROOT = Path(
    "from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06"
)


def _paired_ci(sparse_correct, sparse_exact, dense_correct, dense_exact, *, seed, reps=10_000):
    if not (len(sparse_correct) == len(sparse_exact) == len(dense_correct) == len(dense_exact)):
        raise ValueError("paired outcomes must contain the same number of sequences")
    n = len(sparse_correct)
    rng = np.random.default_rng(seed)
    accuracy_delta, exact_delta = [], []
    for start in range(0, reps, 100):
        take = rng.integers(0, n, size=(min(100, reps - start), n))
        accuracy_delta.extend(
            (100 * (sparse_correct[take].mean(axis=1) - dense_correct[take].mean(axis=1) / 16)).tolist()
        )
        exact_delta.extend(
            (100 * (sparse_exact[take].mean(axis=1) - dense_exact[take].mean(axis=1))).tolist()
        )
    return {
        "accuracy_pp": [float(x) for x in np.quantile(accuracy_delta, [0.025, 0.975])],
        "exact_match_pp": [float(x) for x in np.quantile(exact_delta, [0.025, 0.975])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed43-checkpoint", type=Path, required=True)
    parser.add_argument("--seed44-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    args = parser.parse_args()

    results = {}
    for seed, checkpoint in ((43, args.seed43_checkpoint), (44, args.seed44_checkpoint)):
        eval_seed = 700_000 + seed
        dense_summary = json.loads((ROOT / f"seed{seed}_active_ssm" / f"holdout_10k_seed{eval_seed}.json").read_text())
        dense_outcomes = json.loads((ROOT / f"seed{seed}_active_ssm" / f"holdout_10k_seed{eval_seed}_outcomes.json").read_text())
        dense_correct = np.asarray(dense_outcomes["sequence_candidate_correct_counts"], dtype=np.float64)
        dense_exact = np.asarray(dense_outcomes["sequence_exact_flags"], dtype=np.float64)

        print(f"start seed={seed} eval_seed={eval_seed}: {checkpoint}", flush=True)
        sparse = _run_arm(
            checkpoint,
            None,
            "ssm",
            examples=args.examples,
            batch_size=args.batch_size,
            eval_seed=eval_seed,
        )
        sparse_boot = sparse.pop("_bootstrap")
        sparse_correct = np.asarray(sparse_boot["candidate_correct_per_sequence"], dtype=np.float64)
        sparse_exact = np.asarray(sparse_boot["exact_per_sequence"], dtype=np.float64)
        if len(sparse_correct) != args.examples or len(dense_correct) != args.examples:
            raise ValueError("sparse and dense holdout sequence counts do not match --examples")

        sparse["checkpoint"] = str(checkpoint)
        sparse["teacher_dt_cap"] = None
        sparse["student_dt_cap"] = None
        sparse["holdout_seed"] = eval_seed
        sparse["paired_dense_reference"] = {
            "candidate_accuracy_pct": dense_summary["candidate_accuracy_pct"],
            "candidate_ce": dense_summary["candidate_ce"],
            "sequence_exact_match_pct": dense_summary["sequence_exact_match_pct"],
        }
        sparse["paired_delta_vs_dense"] = {
            "candidate_accuracy_pp": sparse["candidate_accuracy_pct"] - dense_summary["candidate_accuracy_pct"],
            "candidate_ce_nats": sparse["candidate_ce"] - dense_summary["candidate_ce"],
            "sequence_exact_match_pp": sparse["sequence_exact_match_pct"] - dense_summary["sequence_exact_match_pct"],
            "paired_sequence_bootstrap_95pct_ci": _paired_ci(
                sparse_correct,
                sparse_exact,
                dense_correct,
                dense_exact,
                seed=eval_seed,
                reps=args.bootstrap_replicates,
            ),
        }
        results[str(seed)] = sparse
        print(
            f"done seed={seed}: sparse={sparse['candidate_accuracy_pct']:.4f}% "
            f"dense={dense_summary['candidate_accuracy_pct']:.4f}% "
            f"CE={sparse['candidate_ce']:.6f} EM={sparse['sequence_exact_match_pct']:.4f}%",
            flush=True,
        )

    payload = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "design": {
            "adaptation_updates": 1000,
            "adaptation_batch_size": 64,
            "student_dt_cap": None,
            "teacher_dt_cap": None,
            "cache_budget": {"w_sink": 0, "w_nursery": 64, "k_max": 64, "span": 1},
            "examples_per_seed": args.examples,
            "queries_per_sequence": 16,
            "paired_unit": "sequence",
            "bootstrap_replicates": args.bootstrap_replicates,
        },
        "seeds": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
