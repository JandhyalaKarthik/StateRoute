"""Evaluate Stage 4 adaptation horizon checkpoints on one canonical 10K holdout."""

import argparse
import json
from pathlib import Path

import numpy as np

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import _run_arm


def _paired_ci(sparse_correct, sparse_exact, dense_correct_counts, dense_exact, *, seed, reps=10_000):
    n = len(sparse_correct)
    if not (n == len(sparse_exact) == len(dense_correct_counts) == len(dense_exact)):
        raise ValueError("paired outcomes must contain the same 10K sequences")
    rng = np.random.default_rng(seed)
    acc, em = [], []
    for start in range(0, reps, 100):
        take = rng.integers(0, n, size=(min(100, reps - start), n))
        acc.extend((100 * (sparse_correct[take].mean(axis=1) - dense_correct_counts[take].mean(axis=1) / 16)).tolist())
        em.extend((100 * (sparse_exact[take].mean(axis=1) - dense_exact[take].mean(axis=1))).tolist())
    return {
        "candidate_accuracy_pp": [float(x) for x in np.quantile(acc, [0.025, 0.975])],
        "exact_match_pp": [float(x) for x in np.quantile(em, [0.025, 0.975])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dense-summary", type=Path, required=True)
    parser.add_argument("--dense-outcomes", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    args = parser.parse_args()

    train_manifest = next(args.run_dir.glob("*.json"))
    manifest = json.loads(train_manifest.read_text())
    stem = Path(manifest["checkpoint"]).stem
    dense_summary = json.loads(args.dense_summary.read_text())
    dense_outcomes = json.loads(args.dense_outcomes.read_text())
    dense_correct = np.asarray(dense_outcomes["sequence_candidate_correct_counts"], dtype=np.float64)
    dense_exact = np.asarray(dense_outcomes["sequence_exact_flags"], dtype=np.float64)
    if len(dense_correct) != args.examples:
        raise ValueError("dense reference holdout does not match --examples")

    results = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "protocol": {
            "holdout_seed": args.eval_seed,
            "examples": args.examples,
            "queries_per_sequence": 16,
            "sequence_length": 1024,
            "batch_size": args.batch_size,
            "student_dt_cap": 5.0,
            "teacher_dt_cap": None,
            "w_sink": 0,
            "w_nursery": 64,
            "k_max": 64,
            "span": 1,
            "paired_bootstrap_replicates": 10_000,
            "bootstrap_unit": "sequence",
        },
        "dense_reference": dense_summary,
        "checkpoints": {},
    }
    for step in (1000, 2000, 3000, 4000):
        checkpoint = args.run_dir / f"{stem}.step{step}.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f"start step={step}: {checkpoint}", flush=True)
        result = _run_arm(
            checkpoint, 5.0, "ssm", examples=args.examples,
            batch_size=args.batch_size, eval_seed=args.eval_seed,
        )
        boot = result.pop("_bootstrap")
        correct = np.asarray(boot["candidate_correct_per_sequence"], dtype=np.float64)
        exact = np.asarray(boot["exact_per_sequence"], dtype=np.float64)
        result["step"] = step
        result["paired_delta_vs_dense"] = {
            "candidate_accuracy_pp": result["candidate_accuracy_pct"] - dense_summary["candidate_accuracy_pct"],
            "candidate_ce_nats": result["candidate_ce"] - dense_summary["candidate_ce"],
            "sequence_exact_match_pp": result["sequence_exact_match_pct"] - dense_summary["sequence_exact_match_pct"],
            "sequence_bootstrap_95pct_ci": _paired_ci(
                correct, exact, dense_correct, dense_exact, seed=700_042 + step
            ),
        }
        results["checkpoints"][str(step)] = result
        print(
            f"done step={step} acc={result['candidate_accuracy_pct']:.3f}% "
            f"ce={result['candidate_ce']:.4f} em={result['sequence_exact_match_pct']:.3f}% "
            f"outside64={result['outside_nursery_64']['candidate_accuracy_pct']:.3f}%",
            flush=True,
        )
        out = args.run_dir / "stage4_horizon_10k_eval_seed700042.json"
        out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved={args.run_dir / 'stage4_horizon_10k_eval_seed700042.json'}", flush=True)


if __name__ == "__main__":
    main()
