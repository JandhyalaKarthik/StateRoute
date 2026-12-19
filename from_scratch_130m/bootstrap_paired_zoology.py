"""Paired, sequence-level bootstrap for matched Zoology MQAR holdouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    required = (
        "evaluation_examples",
        "queries_per_sequence",
        "evaluation_targets",
        "seed_base",
        "sequence_candidate_correct_counts",
        "sequence_exact_flags",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path} is missing per-sequence fields: {missing}")
    n = int(data["evaluation_examples"])
    if len(data["sequence_candidate_correct_counts"]) != n:
        raise ValueError(f"{path} candidate-count array length does not match examples")
    if len(data["sequence_exact_flags"]) != n:
        raise ValueError(f"{path} exact-match array length does not match examples")
    return data


def _bootstrap_pair(arm1_path: str, arm3_path: str, *, replicates: int, rng) -> dict:
    arm1, arm3 = _load(arm1_path), _load(arm3_path)
    shared = (
        "evaluation_examples",
        "queries_per_sequence",
        "evaluation_targets",
        "seed_base",
    )
    mismatches = [key for key in shared if arm1[key] != arm3[key]]
    if mismatches:
        raise ValueError(f"holdouts do not match on {mismatches}")

    n = int(arm1["evaluation_examples"])
    queries = int(arm1["queries_per_sequence"])
    counts1 = np.asarray(arm1["sequence_candidate_correct_counts"], dtype=np.int16)
    counts3 = np.asarray(arm3["sequence_candidate_correct_counts"], dtype=np.int16)
    exact1 = np.asarray(arm1["sequence_exact_flags"], dtype=np.float64)
    exact3 = np.asarray(arm3["sequence_exact_flags"], dtype=np.float64)
    d_hits = counts3 - counts1
    d_exact = exact3 - exact1

    boot_acc = np.empty(replicates, dtype=np.float64)
    boot_em = np.empty(replicates, dtype=np.float64)
    chunk = max(1, min(200, 2_000_000 // n))
    for start in range(0, replicates, chunk):
        size = min(chunk, replicates - start)
        indices = rng.integers(0, n, size=(size, n))
        boot_acc[start : start + size] = (
            d_hits[indices].mean(axis=1) / queries * 100.0
        )
        boot_em[start : start + size] = d_exact[indices].mean(axis=1) * 100.0

    def interval(values):
        low, high = np.percentile(values, [2.5, 97.5])
        return [float(low), float(high)]

    return {
        "arm1_outcomes": arm1_path,
        "arm3_outcomes": arm3_path,
        "seed_base": int(arm1["seed_base"]),
        "evaluation_examples": n,
        "queries_per_sequence": queries,
        "arm1_candidate_accuracy_pct": float(counts1.sum() / (n * queries) * 100),
        "arm3_candidate_accuracy_pct": float(counts3.sum() / (n * queries) * 100),
        "arm1_exact_match_pct": float(exact1.mean() * 100),
        "arm3_exact_match_pct": float(exact3.mean() * 100),
        "arm3_minus_arm1_candidate_accuracy_pp": float(d_hits.sum() / (n * queries) * 100),
        "arm3_minus_arm1_candidate_accuracy_paired_bootstrap_95pct_pp": interval(boot_acc),
        "arm3_minus_arm1_exact_match_pp": float(d_exact.mean() * 100),
        "arm3_minus_arm1_exact_match_paired_bootstrap_95pct_pp": interval(boot_em),
        "sequence_exact_match_win_tie_loss_arm3": {
            "win": int(np.sum(d_exact > 0)),
            "tie": int(np.sum(d_exact == 0)),
            "loss": int(np.sum(d_exact < 0)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        metavar=("ARM1_OUTCOMES", "ARM3_OUTCOMES"),
        required=True,
        help="Provide one matched per-sequence outcomes pair; repeat once per training seed.",
    )
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_261_204)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.replicates < 100:
        parser.error("--replicates must be at least 100")

    rng = np.random.default_rng(args.bootstrap_seed)
    pairs = [
        _bootstrap_pair(a, b, replicates=args.replicates, rng=rng)
        for a, b in args.pair
    ]
    acc_deltas = [p["arm3_minus_arm1_candidate_accuracy_pp"] for p in pairs]
    em_deltas = [p["arm3_minus_arm1_exact_match_pp"] for p in pairs]
    result = {
        "comparison": "Arm 3 (gain=1, SSM scale=0) minus Arm 1 (gain=1, trainable SSM scale)",
        "bootstrap_unit": "matched sequence; resample sequence rows with replacement",
        "bootstrap_replicates_per_seed": args.replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "seed_pairs": pairs,
        "across_seed_summary": {
            "training_seed_count": len(pairs),
            "mean_candidate_accuracy_delta_pp": float(np.mean(acc_deltas)),
            "candidate_accuracy_delta_seed_range_pp": [
                float(min(acc_deltas)), float(max(acc_deltas))
            ],
            "mean_exact_match_delta_pp": float(np.mean(em_deltas)),
            "exact_match_delta_seed_range_pp": [float(min(em_deltas)), float(max(em_deltas))],
            "note": "Across-seed range is descriptive; three training seeds do not support a precise population-level interval.",
        },
    }
    serialized = json.dumps(result, indent=2)
    print(serialized)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized + "\n")


if __name__ == "__main__":
    main()
