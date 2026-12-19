"""Paired 10K holdout comparison of two Stage 4 horizon checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import _run_arm


def _bootstrap(a, b, *, seed=700_042, reps=10_000):
    aa, bb = a["_bootstrap"], b["_bootstrap"]
    ac = np.asarray(aa["candidate_correct_per_sequence"], dtype=np.float64)
    bc = np.asarray(bb["candidate_correct_per_sequence"], dtype=np.float64)
    ae = np.asarray(aa["exact_per_sequence"], dtype=np.float64)
    be = np.asarray(bb["exact_per_sequence"], dtype=np.float64)
    if not (len(ac) == len(bc) == len(ae) == len(be)):
        raise ValueError("comparison requires identical holdout sequences")
    rng = np.random.default_rng(seed)
    d_acc, d_em = [], []
    for start in range(0, reps, 100):
        take = rng.integers(0, len(ac), size=(min(100, reps - start), len(ac)))
        d_acc.extend((100 * (ac[take].mean(axis=1) - bc[take].mean(axis=1))).tolist())
        d_em.extend((100 * (ae[take].mean(axis=1) - be[take].mean(axis=1))).tolist())
    return {
        "candidate_accuracy_pp": [float(x) for x in np.quantile(d_acc, [0.025, 0.975])],
        "exact_match_pp": [float(x) for x in np.quantile(d_em, [0.025, 0.975])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap5-checkpoint", type=Path, required=True)
    parser.add_argument("--uncapped-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    args = parser.parse_args()

    outcomes = {}
    for label, checkpoint in (("cap5_pretraining", args.cap5_checkpoint), ("uncapped_pretraining", args.uncapped_checkpoint)):
        print(f"start {label}: {checkpoint}", flush=True)
        outcomes[label] = _run_arm(
            checkpoint, 5.0, "ssm", examples=args.examples,
            batch_size=args.batch_size, eval_seed=args.eval_seed,
        )
        print(
            f"done {label} acc={outcomes[label]['candidate_accuracy_pct']:.3f}% "
            f"ce={outcomes[label]['candidate_ce']:.4f} "
            f"em={outcomes[label]['sequence_exact_match_pct']:.3f}%",
            flush=True,
        )
    a, b = outcomes["cap5_pretraining"], outcomes["uncapped_pretraining"]
    result = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "protocol": {"examples": args.examples, "queries_per_sequence": 16,
                     "sequence_length": 1024, "holdout_seed": args.eval_seed,
                     "student_adaptation_dt_cap": 5.0, "paired_bootstrap_replicates": 10_000,
                     "bootstrap_unit": "sequence"},
        "cap5_pretraining": {k: v for k, v in a.items() if k != "_bootstrap"},
        "uncapped_pretraining": {k: v for k, v in b.items() if k != "_bootstrap"},
        "cap5_minus_uncapped": {
            "candidate_accuracy_pp": a["candidate_accuracy_pct"] - b["candidate_accuracy_pct"],
            "candidate_ce_nats": a["candidate_ce"] - b["candidate_ce"],
            "exact_match_pp": a["sequence_exact_match_pct"] - b["sequence_exact_match_pct"],
            "paired_sequence_bootstrap_95pct_ci": _bootstrap(a, b),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
