"""Canonical 10K paired evaluation for the Stage 4 adaptation screen."""

import argparse
import json
from pathlib import Path

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import (
    _paired_bootstrap,
    _run_arm,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncapped-ssm", type=Path, required=True)
    parser.add_argument("--capped-ssm", type=Path, required=True)
    parser.add_argument("--random", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    specs = (
        ("uncapped_ssm", args.uncapped_ssm, None, "ssm"),
        ("capped_ssm", args.capped_ssm, 5.0, "ssm"),
        ("random_span1", args.random, None, "random"),
        ("local_128", args.local, None, "local"),
    )
    results = {}
    for name, checkpoint, cap, arm in specs:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f"start {name}: {checkpoint}", flush=True)
        result = _run_arm(
            checkpoint,
            cap,
            arm,
            examples=args.examples,
            batch_size=args.batch_size,
            eval_seed=args.eval_seed,
        )
        print(
            f"done {name}: acc={result['candidate_accuracy_pct']:.4f}% "
            f"CE={result['candidate_ce']:.6f} "
            f"EM={result['sequence_exact_match_pct']:.4f}%",
            flush=True,
        )
        results[name] = result

    comparisons = {
        "uncapped_ssm_minus_random": _paired_bootstrap(
            results["uncapped_ssm"], results["random_span1"], seed=args.eval_seed
        ),
        "uncapped_ssm_minus_local": _paired_bootstrap(
            results["uncapped_ssm"], results["local_128"], seed=args.eval_seed + 1
        ),
        "capped_ssm_minus_random": _paired_bootstrap(
            results["capped_ssm"], results["random_span1"], seed=args.eval_seed + 2
        ),
        "capped_ssm_minus_local": _paired_bootstrap(
            results["capped_ssm"], results["local_128"], seed=args.eval_seed + 3
        ),
        "capped_ssm_minus_uncapped_ssm": _paired_bootstrap(
            results["capped_ssm"], results["uncapped_ssm"], seed=args.eval_seed + 4
        ),
    }
    for result in results.values():
        result.pop("_bootstrap", None)
    payload = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "protocol": {
            "holdout_seed": args.eval_seed,
            "generation_block_size": 250,
            "examples": args.examples,
            "inference_batch_size": args.batch_size,
            "queries_per_sequence": 16,
            "sequence_length": 1024,
            "budget": {"w_sink": 0, "w_nursery": 64, "k_max": 64, "span": 1},
            "bootstrap_replicates": 10_000,
            "bootstrap_unit": "paired sequence",
            "random_mask_uncertainty": "One deterministic random-priority realization; CIs omit mask-seed variance.",
        },
        "arms": results,
        "paired_95pct_bootstrap_ci_pp": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
