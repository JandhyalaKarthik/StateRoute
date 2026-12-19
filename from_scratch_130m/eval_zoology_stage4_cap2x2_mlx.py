"""Paired 10K evaluation for the Stage 4 pretraining-cap x adaptation-cap 2x2."""

import argparse
import json
from pathlib import Path

import numpy as np

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import (
    _paired_bootstrap,
    _run_arm,
)


def _interaction_ci(a, b, c, d, *, reps=10_000, seed=12345):
    """CI for (B-A)-(D-C), resampling matched sequences jointly."""
    arrays = [
        item["_bootstrap"]["candidate_correct_per_sequence"]
        for item in (a, b, c, d)
    ]
    n = len(arrays[0])
    if any(len(x) != n for x in arrays):
        raise ValueError("factorial arms must share the same sequence holdout")
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, reps, 100):
        take = rng.integers(0, n, size=(min(100, reps - start), n))
        means = [x[take].mean(axis=1) for x in arrays]
        values.extend((100 * ((means[1] - means[0]) - (means[3] - means[2]))).tolist())
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cap5-pretrain-adapt-uncapped", type=Path, required=True)
    p.add_argument("--cap5-pretrain-adapt-cap5", type=Path, required=True)
    p.add_argument("--uncapped-pretrain-adapt-uncapped", type=Path, required=True)
    p.add_argument("--uncapped-pretrain-adapt-cap5", type=Path, required=True)
    p.add_argument("--examples", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-seed", type=int, default=700_042)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    specs = (
        ("cap5pre_adapt_uncapped", args.cap5_pretrain_adapt_uncapped, None),
        ("cap5pre_adapt_cap5", args.cap5_pretrain_adapt_cap5, 5.0),
        ("uncappedpre_adapt_uncapped", args.uncapped_pretrain_adapt_uncapped, None),
        ("uncappedpre_adapt_cap5", args.uncapped_pretrain_adapt_cap5, 5.0),
    )
    results = {}
    for name, checkpoint, adapt_cap in specs:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f"start {name}: {checkpoint}", flush=True)
        result = _run_arm(
            checkpoint,
            adapt_cap,
            "ssm",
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

    a = results["cap5pre_adapt_uncapped"]
    b = results["cap5pre_adapt_cap5"]
    c = results["uncappedpre_adapt_uncapped"]
    d = results["uncappedpre_adapt_cap5"]
    pair_specs = (
        ("adapt_cap_effect_cap5_pretraining", b, a),
        ("adapt_cap_effect_uncapped_pretraining", d, c),
        ("pretraining_cap_effect_adapt_uncapped", a, c),
        ("pretraining_cap_effect_adapt_cap5", b, d),
    )
    comparisons = {
        name: _paired_bootstrap(left, right, seed=args.eval_seed + i)
        for i, (name, left, right) in enumerate(pair_specs)
    }
    comparisons["difference_in_differences_candidate_accuracy_pp"] = {
        "point_estimate": (
            b["candidate_accuracy_pct"] - a["candidate_accuracy_pct"]
            - d["candidate_accuracy_pct"] + c["candidate_accuracy_pct"]
        ),
        "paired_sequence_bootstrap_95pct_ci": _interaction_ci(
            a, b, c, d, seed=args.eval_seed + 100
        ),
        "definition": "(cap5-adaptation minus uncapped-adaptation | cap5 pretraining) minus the same effect | uncapped pretraining",
    }
    for result in results.values():
        result.pop("_bootstrap", None)

    payload = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "design": {
            "factor_1": "dense checkpoint pretraining dt_cap",
            "factor_2": "student adaptation dt_cap",
            "teacher_dt_cap": "uncapped for all four arms in this controlled run",
            "teacher_dt_cap_by_arm": {name: None for name in results},
            "holdout_seed": args.eval_seed,
            "generation_block_size": 250,
            "examples": args.examples,
            "inference_batch_size": args.batch_size,
            "queries_per_sequence": 16,
            "sequence_length": 1024,
            "cache_budget": {"w_sink": 0, "w_nursery": 64, "k_max": 64, "span": 1},
            "bootstrap_replicates": 10_000,
            "bootstrap_unit": "paired sequence",
        },
        "arms": results,
        "paired_contrasts": comparisons,
    }
    for result in results.values():
        result["teacher_dt_cap"] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
