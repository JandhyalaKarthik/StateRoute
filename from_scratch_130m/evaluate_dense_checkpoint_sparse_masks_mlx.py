"""Evaluate one Dense checkpoint under matched sparse masks without training."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _make_model,
    evaluate_model,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_dense_bos_attn_masked/"
            "zoology_mqar_stage2a_dense_model42_data42.safetensors"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_dense_warmstart_ramp_seed42_lr2e4/"
            "dense_checkpoint_sparse_mask_zeroshot.json"
        ),
    )
    args = parser.parse_args()

    results = {}
    # Keep the same BOS sink setting used by the warm-start run. BOS attention
    # remains masked in every arm; this setting only governs cache eligibility.
    for arm in ("dense", "local", "random", "learned"):
        config = _config(arm, prepend_bos=True, w_sink=1)
        model = _make_model(
            arm,
            config,
            seed=args.seed,
            mask_bos_attention=True,
        )
        model.load_weights(str(args.checkpoint))
        model.eval()
        if arm == "random":
            # Make the random-priority inference stream reproducible. This is
            # still a single stochastic realization of the Random policy.
            mx.random.seed(420_042)
        results[arm] = evaluate_model(
            model,
            arm,
            config,
            examples=args.examples,
            batch_size=args.batch_size,
            seed=args.eval_seed,
            prepend_bos=True,
        )
        print(
            f"{arm}: grad_acc={results[arm]['graduated_candidate_accuracy_pct']:.3f}% "
            f"grad_ce={results[arm]['graduated_candidate_ce']:.4f} "
            f"grad_em={results[arm]['graduated_sequence_exact_match_pct']:.3f}% "
            f"all_layer_pair_ret={results[arm]['retention']['all_layers']['pair_retention_pct']:.2f}%",
            flush=True,
        )
        del model
        mx.clear_cache()

    result = {
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "holdout_seed": args.eval_seed,
        "examples": args.examples,
        "batch_size": args.batch_size,
        "warmstart_protocol_match": {
            "prepend_bos": True,
            "mask_bos_attention": True,
            "w_sink": 1,
            "mask_ramp_training_steps": 1000,
            "single_random_priority_realization": True,
        },
        "variants": results,
        "interpretation_limit": (
            "This is a zero-shot mask ablation on the Dense checkpoint. Random uses one "
            "reproducible stochastic mask stream. Results are paired by generated examples, "
            "but the random mask itself varies per example."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
