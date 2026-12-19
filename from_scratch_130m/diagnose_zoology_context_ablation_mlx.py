"""Post-training context ablations for BOS-masked Stage 2A checkpoints."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _aggregate_metrics,
    _config,
    _generate_stage2a_batch,
    _make_model,
)


def diagnose(checkpoint, *, seed, examples=1024, batch_size=64, holdout_seed=700042):
    inputs, labels, metadata = _generate_stage2a_batch(
        batch_size=examples,
        seed=holdout_seed,
        prepend_bos=True,
    )
    config = _config("learned", prepend_bos=True, w_sink=0)
    model = _make_model(
        "learned",
        config,
        seed=seed,
        mask_bos_attention=True,
    )
    model.load_weights(str(checkpoint))
    model.eval()

    results = {}
    for variant in ("trained_sparse", "local_only", "dense_context"):
        if variant == "trained_sparse":
            nursery, k_max = 16, 32
        elif variant == "local_only":
            nursery, k_max = 16, 0
        else:
            nursery, k_max = 128, 0
        for layer in model.layers:
            layer.config.w_sink = 0
            layer.config.w_nursery = nursery
            layer.config.k_max = k_max
        metrics = _aggregate_metrics(
            model,
            inputs,
            labels,
            metadata,
            batch_size=batch_size,
            graduated_w_sink=0,
        )
        results[variant] = metrics
        print(
            f"{variant}: graduated_acc={metrics['graduated_candidate_accuracy_pct']:.3f}% "
            f"graduated_ce={metrics['graduated_candidate_ce']:.4f} "
            f"sequence_em={metrics['graduated_sequence_exact_match_pct']:.3f}%"
        )

    return {
        "checkpoint": str(checkpoint),
        "seed": seed,
        "holdout_seed": holdout_seed,
        "holdout_examples": examples,
        "post_training_only": True,
        "mask_bos_attention": True,
        "variants": results,
        "interpretation": (
            "Dense-context recovery would indicate that the trained reader can retrieve "
            "when all prefix tokens are available; continued failure would indicate that "
            "the sparse-trained checkpoint did not form a reusable retrieval circuit."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--holdout-seed", type=int, default=700042)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_bos_masked_sink0_seed42/"
            "zoology_mqar_stage2a_learned_model42_data42.safetensors"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("from_scratch_130m/metrics/zoology_mqar_attention_use_mlx/context_ablation_seed42.json"),
    )
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint,
        seed=args.seed,
        examples=args.examples,
        batch_size=args.batch_size,
        holdout_seed=args.holdout_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
