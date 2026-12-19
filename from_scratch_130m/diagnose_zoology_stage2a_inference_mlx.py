"""Run inference-only gate and cache-mask controls on a BOS Stage 2A model."""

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


def diagnose(checkpoint: Path, *, seed: int, holdout_seed: int, examples: int):
    inputs, labels, metadata = _generate_stage2a_batch(
        batch_size=examples,
        seed=holdout_seed,
        prepend_bos=True,
    )
    metrics = {}
    for variant in ("baseline", "gate_unity", "no_zone3", "dense_context"):
        config = _config("learned", prepend_bos=True)
        mx.random.seed(seed)
        model = _make_model("learned", config, seed=seed)
        model.load_weights(str(checkpoint))
        if variant == "gate_unity":
            for layer in model.layers:
                layer.gate_proj.weight = mx.zeros_like(layer.gate_proj.weight)
                layer.gate_proj.bias = mx.zeros_like(layer.gate_proj.bias)
        elif variant in {"no_zone3", "dense_context"}:
            for layer in model.layers:
                layer.config.k_max = 0
                if variant == "dense_context":
                    layer.config.w_nursery = 128
        model.eval()
        metrics[variant] = _aggregate_metrics(
            model,
            inputs,
            labels,
            metadata,
            batch_size=64,
            graduated_w_sink=1,
        )
    return {
        "checkpoint": str(checkpoint),
        "seed": seed,
        "holdout_seed": holdout_seed,
        "examples": examples,
        "inference_variants": metrics,
        "note": (
            "Post-training interventions only. gate_unity sets both gate "
            "projections to zero so identity_tanh yields a unit gate. no_zone3 "
            "sets k_max=0 while retaining the 16-token nursery. dense_context "
            "sets k_max=0 and w_nursery=128. These do not test training-time causality."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--holdout-seed", type=int, default=700042)
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_stage2a_bos_sink1/"
            "zoology_mqar_stage2a_learned_model44_data44.safetensors"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_stage2a_bos_sink1/"
            "learned_seed44_inference_ablation.json"
        ),
    )
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint,
        seed=args.seed,
        holdout_seed=args.holdout_seed,
        examples=args.examples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
