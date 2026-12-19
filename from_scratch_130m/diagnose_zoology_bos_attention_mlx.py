"""Measure attention mass assigned to the prepended BOS token on MQAR queries."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _generate_stage2a_batch,
    _make_model,
)


def _target_query_masks(metadata, config, batch_size):
    # Compare all arms on the benchmark's fixed 16-token graduated boundary;
    # the dense arm itself has w_nursery=128 to expose every causal prefix.
    graduated = np.zeros((batch_size, 128), dtype=bool)
    in_nursery = np.zeros_like(graduated)
    for row, item in enumerate(metadata):
        for (query_pos, _key, _value), (_key_pos, value_pos) in zip(
            item["queries"], item["query_context_positions"]
        ):
            nursery_start = max(
                config.w_sink, int(query_pos) - 16 + 1
            )
            mask = graduated if int(value_pos) < nursery_start else in_nursery
            mask[row, int(query_pos)] = True
    return graduated, in_nursery


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"queries": 0, "mean": None, "median": None, "p90": None}
    return {
        "queries": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "fraction_over_50pct": float(np.mean(values > 0.5)),
    }


def diagnose(
    checkpoint_dir, *, seeds, arms, w_sink, examples, batch_size, holdout_seed
):
    results = []
    for seed in seeds:
        for arm in arms:
            config = _config(arm, prepend_bos=True, w_sink=w_sink)
            mx.random.seed(seed)
            model = _make_model(
                arm, config, seed=seed, capture_attention_stats=True
            )
            checkpoint = checkpoint_dir / (
                f"zoology_mqar_stage2a_{arm}_model{seed}_data{seed}.safetensors"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            model.load_weights(str(checkpoint))
            model.eval()
            collected = {name: [[] for _ in model.layers] for name in ("all", "graduated", "in_nursery")}

            for start in range(0, examples, batch_size):
                end = min(examples, start + batch_size)
                # Recreate this contiguous portion using the same per-batch
                # generator convention as the Stage 2A evaluator.
                batch_inputs, _batch_labels, batch_metadata = _generate_stage2a_batch(
                    batch_size=end - start,
                    seed=holdout_seed + seed + start,
                    prepend_bos=True,
                )
                _logits, aux_list = model(input_ids=batch_inputs, return_aux_info=True)
                mx.eval(*[aux["bos_attention_mass"] for aux in aux_list])
                graduated_mask, nursery_mask = _target_query_masks(
                    batch_metadata, config, end - start
                )
                for layer_idx, aux in enumerate(aux_list):
                    mass = np.asarray(aux["bos_attention_mass"]).mean(axis=1)
                    target_mask = graduated_mask | nursery_mask
                    collected["all"][layer_idx].extend(mass[target_mask].tolist())
                    collected["graduated"][layer_idx].extend(
                        mass[graduated_mask].tolist()
                    )
                    collected["in_nursery"][layer_idx].extend(
                        mass[nursery_mask].tolist()
                    )

            results.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "holdout_seed": holdout_seed + seed,
                    "examples": examples,
                    "queries_per_example": 16,
                    "per_layer": [
                        {
                            scope: _summary(collected[scope][layer_idx])
                            for scope in ("all", "graduated", "in_nursery")
                        }
                        for layer_idx in range(len(model.layers))
                    ],
                }
            )
            del model
            mx.clear_cache()
    return {
        "diagnostic": "BOS attention-mass attribution at supervised MQAR query positions",
        "w_sink": w_sink,
        "w_nursery": 16,
        "note": (
            "Mass is averaged over heads at each target query. This is a descriptive "
            "checkpoint diagnostic; large BOS mass alone does not establish that BOS "
            "caused the training collapse."
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("from_scratch_130m/metrics/zoology_mqar_stage2a_bos_sink1"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 44])
    parser.add_argument(
        "--arms", nargs="+", choices=("dense", "local", "random", "learned"),
        default=["local", "random", "learned"],
    )
    parser.add_argument("--w-sink", type=int, choices=(0, 1), default=1)
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--holdout-seed", type=int, default=710000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint_dir,
        seeds=args.seeds,
        arms=args.arms,
        w_sink=args.w_sink,
        examples=args.examples,
        batch_size=args.batch_size,
        holdout_seed=args.holdout_seed,
    )
    output = args.output or args.checkpoint_dir / "bos_attention_mass_diagnostic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved={output}")


if __name__ == "__main__":
    main()
