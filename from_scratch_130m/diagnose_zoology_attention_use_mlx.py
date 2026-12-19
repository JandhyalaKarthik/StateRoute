"""Measure whether supervised MQAR queries attend to their target pair."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _active_masks_original,
    _config,
    _generate_stage2a_batch,
    _make_model,
)


def _checkpoint(arm, seed):
    if arm == "dense":
        root = Path("from_scratch_130m/metrics/zoology_mqar_dense_bos_attn_masked")
    elif seed == 42:
        root = Path("from_scratch_130m/metrics/zoology_mqar_bos_masked_sink0_seed42")
    else:
        root = Path("from_scratch_130m/metrics/zoology_mqar_bos_masked_sink0_seeds43_44")
    return root / f"zoology_mqar_stage2a_{arm}_model{seed}_data{seed}.safetensors"


def _summarize(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "mean": None, "median": None}
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
    }


def diagnose(*, examples=1024, batch_size=64, holdout_seed=700042, seeds=(42, 43, 44)):
    inputs, _labels, metadata = _generate_stage2a_batch(
        batch_size=examples,
        seed=holdout_seed,
        prepend_bos=True,
    )
    results = {}
    for arm, arm_seeds in (("dense", (42,)), ("local", seeds), ("random", seeds), ("learned", seeds)):
        for seed in arm_seeds:
            config = _config(
                arm,
                prepend_bos=True,
                w_sink=(1 if arm == "dense" else 0),
            )
            model = _make_model(
                arm,
                config,
                seed=seed,
                capture_attention_weights=True,
                mask_bos_attention=True,
            )
            checkpoint = _checkpoint(arm, seed)
            model.load_weights(str(checkpoint))
            model.eval()

            totals = {}
            count = 0
            for start in range(0, examples, batch_size):
                end = min(examples, start + batch_size)
                batch_inputs = inputs[start:end]
                _logits, aux = model(input_ids=batch_inputs, return_aux_info=True)
                mx.eval(_logits, *[layer["attention_weights"] for layer in aux])

                # Attention weights are stored in score-sorted KV order. Reorder
                # the last axis to original token positions for metadata lookup.
                layer_weights = [
                    np.asarray(layer["attention_weights"], dtype=np.float32)
                    for layer in aux
                ]
                layer_orders = [
                    np.asarray(layer["final_key_order"], dtype=np.int32)
                    for layer in aux
                ]
                active_by_layer = _active_masks_original(aux, config, seq_len=128)
                rows = metadata[start:end]
                for row, item in enumerate(rows):
                    for (query_pos, _key, _value), (key_pos, value_pos) in zip(
                        item["queries"], item["query_context_positions"]
                    ):
                        q = int(query_pos)
                        key_pos = int(key_pos)
                        value_pos = int(value_pos)
                        graduated_nursery_start = max(config.w_sink, q - 16 + 1)
                        if value_pos < config.w_sink or value_pos >= graduated_nursery_start:
                            continue
                        cache_nursery_start = max(
                            config.w_sink, q - config.w_nursery + 1
                        )
                        pair_mass_by_layer = []
                        key_mass_by_layer = []
                        value_mass_by_layer = []
                        zone3_mass_by_layer = []
                        target_pair_kept_by_layer = []
                        for layer_idx, sorted_weights in enumerate(layer_weights):
                            order = layer_orders[layer_idx][row]
                            inverse_order = np.argsort(order)
                            weights = sorted_weights[row, :, q, :][..., inverse_order]
                            active = active_by_layer[layer_idx][row, q]
                            key_mass = float(weights[:, key_pos].mean())
                            value_mass = float(weights[:, value_pos].mean())
                            pair_mass = key_mass + value_mass
                            z3_positions = (
                                active
                                & (np.arange(128) >= config.w_sink)
                                & (np.arange(128) < cache_nursery_start)
                            )
                            zone3_mass = float(weights[:, z3_positions].sum(axis=-1).mean())
                            key_kept = bool(active[key_pos])
                            value_kept = bool(active[value_pos])
                            key_mass_by_layer.append(key_mass)
                            value_mass_by_layer.append(value_mass)
                            pair_mass_by_layer.append(pair_mass)
                            zone3_mass_by_layer.append(zone3_mass)
                            target_pair_kept_by_layer.append(key_kept and value_kept)

                        record = {
                            "target_key_attention_mass": float(np.mean(key_mass_by_layer)),
                            "target_value_attention_mass": float(np.mean(value_mass_by_layer)),
                            "target_pair_attention_mass": float(np.mean(pair_mass_by_layer)),
                            "zone3_attention_mass": float(np.mean(zone3_mass_by_layer)),
                            "target_pair_retained_all_layers": bool(all(target_pair_kept_by_layer)),
                        }
                        for key, value in record.items():
                            totals.setdefault(key, []).append(value)
                        count += 1

            results[f"{arm}_seed{seed}"] = {
                "checkpoint": str(checkpoint),
                "holdout_seed": holdout_seed,
                "holdout_examples": examples,
                "graduated_query_count": count,
                "metrics": {
                    name: (_summarize(values) if name != "target_pair_retained_all_layers" else {
                        "count": len(values), "mean_fraction": float(np.mean(values))
                    })
                    for name, values in totals.items()
                },
            }
            print(
                f"{arm} seed={seed}: "
                f"pair_attn={results[f'{arm}_seed{seed}']['metrics']['target_pair_attention_mass']['mean']:.5f} "
                f"zone3_attn={results[f'{arm}_seed{seed}']['metrics']['zone3_attention_mass']['mean']:.5f} "
                f"pair_retained={results[f'{arm}_seed{seed}']['metrics']['target_pair_retained_all_layers']['mean_fraction']:.3f}"
            )

    return {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "purpose": "Post-training read-path diagnostic; no parameter updates.",
        "attention_mass_definition": (
            "Per supervised graduated query, average across layers and heads the attention "
            "probability assigned to the associated key position plus its following value position."
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--holdout-seed", type=int, default=700042)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("from_scratch_130m/metrics/zoology_mqar_attention_use_mlx/attention_use.json"),
    )
    args = parser.parse_args()
    result = diagnose(
        examples=args.examples,
        batch_size=args.batch_size,
        holdout_seed=args.holdout_seed,
        seeds=tuple(args.seeds),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
