"""Evaluate all Stage 2B arms on one fresh, shared Zoology MQAR holdout."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _make_model,
    evaluate_model,
)


METRICS = Path("from_scratch_130m/metrics")
CONTROL_DIR = METRICS / "zoology_mqar_no_bos_matched_4k_controls_seed42_44"
SINK1_CONTROL_DIR = METRICS / "zoology_mqar_no_bos_sink1_matched_controls_4k"
STAGE2B_DIR_PREFIX = "zoology_mqar_stage2b_keyorderfix_softkl_seed"


def _checkpoint(arm, seed):
    if arm == "dense":
        path = CONTROL_DIR / f"zoology_mqar_stage2a_dense_model{seed}_data{seed}.safetensors"
    elif arm in {"local", "random"}:
        path = SINK1_CONTROL_DIR / f"zoology_mqar_stage2a_{arm}_model{seed}_data{seed}.safetensors"
    elif arm == "learned":
        path = METRICS / f"{STAGE2B_DIR_PREFIX}{seed}" / f"zoology_mqar_stage2b_soft_kl_seed{seed}.safetensors"
    else:
        raise ValueError(f"unsupported arm: {arm}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def evaluate(*, seeds, arms, examples, batch_size, eval_seed, output):
    records = []
    for seed in seeds:
        for arm in arms:
            config = _config(arm, w_sink=1)
            checkpoint = _checkpoint(arm, seed)
            model = _make_model(arm, config, seed=seed)
            model.load_weights(str(checkpoint))
            model.eval()
            metrics = evaluate_model(
                model,
                arm,
                config,
                examples=examples,
                batch_size=batch_size,
                seed=eval_seed,
                prepend_bos=False,
            )
            training_w_sink = 0 if arm == "dense" else 1
            record = {
                **metrics,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "training_w_sink": training_w_sink,
                "evaluation_w_sink": 1,
                "evaluation_w_nursery": config.w_nursery,
                "evaluation_k_max": config.k_max,
                "evaluation_admission_span": config.zone3_admission_span,
                "evaluation_max_active_slots": min(
                    128, config.w_sink + config.w_nursery + config.k_max
                ),
            }
            records.append(record)
            print(
                f"arm={arm} seed={seed} graduated_acc="
                f"{record['graduated_candidate_accuracy_pct']:.3f}% "
                f"CE={record['graduated_candidate_ce']:.5f} "
                f"EM={record['graduated_sequence_exact_match_pct']:.3f}%",
                flush=True,
            )
            del model
            mx.clear_cache()

    aggregate = {}
    for arm in arms:
        subset = [row for row in records if row["arm"] == arm]
        aggregate[arm] = {}
        for metric in (
            "graduated_candidate_accuracy_pct",
            "graduated_candidate_ce",
            "graduated_sequence_exact_match_pct",
        ):
            values = [float(row[metric]) for row in subset]
            aggregate[arm][metric] = {
                "per_seed": values,
                "mean": float(np.mean(values)),
                "std_population": float(np.std(values)),
            }

    result = {
        "benchmark": "Zoology MQAR",
        "stage": "Stage 2B matched one-sink final evaluation",
        "protocol": {
            "seeds": seeds,
            "arms": arms,
            "examples_per_arm_seed": examples,
            "evaluation_seed": eval_seed,
            "evaluation_w_sink": 1,
            "w_nursery": 16,
            "k_max": 32,
            "admission_span": 1,
            "max_active_slots": 49,
            "trained_models": {
                "dense": "matched 4k Dense control; dense attention is unchanged by the sink setting",
                "local": "4k w_sink=1 warm-start/ramp control",
                "random": "4k w_sink=1 warm-start/ramp control",
                "learned": "4k frozen-Dense soft-KL router distillation",
            },
            "holdout_shared_across_all_arms_and_seeds": True,
        },
        "aggregate": aggregate,
        "records": records,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved={output}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("dense", "local", "random", "learned"),
        default=["dense", "local", "random", "learned"],
    )
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    # 700044/700045 were used during development and the first full comparison;
    # keep the final shared holdout fresh to avoid reusing inspected examples.
    parser.add_argument("--eval-seed", type=int, default=700_047)
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/zoology_mqar_stage2b_matched_10k.json",
    )
    args = parser.parse_args()
    evaluate(
        seeds=args.seeds,
        arms=args.arms,
        examples=args.examples,
        batch_size=args.batch_size,
        eval_seed=args.eval_seed,
        output=args.output,
    )


if __name__ == "__main__":
    main()
