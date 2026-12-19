"""Evaluate the matched w_sink=0-trained arms with a common w_sink=1 mask.

This is a test-time mask intervention: all arm weights were trained from the
same Dense initialization under the same w_sink=0 protocol, then every arm is
evaluated with w_sink=1. It does not claim to compare w_sink=1-trained arms.
"""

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
LEARNED_DIRS = {
    42: METRICS / "zoology_mqar_dense_warmstart_ramp_seed42_l0pairwise_lr2e4",
    43: METRICS / "zoology_mqar_dense_warmstart_ramp_seeds43_44_l0pairwise_lr2e4",
    44: METRICS / "zoology_mqar_dense_warmstart_ramp_seeds43_44_l0pairwise_lr2e4",
}


def _checkpoint(arm, seed):
    directory = LEARNED_DIRS[seed] if arm == "learned" else CONTROL_DIR
    path = directory / f"zoology_mqar_stage2a_{arm}_model{seed}_data{seed}.safetensors"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def evaluate(*, seeds, arms, examples, batch_size, eval_seed, output):
    records = []
    for seed in seeds:
        for arm in arms:
            config = _config(arm, w_sink=1)
            model = _make_model(arm, config, seed=seed)
            checkpoint = _checkpoint(arm, seed)
            model.load_weights(str(checkpoint))
            model.eval()
            result = evaluate_model(
                model,
                arm,
                config,
                examples=examples,
                batch_size=batch_size,
                seed=eval_seed,
                prepend_bos=False,
            )
            record = {
                **result,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "training_w_sink": 0,
                "evaluation_w_sink": 1,
                "evaluation_w_nursery": config.w_nursery,
                "evaluation_k_max": config.k_max,
                "evaluation_admission_span": config.zone3_admission_span,
                "evaluation_max_active_slots": (
                    min(
                        128,
                        config.w_sink + config.w_nursery + config.k_max,
                    )
                ),
                "evaluation_is_test_time_sink_intervention": True,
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
        subset = [item for item in records if item["arm"] == arm]
        aggregate[arm] = {}
        for metric in (
            "graduated_candidate_accuracy_pct",
            "graduated_candidate_ce",
            "graduated_sequence_exact_match_pct",
        ):
            values = [float(item[metric]) for item in subset]
            aggregate[arm][metric] = {
                "per_seed": values,
                "mean": float(np.mean(values)),
                "std_population": float(np.std(values)),
            }
    result = {
        "benchmark": "Zoology MQAR",
        "protocol": {
            "seeds": seeds,
            "arms": arms,
            "examples_per_arm_seed": examples,
            "evaluation_seed": eval_seed,
            "training_w_sink": 0,
            "evaluation_w_sink": 1,
            "comparison_type": "common test-time mask intervention on matched w_sink=0-trained weights",
            "warning": "does not represent models trained under w_sink=1",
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
        "--arms", nargs="+", choices=("dense", "local", "random", "learned"),
        default=["dense", "local", "random", "learned"],
    )
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/zoology_mqar_sink1_eval_intervention/matched_summary.json",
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
