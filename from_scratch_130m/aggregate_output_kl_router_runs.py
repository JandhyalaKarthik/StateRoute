"""Aggregate matched multi-seed output-KL routing pilot summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ("ssm_innovation", "fixed_random", "linear_hidden")
METRICS = (
    "output_kl_nats",
    "validation_ce_nats",
    "validation_ppl",
    "validation_top1_accuracy",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-root",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(42032, 42033, 42034))
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Updates per arm; selects the corresponding run directory and output filename.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=117)
    parser.add_argument(
        "--output-name",
        help="Optional output JSON filename; defaults to output_kl_router_multiseed_{steps}step_aggregate.json.",
    )
    args = parser.parse_args()
    if len(args.seeds) < 2:
        parser.error("at least two seeds are needed for a multi-seed summary")
    if args.bootstrap_replicates < 1:
        parser.error("bootstrap-replicates must be positive")

    runs = []
    for seed in args.seeds:
        path = (
            args.metrics_root
            / f"output_kl_router_multiseed_{args.steps}step_seed{seed}"
            / "summary.json"
        )
        summary = json.loads(path.read_text(encoding="utf-8"))
        if not summary.get("complete") or summary.get("device") != "mps":
            raise ValueError(f"run is incomplete or not on MPS: {path}")
        if summary.get("completed_arms") != list(ARMS):
            raise ValueError(f"arm set/order mismatch: {path}")
        if summary.get("validation_tokens") != 32 * 128:
            raise ValueError(f"expected 32 windows × 128 labels: {path}")
        runs.append((path, summary))

    common_keys = (
        "teacher_checkpoint_sha256",
        "manifest_sha256",
        "sequence_length",
        "sampled_output_rows",
        "validation_window_starts",
        "cache",
        "optimizer",
    )
    reference = runs[0][1]
    for path, summary in runs[1:]:
        mismatched = [key for key in common_keys if summary.get(key) != reference.get(key)]
        if mismatched:
            raise ValueError(f"runs do not share matched inputs/settings ({path}): {mismatched}")

    metrics_by_arm: dict[str, dict[str, object]] = {}
    final_windows: dict[str, list[np.ndarray]] = {}
    for arm in ARMS:
        by_seed = []
        by_seed_initial = []
        by_seed_training = []
        per_window = []
        for _, summary in runs:
            result = summary["arms"][arm]
            final = result["final_validation"]
            initial = result["initial_validation"]
            by_seed.append({metric: float(final[metric]) for metric in METRICS})
            by_seed_initial.append({metric: float(initial[metric]) for metric in METRICS})
            by_seed_training.append(
                {
                    "first_train_output_kl": result["first_train_output_kl"],
                    "last_train_output_kl": result["last_train_output_kl"],
                    "mean_train_output_kl": result["mean_train_output_kl"],
                }
            )
            windows = final["per_window"]
            if len(windows) != 32 or [row["window_index"] for row in windows] != list(range(32)):
                raise ValueError(f"expected complete ordered window metrics for {arm}")
            per_window.append(np.asarray([row["output_kl_nats"] for row in windows]))

        metrics_by_arm[arm] = {
            "final_by_seed": by_seed,
            "final_mean_across_seeds": {
                metric: float(np.mean([row[metric] for row in by_seed])) for metric in METRICS
            },
            "final_sd_across_seeds": {
                metric: float(np.std([row[metric] for row in by_seed], ddof=1))
                for metric in METRICS
            },
            "initial_by_seed": by_seed_initial,
            "mean_training_by_seed": by_seed_training,
            "output_kl_by_seed_and_window": [row.tolist() for row in per_window],
        }
        final_windows[arm] = per_window

    paired = {}
    rng = np.random.default_rng(args.bootstrap_seed)
    for comparator in ("fixed_random", "linear_hidden"):
        delta = np.stack(
            [
                final_windows["ssm_innovation"][index]
                - final_windows[comparator][index]
                for index in range(len(runs))
            ]
        )
        bootstrap = np.empty(args.bootstrap_replicates, dtype=np.float64)
        for replicate in range(args.bootstrap_replicates):
            sampled_seeds = rng.integers(0, len(runs), size=len(runs))
            seed_means = []
            for seed_index in sampled_seeds:
                sampled_windows = rng.integers(0, 32, size=32)
                seed_means.append(float(delta[seed_index, sampled_windows].mean()))
            bootstrap[replicate] = float(np.mean(seed_means))
        paired[comparator] = {
            "contrast": "SSM innovation minus comparator; positive means SSM has higher/worse output KL",
            "mean_delta_nats": float(delta.mean()),
            "seed_mean_deltas_nats": delta.mean(axis=1).tolist(),
            "paired_window_fraction_ssm_worse": float((delta > 0).mean()),
            "hierarchical_paired_bootstrap_95_ci_nats": [
                float(value) for value in np.quantile(bootstrap, [0.025, 0.975])
            ],
            "bootstrap_method": "resample seeds, then paired validation windows within each sampled seed",
        }

    dense = [summary["dense_reference"] for _, summary in runs]
    fixed = [summary["fixed512_meta4_reference"]["metrics"] for _, summary in runs]
    references = {
        "dense": {
            metric: float(np.mean([row[metric] for row in dense]))
            for metric in ("validation_ppl", "validation_top1_accuracy")
        },
        "fixed512_meta4": {
            metric: float(np.mean([row[metric] for row in fixed]))
            for metric in ("output_kl_nats", "validation_ppl", "validation_top1_accuracy")
        },
        "fixed512_meta4_budget_note": "checkpoint trained at nursery 512, evaluated at 508 to match 516 total active slots",
    }

    output = {
        "experiment": f"three-seed matched 4K output-KL route comparison ({args.steps} updates/arm)",
        "device": "mps",
        "seeds": list(args.seeds),
        "updates_per_arm_per_seed": reference["steps_per_arm"],
        "training_windows_per_seed": len(reference["train_window_starts"]),
        "training_window_passes_per_seed": args.steps / len(reference["train_window_starts"]),
        "input_token_exposures_per_arm_per_seed": args.steps * reference["sequence_length"],
        "held_out_windows": len(reference["validation_window_starts"]),
        "held_out_tokens_per_seed": reference["validation_tokens"],
        "sequence_length": reference["sequence_length"],
        "active_slots": sum(
            reference["cache"][key] for key in ("w_sink", "w_nursery", "k_max")
        ),
        "teacher_checkpoint": reference["teacher_checkpoint"],
        "teacher_checkpoint_sha256": reference["teacher_checkpoint_sha256"],
        "manifest_sha256": reference["manifest_sha256"],
        "arms": metrics_by_arm,
        "paired_output_kl_contrasts": paired,
        "references": references,
        "limits": [
            f"Each arm repeats the same {len(reference['train_window_starts'])} training windows for {args.steps / len(reference['train_window_starts']):.1f} passes; input-token exposures are not unique corpus tokens.",
            "The dense checkpoint is weak on retrieval; this is language-model output preservation, not a RULER test.",
            "The hierarchical bootstrap is descriptive with only three training seeds.",
            "The fixed-window/meta comparison has a training/evaluation nursery-size mismatch despite equal evaluation slot count.",
        ],
    }
    output_name = args.output_name or f"output_kl_router_multiseed_{args.steps}step_aggregate.json"
    out_path = args.metrics_root / output_name
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(out_path)
    for arm in ARMS:
        print(arm, json.dumps(metrics_by_arm[arm]["final_mean_across_seeds"]))
    print("paired contrasts", json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
