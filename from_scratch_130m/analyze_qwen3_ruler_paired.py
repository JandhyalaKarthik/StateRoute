"""Compute paired per-prompt RULER scores and stratified bootstrap intervals.

The bootstrap resamples examples within each fixed RULER task, preserving the
paired prompt identity across arms. The task set itself is held fixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def _parse_arms(values: list[str]) -> dict[str, Path]:
    arms = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"arm must be LABEL=PATH, got {value!r}")
        label, raw_path = value.split("=", 1)
        if not label or label in arms:
            raise ValueError(f"invalid or duplicate arm label: {label!r}")
        arms[label] = Path(raw_path)
    if len(arms) < 2:
        raise ValueError("provide at least two --arm LABEL=PATH values")
    return arms


def _clean_prediction(prediction: str) -> str:
    return re.sub(r"[\x00-\x1f]", "\n", prediction.strip()).strip()


def _per_example_score(task: str, prediction: str, references: list[str]) -> float:
    """Return an unrounded per-example score matching pinned RULER metrics."""
    pred = _clean_prediction(prediction)
    refs = references or [""]
    if task in {"qa_1", "qa_2"}:
        return 100.0 * float(any(ref.lower() in pred.lower() for ref in refs))
    return 100.0 * sum(ref.lower() in pred.lower() for ref in refs) / len(refs)


def _load_predictions(path: Path, task: str) -> list[dict[str, object]]:
    task_path = path / f"{task}.jsonl"
    if not task_path.is_file():
        raise FileNotFoundError(task_path)
    records = [
        json.loads(line)
        for line in task_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"no predictions in {task_path}")
    return records


def _task_names(prediction_dirs: dict[str, Path]) -> list[str]:
    summary = prediction_dirs[next(iter(prediction_dirs))] / "summary.csv"
    if not summary.is_file():
        raise FileNotFoundError(summary)
    with summary.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if len(rows) < 2 or not rows[1] or rows[1][0] != "Tasks":
        raise ValueError(f"unexpected RULER summary format: {summary}")
    return rows[1][1:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="RULER prediction directory; repeat for each arm",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")

    arms = _parse_arms(args.arm)
    tasks = _task_names(arms)
    per_arm: dict[str, dict[str, np.ndarray]] = {label: {} for label in arms}
    prompt_ids: dict[str, list[object]] = {}
    for task in tasks:
        reference_ids = None
        reference_outputs = None
        reference_inputs = None
        for label, directory in arms.items():
            rows = _load_predictions(directory, task)
            ids = [row.get("others", {}).get("id", row["index"]) for row in rows]
            inputs = [row["input"] for row in rows]
            outputs = [row.get("outputs", [row.get("output", "")]) for row in rows]
            if reference_ids is None:
                reference_ids = ids
                reference_inputs = inputs
                reference_outputs = outputs
                prompt_ids[task] = ids
            elif ids != reference_ids or inputs != reference_inputs or outputs != reference_outputs:
                raise ValueError(f"prompt IDs/inputs/references differ for task={task}, arm={label}")
            per_arm[label][task] = np.asarray(
                [
                    _per_example_score(task, row["pred"], row.get("outputs", [row.get("output", "")]))
                    for row in rows
                ],
                dtype=np.float64,
            )

    task_scores = {
        label: {
            task: float(scores.mean())
            for task, scores in per_arm[label].items()
        }
        for label in arms
    }
    macro_scores = {
        label: float(np.mean(list(scores.values())))
        for label, scores in task_scores.items()
    }

    rng = np.random.default_rng(args.seed)
    contrasts = {}
    labels = list(arms)
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            deltas = {
                task: per_arm[left][task] - per_arm[right][task]
                for task in tasks
            }
            point = float(np.mean([values.mean() for values in deltas.values()]))
            bootstrap = np.zeros(args.bootstrap_replicates, dtype=np.float64)
            for task, values in deltas.items():
                indices = rng.integers(
                    0, len(values), size=(args.bootstrap_replicates, len(values))
                )
                bootstrap += values[indices].mean(axis=1) / len(tasks)
            contrasts[f"{left}_minus_{right}"] = {
                "mean_macro_delta_percentage_points": point,
                "percentile_95_ci_percentage_points": [
                    float(value)
                    for value in np.quantile(bootstrap, [0.025, 0.975])
                ],
                "per_task_delta_percentage_points": {
                    task: float(values.mean()) for task, values in deltas.items()
                },
            }

    result = {
        "metric_source": "pinned NVIDIA/RULER synthetic constants; per-example equivalent of string_match_all/string_match_part",
        "tasks": tasks,
        "examples_per_task": {
            task: len(prompt_ids[task]) for task in tasks
        },
        "matching_prompt_ids_and_references": True,
        "unweighted_macro_score_percentage": macro_scores,
        "per_task_score_percentage": task_scores,
        "paired_stratified_prompt_bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "resampling": "sample prompts with replacement within each fixed task; average task means equally",
            "contrasts": contrasts,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    for label, score in macro_scores.items():
        print(f"{label}: {score:.4f}")
    for contrast, record in contrasts.items():
        lo, hi = record["percentile_95_ci_percentage_points"]
        print(
            f"{contrast}: {record['mean_macro_delta_percentage_points']:+.4f} pp "
            f"[95% {lo:+.4f}, {hi:+.4f}]"
        )


if __name__ == "__main__":
    main()
