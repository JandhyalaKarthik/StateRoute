"""Run dense or bounded-cache Qwen MLX-LM inference on pinned RULER JSONL data.

The dense arm is the pretrained reference; routed arms keep Qwen's weights and
change only its write-time KV retention policy. Predictions use the JSONL
format expected by the pinned NVIDIA RULER scorer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _task_names_and_generation_lengths(ruler_root: Path) -> tuple[list[str], dict[str, int]]:
    import yaml

    configs = yaml.safe_load((ruler_root / "scripts" / "synthetic.yaml").read_text())
    sys.path.insert(0, str(ruler_root / "scripts" / "data"))
    from synthetic.constants import TASKS as TASK_TYPES  # noqa: PLC0415

    names = list(configs)
    lengths = {
        name: int(TASK_TYPES[config["task"]]["tokens_to_generate"])
        for name, config in configs.items()
    }
    return names, lengths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local MLX-LM model directory")
    parser.add_argument("--ruler-root", type=Path, required=True, help="Pinned NVIDIA/RULER checkout")
    parser.add_argument("--data-dir", type=Path, required=True, help="Qwen-tokenized RULER data directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for prediction JSONL files")
    parser.add_argument(
        "--arm",
        choices=("dense", "local512", "random_zone3", "learned_zone3"),
        default="dense",
    )
    parser.add_argument("--router-checkpoint", type=Path, default=None)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=256)
    parser.add_argument("--k-max", type=int, default=256)
    parser.add_argument(
        "--span-ahead",
        type=int,
        default=0,
        help="Causally propagate a candidate score to this many following tokens.",
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit-per-task", type=int, default=None)
    parser.add_argument(
        "--routing-diagnostics",
        action="store_true",
        help=(
            "For Zone-3 arms, record whether each example's RULER "
            "token_position_answer survives in each layer's final cache."
        ),
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=256,
        help="Use <= nursery width for exact online-equivalent routed prefill.",
    )
    parser.add_argument("--max-seq-length", type=int, default=4096)
    args = parser.parse_args()
    if args.limit_per_task is not None and args.limit_per_task < 1:
        parser.error("--limit-per-task must be positive")
    if args.prefill_step_size < 1:
        parser.error("--prefill-step-size must be positive")
    if args.max_seq_length < 1:
        parser.error("--max-seq-length must be positive")
    if args.arm == "learned_zone3" and args.router_checkpoint is None:
        parser.error("learned_zone3 requires --router-checkpoint")
    if args.routing_diagnostics and args.arm not in {"learned_zone3", "random_zone3"}:
        parser.error("--routing-diagnostics requires a Zone-3 arm")
    if args.w_sink < 0 or args.w_nursery < 1 or args.k_max < 0:
        parser.error("require w-sink >= 0, w-nursery >= 1, and k-max >= 0")
    if not 0 <= args.span_ahead <= args.w_nursery:
        parser.error("require 0 <= span-ahead <= w-nursery")
    if args.span_ahead and args.arm not in {"learned_zone3", "random_zone3"}:
        parser.error("--span-ahead applies only to Zone-3 arms")

    try:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ModuleNotFoundError as exc:
        if exc.name == "mlx_lm":
            raise SystemExit(
                "mlx_lm is not installed in this Python environment. On this Mac, "
                "use /opt/homebrew/opt/mlx-lm/libexec/bin/python to run this script."
            ) from exc
        raise

    if mx.default_device() != mx.gpu:
        raise RuntimeError(
            f"MLX default device is {mx.default_device()}, not Metal GPU; "
            "run from a macOS Terminal session with Metal available."
        )
    if args.arm in {"random_zone3", "learned_zone3"} and args.prefill_step_size > args.w_nursery:
        parser.error("routed prefill-step-size must not exceed w-nursery")

    model, tokenizer, model_config = load(str(args.model), return_config=True)
    model.eval()
    if args.arm != "dense":
        # Import this sibling module directly: the package's src/__init__.py
        # imports the PyTorch model, which is intentionally absent from the
        # isolated Homebrew MLX-LM environment.
        from qwen3_routing_mlx import (
            ScorerBank,
            install_qwen3_routing,
        )

        scorer_bank = None
        if args.arm == "learned_zone3":
            scorer_bank = ScorerBank(
                model.args.num_hidden_layers,
                model.args.hidden_size,
            )
            scorer_bank.load_weights(str(args.router_checkpoint))
            scorer_bank.eval()
        install_qwen3_routing(
            model,
            arm=args.arm,
            w_sink=args.w_sink,
            w_nursery=args.w_nursery,
            k_max=args.k_max,
            span_ahead=args.span_ahead,
            scorers=scorer_bank,
        )
    sampler = make_sampler(temp=0.0)
    task_names, generation_lengths = _task_names_and_generation_lengths(args.ruler_root)
    if args.tasks is not None:
        unknown = sorted(set(args.tasks) - set(task_names))
        if unknown:
            raise ValueError(f"unknown RULER tasks: {unknown}")
        task_names = args.tasks

    max_positions = int(
        model_config.get("max_position_embeddings", model_config.get("max_seq_len", 4096))
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = {
        "model": str(args.model),
        "model_type": model_config.get("model_type"),
        "device": str(mx.default_device()),
        "arm": args.arm,
        "cache_budget": (
            args.w_sink + 512
            if args.arm == "local512"
            else args.w_sink + args.w_nursery + args.k_max
            if args.arm != "dense"
            else None
        ),
        "w_sink": args.w_sink if args.arm != "dense" else None,
        "w_nursery": args.w_nursery if args.arm in {"random_zone3", "learned_zone3"} else None,
        "k_max": args.k_max if args.arm in {"random_zone3", "learned_zone3"} else None,
        "span_ahead": args.span_ahead if args.arm in {"random_zone3", "learned_zone3"} else None,
        "router_checkpoint": str(args.router_checkpoint) if args.router_checkpoint else None,
        "decoding": "MLX-LM cached greedy; base prompt; official task generation limits",
        "max_seq_length": args.max_seq_length,
        "data_dir": str(args.data_dir),
        "limit_per_task": args.limit_per_task,
        "tasks": {},
    }

    for task in task_names:
        source = args.data_dir / task / "validation.jsonl"
        records = _read_jsonl(source)
        if args.limit_per_task is not None:
            records = records[: args.limit_per_task]
        max_new_tokens = generation_lengths[task]
        output_path = args.output_dir / f"{task}.jsonl"
        temp_path = output_path.with_suffix(".jsonl.tmp")
        active_observations = []
        target_position_observations = []
        with temp_path.open("w", encoding="utf-8") as output:
            for i, record in enumerate(records, start=1):
                prompt = record["input"] + record.get("answer_prefix", "")
                prompt_tokens = tokenizer.encode(prompt)
                total_length = len(prompt_tokens) + max_new_tokens
                if total_length > min(max_positions, args.max_seq_length):
                    raise ValueError(
                        f"{task} row {record['index']} exceeds configured/model context: "
                        f"{len(prompt_tokens)}+{max_new_tokens}="
                        f"{total_length}>{min(max_positions, args.max_seq_length)}"
                    )
                prediction = generate(
                    model,
                    tokenizer,
                    prompt,
                    max_tokens=max_new_tokens,
                    sampler=sampler,
                    prefill_step_size=args.prefill_step_size,
                    verbose=False,
                )
                if args.arm in {"random_zone3", "learned_zone3"}:
                    caches = getattr(model, "_stateroute_last_caches", [])
                    active_observations.append(
                        max((cache.max_active_tokens for cache in caches), default=0)
                    )
                row = dict(record)
                row.setdefault("others", {"id": record["index"]})
                row["pred"] = prediction
                if args.routing_diagnostics and "token_position_answer" in record:
                    target_position = int(record["token_position_answer"])
                    caches = getattr(model, "_stateroute_last_caches", [])
                    retained_by_layer = []
                    active_by_layer = []
                    for cache in caches:
                        cache_positions = (
                            [] if cache.positions is None else cache.positions.tolist()
                        )
                        active_by_layer.append(len(cache_positions))
                        retained_by_layer.append(target_position in cache_positions)
                    row["route_diagnostics"] = {
                        "target_position": target_position,
                        "retained_by_layer": retained_by_layer,
                        "active_tokens_by_layer": active_by_layer,
                        "active_positions_by_layer": [
                            [] if cache.positions is None else cache.positions.tolist()
                            for cache in caches
                        ],
                    }
                    target_position_observations.append(retained_by_layer)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i % 25 == 0:
                    output.flush()
                    print(f"task={task} {i}/{len(records)}", flush=True)
        temp_path.replace(output_path)
        report["tasks"][task] = {
            "count": len(records),
            "max_new_tokens": max_new_tokens,
            "prediction_file": str(output_path),
        }
        if active_observations:
            report["tasks"][task]["max_active_tokens_observed"] = max(active_observations)
        if target_position_observations:
            n_layers = len(target_position_observations[0])
            report["tasks"][task]["target_position_retention"] = {
                "examples": len(target_position_observations),
                "fraction_of_layers_retaining_target_position": sum(
                    sum(retained) / max(1, n_layers)
                    for retained in target_position_observations
                )
                / len(target_position_observations),
                "fraction_of_examples_retained_in_every_layer": sum(
                    all(retained) for retained in target_position_observations
                )
                / len(target_position_observations),
                "per_layer_retention_fraction": [
                    sum(row[layer] for row in target_position_observations)
                    / len(target_position_observations)
                    for layer in range(n_layers)
                ],
            }
        print(f"completed task={task} count={len(records)}", flush=True)

    report["elapsed_seconds"] = time.perf_counter() - started
    report_path = args.output_dir / "inference_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved={report_path}")


if __name__ == "__main__":
    main()
