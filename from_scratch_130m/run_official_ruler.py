"""Run NVIDIA RULER JSONL inputs through a saved StateRoute PyTorch checkpoint.

The official RULER generator creates each task's input/answer-prefix records.
This adapter supplies deterministic greedy inference for the local model; the
official RULER evaluator scores the resulting prediction JSONL files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--ruler-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument(
        "--arm",
        choices=(
            "dense",
            "checkpoint",
            "learned_zone3",
            "fixed512_meta4",
            "local512",
            "random_zone3",
            "ema_zone3",
            "meta4_local512",
        ),
        default="dense",
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit-per-task", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42042)
    args = parser.parse_args()
    if args.limit_per_task is not None and args.limit_per_task < 1:
        parser.error("limit-per-task must be positive")
    return args


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _load_task_generation_lengths(ruler_root: Path) -> tuple[list[str], dict[str, int]]:
    import yaml

    task_configs = yaml.safe_load((ruler_root / "scripts" / "synthetic.yaml").read_text())
    sys.path.insert(0, str(ruler_root / "scripts" / "data"))
    from synthetic.constants import TASKS as TASK_TYPES  # noqa: PLC0415

    names = list(task_configs)
    lengths = {
        name: int(TASK_TYPES[config["task"]]["tokens_to_generate"])
        for name, config in task_configs.items()
    }
    return names, lengths


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoTokenizer

    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; run this process outside the Codex sandbox")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)

    metadata_path = args.metadata or args.checkpoint.parent / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload

    config_data = dict(metadata["model_config"])
    config_data["pyramid_scales"] = tuple(config_data["pyramid_scales"])
    config = StateRoute130MConfig(**config_data)
    model_options = dict(metadata["model_options"])
    if args.arm == "local512":
        config.w_nursery, config.k_max = 512, 0
        config.target_density = 1.0
    elif args.arm in {"random_zone3", "ema_zone3"}:
        config.w_nursery, config.k_max = 256, 256
        config.zone3_admission_span = 0
        config.target_density = 1.0
    elif args.arm in {"meta4_local512", "fixed512_meta4"}:
        config.w_nursery, config.k_max = 512, 0
        config.target_density = 1.0
        model_options.update(num_meta_tokens=4, use_meta_tokens=True)

    torch.manual_seed(args.seed)
    model = StateRoute130MCausalLM(config, **model_options).to(device)
    allow_untrained_meta = args.arm == "meta4_local512"
    incompatible = model.load_state_dict(state_dict, strict=not allow_untrained_meta)
    if allow_untrained_meta:
        unexpected = list(incompatible.unexpected_keys)
        allowed_missing = {
            f"layers.{index}.meta_key" for index in range(config.num_hidden_layers)
        } | {
            f"layers.{index}.meta_value" for index in range(config.num_hidden_layers)
        }
        other_missing = set(incompatible.missing_keys) - allowed_missing
        if unexpected or other_missing:
            raise RuntimeError(
                f"unexpected checkpoint mismatch: missing={sorted(other_missing)}, "
                f"unexpected={unexpected}"
            )
    model.eval()

    if args.arm == "random_zone3":
        # Random priorities use the same admission threshold and bounded cache
        # as the learned router, but replace its score with seeded IID values.
        for layer in model.layers:
            normalize = layer.stationarity.normalize_sequence

            def random_scores(m, initial_mu=None, initial_var=None, predictive=False,
                              *, _normalize=normalize):
                scores, next_mu, next_var = _normalize(
                    m,
                    initial_mu=initial_mu,
                    initial_var=initial_var,
                    predictive=predictive,
                )
                return torch.rand_like(scores), next_mu, next_var

            layer.stationarity.normalize_sequence = random_scores

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer_path), local_files_only=True
    )
    # The GPT-2 tokenizer metadata defaults to 1,024 even though this model
    # and the prepared RULER prompts are evaluated at 4,096 positions.
    tokenizer.model_max_length = config.max_position_embeddings
    task_names, tokens_to_generate = _load_task_generation_lengths(args.ruler_root)
    if args.tasks is not None:
        unknown = sorted(set(args.tasks) - set(task_names))
        if unknown:
            raise ValueError(f"unknown RULER tasks: {unknown}")
        task_names = args.tasks

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ruler_revision = subprocess.run(
        ["git", "-C", str(args.ruler_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    checkpoint_digest = hashlib.sha256()
    with args.checkpoint.open("rb") as checkpoint_stream:
        for chunk in iter(lambda: checkpoint_stream.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "dataset_revision": metadata.get("dataset_revision"),
        "tokenizer_revision": metadata.get("tokenizer_revision"),
        "ruler_source_revision": ruler_revision,
        "device": str(device),
        "arm": args.arm,
        "temperature": 0.0,
        "decoding": "greedy, cached, fixed official tokens_to_generate, base template",
        "limit_per_task": args.limit_per_task,
        "tasks": {},
    }

    for task_name in task_names:
        input_path = args.data_dir / task_name / "validation.jsonl"
        records = _read_jsonl(input_path)
        if args.limit_per_task is not None:
            records = records[: args.limit_per_task]
        max_new_tokens = tokens_to_generate[task_name]
        pred_path = args.output_dir / f"{task_name}.jsonl"
        temp_path = pred_path.with_suffix(".jsonl.tmp")
        count = 0
        with temp_path.open("w", encoding="utf-8") as output:
            for record in records:
                prompt = record["input"] + record.get("answer_prefix", "")
                encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
                input_ids = encoded["input_ids"].to(device)
                prompt_length = input_ids.shape[1]
                if prompt_length + max_new_tokens > config.max_position_embeddings:
                    raise ValueError(
                        f"{task_name} sample {record['index']} exceeds context: "
                        f"{prompt_length}+{max_new_tokens}>{config.max_position_embeddings}"
                    )
                with torch.no_grad():
                    generated = model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=0.0,
                        top_k=0,
                        use_cache=True,
                        use_exact_inference=True,
                    )
                prediction = tokenizer.decode(
                    generated[0, prompt_length:].detach().cpu().tolist(),
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                row = dict(record)
                # The pinned NVIDIA evaluator unconditionally reads
                # ``others.id`` even though the official generator currently
                # emits only ``index``. Preserve the source index in the
                # evaluator's expected metadata field.
                row.setdefault("others", {"id": record["index"]})
                row["pred"] = prediction
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
                if count % 25 == 0:
                    output.flush()
                    print(
                        f"arm={args.arm} task={task_name} {count}/{len(records)}",
                        flush=True,
                    )
        temp_path.replace(pred_path)
        report["tasks"][task_name] = {
            "count": count,
            "max_new_tokens": max_new_tokens,
            "prediction_file": str(pred_path),
        }
        print(f"completed arm={args.arm} task={task_name} count={count}", flush=True)

    report["elapsed_seconds"] = time.perf_counter() - started
    report_path = args.output_dir / "inference_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved={report_path}")


if __name__ == "__main__":
    main()
