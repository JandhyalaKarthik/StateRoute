#!/usr/bin/env python3
"""Evaluate a saved dense real-text checkpoint on the fixed held-out split."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from train_real_text import DEFAULT_MANIFEST, evaluate, load_split, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--split",
        choices=("validation", "validation_long_documents"),
        default="validation",
        help="fixed held-out token split to evaluate",
    )
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument(
        "--contiguous",
        action="store_true",
        help="score every adjacent-token target once in sequential windows with one-token overlap",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("batches must be positive")
    return args


def evaluate_contiguous(
    torch,
    model,
    tokens,
    *,
    device,
    sequence_length: int,
) -> dict:
    """Score every transition once, resetting model context every sequence_length - 1 tokens."""
    import math
    import torch.nn.functional as F

    model.eval()
    total_nll = total_correct = total_count = 0
    early_nll = early_correct = early_count = 0
    late_nll = late_correct = late_count = 0
    stride = sequence_length - 1
    starts = range(0, len(tokens) - 1, stride)
    boundary = min(256, sequence_length)

    with torch.no_grad():
        for start in starts:
            window = tokens[start : min(start + sequence_length, len(tokens))]
            batch = torch.from_numpy(window.astype("int32", copy=True)).to(
                device=device, dtype=torch.long
            ).unsqueeze(0)
            logits = model(input_ids=batch, target_density=1.0)
            shift_logits = logits[:, :-1, :].float()
            shift_labels = batch[:, 1:]
            losses = F.cross_entropy(
                shift_logits.reshape(-1, model.config.vocab_size),
                shift_labels.reshape(-1),
                reduction="none",
            )
            correct = shift_logits.argmax(dim=-1).reshape(-1) == shift_labels.reshape(-1)
            positions = torch.arange(1, batch.shape[1], device=device)
            early_mask = positions < boundary
            late_mask = positions >= boundary

            total_nll += float(losses.sum().item())
            total_count += losses.numel()
            total_correct += int(correct.sum().item())
            if early_mask.any():
                early_nll += float(losses[early_mask].sum().item())
                early_count += int(early_mask.sum().item())
                early_correct += int(correct[early_mask].sum().item())
            if late_mask.any():
                late_nll += float(losses[late_mask].sum().item())
                late_count += int(late_mask.sum().item())
                late_correct += int(correct[late_mask].sum().item())
            del logits, shift_logits, shift_labels, losses, correct, batch

    mean_nll = total_nll / max(1, total_count)
    early_ce = early_nll / max(1, early_count)
    late_ce = late_nll / max(1, late_count)
    return {
        "validation_ce": mean_nll,
        "validation_perplexity": math.exp(mean_nll),
        "validation_top1_accuracy": total_correct / max(1, total_count),
        "early_ce_targets_lt_256": early_ce,
        "early_perplexity_targets_lt_256": math.exp(early_ce),
        "early_top1_accuracy_targets_lt_256": early_correct / max(1, early_count),
        "post_nursery_ce_targets_ge_256": late_ce,
        "post_nursery_perplexity_targets_ge_256": math.exp(late_ce),
        "post_nursery_top1_accuracy_targets_ge_256": late_correct / max(1, late_count),
        "validation_targets": float(total_count),
        "validation_windows": float((len(tokens) - 1 + stride - 1) // stride),
        "validation_window_start_min": 0.0,
        "validation_window_start_max": float(max(starts, default=0)),
    }


def main() -> None:
    args = parse_args()
    import torch

    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig
    from train_real_text import choose_device

    device = choose_device(torch, args.device)
    if args.checkpoint.name == "latest.pt":
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = payload["model"]
        metadata = payload["metadata"]
    else:
        metadata_path = args.checkpoint.parent / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = payload["model"] if "model" in payload else payload

    config_data = dict(metadata["model_config"])
    config_data["pyramid_scales"] = tuple(config_data["pyramid_scales"])
    config = StateRoute130MConfig(**config_data)
    model = StateRoute130MCausalLM(
        config,
        **metadata["model_options"],
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    tokens, manifest = load_split(args.manifest, args.split)
    if args.contiguous:
        metrics = evaluate_contiguous(
            torch,
            model,
            tokens,
            device=device,
            sequence_length=int(metadata["sequence_length"]),
        )
        sampling = "contiguous windows with one-token overlap; every target transition scored once"
    else:
        metrics = evaluate(
            torch,
            model,
            tokens,
            device=device,
            sequence_length=int(metadata["sequence_length"]),
            batch_count=args.batches,
        )
        sampling = "evenly spaced windows spanning the full held-out token shard"
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "global_step": payload.get("step"),
        "device": str(device),
        "split": args.split,
        "evaluation_mode": "contiguous" if args.contiguous else "evenly_spaced_windows",
        "validation_batches": int(metrics["validation_windows"]),
        "validation_sampling": sampling,
        "dataset_revision": manifest["source"]["revision"],
        "tokenizer_revision": manifest["tokenizer"]["revision"],
        **metrics,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    print(rendered, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"saved={args.output}")


if __name__ == "__main__":
    main()
