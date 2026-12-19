"""Adapt a dense FineWeb checkpoint to bounded Zone 3 or a fixed meta window.

The Soft-KL variants use exact dense-teacher attention-importance targets on
the same 4K real-text stream. The fixed-window meta variant is a CE-only
matched adaptation control. All variants start from the same dense checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from from_scratch_130m.src.router_distillation import (
    dense_attention_importance_from_qk,
    soft_kl_router_loss,
)
from from_scratch_130m.src.stateroute_block import _apply_rope
from from_scratch_130m.train_real_text import load_split, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-checkpoint", type=Path, required=True)
    parser.add_argument("--dense-metadata", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("softkl_zone3", "fixed512_meta4"), required=True)
    parser.add_argument("--span", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--decay-fraction", type=float, default=0.1)
    parser.add_argument("--router-loss-weight", type=float, default=0.1)
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument("--teacher-query-chunk-size", type=int, default=128)
    parser.add_argument("--target-density", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--log-interval", type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 2:
        parser.error("steps, batch size, and sequence length must be positive")
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("warmup-steps must be in [0, steps)")
    if not 0 < args.decay_fraction <= 1:
        parser.error("decay-fraction must be in (0, 1]")
    if args.learning_rate <= 0 or not 0 < args.min_lr_ratio <= 1:
        parser.error("learning rate must be positive and min-lr-ratio in (0, 1]")
    if args.target_density <= 0 or args.target_density >= 1:
        parser.error("target-density must be strictly between 0 and 1")
    if args.save_interval < 1 or args.log_interval < 1:
        parser.error("save and log intervals must be positive")
    if args.variant == "fixed512_meta4" and args.span != 0:
        parser.error("fixed512_meta4 does not use Zone-3 successor spans")
    return args


def _lr_for_step(args: argparse.Namespace, step: int) -> float:
    if args.warmup_steps and step <= args.warmup_steps:
        return args.learning_rate * step / args.warmup_steps
    decay_start = args.steps - max(1, math.ceil(args.steps * args.decay_fraction))
    if step <= decay_start:
        return args.learning_rate
    progress = min(1.0, max(0.0, (step - decay_start) / (args.steps - decay_start)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.learning_rate * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine)


def _random_training_window(
    tokens: np.ndarray, *, batch_size: int, sequence_length: int
) -> np.ndarray:
    """Sample reproducible starts across the full training shard."""
    max_start = len(tokens) - sequence_length
    if max_start < 0:
        raise ValueError("training shard is shorter than the requested sequence")
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    return np.stack(
        [tokens[int(start) : int(start) + sequence_length] for start in starts]
    ).astype(np.int32)


def _extract_teacher_targets(
    teacher,
    inputs,
    *,
    w_sink: int,
    w_nursery: int,
    query_chunk_size: int,
):
    hidden_by_layer = [None] * len(teacher.layers)
    hooks = []
    for index, layer in enumerate(teacher.layers):
        def capture(_module, layer_inputs, *, _index=index, _layer=layer):
            hidden_by_layer[_index] = _layer.norm(layer_inputs[0]).detach()
        hooks.append(layer.register_forward_pre_hook(capture))

    with __import__("torch").no_grad():
        teacher(input_ids=inputs, logits_to_keep=1)
    for hook in hooks:
        hook.remove()

    targets = []
    for layer, normalized in zip(teacher.layers, hidden_by_layer):
        if normalized is None:
            raise RuntimeError("dense teacher did not expose every layer input")
        batch, length, _ = normalized.shape
        query = layer.q_proj(normalized).view(
            batch, length, teacher.config.num_heads, teacher.config.d_head
        ).transpose(1, 2)
        key = layer.k_proj(normalized).view(
            batch, length, teacher.config.num_kv_heads, teacher.config.d_head
        ).transpose(1, 2)
        if layer.use_rope:
            query = _apply_rope(query)
            key = _apply_rope(key)
        target = dense_attention_importance_from_qk(
            query,
            key,
            w_sink=w_sink,
            w_nursery=w_nursery,
            query_chunk_size=query_chunk_size,
        )
        targets.append(target)
        del normalized, query, key
    del hidden_by_layer
    return targets


def _atomic_save(torch, payload: dict, path: Path) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def _calibrate_thresholds(torch, student, tokens, *, device, sequence_length, target_density):
    eligible = None
    score_chunks = [[] for _ in student.layers]
    max_start = len(tokens) - sequence_length
    starts = np.linspace(0, max_start, num=min(32, max_start + 1), dtype=np.int64)
    student.eval()
    with torch.no_grad():
        for start in starts:
            window = tokens[int(start): int(start) + sequence_length]
            inputs = torch.from_numpy(window.astype(np.int32, copy=True)).to(
                device=device, dtype=torch.long
            ).unsqueeze(0)
            _logits, aux = student(input_ids=inputs, return_aux_info=True, target_density=1.0)
            length = inputs.shape[1]
            if eligible is None:
                positions = torch.arange(length, device=device)
                eligible = (positions >= student.config.w_sink) & (
                    positions + student.config.w_nursery < length
                )
            for layer_index, layer_aux in enumerate(aux):
                score_chunks[layer_index].append(
                    layer_aux["router_scores"][:, eligible].detach().float().reshape(-1).cpu().numpy()
                )
            del inputs, _logits, aux

    thresholds = []
    for index, layer in enumerate(student.layers):
        pooled = np.concatenate(score_chunks[index])
        threshold = float(np.quantile(pooled, 1.0 - target_density))
        with torch.no_grad():
            layer.tau.fill_(threshold)
        thresholds.append(threshold)
    return thresholds


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as F
    from torch.optim import AdamW

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; run this process outside the Codex sandbox")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_tokens, train_manifest = load_split(args.manifest, "train")
    if train_manifest["tokenizer"] != manifest_data["tokenizer"]:
        raise RuntimeError("training tokenizer metadata changed while loading shards")
    if len(train_tokens) < args.sequence_length + 1:
        raise ValueError("train split is shorter than the requested sequence length")

    metadata_path = args.dense_metadata or args.dense_checkpoint.parent / "run_metadata.json"
    dense_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dense_payload = torch.load(args.dense_checkpoint, map_location="cpu", weights_only=False)
    dense_state = dense_payload["model"] if isinstance(dense_payload, dict) and "model" in dense_payload else dense_payload

    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig

    base_config_data = dict(dense_metadata["model_config"])
    base_config_data["pyramid_scales"] = tuple(base_config_data["pyramid_scales"])
    teacher_config = StateRoute130MConfig(**base_config_data)
    student_config_data = dict(base_config_data)
    if args.variant == "softkl_zone3":
        student_config_data.update(
            w_nursery=256,
            k_max=256,
            zone3_admission_span=args.span,
            target_density=args.target_density,
        )
        student_options = dict(dense_metadata["model_options"])
    else:
        student_config_data.update(
            w_nursery=512,
            k_max=0,
            zone3_admission_span=0,
            target_density=1.0,
        )
        student_options = dict(dense_metadata["model_options"])
        student_options.update(num_meta_tokens=4, use_meta_tokens=True)
    student_config = StateRoute130MConfig(**student_config_data)

    teacher = StateRoute130MCausalLM(
        teacher_config, **dense_metadata["model_options"]
    ).to(device)
    teacher.load_state_dict(dense_state)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    student = StateRoute130MCausalLM(student_config, **student_options).to(device)
    incompatible = student.load_state_dict(
        dense_state, strict=args.variant != "fixed512_meta4"
    )
    if args.variant == "fixed512_meta4":
        allowed_missing = {
            f"layers.{index}.meta_key" for index in range(student_config.num_hidden_layers)
        } | {
            f"layers.{index}.meta_value" for index in range(student_config.num_hidden_layers)
        }
        other_missing = set(incompatible.missing_keys) - allowed_missing
        if other_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"unexpected checkpoint mismatch: missing={sorted(other_missing)}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
    student.train()

    optimizer = AdamW(
        student.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
    )
    metrics_path = args.run_dir / "metrics.jsonl"
    run_metadata = {
        "variant": args.variant,
        "span": args.span if args.variant == "softkl_zone3" else None,
        "teacher_checkpoint": str(args.dense_checkpoint.resolve()),
        "teacher_checkpoint_sha256": sha256_file(args.dense_checkpoint),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "dataset_revision": manifest_data["source"]["revision"],
        "tokenizer_revision": manifest_data["tokenizer"]["revision"],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "training_window_sampling": "seeded uniform random starts across the training shard",
        "peak_learning_rate": args.learning_rate,
        "min_lr_ratio": args.min_lr_ratio,
        "warmup_steps": args.warmup_steps,
        "decay_fraction": args.decay_fraction,
        "router_loss_weight": args.router_loss_weight if args.variant == "softkl_zone3" else 0.0,
        "teacher_temperature": args.teacher_temperature if args.variant == "softkl_zone3" else None,
        "teacher_query_selection": (
            "all eligible causal query positions; exact max target"
            if args.variant == "softkl_zone3"
            else None
        ),
        "teacher_query_chunk_size": args.teacher_query_chunk_size,
        "target_density": args.target_density if args.variant == "softkl_zone3" else 1.0,
        "seed": args.seed,
        "device": str(device),
        "model_parameters": student.num_parameters(),
        "model_config": dataclasses.asdict(student_config),
        "model_options": student_options,
        "tau_calibration": "per-layer validation-score quantile to requested activation rate",
    }
    (args.run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
    )

    hooks = []
    if args.variant == "softkl_zone3":
        started = time.perf_counter()
        for step in range(1, args.steps + 1):
            learning_rate = _lr_for_step(args, step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            window = _random_training_window(
                train_tokens, batch_size=args.batch_size, sequence_length=args.sequence_length
            )
            inputs = torch.from_numpy(window).to(device=device, dtype=torch.long)
            teacher_targets = _extract_teacher_targets(
                teacher,
                inputs,
                w_sink=student_config.w_sink,
                w_nursery=student_config.w_nursery,
                query_chunk_size=args.teacher_query_chunk_size,
            )
            optimizer.zero_grad(set_to_none=True)
            logits, student_aux = student(
                input_ids=inputs,
                return_aux_info=True,
                target_density=student_config.target_density,
            )
            language_model_loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, student_config.vocab_size),
                inputs[:, 1:].reshape(-1),
            )
            router_loss = soft_kl_router_loss(
                student_aux,
                teacher_targets,
                w_sink=student_config.w_sink,
                w_nursery=student_config.w_nursery,
                student_temperature=student_config.temp,
                teacher_temperature=args.teacher_temperature,
            )
            loss = language_model_loss + args.router_loss_weight * router_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()

            if step == 1 or step % args.log_interval == 0 or step == args.steps:
                torch.mps.synchronize() if device.type == "mps" else None
                row = {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "learning_rate": learning_rate,
                    "loss": float(loss.detach().item()),
                    "train_ce": float(language_model_loss.detach().item()),
                    "router_soft_kl": float(router_loss.detach().item()),
                    "grad_norm": float(grad_norm.detach().item()),
                    "elapsed_seconds": time.perf_counter() - started,
                }
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(
                    f"variant=softkl_span{args.span} step={step}/{args.steps} "
                    f"ce={row['train_ce']:.4f} kl={row['router_soft_kl']:.4f} "
                    f"grad={row['grad_norm']:.3f} elapsed={row['elapsed_seconds']:.1f}s",
                    flush=True,
                )
            if step % args.save_interval == 0 or step == args.steps:
                checkpoint = {
                    "model": student.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "metadata": run_metadata,
                }
                _atomic_save(torch, checkpoint, args.run_dir / "latest.pt")
            del inputs, logits, student_aux, teacher_targets, loss
            if step % 20 == 0 and device.type == "mps":
                torch.mps.empty_cache()

        thresholds = _calibrate_thresholds(
            torch,
            student,
            load_split(args.manifest, "validation")[0],
            device=device,
            sequence_length=args.sequence_length,
            target_density=args.target_density,
        )
        run_metadata["calibrated_tau_by_layer"] = thresholds
        (args.run_dir / "run_metadata.json").write_text(
            json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
        )
        checkpoint = {
            "model": student.state_dict(),
            "step": args.steps,
            "metadata": run_metadata,
        }
        _atomic_save(torch, checkpoint, args.run_dir / "final_model.pt")
        print(f"calibrated_tau={thresholds}", flush=True)
    else:
        started = time.perf_counter()
        for step in range(1, args.steps + 1):
            learning_rate = _lr_for_step(args, step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            window = _random_training_window(
                train_tokens, batch_size=args.batch_size, sequence_length=args.sequence_length
            )
            inputs = torch.from_numpy(window).to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            logits = student(input_ids=inputs)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, student_config.vocab_size),
                inputs[:, 1:].reshape(-1),
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % args.log_interval == 0 or step == args.steps:
                torch.mps.synchronize() if device.type == "mps" else None
                row = {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "learning_rate": learning_rate,
                    "loss": float(loss.detach().item()),
                    "train_ce": float(loss.detach().item()),
                    "grad_norm": float(grad_norm.detach().item()),
                    "elapsed_seconds": time.perf_counter() - started,
                }
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(
                    f"variant=fixed512_meta4 step={step}/{args.steps} "
                    f"ce={row['train_ce']:.4f} grad={row['grad_norm']:.3f} "
                    f"elapsed={row['elapsed_seconds']:.1f}s",
                    flush=True,
                )
            if step % args.save_interval == 0 or step == args.steps:
                checkpoint = {
                    "model": student.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "metadata": run_metadata,
                }
                _atomic_save(torch, checkpoint, args.run_dir / "latest.pt")
            del inputs, logits, loss
            if step % 20 == 0 and device.type == "mps":
                torch.mps.empty_cache()

        _atomic_save(
            torch,
            {"model": student.state_dict(), "step": args.steps, "metadata": run_metadata},
            args.run_dir / "final_model.pt",
        )

    print(f"saved={args.run_dir / 'final_model.pt'}", flush=True)


if __name__ == "__main__":
    main()
