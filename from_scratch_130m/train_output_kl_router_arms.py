"""Short matched output-KL pilot for SSM, random, and linear write-time routes.

Each learned arm starts from the same dense FineWeb checkpoint. Only per-layer
SSM ``b_proj`` weights are trainable in the SSM and random arms; the linear arm
also trains a per-layer hidden-state scorer. The random arm keeps its route
detached while still training ``b_proj`` through the SSM recurrence.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _model_from_checkpoint(torch, checkpoint: Path, metadata_path: Path, overrides=None):
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config_data = dict(metadata["model_config"])
    config_data["pyramid_scales"] = tuple(config_data["pyramid_scales"])
    if overrides:
        config_data.update(overrides)
    model = StateRoute130MCausalLM(
        StateRoute130MConfig(**config_data), **metadata["model_options"]
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    return model, metadata


def _sample_windows(tokens, *, count, sequence_length, seed, evenly_spaced=False):
    max_start = len(tokens) - sequence_length
    if max_start < 0:
        raise ValueError("token split is shorter than sequence_length")
    if evenly_spaced:
        starts = np.linspace(0, max_start, num=count, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, max_start + 1, size=count, dtype=np.int64)
    return [
        np.asarray(tokens[int(start) : int(start) + sequence_length], dtype=np.int32).copy()
        for start in starts
    ], [int(start) for start in starts]


def _covered_token_positions(starts: list[int], width: int) -> int:
    """Count unique token positions covered by fixed-width sampled windows."""
    intervals = sorted((int(start), int(start) + width) for start in starts)
    if not intervals:
        return 0
    covered = 0
    left, right = intervals[0]
    for next_left, next_right in intervals[1:]:
        if next_left <= right:
            right = max(right, next_right)
        else:
            covered += right - left
            left, right = next_left, next_right
    return covered + right - left


def _route_random_scores(torch, *, batch, length, layers, seed, device):
    scores = []
    for layer_index in range(layers):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + layer_index * 1_000_003)
        score = torch.rand((batch, length), generator=generator, dtype=torch.float32)
        scores.append(score.to(device=device))
    return scores


def _evaluate(
    torch,
    F,
    model,
    windows,
    teacher_logits_cpu,
    *,
    sequence_length,
    query_rows,
    device,
    arm="ssm_innovation",
    scorers=None,
    random_seed=0,
):
    model.eval()
    total_ce = 0.0
    total_correct = 0
    total_tokens = 0
    total_kl = 0.0
    occupancy = []
    per_window = []
    with torch.no_grad():
        for index, window in enumerate(windows):
            inputs = torch.from_numpy(window[:sequence_length].copy()).to(
                device=device, dtype=torch.long
            ).unsqueeze(0)
            labels = torch.from_numpy(
                window[sequence_length - query_rows + 1 : sequence_length + 1].copy()
            ).to(device=device, dtype=torch.long).unsqueeze(0)
            overrides = None
            router_scorers = None
            if arm == "fixed_random":
                overrides = _route_random_scores(
                    torch,
                    batch=1,
                    length=sequence_length,
                    layers=len(model.layers),
                    seed=random_seed + index * 100_019,
                    device=device,
                )
            elif arm == "linear_hidden":
                router_scorers = scorers
            logits, aux = model(
                input_ids=inputs,
                target_density=1.0,
                return_aux_info=True,
                logits_to_keep=query_rows,
                router_scorers=router_scorers,
                router_score_overrides=overrides,
            )
            target_logits = teacher_logits_cpu[index].to(device=device, dtype=torch.float32)
            logp_s = F.log_softmax(logits.float(), dim=-1)
            logp_t = F.log_softmax(target_logits, dim=-1)
            probs_t = logp_t.exp()
            window_kl = float((probs_t * (logp_t - logp_s)).sum(dim=-1).mean().item())
            window_ce = float(
                F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="mean",
                ).item()
            )
            window_correct = int((logits.argmax(dim=-1) == labels).sum().item())
            window_accuracy = window_correct / int(labels.numel())
            total_kl += window_kl * labels.numel()
            total_ce += window_ce * labels.numel()
            total_correct += window_correct
            total_tokens += int(labels.numel())
            per_window.append(
                {
                    "window_index": index,
                    "output_kl_nats": window_kl,
                    "validation_ce_nats": window_ce,
                    "validation_top1_accuracy": window_accuracy,
                    "validation_tokens": int(labels.numel()),
                }
            )
            occupancy.extend(
                float(layer_aux["final_active_mask"].float().sum(dim=-1).mean().item())
                for layer_aux in aux
            )
            del inputs, labels, logits, aux, target_logits, logp_s, logp_t, probs_t
    mean_ce = total_ce / total_tokens
    return {
        "output_kl_nats": total_kl / total_tokens,
        "validation_ce_nats": mean_ce,
        "validation_ppl": math.exp(min(mean_ce, 30.0)),
        "validation_top1_accuracy": total_correct / total_tokens,
        "mean_active_slots_per_layer": float(np.mean(occupancy)) if occupancy else 0.0,
        "validation_tokens": total_tokens,
        "per_window": per_window,
    }


def _adapter_payload(torch, model, scorers, path: Path, arm: str, step: int):
    payload = {
        "arm": arm,
        "step": step,
        "b_proj_by_layer": {
            str(index): layer.ssm.b_proj.weight.detach().cpu()
            for index, layer in enumerate(model.layers)
        },
    }
    if scorers is not None:
        payload["linear_router_by_layer"] = {
            str(index): {
                "weight": scorer.weight.detach().cpu(),
                "bias": scorer.bias.detach().cpu(),
            }
            for index, scorer in enumerate(scorers)
        }
    torch.save(payload, path)


def _to_cpu_tree(value):
    """Copy nested optimizer state to CPU before durable checkpointing."""
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu_tree(item) for item in value)
    return value


def _save_arm_state(
    torch,
    path: Path,
    *,
    model,
    scorers,
    optimizer,
    completed_steps: int,
    train_loss_history: list[float],
    step_rows: list[dict[str, object]],
    elapsed_seconds: float,
    initial_validation: dict[str, object],
) -> None:
    payload = {
        "completed_steps": completed_steps,
        "b_proj_by_layer": {
            str(index): layer.ssm.b_proj.weight.detach().cpu()
            for index, layer in enumerate(model.layers)
        },
        "linear_router_state": _to_cpu_tree(scorers.state_dict()) if scorers is not None else None,
        "optimizer_state": _to_cpu_tree(optimizer.state_dict()),
        "train_loss_history": train_loss_history,
        "logged_steps": step_rows,
        "elapsed_seconds": elapsed_seconds,
        "initial_validation": initial_validation,
    }
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def _load_arm_state(torch, path: Path, *, model, scorers, optimizer, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for index, layer in enumerate(model.layers):
        layer.ssm.b_proj.weight.data.copy_(
            payload["b_proj_by_layer"][str(index)].to(device=device)
        )
    if scorers is not None:
        if payload["linear_router_state"] is None:
            raise ValueError(f"resume state has no linear scorer weights: {path}")
        scorers.load_state_dict(payload["linear_router_state"])
    elif payload["linear_router_state"] is not None:
        raise ValueError(f"resume state unexpectedly contains a linear scorer: {path}")
    optimizer.load_state_dict(payload["optimizer_state"])
    return (
        int(payload["completed_steps"]),
        [float(value) for value in payload["train_loss_history"]],
        list(payload["logged_steps"]),
        float(payload.get("elapsed_seconds", 0.0)),
        payload.get("initial_validation"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dense-run-dir",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/dense_fineweb_100m_wsd_seed42"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/real_text_pilot/data_100m/"
            "fineweb_edu_sample10bt_gpt2_87f09149/manifest.json"
        ),
    )
    parser.add_argument(
        "--local-run-dir",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/ruler_4k/fixed512_meta4"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/output_kl_router_pilot"),
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--query-rows", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=50)
    parser.add_argument("--validation-windows", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--ste-temperature", type=float, default=0.5)
    parser.add_argument("--logit-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42032)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=50,
        help="Persist model and AdamW state every N updates so long runs can resume exactly.",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("ssm_innovation", "fixed_random", "linear_hidden"),
        default=("ssm_innovation", "fixed_random", "linear_hidden"),
        help="Arms to run, in order. Completed-arm metrics are checkpointed after each arm.",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Resume remaining requested arms from a compatible summary.partial.json in --run-dir.",
    )
    args = parser.parse_args()
    if min(args.steps, args.sequence_length, args.query_rows, args.train_windows, args.validation_windows) < 1:
        parser.error("steps, lengths, and window counts must be positive")
    if args.query_rows > args.sequence_length:
        parser.error("query-rows cannot exceed sequence-length")
    if args.learning_rate <= 0 or args.ste_temperature <= 0 or args.logit_temperature <= 0:
        parser.error("learning rate and temperatures must be positive")
    if args.log_interval < 1 or args.checkpoint_interval < 1:
        parser.error("log and checkpoint intervals must be positive")

    import torch
    import torch.nn.functional as F
    from torch import nn
    from from_scratch_130m.train_real_text import load_split, sha256_file

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; run with the Metal-enabled host Python")
    device = torch.device("mps")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    dense_checkpoint = args.dense_run_dir / "best_model.pt"
    dense_metadata = args.dense_run_dir / "run_metadata.json"
    teacher, teacher_meta = _model_from_checkpoint(
        torch, dense_checkpoint, dense_metadata
    )
    teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_tokens, _ = load_split(args.manifest, "train")
    val_tokens, _ = load_split(args.manifest, "validation")
    train_windows, train_starts = _sample_windows(
        train_tokens,
        count=args.train_windows,
        sequence_length=args.sequence_length,
        seed=args.seed + 1,
    )
    validation_windows, validation_starts = _sample_windows(
        val_tokens,
        count=args.validation_windows,
        sequence_length=args.sequence_length + 1,
        seed=args.seed + 2,
        evenly_spaced=True,
    )

    # Cache detached dense output distributions for the small fixed validation
    # set on CPU so all learned arms use exactly the same teacher targets.
    teacher_logits_cpu = []
    with torch.no_grad():
        for window in validation_windows:
            inputs = torch.from_numpy(window[: args.sequence_length].copy()).to(
                device=device, dtype=torch.long
            ).unsqueeze(0)
            logits = teacher(input_ids=inputs, logits_to_keep=args.query_rows)
            teacher_logits_cpu.append(logits.detach().float().cpu())
            del inputs, logits
        torch.mps.synchronize()

    validation_labels_dense = []
    validation_total_ce = 0.0
    validation_correct = 0
    validation_count = 0
    for window, logits_cpu in zip(validation_windows, teacher_logits_cpu):
        labels = torch.from_numpy(
            window[args.sequence_length - args.query_rows + 1 : args.sequence_length + 1].copy()
        ).long().unsqueeze(0)
        logits_cpu_f = logits_cpu.float()
        validation_total_ce += float(
            F.cross_entropy(
                logits_cpu_f.reshape(-1, logits_cpu_f.shape[-1]),
                labels.reshape(-1),
                reduction="sum",
            ).item()
        )
        validation_correct += int((logits_cpu_f.argmax(dim=-1) == labels).sum().item())
        validation_count += int(labels.numel())
        validation_labels_dense.append(labels)
    dense_ce = validation_total_ce / validation_count
    dense_reference = {
        "output_kl_nats": 0.0,
        "validation_ce_nats": dense_ce,
        "validation_ppl": math.exp(min(dense_ce, 30.0)),
        "validation_top1_accuracy": validation_correct / validation_count,
        "mean_active_slots_per_layer": float(args.sequence_length),
        "validation_tokens": validation_count,
    }

    arms = tuple(args.arms)
    summary = {
        "experiment": "matched multi-pass output-KL routing experiment",
        "device": str(device),
        "seed": args.seed,
        "steps_per_arm": args.steps,
        "sequence_length": args.sequence_length,
        "sampled_output_rows": args.query_rows,
        "sampled_query_positions": [args.sequence_length - args.query_rows, args.sequence_length - 1],
        "optimizer": {"name": "AdamW", "learning_rate": args.learning_rate, "weight_decay": 0.0},
        "checkpoint_interval": args.checkpoint_interval,
        "router_ste_temperature": args.ste_temperature,
        "logit_temperature": args.logit_temperature,
        "cache": {"w_sink": 4, "w_nursery": 256, "k_max": 256, "tau_policy": "fixed -1e9 to fill the exact top-k budget"},
        "teacher_checkpoint": str(dense_checkpoint.resolve()),
        "teacher_checkpoint_sha256": sha256_file(dense_checkpoint),
        "manifest_sha256": sha256_file(args.manifest),
        "train_window_starts": train_starts,
        "training_window_passes": args.steps / len(train_windows),
        "input_token_exposures_per_arm": args.steps * args.sequence_length,
        "unique_training_token_positions": _covered_token_positions(
            train_starts, args.sequence_length
        ),
        "validation_window_starts": validation_starts,
        "validation_tokens": validation_count,
        "dense_reference": dense_reference,
        "arms": {},
        "requested_arms": list(arms),
        "completed_arms": [],
        "limits": "Output-KL preservation does not establish retrieval accuracy; the dense teacher is weak on long-context RULER.",
    }

    if args.resume_existing:
        partial_path = args.run_dir / "summary.partial.json"
        if not partial_path.is_file():
            raise FileNotFoundError(f"no partial summary to resume: {partial_path}")
        saved = json.loads(partial_path.read_text(encoding="utf-8"))
        compatibility_keys = (
            "seed",
            "steps_per_arm",
            "sequence_length",
            "sampled_output_rows",
            "optimizer",
            "checkpoint_interval",
            "router_ste_temperature",
            "logit_temperature",
            "cache",
            "teacher_checkpoint_sha256",
            "manifest_sha256",
            "train_window_starts",
            "validation_window_starts",
        )
        mismatched = [key for key in compatibility_keys if saved.get(key) != summary.get(key)]
        if mismatched:
            raise ValueError(f"partial run does not match requested settings: {mismatched}")
        if any(arm not in saved.get("requested_arms", []) for arm in arms):
            raise ValueError("requested resume arms were not part of the saved run")
        summary = saved
        summary["complete"] = False
        print(f"resuming arms; already completed: {summary.get('completed_arms', [])}", flush=True)

    def save_summary(*, complete: bool) -> None:
        summary["complete"] = complete
        output_path = args.run_dir / ("summary.json" if complete else "summary.partial.json")
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        temporary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_path, output_path)

    if not args.resume_existing:
        save_summary(complete=False)

    for arm_index, arm in enumerate(arms):
        if arm in summary.get("completed_arms", []):
            continue
        torch.manual_seed(args.seed + 100 + arm_index)
        config_override = {
            "w_sink": 4,
            "w_nursery": 256,
            "k_max": 256,
            "zone3_admission_span": 0,
            "target_density": 1.0,
        }
        model, _ = _model_from_checkpoint(
            torch, dense_checkpoint, dense_metadata, config_override
        )
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trainable = []
        for layer in model.layers:
            layer.ssm.b_proj.weight.requires_grad_(True)
            layer.tau.requires_grad_(False)
            with torch.no_grad():
                layer.tau.fill_(-1e9)
            trainable.append(layer.ssm.b_proj.weight)

        scorers = None
        if arm == "linear_hidden":
            scorers = nn.ModuleList(
                [nn.Linear(model.config.d_model, 1, bias=True) for _ in model.layers]
            ).to(device)
            trainable.extend(scorers.parameters())

        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
        model.eval()
        arm_state_path = args.run_dir / f"{arm}_training_state.pt"
        start_step = 0
        train_loss_history = []
        step_rows = []
        elapsed_before_resume = 0.0
        saved_initial_metrics = None
        if args.resume_existing and arm_state_path.is_file():
            (
                start_step,
                train_loss_history,
                step_rows,
                elapsed_before_resume,
                saved_initial_metrics,
            ) = _load_arm_state(
                torch,
                arm_state_path,
                model=model,
                scorers=scorers,
                optimizer=optimizer,
                device=device,
            )
            if not 0 <= start_step <= args.steps:
                raise ValueError(
                    f"resume step {start_step} is outside requested run length {args.steps}"
                )
            print(f"resuming arm={arm} at step={start_step}/{args.steps}", flush=True)
        elif args.resume_existing and summary.get("arm_progress", {}).get(arm, 0):
            raise FileNotFoundError(
                f"summary records progress for {arm}, but its state file is missing: {arm_state_path}"
            )

        if arm not in summary.get("arms", {}):
            if saved_initial_metrics is not None:
                initial_metrics = saved_initial_metrics
            else:
                initial_metrics = _evaluate(
                    torch,
                    F,
                    model,
                    validation_windows,
                    teacher_logits_cpu,
                    sequence_length=args.sequence_length,
                    query_rows=args.query_rows,
                    device=device,
                    arm=arm,
                    scorers=scorers,
                    random_seed=args.seed + 700_000,
                )
        else:
            initial_metrics = summary["arms"][arm]["initial_validation"]
        started = time.perf_counter()

        for step in range(start_step, args.steps):
            window = train_windows[step % len(train_windows)]
            inputs = torch.from_numpy(window.copy()).to(device=device, dtype=torch.long).unsqueeze(0)
            with torch.no_grad():
                teacher_logits = teacher(input_ids=inputs, logits_to_keep=args.query_rows)
            overrides = None
            router_scorers = None
            if arm == "fixed_random":
                overrides = _route_random_scores(
                    torch,
                    batch=1,
                    length=args.sequence_length,
                    layers=len(model.layers),
                    seed=args.seed + step * 100_019,
                    device=device,
                )
            elif arm == "linear_hidden":
                router_scorers = scorers

            optimizer.zero_grad(set_to_none=True)
            logits, aux = model(
                input_ids=inputs,
                target_density=1.0,
                return_aux_info=True,
                logits_to_keep=args.query_rows,
                router_ste_temperature=args.ste_temperature,
                router_scorers=router_scorers,
                router_score_overrides=overrides,
            )
            for layer_aux in aux:
                if layer_aux["router_scores"].requires_grad:
                    layer_aux["router_scores"].retain_grad()
            student_logp = F.log_softmax(logits.float() / args.logit_temperature, dim=-1)
            teacher_logp = F.log_softmax(teacher_logits.float() / args.logit_temperature, dim=-1)
            teacher_prob = teacher_logp.exp()
            loss = (
                teacher_prob * (teacher_logp - student_logp)
            ).sum(dim=-1).mean() * (args.logit_temperature**2)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            route_grad_norms = [
                float(aux[index]["router_scores"].grad.float().norm().item())
                if aux[index]["router_scores"].grad is not None
                else 0.0
                for index in range(len(model.layers))
            ]
            optimizer.step()
            loss_value = float(loss.detach().item())
            train_loss_history.append(loss_value)
            if step == 0 or (step + 1) % args.log_interval == 0 or step + 1 == args.steps:
                row = {
                    "step": step + 1,
                    "output_kl": loss_value,
                    "grad_norm": float(grad_norm.detach().item()),
                    "route_score_grad_norm_by_layer": route_grad_norms,
                    "elapsed_seconds": elapsed_before_resume + time.perf_counter() - started,
                }
                step_rows.append(row)
                print(
                    f"arm={arm} step={step + 1}/{args.steps} "
                    f"output_kl={loss_value:.6f} grad={row['grad_norm']:.4f} "
                    f"elapsed={row['elapsed_seconds']:.1f}s",
                    flush=True,
                )
            del inputs, teacher_logits, logits, aux, student_logp, teacher_logp, teacher_prob, loss
            if (step + 1) % 10 == 0:
                torch.mps.empty_cache()

            if (step + 1) % args.checkpoint_interval == 0 or step + 1 == args.steps:
                _save_arm_state(
                    torch,
                    arm_state_path,
                    model=model,
                    scorers=scorers,
                    optimizer=optimizer,
                    completed_steps=step + 1,
                    train_loss_history=train_loss_history,
                    step_rows=step_rows,
                    elapsed_seconds=elapsed_before_resume + time.perf_counter() - started,
                    initial_validation=initial_metrics,
                )
                summary.setdefault("arm_progress", {})[arm] = step + 1
                save_summary(complete=False)

        final_metrics = _evaluate(
            torch,
            F,
            model,
            validation_windows,
            teacher_logits_cpu,
            sequence_length=args.sequence_length,
            query_rows=args.query_rows,
            device=device,
            arm=arm,
            scorers=scorers,
            random_seed=args.seed + 700_000,
        )
        adapter_path = args.run_dir / f"{arm}_adapter.pt"
        _adapter_payload(torch, model, scorers, adapter_path, arm, args.steps)
        summary["arms"][arm] = {
            "initial_validation": initial_metrics,
            "final_validation": final_metrics,
            "first_train_output_kl": train_loss_history[0],
            "last_train_output_kl": train_loss_history[-1],
            "mean_train_output_kl": float(np.mean(train_loss_history)),
            "logged_steps": step_rows,
            "adapter_path": str(adapter_path.resolve()),
        }
        summary["completed_arms"].append(arm)
        summary.setdefault("arm_progress", {}).pop(arm, None)
        save_summary(complete=False)
        del model, scorers, optimizer, trainable
        gc.collect()
        torch.mps.empty_cache()

    # Evaluate the existing matched-budget fixed-window/meta checkpoint on the
    # exact same held-out windows; it was CE-adapted, not output-KL-adapted.
    local_checkpoint = args.local_run_dir / "final_model.pt"
    local_metadata = args.local_run_dir / "run_metadata.json"
    if local_checkpoint.exists() and local_metadata.exists():
        local_model, local_meta = _model_from_checkpoint(
            torch,
            local_checkpoint,
            local_metadata,
            {"w_nursery": 508},
        )
        local_model.to(device).eval()
        for parameter in local_model.parameters():
            parameter.requires_grad_(False)
        summary["fixed512_meta4_reference"] = {
            "metrics": _evaluate(
                torch,
                F,
                local_model,
                validation_windows,
                teacher_logits_cpu,
                sequence_length=args.sequence_length,
                query_rows=args.query_rows,
                device=device,
            ),
            "training_objective": "existing CE adaptation",
            "checkpoint": str(local_checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(local_checkpoint),
            "trained_w_nursery": int(local_meta["model_config"]["w_nursery"]),
            "evaluation_w_nursery": int(local_model.config.w_nursery),
            "nominal_kv_slots": int(
                local_model.config.w_sink
                + local_model.config.w_nursery
                + local_meta["model_options"].get("num_meta_tokens", 0)
            ),
        }

    save_summary(complete=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
