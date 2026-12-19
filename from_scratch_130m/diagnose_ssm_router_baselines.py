"""Compare SSM router scores with simple and trainable held-out baselines.

The linear baseline is trained on detached features from the fixed sparse
student and dense-teacher attention-importance targets from FineWeb train
windows. It is evaluated on the disjoint FineWeb validation split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _topk_recall(torch, scores, target, eligible, k):
    predicted = scores.masked_fill(~eligible, float("-inf")).topk(k, dim=-1).indices
    truth = target.masked_fill(~eligible, float("-inf")).topk(k, dim=-1).indices
    hits = (predicted.unsqueeze(-1) == truth.unsqueeze(-2)).any(dim=-1)
    return hits.float().mean(dim=-1)


def _distribution_metrics(torch, F, scores, target, eligible, *, teacher_temp, student_temp):
    teacher_logits = (target.float() / teacher_temp).masked_fill(~eligible, -1e9)
    teacher_logp = F.log_softmax(teacher_logits, dim=-1)
    teacher_p = teacher_logp.exp()
    student_logits = (scores.float() / student_temp).masked_fill(~eligible, -1e9)
    student_logp = F.log_softmax(student_logits, dim=-1)
    kl = (teacher_p * (teacher_logp - student_logp)).sum(dim=-1)
    entropy = -(teacher_p * teacher_logp).sum(dim=-1)
    eligible_count = int(eligible.sum().item())
    uniform_kl = np.log(eligible_count) - entropy
    # This normalized score is ill-conditioned when the teacher is itself
    # almost uniform. Report it only when the uniform baseline has margin.
    valid_skill = uniform_kl > 0.1
    skill = 1.0 - kl[valid_skill] / uniform_kl[valid_skill] if valid_skill.any() else None
    return {
        "kl_teacher_to_scorer": float(kl.mean().item()),
        "teacher_entropy_nats": float(entropy.mean().item()),
        "kl_teacher_to_uniform": float(uniform_kl.mean().item()),
        "kl_skill_vs_uniform": float(skill.mean().item()) if skill is not None else None,
        "kl_skill_defined": bool(valid_skill.all().item()),
    }


def _teacher_mass_captured(torch, target, eligible, predicted_indices, *, teacher_temp):
    teacher_logits = (target.float() / teacher_temp).masked_fill(~eligible, -1e9)
    teacher_prob = torch.softmax(teacher_logits, dim=-1)
    selected = torch.zeros_like(eligible, dtype=torch.bool).expand_as(target).clone()
    selected.scatter_(1, predicted_indices, True)
    return float((teacher_prob * selected).sum(dim=-1).mean().item())


def _capture_student(torch, student, inputs, target_density):
    normalized_hidden = [None] * len(student.layers)
    raw_hidden_norm = [None] * len(student.layers)
    hooks = []
    for index, layer in enumerate(student.layers):
        def capture(_module, layer_inputs, *, _index=index, _layer=layer):
            with torch.no_grad():
                raw = layer_inputs[0].float()
                raw_hidden_norm[_index] = torch.linalg.vector_norm(raw, dim=-1).detach()
                normalized_hidden[_index] = _layer.norm(layer_inputs[0]).float().detach()
        hooks.append(layer.register_forward_pre_hook(capture))
    with torch.no_grad():
        logits, aux = student(
            input_ids=inputs,
            return_aux_info=True,
            target_density=target_density,
            logits_to_keep=1,
        )
    for hook in hooks:
        hook.remove()
    if any(item is None for item in normalized_hidden + raw_hidden_norm):
        raise RuntimeError("student did not expose every layer's hidden state")
    return normalized_hidden, raw_hidden_norm, aux, logits


def _teacher_targets(torch, teacher, inputs, *, w_sink, w_nursery, query_chunk_size):
    from from_scratch_130m.src.stateroute_block import _apply_rope
    from from_scratch_130m.src.router_distillation import dense_attention_importance_from_qk

    hidden_by_layer = [None] * len(teacher.layers)
    hooks = []
    for index, layer in enumerate(teacher.layers):
        def capture(_module, layer_inputs, *, _index=index, _layer=layer):
            hidden_by_layer[_index] = _layer.norm(layer_inputs[0]).detach()
        hooks.append(layer.register_forward_pre_hook(capture))
    with torch.no_grad():
        teacher(input_ids=inputs, logits_to_keep=1)
    for hook in hooks:
        hook.remove()

    targets = []
    for layer, normalized in zip(teacher.layers, hidden_by_layer):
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
        targets.append(dense_attention_importance_from_qk(
            query,
            key,
            w_sink=w_sink,
            w_nursery=w_nursery,
            query_chunk_size=query_chunk_size,
        ))
    return targets


def _window_starts(token_count: int, length: int, count: int, rng: np.random.Generator):
    max_start = token_count - length
    if max_start < 0:
        raise ValueError("split is shorter than the requested sequence length")
    # Sample nonoverlapping, sequence-aligned windows from the split.
    starts = np.arange(0, max_start + 1, length, dtype=np.int64)
    if count > len(starts):
        raise ValueError(f"requested {count} windows but split has only {len(starts)} disjoint windows")
    return np.sort(rng.choice(starts, size=count, replace=False))


def _bootstrap_ci(values, seed: int, rounds: int = 10_000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(rounds, len(values)))
    means = values[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-run-dir", type=Path, default=Path(
        "from_scratch_130m/metrics/real_text_pilot/dense_fineweb_100m_wsd_seed42"))
    parser.add_argument("--router-run-dir", type=Path, default=Path(
        "from_scratch_130m/metrics/real_text_pilot/ruler_4k/softkl_span0_chunk512"))
    parser.add_argument("--manifest", type=Path, default=Path(
        "from_scratch_130m/metrics/real_text_pilot/data_100m/"
        "fineweb_edu_sample10bt_gpt2_87f09149/manifest.json"))
    parser.add_argument("--train-windows", type=int, default=128)
    parser.add_argument("--validation-windows", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=256)
    parser.add_argument("--k-max", type=int, default=256)
    parser.add_argument("--teacher-query-chunk-size", type=int, default=128)
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument("--student-temperature", type=float, default=0.5)
    parser.add_argument("--linear-learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42030)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.train_windows < 1 or args.validation_windows < 2:
        parser.error("need at least one train window and two validation windows")
    if args.k_max < 1 or args.teacher_query_chunk_size < 1:
        parser.error("k-max and teacher-query-chunk-size must be positive")
    if args.teacher_temperature <= 0 or args.student_temperature <= 0:
        parser.error("temperatures must be positive")
    if args.linear_learning_rate <= 0:
        parser.error("linear-learning-rate must be positive")

    import torch
    import torch.nn.functional as F
    from torch import nn
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig
    from from_scratch_130m.train_real_text import load_split

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; use the host's Metal-enabled Python")
    device = torch.device("mps")
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)

    dense_metadata = json.loads((args.dense_run_dir / "run_metadata.json").read_text())
    router_metadata = json.loads((args.router_run_dir / "run_metadata.json").read_text())
    dense_config = dict(dense_metadata["model_config"])
    dense_config["pyramid_scales"] = tuple(dense_config["pyramid_scales"])
    router_config = dict(router_metadata["model_config"])
    router_config["pyramid_scales"] = tuple(router_config["pyramid_scales"])
    teacher = StateRoute130MCausalLM(
        StateRoute130MConfig(**dense_config), **dense_metadata["model_options"]
    ).to(device)
    student = StateRoute130MCausalLM(
        StateRoute130MConfig(**router_config), **router_metadata["model_options"]
    ).to(device)
    teacher_payload = torch.load(args.dense_run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    student_payload = torch.load(args.router_run_dir / "final_model.pt", map_location="cpu", weights_only=False)
    teacher.load_state_dict(teacher_payload["model"] if "model" in teacher_payload else teacher_payload)
    student.load_state_dict(student_payload["model"] if "model" in student_payload else student_payload)
    teacher.eval()
    student.eval()
    for model in (teacher, student):
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    train_tokens, _ = load_split(args.manifest, "train")
    validation_tokens, _ = load_split(args.manifest, "validation")
    train_starts = _window_starts(
        len(train_tokens), args.sequence_length, args.train_windows, np_rng
    )
    max_val_start = len(validation_tokens) - args.sequence_length
    if max_val_start < 0:
        raise ValueError("validation split is shorter than sequence length")
    validation_starts = np.linspace(
        0, max_val_start, num=args.validation_windows, dtype=np.int64
    )
    eligible = (
        (torch.arange(args.sequence_length, device=device) >= args.w_sink)
        & (torch.arange(args.sequence_length, device=device) + args.w_nursery < args.sequence_length)
    )[None, :]
    k = min(args.k_max, int(eligible.sum().item()))
    layers = len(student.layers)
    d_model = student.config.d_model
    linear_scorers = nn.ModuleList([nn.Linear(d_model, 1, bias=True) for _ in range(layers)]).to(device)
    for scorer in linear_scorers:
        nn.init.zeros_(scorer.weight)
        nn.init.zeros_(scorer.bias)
    # Fit one score scale per layer for each raw-magnitude baseline on the
    # training split. Its raw top-k ranking is reported separately.
    calibration_scales = nn.Parameter(torch.zeros(3, layers, device=device))
    optimizer = torch.optim.Adam(
        [*linear_scorers.parameters(), calibration_scales],
        lr=args.linear_learning_rate,
    )

    train_losses = []
    for window_index, start in enumerate(train_starts):
        window = np.asarray(train_tokens[int(start):int(start) + args.sequence_length], dtype=np.int32)
        inputs = torch.from_numpy(window.copy()).to(device=device, dtype=torch.long).unsqueeze(0)
        targets = _teacher_targets(
            torch, teacher, inputs, w_sink=args.w_sink, w_nursery=args.w_nursery,
            query_chunk_size=args.teacher_query_chunk_size,
        )
        features, raw_norms, aux, _logits = _capture_student(
            torch, student, inputs, router_config["target_density"]
        )
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for layer_index, (scorer, feature, raw_norm, target, layer_aux) in enumerate(
            zip(linear_scorers, features, raw_norms, targets, aux)
        ):
            teacher_logits = (target / args.teacher_temperature).masked_fill(~eligible, -1e9)
            teacher_logp = F.log_softmax(teacher_logits, dim=-1)
            teacher_prob = teacher_logp.exp()
            score_families = [
                scorer(feature).squeeze(-1) / args.student_temperature,
                calibration_scales[0, layer_index] * layer_aux["router_magnitude"].float(),
                calibration_scales[1, layer_index] * raw_norm.float(),
                calibration_scales[2, layer_index]
                * torch.linalg.vector_norm(feature.float(), dim=-1),
            ]
            for student_logits in score_families:
                student_logits = student_logits.masked_fill(~eligible, -1e9)
                student_logp = F.log_softmax(student_logits, dim=-1)
                losses.append(
                    (teacher_prob * (teacher_logp - student_logp)).sum(dim=-1).mean()
                )
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        train_losses.append(float(loss.detach().item()))
        if (window_index + 1) % 16 == 0 or window_index + 1 == len(train_starts):
            print(
                f"linear_fit={window_index + 1}/{len(train_starts)} "
                f"soft_kl={train_losses[-1]:.4f}", flush=True
            )
        del inputs, targets, features, raw_norms, aux, _logits, loss
        if (window_index + 1) % 8 == 0:
            torch.mps.empty_cache()

    metric_values = {
        name: [[] for _ in range(layers)]
        for name in (
            "ssm_innovation", "raw_b_norm", "raw_pre_rmsnorm_hidden_norm",
            "post_rmsnorm_hidden_norm", "calibrated_b_norm",
            "calibrated_pre_rmsnorm_hidden_norm",
            "calibrated_post_rmsnorm_hidden_norm", "trained_linear_hidden",
        )
    }
    per_window = []
    for window_index, start in enumerate(validation_starts):
        window = np.asarray(validation_tokens[int(start):int(start) + args.sequence_length], dtype=np.int32)
        inputs = torch.from_numpy(window.copy()).to(device=device, dtype=torch.long).unsqueeze(0)
        targets = _teacher_targets(
            torch, teacher, inputs, w_sink=args.w_sink, w_nursery=args.w_nursery,
            query_chunk_size=args.teacher_query_chunk_size,
        )
        features, raw_norms, aux, logits = _capture_student(
            torch, student, inputs, router_config["target_density"]
        )
        window_layers = {name: [] for name in metric_values}
        window_masses = {name: [] for name in metric_values}
        with torch.no_grad():
            for layer_index, (feature, raw_norm, target, layer_aux, scorer) in enumerate(
                zip(features, raw_norms, targets, aux, linear_scorers)
            ):
                scores = {
                    "ssm_innovation": layer_aux["router_scores"].float(),
                    "raw_b_norm": layer_aux["router_magnitude"].float(),
                    "raw_pre_rmsnorm_hidden_norm": raw_norm.float(),
                    "post_rmsnorm_hidden_norm": torch.linalg.vector_norm(feature.float(), dim=-1),
                    "calibrated_b_norm": calibration_scales[0, layer_index] * layer_aux["router_magnitude"].float(),
                    "calibrated_pre_rmsnorm_hidden_norm": calibration_scales[1, layer_index] * raw_norm.float(),
                    "calibrated_post_rmsnorm_hidden_norm": calibration_scales[2, layer_index] * torch.linalg.vector_norm(feature.float(), dim=-1),
                    "trained_linear_hidden": scorer(feature).squeeze(-1).float(),
                }
                for name, score in scores.items():
                    recall = float(_topk_recall(torch, score, target, eligible, k).mean().item())
                    selected = score.masked_fill(~eligible, float("-inf")).topk(k, dim=-1).indices
                    teacher_mass = _teacher_mass_captured(
                        torch, target, eligible, selected,
                        teacher_temp=args.teacher_temperature,
                    )
                    # Raw controls use their train-fitted score scales for KL;
                    # their raw ranking metrics remain uncalibrated.
                    if name == "ssm_innovation":
                        kl_score = (score - layer_aux["router_threshold"]) / args.student_temperature
                        kl_temperature = 1.0
                    elif name == "raw_b_norm":
                        kl_score = scores["calibrated_b_norm"]
                        kl_temperature = 1.0
                    elif name == "raw_pre_rmsnorm_hidden_norm":
                        kl_score = scores["calibrated_pre_rmsnorm_hidden_norm"]
                        kl_temperature = 1.0
                    elif name == "post_rmsnorm_hidden_norm":
                        kl_score = scores["calibrated_post_rmsnorm_hidden_norm"]
                        kl_temperature = 1.0
                    elif name in {
                        "calibrated_b_norm",
                        "calibrated_pre_rmsnorm_hidden_norm",
                        "calibrated_post_rmsnorm_hidden_norm",
                    }:
                        kl_score = score
                        kl_temperature = 1.0
                    else:
                        kl_score = score
                        kl_temperature = args.student_temperature
                    dist = _distribution_metrics(
                        torch, F, kl_score, target, eligible,
                        teacher_temp=args.teacher_temperature,
                        student_temp=kl_temperature,
                    )
                    metric_values[name][layer_index].append(
                        {"recall": recall, "teacher_mass_captured": teacher_mass, **dist}
                    )
                    window_layers[name].append(recall)
                    window_masses[name].append(teacher_mass)
        per_window.append({
            "window_index": int(window_index),
            "start": int(start),
            "mean_recall_by_scorer": {name: float(np.mean(values)) for name, values in window_layers.items()},
            "mean_teacher_mass_by_scorer": {name: float(np.mean(values)) for name, values in window_masses.items()},
        })
        print(
            f"validation={window_index + 1}/{len(validation_starts)} "
            f"ssm_recall={per_window[-1]['mean_recall_by_scorer']['ssm_innovation']:.4f} "
            f"linear_recall={per_window[-1]['mean_recall_by_scorer']['trained_linear_hidden']:.4f}",
            flush=True,
        )
        del inputs, targets, features, raw_norms, aux, logits
        torch.mps.empty_cache()

    overall_summary = {}
    ssm_recall_windows = np.asarray(
        [row["mean_recall_by_scorer"]["ssm_innovation"] for row in per_window],
        dtype=np.float64,
    )
    for scorer_index, name in enumerate(metric_values):
        recall_windows = np.asarray(
            [row["mean_recall_by_scorer"][name] for row in per_window],
            dtype=np.float64,
        )
        mass_windows = np.asarray(
            [row["mean_teacher_mass_by_scorer"][name] for row in per_window],
            dtype=np.float64,
        )
        overall_summary[name] = {
            "mean_topk_recall": float(recall_windows.mean()),
            "topk_recall_bootstrap_95_ci_by_window": _bootstrap_ci(recall_windows, args.seed + scorer_index),
            "mean_teacher_mass_captured": float(mass_windows.mean()),
            "teacher_mass_bootstrap_95_ci_by_window": _bootstrap_ci(mass_windows, args.seed + 100 + scorer_index),
            "teacher_mass_difference_vs_ssm": float((mass_windows - np.asarray(
                [row["mean_teacher_mass_by_scorer"]["ssm_innovation"] for row in per_window],
                dtype=np.float64,
            )).mean()),
            "teacher_mass_difference_vs_ssm_bootstrap_95_ci_by_window": _bootstrap_ci(
                mass_windows - np.asarray(
                    [row["mean_teacher_mass_by_scorer"]["ssm_innovation"] for row in per_window],
                    dtype=np.float64,
                ),
                args.seed + 300 + scorer_index,
            ),
            "recall_difference_vs_ssm": float((recall_windows - ssm_recall_windows).mean()),
            "recall_difference_vs_ssm_bootstrap_95_ci_by_window": _bootstrap_ci(
                recall_windows - ssm_recall_windows, args.seed + 200 + scorer_index
            ),
        }

    report = {
        "experiment": "held-out comparison of SSM router signal and hidden/raw-magnitude baselines",
        "device": str(device),
        "teacher_checkpoint": str((args.dense_run_dir / "best_model.pt").resolve()),
        "student_checkpoint": str((args.router_run_dir / "final_model.pt").resolve()),
        "train_split": "FineWeb train only",
        "held_out_split": "FineWeb validation only",
        "train_window_count": int(args.train_windows),
        "train_window_starts": [int(item) for item in train_starts],
        "validation_window_count": int(args.validation_windows),
        "validation_window_starts": [int(item) for item in validation_starts],
        "sequence_length": int(args.sequence_length),
        "w_sink": int(args.w_sink),
        "w_nursery": int(args.w_nursery),
        "k_max": int(args.k_max),
        "eligible_positions_per_window": int(eligible.sum().item()),
        "topk": int(k),
        "random_expected_recall_at_k": float(k / int(eligible.sum().item())),
        "random_expected_teacher_mass": float(k / int(eligible.sum().item())),
        "teacher_mass_definition": "Fraction of the teacher softmax attention-importance probability mass captured by the scorer's top-k selected eligible positions; random expectation is k / eligible_position_count.",
        "teacher_temperature": float(args.teacher_temperature),
        "student_temperature": float(args.student_temperature),
        "linear_learning_rate": float(args.linear_learning_rate),
        "joint_training_objective_soft_kl_mean": float(np.mean(train_losses)),
        "joint_training_objective_soft_kl_last": float(train_losses[-1]),
        "joint_training_objective_components": [
            "trainable linear hidden scorer",
            "per-layer scalar calibration of raw B magnitude",
            "per-layer scalar calibration of pre-RMSNorm hidden norm",
            "per-layer scalar calibration of post-RMSNorm hidden norm",
        ],
        "calibration_scales_by_layer": {
            "raw_b_norm": calibration_scales[0].detach().cpu().tolist(),
            "raw_pre_rmsnorm_hidden_norm": calibration_scales[1].detach().cpu().tolist(),
            "post_rmsnorm_hidden_norm": calibration_scales[2].detach().cpu().tolist(),
        },
        "linear_scorer_weights_by_layer": [
            {
                "weight": scorer.weight.detach().cpu().flatten().tolist(),
                "bias": float(scorer.bias.detach().item()),
            }
            for scorer in linear_scorers
        ],
        "overall_summary": overall_summary,
        "raw_baseline_kl_note": "KL for raw magnitude controls uses a per-layer scalar fitted on train windows; raw_* top-k ranking uses the uncalibrated score. calibrated_* uses the fitted scale for both ranking and KL.",
        "mean_by_scorer_and_layer": {
            name: [
                {
                    key: float(np.mean([row[key] for row in layer_rows]))
                    for key in (
                        "recall", "teacher_mass_captured", "kl_teacher_to_scorer",
                        "teacher_entropy_nats", "kl_teacher_to_uniform",
                    )
                }
                | {
                    "kl_skill_vs_uniform": (
                        float(np.mean([row["kl_skill_vs_uniform"] for row in layer_rows if row["kl_skill_vs_uniform"] is not None]))
                        if any(row["kl_skill_vs_uniform"] is not None for row in layer_rows)
                        else None
                    ),
                    "kl_skill_defined_fraction": float(np.mean([row["kl_skill_defined"] for row in layer_rows])),
                }
                for layer_rows in layer_values
            ]
            for name, layer_values in metric_values.items()
        },
        "per_window": per_window,
        "interpretation_limit": "This evaluates teacher-attention importance prediction on one fixed trained checkpoint. It does not measure whether selected positions improve next-token or retrieval accuracy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
