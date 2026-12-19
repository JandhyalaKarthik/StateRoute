"""Measure whether StateRoute's SSM-derived scores predict dense attention importance.

Held-out FineWeb diagnostic for the real-text Soft-KL checkpoint. Compares the
EMA-normalized SSM B-magnitude score with the same checkpoint's frozen dense
teacher attention-importance targets, a normalized-hidden-norm ranking, and
the random top-k expectation. This tests score alignment, not end-task quality.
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


def _topk_recall(scores, target, eligible, k):
    pred = scores.masked_fill(~eligible, float("-inf")).topk(k, dim=-1).indices
    truth = target.masked_fill(~eligible, float("-inf")).topk(k, dim=-1).indices
    matches = (pred.unsqueeze(-1) == truth.unsqueeze(-2)).any(dim=-1)
    return matches.float().mean(dim=-1)


def _distillation_kl(torch, scores, target, eligible, *, student_temp, teacher_temp):
    import torch.nn.functional as F

    teacher_logp = F.log_softmax(
        (target / teacher_temp).masked_fill(~eligible, -1e9), dim=-1
    )
    student_logp = F.log_softmax(
        (scores / student_temp).masked_fill(~eligible, -1e9), dim=-1
    )
    return (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1)


def _bootstrap_mean_ci(values: np.ndarray, seed: int, rounds: int = 10_000):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    samples = rng.integers(0, len(values), size=(rounds, len(values)))
    means = values[samples].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dense-run-dir",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/dense_fineweb_100m_wsd_seed42"),
    )
    parser.add_argument(
        "--router-run-dir",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/ruler_4k/softkl_span0_chunk512"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/data_100m/fineweb_edu_sample10bt_gpt2_87f09149/manifest.json"),
    )
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=256)
    parser.add_argument("--k-max", type=int, default=256)
    parser.add_argument("--teacher-query-chunk-size", type=int, default=128)
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument("--student-temperature", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42029)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.windows < 2 or args.sequence_length < args.w_sink + args.w_nursery + 1:
        parser.error("need at least 2 windows and a sequence longer than sink+nursery")
    if args.k_max < 1 or args.teacher_query_chunk_size < 1:
        parser.error("k-max and teacher-query-chunk-size must be positive")
    if args.teacher_temperature <= 0 or args.student_temperature <= 0:
        parser.error("distillation temperatures must be positive")

    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; use the local Metal-enabled Python")
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig
    from from_scratch_130m.train_real_text import load_split
    from from_scratch_130m.train_real_text_router_distillation import _extract_teacher_targets

    device = torch.device("mps")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dense_metadata = json.loads((args.dense_run_dir / "run_metadata.json").read_text())
    router_metadata = json.loads((args.router_run_dir / "run_metadata.json").read_text())
    dense_config_data = dict(dense_metadata["model_config"])
    dense_config_data["pyramid_scales"] = tuple(dense_config_data["pyramid_scales"])
    router_config_data = dict(router_metadata["model_config"])
    router_config_data["pyramid_scales"] = tuple(router_config_data["pyramid_scales"])

    teacher = StateRoute130MCausalLM(
        StateRoute130MConfig(**dense_config_data), **dense_metadata["model_options"]
    ).to(device)
    teacher_payload = torch.load(
        args.dense_run_dir / "best_model.pt", map_location="cpu", weights_only=False
    )
    teacher_state = teacher_payload["model"] if isinstance(teacher_payload, dict) and "model" in teacher_payload else teacher_payload
    teacher.load_state_dict(teacher_state)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    student = StateRoute130MCausalLM(
        StateRoute130MConfig(**router_config_data), **router_metadata["model_options"]
    ).to(device)
    student_payload = torch.load(
        args.router_run_dir / "final_model.pt", map_location="cpu", weights_only=False
    )
    student_state = student_payload["model"] if isinstance(student_payload, dict) and "model" in student_payload else student_payload
    student.load_state_dict(student_state)
    student.eval()

    tokens, _manifest_info = load_split(args.manifest, "validation")
    max_start = len(tokens) - args.sequence_length
    if max_start < 0:
        raise ValueError("validation split is shorter than the requested window")
    starts = np.linspace(0, max_start, num=args.windows, dtype=np.int64)
    positions = torch.arange(args.sequence_length, device=device)
    eligible = ((positions >= args.w_sink) & (positions + args.w_nursery < args.sequence_length))[None, :]
    eligible_count = int(eligible.sum().item())
    k = min(args.k_max, eligible_count)

    layer_kl = [[] for _ in student.layers]
    layer_router_recall = [[] for _ in student.layers]
    layer_hidden_norm_recall = [[] for _ in student.layers]
    per_window_router_recall = []
    per_window_hidden_recall = []
    score_finite = True

    for window_index, start in enumerate(starts):
        window = np.asarray(tokens[int(start) : int(start) + args.sequence_length], dtype=np.int32)
        inputs = torch.from_numpy(window.copy()).to(device=device, dtype=torch.long).unsqueeze(0)
        teacher_targets = _extract_teacher_targets(
            teacher,
            inputs,
            w_sink=args.w_sink,
            w_nursery=args.w_nursery,
            query_chunk_size=args.teacher_query_chunk_size,
        )
        hidden_norms = [None] * len(student.layers)
        hooks = []
        for index, layer in enumerate(student.layers):
            def capture(_module, layer_inputs, *, _index=index, _layer=layer):
                with torch.no_grad():
                    hidden_norms[_index] = torch.linalg.vector_norm(
                        _layer.norm(layer_inputs[0]).float(), dim=-1
                    ).detach()
            hooks.append(layer.register_forward_pre_hook(capture))
        with torch.no_grad():
            _logits, student_aux = student(
                input_ids=inputs,
                return_aux_info=True,
                target_density=router_config_data["target_density"],
                logits_to_keep=1,
            )
        for hook in hooks:
            hook.remove()

        router_recall_row = []
        hidden_recall_row = []
        for layer_index, (aux, target, hidden_norm) in enumerate(
            zip(student_aux, teacher_targets, hidden_norms)
        ):
            score = aux["router_scores"].float()
            score_finite = score_finite and bool(torch.isfinite(score).all().item())
            target = target.float()
            threshold = aux["router_threshold"]
            kl = _distillation_kl(
                torch,
                score - threshold,
                target,
                eligible,
                student_temp=args.student_temperature,
                teacher_temp=args.teacher_temperature,
            )
            router_recall = _topk_recall(score, target, eligible, k)
            hidden_recall = _topk_recall(hidden_norm.float(), target, eligible, k)
            layer_kl[layer_index].append(float(kl.mean().item()))
            router_value = float(router_recall.mean().item())
            hidden_value = float(hidden_recall.mean().item())
            layer_router_recall[layer_index].append(router_value)
            layer_hidden_norm_recall[layer_index].append(hidden_value)
            router_recall_row.append(router_value)
            hidden_recall_row.append(hidden_value)

        per_window_router_recall.append(float(np.mean(router_recall_row)))
        per_window_hidden_recall.append(float(np.mean(hidden_recall_row)))
        print(
            f"window={window_index + 1}/{len(starts)} start={int(start)} "
            f"router_recall@{k}={per_window_router_recall[-1]:.4f} "
            f"hidden_norm_recall@{k}={per_window_hidden_recall[-1]:.4f}",
            flush=True,
        )
        del inputs, teacher_targets, student_aux, _logits, hidden_norms
        torch.mps.empty_cache()

    router_values = np.asarray(per_window_router_recall, dtype=np.float64)
    hidden_values = np.asarray(per_window_hidden_recall, dtype=np.float64)
    output = {
        "experiment": "held-out SSM B-magnitude router alignment with dense attention importance",
        "device": str(device),
        "teacher_checkpoint": str((args.dense_run_dir / "best_model.pt").resolve()),
        "student_checkpoint": str((args.router_run_dir / "final_model.pt").resolve()),
        "teacher_target": "max over dense-attention heads and causal future queries, identical to training target",
        "held_out_split": "FineWeb validation only",
        "validation_manifest": str(args.manifest.resolve()),
        "windows": int(len(starts)),
        "sequence_length": args.sequence_length,
        "window_starts": [int(item) for item in starts],
        "w_sink": args.w_sink,
        "w_nursery": args.w_nursery,
        "k_max": args.k_max,
        "eligible_positions_per_window": eligible_count,
        "topk": k,
        "random_expected_recall_at_k": float(k / eligible_count),
        "teacher_temperature": args.teacher_temperature,
        "student_temperature": args.student_temperature,
        "router_score_finite": score_finite,
        "router_teacher_topk_recall_mean": float(router_values.mean()),
        "router_teacher_topk_recall_bootstrap_95_ci_by_window": _bootstrap_mean_ci(router_values, args.seed),
        "hidden_norm_teacher_topk_recall_mean": float(hidden_values.mean()),
        "hidden_norm_teacher_topk_recall_bootstrap_95_ci_by_window": _bootstrap_mean_ci(hidden_values, args.seed + 1),
        "router_minus_hidden_norm_recall_mean": float((router_values - hidden_values).mean()),
        "router_minus_hidden_norm_recall_bootstrap_95_ci_by_window": _bootstrap_mean_ci(router_values - hidden_values, args.seed + 2),
        "router_distillation_soft_kl_mean_by_layer": [float(np.mean(values)) for values in layer_kl],
        "router_teacher_topk_recall_mean_by_layer": [float(np.mean(values)) for values in layer_router_recall],
        "hidden_norm_teacher_topk_recall_mean_by_layer": [float(np.mean(values)) for values in layer_hidden_norm_recall],
        "interpretation_limit": "Attention-importance agreement is a router proxy, not causal evidence that retaining those keys improves next-token or RULER accuracy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
