"""One-step MPS smoke for hard-forward, soft-backward StateRoute admission.

This is an implementation/gradient diagnostic, not a training run. It compares
full-prefill and cached hard routes, verifies that enabling the STE leaves the
forward logits unchanged, then measures output-KL gradients with and without
the route surrogate to separate the direct SSM gradient from its added router
gradient component.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _MpsMemorySampler:
    def __init__(self, torch, period_seconds: float = 0.05):
        self.torch = torch
        self.period_seconds = period_seconds
        self.stop_event = threading.Event()
        self.thread = None
        self.peak_current = 0
        self.peak_driver = 0

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                self.peak_current = max(
                    self.peak_current, int(self.torch.mps.current_allocated_memory())
                )
                self.peak_driver = max(
                    self.peak_driver, int(self.torch.mps.driver_allocated_memory())
                )
            except Exception:
                pass
            self.stop_event.wait(self.period_seconds)

    def __enter__(self):
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)


def _kl(torch, F, student_logits, teacher_logits, temperature: float):
    student_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_logp = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    teacher_p = teacher_logp.exp()
    return (teacher_p * (teacher_logp - student_logp)).sum(dim=-1).mean() * (
        temperature * temperature
    )


def _load_model(torch, checkpoint, metadata_path, config_override=None):
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config_values = dict(metadata["model_config"])
    config_values["pyramid_scales"] = tuple(config_values["pyramid_scales"])
    if config_override:
        config_values.update(config_override)
    model = StateRoute130MCausalLM(
        StateRoute130MConfig(**config_values), **metadata["model_options"]
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    return model, metadata


def _memory_bytes(torch):
    return {
        "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
    }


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
        "--output",
        type=Path,
        default=Path("from_scratch_130m/metrics/real_text_pilot/ssm_output_kl_ste_smoke4k.json"),
    )
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--query-rows", type=int, default=128)
    parser.add_argument("--sink", type=int, default=4)
    parser.add_argument("--nursery", type=int, default=256)
    parser.add_argument("--k-max", type=int, default=256)
    parser.add_argument("--target-density", type=float, default=0.10)
    parser.add_argument("--ste-temperature", type=float, default=0.5)
    parser.add_argument("--logit-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42031)
    args = parser.parse_args()
    if args.sequence_length < args.sink + args.nursery + args.k_max:
        parser.error("sequence length must reach the configured cache budget")
    if args.chunk_size < 1 or args.query_rows < 1:
        parser.error("chunk size and query rows must be positive")
    if args.sequence_length % args.chunk_size:
        parser.error("sequence length must be divisible by chunk size for this seam check")
    if args.query_rows > args.chunk_size:
        parser.error("query-rows must not exceed chunk-size for the final cached chunk")
    if not 0 < args.target_density < 1:
        parser.error("target-density must be strictly between zero and one")

    import torch
    import torch.nn.functional as F
    from from_scratch_130m.src.three_zone_cache import ThreeZoneMemoryHierarchy130M
    from from_scratch_130m.train_real_text import load_split, sha256_file
    from stateroute.core.three_zone_cache import build_prefix_active_mask_for_queries

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; run with the host Metal-enabled Python")
    device = torch.device("mps")
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)

    dense_dir = args.dense_run_dir
    metadata_path = dense_dir / "run_metadata.json"
    checkpoint = dense_dir / "best_model.pt"
    if not metadata_path.exists() or not checkpoint.exists():
        raise FileNotFoundError(f"dense run needs {metadata_path} and {checkpoint}")
    tokens, _manifest = load_split(args.manifest, "train")
    max_start = len(tokens) - args.sequence_length
    if max_start < 0:
        raise ValueError("train split is shorter than the requested sequence length")
    start = int(np_rng.integers(0, max_start + 1))
    input_np = np.asarray(
        tokens[start : start + args.sequence_length], dtype=np.int32
    ).copy()
    inputs = torch.from_numpy(input_np).to(device=device, dtype=torch.long).unsqueeze(0)

    teacher, metadata = _load_model(torch, checkpoint, metadata_path)
    teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student, _ = _load_model(
        torch,
        checkpoint,
        metadata_path,
        {
            "w_sink": args.sink,
            "w_nursery": args.nursery,
            "k_max": args.k_max,
            "zone3_admission_span": 0,
            "target_density": args.target_density,
        },
    )
    student.to(device).eval()

    # Calibrate the static threshold on this training window only. At 4K with
    # a 10% activation threshold and a 256-key cap, the top-k boundary generally
    # binds, so a zero tau gradient is possible and is not automatically a bug.
    with torch.no_grad():
        _calibration_logits, calibration_aux = student(
            input_ids=inputs,
            target_density=1.0,
            return_aux_info=True,
            logits_to_keep=1,
        )
        positions = torch.arange(args.sequence_length, device=device)
        eligible = (positions >= args.sink) & (
            positions + args.nursery < args.sequence_length
        )
        thresholds = []
        for layer, aux in zip(student.layers, calibration_aux):
            cutoff = torch.quantile(
                aux["router_scores"][:, eligible].float(),
                1.0 - args.target_density,
            )
            layer.tau.fill_(cutoff)
            thresholds.append(float(cutoff.item()))
    del calibration_aux, _calibration_logits

    # Establish exact production-cache vs full-prefix-mask behavior, plus
    # STE-off vs STE-on hard-forward equality, before running backward.
    torch.mps.synchronize()
    with torch.no_grad():
        full_start = time.perf_counter()
        hard_logits, hard_aux = student(
            input_ids=inputs,
            target_density=1.0,
            return_aux_info=True,
            logits_to_keep=args.query_rows,
        )
        torch.mps.synchronize()
        full_seconds = time.perf_counter() - full_start

        ste_forward_logits = student(
            input_ids=inputs,
            target_density=1.0,
            logits_to_keep=args.query_rows,
            router_ste_temperature=args.ste_temperature,
        )
        torch.mps.synchronize()
        ste_forward_delta = float(
            (ste_forward_logits.float() - hard_logits.float()).abs().max().item()
        )

        cached_logits = None
        past = None
        cache_start = time.perf_counter()
        for offset in range(0, args.sequence_length, args.chunk_size):
            chunk = inputs[:, offset : offset + args.chunk_size]
            cached_logits, past, _cache_aux = student(
                input_ids=chunk,
                target_density=1.0,
                past_key_values=past,
                use_cache=True,
                return_aux_info=True,
                logits_to_keep=args.query_rows if offset + args.chunk_size == args.sequence_length else 1,
            )
        torch.mps.synchronize()
        cached_seconds = time.perf_counter() - cache_start

    cache_match_by_layer = []
    for index, (layer, aux, layer_past) in enumerate(
        zip(student.layers, hard_aux, past)
    ):
        expected_mask = build_prefix_active_mask_for_queries(
            aux["router_scores"].detach(),
            args.sequence_length - 1,
            args.sequence_length,
            args.sink,
            args.nursery,
            args.k_max,
            layer.tau.detach(),
            admission_span=0,
        )[0, 0]
        expected_indices = torch.where(expected_mask)[0].sort().values
        cache = layer_past[2]
        _cache_keys, _cache_values, actual_indices = cache.get_active_kv()
        actual_indices = actual_indices[0]
        actual_indices = actual_indices[actual_indices >= 0].sort().values
        cache_match_by_layer.append(
            {
                "layer": index,
                "expected_count": int(expected_indices.numel()),
                "cache_count": int(actual_indices.numel()),
                "exact_match": bool(torch.equal(expected_indices, actual_indices)),
            }
        )

    cached_delta = float((cached_logits.float() - hard_logits.float()).abs().max().item())
    del cached_logits, past, _cache_aux
    torch.mps.empty_cache()

    with torch.no_grad():
        teacher_logits = teacher(input_ids=inputs, logits_to_keep=args.query_rows)

    trainable_params = []
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    for layer in student.layers:
        layer.ssm.b_proj.weight.requires_grad_(True)
        layer.tau.requires_grad_(True)
        trainable_params.extend((layer.ssm.b_proj.weight, layer.tau))

    def backward_once(ste_temperature):
        student.zero_grad(set_to_none=True)
        logits, aux = student(
            input_ids=inputs,
            target_density=1.0,
            return_aux_info=True,
            logits_to_keep=args.query_rows,
            router_ste_temperature=ste_temperature,
        )
        for layer_aux in aux:
            layer_aux["router_scores"].retain_grad()
        loss = _kl(torch, F, logits, teacher_logits, args.logit_temperature)
        loss_value = float(loss.detach().item())
        loss.backward()
        values = []
        for index, layer in enumerate(student.layers):
            b_grad = layer.ssm.b_proj.weight.grad
            tau_grad = layer.tau.grad
            score_grad = aux[index]["router_scores"].grad
            values.append(
                {
                    "layer": index,
                    "b_proj_grad_norm": float(b_grad.float().norm().item()) if b_grad is not None else 0.0,
                    "tau_grad_norm": float(tau_grad.float().norm().item()) if tau_grad is not None else 0.0,
                    "router_score_grad_norm": float(score_grad.float().norm().item()) if score_grad is not None else 0.0,
                    "b_proj_grad_finite": bool(torch.isfinite(b_grad).all().item()) if b_grad is not None else False,
                    "router_score_grad_present": score_grad is not None,
                    "router_score_grad_finite": bool(torch.isfinite(score_grad).all().item()) if score_grad is not None else None,
                }
            )
        return loss_value, values

    # No-STE backward is the matched b_proj gradient through the recurrent SSM
    # path alone. The STE backward has the same hard forward and adds gradients
    # through attention's score-to-admission path.
    torch.mps.synchronize()
    backward_start = time.perf_counter()
    with _MpsMemorySampler(torch) as memory_sampler:
        hard_kl, hard_gradients = backward_once(None)
        hard_b_grads = [
            layer.ssm.b_proj.weight.grad.detach().float().cpu().clone()
            for layer in student.layers
        ]
        student.zero_grad(set_to_none=True)
        ste_kl, ste_gradients = backward_once(args.ste_temperature)
        route_component_norms = []
        for layer, hard_grad in zip(student.layers, hard_b_grads):
            total_grad = layer.ssm.b_proj.weight.grad.detach().float().cpu()
            route_component_norms.append(float((total_grad - hard_grad).norm().item()))
    torch.mps.synchronize()
    backward_seconds = time.perf_counter() - backward_start

    optimizer = torch.optim.AdamW(trainable_params, lr=1e-5, weight_decay=0.0)
    bproj_before_step = [
        layer.ssm.b_proj.weight.detach().float().cpu().clone()
        for layer in student.layers
    ]
    bproj_grad_norms = [
        float(layer.ssm.b_proj.weight.grad.detach().float().norm().item())
        for layer in student.layers
    ]
    optimizer.step()
    bproj_update_norms = [
        float((layer.ssm.b_proj.weight.detach().float().cpu() - before).norm().item())
        for layer, before in zip(student.layers, bproj_before_step)
    ]

    output = {
        "experiment": "StateRoute SSM output-KL hard-forward/soft-backward one-step smoke",
        "device": str(device),
        "seed": args.seed,
        "training_window_start": start,
        "sequence_length": args.sequence_length,
        "chunk_size": args.chunk_size,
        "sampled_output_rows": args.query_rows,
        "sampled_query_positions": [args.sequence_length - args.query_rows, args.sequence_length - 1],
        "cache": {
            "w_sink": args.sink,
            "w_nursery": args.nursery,
            "k_max": args.k_max,
            "slots": args.sink + args.nursery + args.k_max,
            "target_density": args.target_density,
            "tau_by_layer": thresholds,
            "full_prefix_seconds": full_seconds,
            "chunked_cache_seconds": cached_seconds,
            "hard_vs_cache_max_abs_logit_delta": cached_delta,
            "ste_on_vs_off_max_abs_logit_delta": ste_forward_delta,
            "active_index_matches_by_layer": cache_match_by_layer,
        },
        "output_kl": {
            "temperature": args.logit_temperature,
            "hard_route_kl": hard_kl,
            "ste_route_kl": ste_kl,
            "backward_seconds": backward_seconds,
            "memory_sample_period_seconds": memory_sampler.period_seconds,
            "sampled_peak_current_allocated_bytes": memory_sampler.peak_current,
            "sampled_peak_driver_allocated_bytes": memory_sampler.peak_driver,
            "memory_after_backward": _memory_bytes(torch),
            "hard_route_gradients_by_layer": hard_gradients,
            "ste_route_gradients_by_layer": ste_gradients,
            "isolated_route_component_b_proj_grad_norm_by_layer": route_component_norms,
            "b_proj_grad_norm_after_ste_by_layer": bproj_grad_norms,
            "b_proj_parameter_update_norm_by_layer": bproj_update_norms,
            "gradient_interpretation": (
                "The no-STE b_proj gradient is the matched recurrent-path contribution. "
                "STE minus no-STE gradient isolates the added route-surrogate contribution "
                "because the hard forward and KL are unchanged. tau may be zero-gradient "
                "when the top-k cap, rather than tau, sets the admission boundary."
            ),
        },
        "model": {
            "teacher_checkpoint": str(checkpoint.resolve()),
            "teacher_sha256": sha256_file(checkpoint),
            "model_parameters": teacher.num_parameters(),
            "model_options": metadata["model_options"],
            "control_limit": "One training window and one optimizer step; this checks graph connectivity and execution cost only, not convergence or retrieval quality.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
