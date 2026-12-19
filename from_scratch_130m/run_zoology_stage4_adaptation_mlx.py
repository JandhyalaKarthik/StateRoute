"""Warm-start Stage-4 adaptation at L=1024 with matched bounded-KV controls."""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from from_scratch_130m.eval_zoology_stage4_zeroshot_mlx import (
    DEFAULT_CAPPED,
    DEFAULT_UNCAPPED,
    _mask_metrics,
    _paired_bootstrap,
    _run_arm,
)
from from_scratch_130m.run_zoology_mqar_mlx import (
    _derive_data_seed,
    _masked_loss,
    _metrics_from_query_logits,
    _query_positions_and_targets,
    _scheduled_learning_rate,
    generate_zoology_batch,
)
from from_scratch_130m.run_zoology_zone3_stage2b_mlx import (
    _attention_targets,
    _soft_kl_router_loss,
)
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import _active_masks_original
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX


LENGTH = 1024
VOCAB = 2048
PAIRS = 16
W_SINK = 0
NURSERY = 64
K_MAX = 64
SPAN = 1
ARMS = ("ssm_innovation", "random_span1", "local_window")


def _config(arm, *, dense=False):
    nursery, k_max, span = (LENGTH, 0, 0) if dense else {
        "ssm_innovation": (NURSERY, K_MAX, SPAN),
        "random_span1": (NURSERY, K_MAX, SPAN),
        "local_window": (128, 0, 0),
    }[arm]
    return StateRoute130MConfig(
        vocab_size=VOCAB, d_model=128, num_hidden_layers=2,
        num_heads=4, num_kv_heads=4, d_head=32, d_state=16,
        d_conv=4, expand=2, intermediate_size=512, chunk_size=32,
        w_sink=W_SINK, w_nursery=nursery, k_max=k_max,
        zone3_admission_span=span, tau_init=0.5, temp=0.5,
        target_density=0.10, tie_word_embeddings=False,
        ssm_scale_init=0.1,
    )


def _make_model(arm, checkpoint, dt_cap, *, dense=False, teacher=False, seed=42,
                router_score_source="ssm_b_norm"):
    cfg = _config(arm, dense=dense)
    mx.random.seed(seed)
    random.seed(seed)
    model = StateRoute130MCausalLMMLX(
        cfg,
        query_chunk_size=32,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity",
        predictive_router_scores=(arm == "ssm_innovation" and not dense),
        router_score_source=(router_score_source if arm == "ssm_innovation" and not dense else "ssm_b_norm"),
        zone3_routing_policy=("random" if arm == "random_span1" else "learned"),
        capture_attention_importance=teacher,
        capture_branch_stats=False,
        capture_dt_stats=False,
        post_scan_rmsnorm=True,
    )
    if dt_cap is not None:
        for layer in model.layers:
            layer.ssm.dt_cap = float(dt_cap)
    model.load_weights(str(checkpoint), strict=(router_score_source == "ssm_b_norm" or dense or teacher))
    model.train(not teacher)
    return model


def _batch(batch_size, seed):
    return generate_zoology_batch(
        vocab_size=VOCAB, task_vocab_size=VOCAB, filler_vocab_size=VOCAB,
        input_seq_len=LENGTH, num_kv_pairs=PAIRS, batch_size=batch_size,
        seed=seed, power_a=1.0, random_non_queries=True,
    )


def _set_ramp(model, arm, step, ramp_steps):
    target_nursery, target_k = {
        "ssm_innovation": (NURSERY, K_MAX),
        "random_span1": (NURSERY, K_MAX),
        "local_window": (128, 0),
    }[arm]
    p = 1.0 if ramp_steps <= 0 else min(1.0, max(0.0, step / ramp_steps))
    nursery = int(round(LENGTH + p * (target_nursery - LENGTH)))
    k_max = int(round(p * target_k))
    for layer in model.layers:
        layer.config.w_nursery = nursery
        layer.config.k_max = k_max
    return nursery, k_max


def _dense_parity_smoke(checkpoint, student_cap, checkpoint_cap, arm, seed):
    dense = _make_model(arm, checkpoint, student_cap, dense=True, teacher=False, seed=seed)
    student = _make_model(arm, checkpoint, student_cap, dense=False, teacher=False, seed=seed)
    _set_ramp(student, arm, 0, 1000)
    # Force the student's pre-ramp state to the same dense mask as its teacher.
    for layer in student.layers:
        layer.config.w_nursery = LENGTH
        layer.config.k_max = 0
    inputs, _labels, metadata = _batch(2, 700_042)
    qpos, _targets = _query_positions_and_targets(metadata)
    dense_logits = dense(input_ids=inputs, logits_positions=qpos)
    student_logits = student(input_ids=inputs, logits_positions=qpos)
    mx.eval(dense_logits, student_logits)
    max_diff = float(mx.max(mx.abs(dense_logits - student_logits)).item())
    if not math.isfinite(max_diff) or max_diff > 1e-6:
        raise AssertionError(f"step-0 dense parity failed (max abs diff {max_diff})")
    if checkpoint_cap == student_cap:
        intervention_shift = 0.0
    else:
        reference = _make_model(
            arm, checkpoint, checkpoint_cap, dense=True, teacher=False, seed=seed
        )
        reference_logits = reference(input_ids=inputs, logits_positions=qpos)
        mx.eval(reference_logits)
        intervention_shift = float(mx.max(mx.abs(dense_logits - reference_logits)).item())
        del reference, reference_logits
    del dense, student
    mx.clear_cache()
    return max_diff, intervention_shift


def _eval_small(model, *, examples, batch_size, seed):
    correct = target_count = exact = 0
    nll_sum = 0.0
    retained = {
        scope: {name: 0 for name in ("targets", "l0_key", "l1_value", "cross_l0_key_l1_value")}
        for scope in ("outside64", "outside128")
    }
    for start in range(0, examples, 250):
        n = min(250, examples - start)
        inputs, _labels, metadata = _batch(n, seed + start)
        for off in range(0, n, batch_size):
            m = min(batch_size, n - off)
            meta = metadata[off:off + m]
            qpos, _ = _query_positions_and_targets(meta)
            logits, aux = model(
                input_ids=inputs[off:off + m],
                logits_positions=qpos,
                return_aux_info=True,
            )
            mx.eval(logits)
            metric = _metrics_from_query_logits(logits, meta)
            correct += metric["candidate_correct_count"]
            target_count += metric["target_count"]
            exact += metric["sequence_exact_count"]
            nll_sum += metric["candidate_ce"] * metric["target_count"]
            active = _active_masks_original(aux, model.config, seq_len=LENGTH)
            mask_metrics = _mask_metrics(active, meta)
            for scope in ("outside64", "outside128"):
                scope_mask = mask_metrics[scope]
                retained[scope]["targets"] += int(scope_mask.sum())
                retained[scope]["l0_key"] += int(
                    (mask_metrics["kept_k"][0] & scope_mask).sum()
                )
                retained[scope]["l1_value"] += int(
                    (mask_metrics["kept_v"][1] & scope_mask).sum()
                )
                retained[scope]["cross_l0_key_l1_value"] += int(
                    (mask_metrics["kept_k"][0] & mask_metrics["kept_v"][1] & scope_mask).sum()
                )
    retention_metrics = {}
    for scope, counts in retained.items():
        denom = max(1, counts["targets"])
        retention_metrics[f"{scope}_query_count"] = counts["targets"]
        for name in ("l0_key", "l1_value", "cross_l0_key_l1_value"):
            retention_metrics[f"{scope}_{name}_retention_pct"] = 100.0 * counts[name] / denom
    return {
        "candidate_accuracy_pct": 100.0 * correct / max(1, target_count),
        "candidate_ce": nll_sum / max(1, target_count),
        "sequence_exact_match_pct": 100.0 * exact / max(1, examples),
        **retention_metrics,
    }


def _enable_diagnostics(model, enabled):
    for layer in model.layers:
        layer.capture_branch_stats = bool(enabled)
        layer.capture_dt_stats = bool(enabled)


def _bproj_gradient_norms(gradients):
    result = {}
    for name, grad in tree_flatten(gradients):
        if ".ssm.b_proj.weight" in name:
            result[name] = mx.sqrt(mx.sum(grad * grad))
    if len(result) != 2:
        raise AssertionError(f"expected two b_proj gradients, found {list(result)}")
    mx.eval(*result.values())
    return {name: float(value.item()) for name, value in result.items()}


def _linear_router_gradient_norms(gradients):
    result = {}
    for name, grad in tree_flatten(gradients):
        if ".router_score_proj.weight" in name:
            result[name] = mx.sqrt(mx.sum(grad * grad))
    mx.eval(*result.values())
    return {name: float(value.item()) for name, value in result.items()}


def _bproj_weight_norms(model):
    result = {}
    for name, weight in tree_flatten(model.parameters()):
        if ".ssm.b_proj.weight" in name:
            result[name] = mx.sqrt(mx.sum(weight * weight))
    if len(result) != 2:
        raise AssertionError(f"expected two b_proj weights, found {list(result)}")
    mx.eval(*result.values())
    return {name: float(value.item()) for name, value in result.items()}


def _router_loss_fn(teacher, inputs, _labels, *, config, temperature):
    """Return only the Soft-KL term, for a clean router-gradient gate."""
    def loss(current_model):
        _logits, aux = current_model(input_ids=inputs, return_aux_info=True)
        targets = _attention_targets(teacher, inputs, w_sink=W_SINK, w_nursery=NURSERY)
        return _soft_kl_router_loss(aux, targets, config, temperature)
    return loss


def _validate_random_mask_reference():
    """Guard against changing the already calibrated eval/training mask policy."""
    reference = Path("from_scratch_130m/metrics/stage4_seed42_64plus64_zeroshot.json")
    if not reference.is_file():
        raise FileNotFoundError(f"missing random-mask calibration artifact: {reference}")
    data = json.loads(reference.read_text())
    expected = {"l1_value": 21.44, "l0_pair": 14.62, "l1_pair": 14.62}
    observed = data["arms"]["uncapped"]["random"]["retention"]["outside64"]
    for key, target in expected.items():
        if abs(float(observed[key]["pct"]) - target) > 0.5:
            raise AssertionError(
                f"random span-1 reference failed for {key}: {observed[key]['pct']:.3f}% vs {target:.2f}%"
            )
    return {key: float(observed[key]["pct"]) for key in expected}


def train_one(
    *, arm, checkpoint, dt_cap, seed, output_dir, steps, batch_size,
    eval_every, learning_rate, warmup_steps, router_loss_weight,
    teacher_temperature, mask_ramp_steps, eval_examples, eval_batch_size,
    eval_seed, checkpoint_dt_cap="manifest", teacher_dt_cap="checkpoint",
    router_score_source="ssm_b_norm",
    run_tag=None, smoke=False,
):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if steps <= warmup_steps or warmup_steps < 1:
        raise ValueError("require steps > warmup_steps >= 1")
    if arm == "ssm_innovation" and router_loss_weight <= 0:
        raise ValueError("SSM-Innovation requires a positive Soft-KL weight")
    if router_score_source not in {"ssm_b_norm", "linear_hidden"}:
        raise ValueError("router_score_source must be ssm_b_norm or linear_hidden")
    if arm != "ssm_innovation" and router_score_source != "ssm_b_norm":
        raise ValueError("alternate router score source is only valid for ssm_innovation")
    random_mask_reference = _validate_random_mask_reference()

    checkpoint_manifest = Path(str(checkpoint).removesuffix(".safetensors") + "_init.json")
    cap_from_manifest = None
    if checkpoint_manifest.is_file():
        cap_from_manifest = json.loads(checkpoint_manifest.read_text()).get("ssm_dt_cap")
    expected_checkpoint_cap = (
        cap_from_manifest if checkpoint_dt_cap == "manifest" else checkpoint_dt_cap
    )
    if cap_from_manifest != expected_checkpoint_cap:
        raise ValueError(
            "checkpoint dt_cap mismatch: expected "
            f"{expected_checkpoint_cap!r}, manifest has {cap_from_manifest!r} ({checkpoint_manifest})"
        )
    resolved_teacher_cap = (
        cap_from_manifest if teacher_dt_cap == "checkpoint" else teacher_dt_cap
    )

    # Verify loaded weights and cap settings before training, on the same input.
    parity, step0_intervention_shift = _dense_parity_smoke(
        checkpoint, dt_cap, cap_from_manifest, arm, seed
    )
    student = _make_model(
        arm, checkpoint, dt_cap, dense=False, teacher=False, seed=seed,
        router_score_source=router_score_source,
    )
    bproj_norms_start = _bproj_weight_norms(student)
    teacher = None
    if arm == "ssm_innovation":
        teacher = _make_model(
            arm, checkpoint, resolved_teacher_cap, dense=True, teacher=True, seed=seed + 10_000
        )
        teacher.eval()
    optimizer = optim.AdamW(
        learning_rate=learning_rate, betas=[0.9, 0.95], eps=1e-8,
        weight_decay=0.0, bias_correction=True,
    )
    rng_seed = seed + {"ssm_innovation": 0, "random_span1": 100, "local_window": 200}[arm]
    mx.random.seed(rng_seed)

    def loss_fn(current_model, inputs, labels):
        logits, aux = current_model(input_ids=inputs, return_aux_info=True)
        task_loss = _masked_loss(logits, labels)
        if arm == "ssm_innovation":
            targets = _attention_targets(
                teacher, inputs, w_sink=W_SINK, w_nursery=NURSERY
            )
            route_loss = _soft_kl_router_loss(
                aux, targets, current_model.config, teacher_temperature
            )
            return task_loss + router_loss_weight * route_loss
        return task_loss

    loss_and_grad = nn.value_and_grad(student, loss_fn)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    final_nursery, final_k = (128, 0) if arm == "local_window" else (NURSERY, K_MAX)
    final_span = 0 if arm == "local_window" else SPAN
    tag = f"_{run_tag}" if run_tag else ""
    source_tag = f"_{router_score_source}" if router_score_source != "ssm_b_norm" else ""
    stem = f"stage4_{arm}_seed{seed}_L{LENGTH}_w{final_nursery}_k{final_k}_span{final_span}_dtcap{dt_cap if dt_cap is not None else 'none'}{source_tag}{tag}"
    csv_path = out / f"{stem}.csv"
    checkpoint_path = out / f"{stem}.safetensors"
    fields = [
        "step", "learning_rate", "loss", "grad_norm", "val_candidate_accuracy_pct",
        "val_candidate_ce", "val_sequence_exact_match_pct",
        "outside64_query_count", "outside64_l0_key_retention_pct",
        "outside64_l1_value_retention_pct", "outside64_cross_l0_key_l1_value_retention_pct",
        "outside128_query_count", "outside128_l0_key_retention_pct",
        "outside128_l1_value_retention_pct", "outside128_cross_l0_key_l1_value_retention_pct",
        "mask_nursery", "mask_k_max",
        "layer0_b_proj_grad_norm", "layer1_b_proj_grad_norm",
        "layer0_softkl_b_proj_grad_norm", "layer1_softkl_b_proj_grad_norm",
        "layer0_softkl_linear_router_grad_norm", "layer1_softkl_linear_router_grad_norm",
        "random_outside64_l1_value_retention_pct",
        "random_outside64_l0_pair_retention_pct",
        "random_outside64_l1_pair_retention_pct",
        "layer0_dt_clip_frac_at_log_batch", "layer0_dt_precap_p99_at_log_batch",
        "layer0_dt_precap_max_at_log_batch", "layer0_raw_ssd_scan_rms_at_log_batch",
        "layer1_dt_clip_frac_at_log_batch", "layer1_dt_precap_p99_at_log_batch",
        "layer1_dt_precap_max_at_log_batch", "layer1_raw_ssd_scan_rms_at_log_batch",
        "elapsed_seconds",
    ]
    started = time.perf_counter()
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            nursery, k_max = _set_ramp(student, arm, step, mask_ramp_steps)
            lr = _scheduled_learning_rate(step, steps, warmup_steps, learning_rate, "cosine")
            optimizer.learning_rate = lr
            inputs, labels, train_metadata = _batch(
                batch_size, _derive_data_seed(seed, step)
            )
            loss, gradients = loss_and_grad(student, inputs, labels)
            grad_norm = mx.sqrt(sum(
                (mx.sum(g * g) for _, g in tree_flatten(gradients)), mx.array(0.0)
            ))
            gradients, clipped_norm = optim.clip_grad_norm(gradients, max_norm=1.0)
            optimizer.update(student, gradients)
            should_log = step == 1 or step % eval_every == 0 or step == steps
            row = {
                "step": step,
                "learning_rate": lr,
                "loss": float(loss.item()) if should_log else None,
                "grad_norm": float(clipped_norm.item()) if should_log else None,
                "mask_nursery": nursery,
                "mask_k_max": k_max,
                "layer0_b_proj_grad_norm": None,
                "layer1_b_proj_grad_norm": None,
                "layer0_softkl_linear_router_grad_norm": None,
                "layer1_softkl_linear_router_grad_norm": None,
                "layer0_dt_clip_frac_at_log_batch": None,
                "layer0_dt_precap_p99_at_log_batch": None,
                "layer0_dt_precap_max_at_log_batch": None,
                "layer0_raw_ssd_scan_rms_at_log_batch": None,
                "layer1_dt_clip_frac_at_log_batch": None,
                "layer1_dt_precap_p99_at_log_batch": None,
                "layer1_dt_precap_max_at_log_batch": None,
                "layer1_raw_ssd_scan_rms_at_log_batch": None,
                "elapsed_seconds": None,
            }
            if step == 1 and arm == "ssm_innovation":
                norms = _bproj_gradient_norms(gradients)
                row["layer0_b_proj_grad_norm"] = next(
                    (v for k, v in norms.items() if "layers.0." in k), None
                )
                row["layer1_b_proj_grad_norm"] = next(
                    (v for k, v in norms.items() if "layers.1." in k), None
                )
                if not all(v is not None and math.isfinite(v) and v > 0 for v in (
                    row["layer0_b_proj_grad_norm"], row["layer1_b_proj_grad_norm"]
                )):
                    raise AssertionError(f"nonzero b_proj gradient gate failed: {norms}")
                softkl_grad_fn = nn.value_and_grad(
                    student,
                    _router_loss_fn(
                        teacher, inputs, labels, config=student.config,
                        temperature=teacher_temperature,
                    ),
                )
                # During the early mask ramp, the student may have only a
                # tiny eligible region (one token at step 1), making the KL
                # gradient vacuously zero. Probe the configured target mask
                # for this diagnostic, then restore the live ramp state.
                ramp_state = [
                    (layer.config.w_nursery, layer.config.k_max)
                    for layer in student.layers
                ]
                for layer in student.layers:
                    layer.config.w_nursery = NURSERY
                    layer.config.k_max = K_MAX
                _softkl_value, softkl_gradients = softkl_grad_fn(student)
                softkl_norms = (
                    _bproj_gradient_norms(softkl_gradients)
                    if router_score_source == "ssm_b_norm"
                    else _linear_router_gradient_norms(softkl_gradients)
                )
                for layer, (nursery, k_max) in zip(student.layers, ramp_state):
                    layer.config.w_nursery = nursery
                    layer.config.k_max = k_max
                for layer_idx in range(2):
                    value = next(
                        (v for k, v in softkl_norms.items() if f"layers.{layer_idx}." in k),
                        None,
                    )
                    grad_field = (
                        f"layer{layer_idx}_softkl_b_proj_grad_norm"
                        if router_score_source == "ssm_b_norm"
                        else f"layer{layer_idx}_softkl_linear_router_grad_norm"
                    )
                    row[grad_field] = value
                    if value is None or not math.isfinite(value) or value <= 0:
                        raise AssertionError(
                            f"Soft-KL-only router gradient failed for {router_score_source} "
                            f"in layer {layer_idx}: {softkl_norms}"
                        )
                # These step-1-only gradient probes retain their backward
                # graphs unless released explicitly. Keeping them alive while
                # the next training step is scheduled can exhaust MLX's
                # in-flight GPU capacity on long-context Metal runs.
                del softkl_gradients, softkl_grad_fn, _softkl_value
            if should_log:
                _enable_diagnostics(student, True)
                student.eval()
                # Capture router/dt/scan diagnostics on the actual training
                # batch at this log step, not the held-out validation batch.
                train_positions, _ = _query_positions_and_targets(train_metadata)
                train_logits, train_aux = student(
                    input_ids=inputs, logits_positions=train_positions,
                    return_aux_info=True,
                )
                mx.eval(loss, clipped_norm, train_logits)
                val_metrics = _eval_small(
                    student, examples=eval_examples,
                    batch_size=eval_batch_size, seed=eval_seed,
                )
                row["val_candidate_accuracy_pct"] = val_metrics["candidate_accuracy_pct"]
                row["val_candidate_ce"] = val_metrics["candidate_ce"]
                row["val_sequence_exact_match_pct"] = val_metrics["sequence_exact_match_pct"]
                for name in (
                    "outside64_query_count", "outside64_l0_key_retention_pct",
                    "outside64_l1_value_retention_pct",
                    "outside64_cross_l0_key_l1_value_retention_pct",
                    "outside128_query_count", "outside128_l0_key_retention_pct",
                    "outside128_l1_value_retention_pct",
                    "outside128_cross_l0_key_l1_value_retention_pct",
                ):
                    row[name] = val_metrics[name]
                for layer_idx, aux in enumerate(train_aux):
                    frac = (aux["dt_clip_count"] / mx.maximum(aux["dt_element_count"], 1.0))
                    raw = aux.get("raw_ssd_scan_rms")
                    mx.eval(frac, aux["dt_precap_p99"], aux["dt_precap_max"])
                    row[f"layer{layer_idx}_dt_clip_frac_at_log_batch"] = float(frac.item())
                    row[f"layer{layer_idx}_dt_precap_p99_at_log_batch"] = float(aux["dt_precap_p99"].item())
                    row[f"layer{layer_idx}_dt_precap_max_at_log_batch"] = float(aux["dt_precap_max"].item())
                    row[f"layer{layer_idx}_raw_ssd_scan_rms_at_log_batch"] = (
                        float(raw.item()) if raw is not None else None
                    )
                if step == 1 and arm == "random_span1":
                    ramp_state = [
                        (layer.config.w_nursery, layer.config.k_max)
                        for layer in student.layers
                    ]
                    for layer in student.layers:
                        layer.config.w_nursery = NURSERY
                        layer.config.k_max = K_MAX
                    # The ramp's first step has k_max=0, so the model keeps
                    # chronological K/V order and leaves random priorities
                    # unsorted. Recreate the target mask's score permutation
                    # from the same sampled priorities before applying the
                    # exact top-k/span mask helper.
                    target_aux = []
                    for aux in train_aux:
                        priorities = aux["sorted_router_scores"]
                        order = mx.stop_gradient(mx.argsort(-priorities, axis=1))
                        sorted_priorities = mx.take_along_axis(priorities, order, axis=1)
                        target_aux.append({
                            **aux,
                            "sorted_router_scores": sorted_priorities,
                            "final_key_order": order,
                        })
                    active = _active_masks_original(
                        target_aux, student.config, seq_len=LENGTH
                    )
                    for layer, (nursery, k_max) in zip(student.layers, ramp_state):
                        layer.config.w_nursery = nursery
                        layer.config.k_max = k_max
                    retention = _mask_metrics(active, train_metadata)
                    out64 = retention["outside64"]
                    observations = {
                        "random_outside64_l1_value_retention_pct":
                            100.0 * float(retention["kept_v"][1][out64].mean()),
                        "random_outside64_l0_pair_retention_pct":
                            100.0 * float((retention["kept_k"][0] & retention["kept_v"][0])[out64].mean()),
                        "random_outside64_l1_pair_retention_pct":
                            100.0 * float((retention["kept_k"][1] & retention["kept_v"][1])[out64].mean()),
                    }
                    row.update(observations)
                    for name, expected in ((
                        "random_outside64_l1_value_retention_pct", 21.44),
                        ("random_outside64_l0_pair_retention_pct", 14.62),
                        ("random_outside64_l1_pair_retention_pct", 14.62),
                    ):
                        if abs(observations[name] - expected) > 6.0:
                            raise AssertionError(
                                f"random training-mask calibration failed: {name}="
                                f"{observations[name]:.2f}% vs {expected:.2f}%"
                            )
                if dt_cap is None and any(
                    row[f"layer{i}_dt_clip_frac_at_log_batch"] != 0.0 for i in range(2)
                ):
                    raise AssertionError("uncapped checkpoint reports nonzero dt clips")
                _enable_diagnostics(student, False)
                student.train()
                row["loss"] = float(loss.item())
                row["grad_norm"] = float(clipped_norm.item())
                row["elapsed_seconds"] = time.perf_counter() - started
                writer.writerow(row)
                handle.flush()
                # Keep the most recent evaluated weights durable. A long
                # Metal run should not lose the entire adaptation if the
                # process or machine stops between evaluation intervals.
                student.save_weights(str(checkpoint_path))
                print(
                    f"stage4 arm={arm} cap={dt_cap} step={step}/{steps} "
                    f"loss={row['loss']:.4f} val_acc={row['val_candidate_accuracy_pct']:.2f}% "
                    f"val_em={row['val_sequence_exact_match_pct']:.2f}% "
                    f"dtclip=({row['layer0_dt_clip_frac_at_log_batch']:.4f},"
                    f"{row['layer1_dt_clip_frac_at_log_batch']:.4f})",
                    flush=True,
                )
            else:
                mx.eval(loss, clipped_norm, student.parameters(), optimizer.state)
                if step % 100 == 0:
                    print(
                        f"stage4 arm={arm} cap={dt_cap} step={step}/{steps} "
                        f"loss={float(loss.item()):.4f} "
                        f"elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
            # Do not keep a previous update's activation graph alive through
            # the next forward/backward pass. In particular, train_aux and
            # train_logits are only diagnostics and have no role in the
            # optimizer update.
            if should_log:
                del train_logits, train_aux, train_positions, val_metrics
                del aux, frac, raw
                if arm == "random_span1" and step == 1:
                    del target_aux, active, retention, out64, observations
            del loss, gradients, grad_norm, clipped_norm
            mx.clear_cache()
    student.save_weights(str(checkpoint_path))
    bproj_norms_end = _bproj_weight_norms(student)
    result = {
        "arm": arm,
        "router_score_source": router_score_source,
        "seed": seed,
        "teacher_checkpoint": str(checkpoint),
        "student_checkpoint": str(checkpoint_path),
        "dt_cap": dt_cap,
        "checkpoint_pretraining_dt_cap": cap_from_manifest,
        "student_adaptation_dt_cap": dt_cap,
        "teacher_dt_cap": resolved_teacher_cap if arm == "ssm_innovation" else None,
        "step0_dense_parity_max_abs_diff": parity,
        "step0_intervention_max_abs_logit_diff_vs_checkpoint_cap": step0_intervention_shift,
        "b_proj_weight_norms_start": bproj_norms_start,
        "b_proj_weight_norms_end": bproj_norms_end,
        "random_span1_mask_calibration_reference": random_mask_reference,
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "mask_ramp_steps": mask_ramp_steps,
        "router_loss_weight": router_loss_weight if arm == "ssm_innovation" else 0.0,
        "teacher_temperature": teacher_temperature if arm == "ssm_innovation" else None,
        "seq_len": LENGTH,
        "vocab_size": VOCAB,
        "num_kv_pairs": PAIRS,
        "power_a": 1.0,
        "w_sink": W_SINK,
        "final_w_nursery": final_nursery,
        "final_k_max": final_k,
        "span": final_span,
        "predictive_router_scores": arm == "ssm_innovation",
        "csv": str(csv_path),
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    result_path = out / f"{stem}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    del student, teacher
    mx.clear_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dt-cap", type=float, default=None)
    p.add_argument(
        "--checkpoint-dt-cap", default="manifest",
        help="Expected checkpoint cap: manifest, none, or a numeric value.",
    )
    p.add_argument(
        "--teacher-dt-cap", default="checkpoint",
        help="Teacher cap: checkpoint, none, or a numeric value.",
    )
    p.add_argument("--run-tag", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--router-loss-weight", type=float, default=0.1)
    p.add_argument("--teacher-temperature", type=float, default=0.05)
    p.add_argument("--mask-ramp-steps", type=int, default=1000)
    p.add_argument("--eval-examples", type=int, default=250)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--eval-seed", type=int, default=700042)
    p.add_argument("--router-score-source", choices=("ssm_b_norm", "linear_hidden"), default="ssm_b_norm")
    args = p.parse_args()
    def parse_cap(value, *, sentinel):
        if value == sentinel:
            return sentinel
        if value.lower() in {"none", "null", "uncapped"}:
            return None
        return float(value)
    if not args.checkpoint.is_file():
        p.error(f"checkpoint not found: {args.checkpoint}")
    result = train_one(
        arm=args.arm,
        checkpoint=args.checkpoint,
        dt_cap=args.dt_cap,
        seed=args.seed,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        router_loss_weight=args.router_loss_weight,
        teacher_temperature=args.teacher_temperature,
        mask_ramp_steps=args.mask_ramp_steps,
        eval_examples=args.eval_examples,
        eval_batch_size=args.eval_batch_size,
        eval_seed=args.eval_seed,
        checkpoint_dt_cap=parse_cap(args.checkpoint_dt_cap, sentinel="manifest"),
        teacher_dt_cap=parse_cap(args.teacher_dt_cap, sentinel="checkpoint"),
        run_tag=args.run_tag,
        router_score_source=args.router_score_source,
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
