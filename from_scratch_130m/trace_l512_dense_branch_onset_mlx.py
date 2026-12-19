"""Zero-training activation/gradient trace for saved L512 MQAR checkpoints.

This diagnostic compares the matched Plain RoPE and dense StateRoute models on
one fixed, independently generated batch. It does not update model weights.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from from_scratch_130m.run_mqar_stateroute_staggered_curriculum_mlx import (
    _build_model,
    _full_model_fingerprint,
    _loss as stateroute_loss,
)
from from_scratch_130m.run_mqar_rope_controls_mlx import (
    _apply_rope,
    _rms_norm,
)
from from_scratch_130m.run_zoology_mqar_mlx import (
    ZoologyPlainRoPEMQARLM,
    _metrics_from_query_logits,
    _query_positions_and_targets,
    _shared_initialization_fingerprint,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig


ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "metrics"
TOPO_DIR = METRICS / "zoology_mqar_l512_curriculum_stateroute_seed42_staggered8k_full_2026-12-10"
PLAIN_DIR = METRICS / "zoology_mqar_l512_curriculum_plain_seed42_staggered8k_2026-12-10"
DEFAULT_OUTPUT = METRICS / "zoology_mqar_l512_fixedbatch_onset_trace_seed42_2026-12-10"
CHECKPOINT_STEPS = (0, 2500, 5000, 8000, 16000)


def _config() -> StateRoute130MConfig:
    return StateRoute130MConfig(
        vocab_size=2048,
        d_model=128,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=4,
        d_head=32,
        d_state=16,
        d_conv=4,
        expand=2,
        intermediate_size=512,
        chunk_size=32,
        w_sink=4,
        w_nursery=512,
        k_max=0,
        tie_word_embeddings=False,
    )


def _plain_instrumented_forward(model, inputs, positions):
    """Mirror PlainRoPEBlock forward while retaining per-layer activations."""
    cfg = model.config
    hidden = model.embed_tokens(inputs)
    layer_stats = []
    attention_weights = []
    for layer in model.layers:
        residual = hidden
        normalized = _rms_norm(residual, layer.norm1_weight, cfg.rms_norm_eps)
        batch, length, _ = normalized.shape
        q = layer.q_proj(normalized).reshape(
            batch, length, cfg.num_heads, cfg.d_head
        ).transpose(0, 2, 1, 3)
        k = layer.k_proj(normalized).reshape(
            batch, length, cfg.num_kv_heads, cfg.d_head
        ).transpose(0, 2, 1, 3)
        v = layer.v_proj(normalized).reshape(
            batch, length, cfg.num_kv_heads, cfg.d_head
        ).transpose(0, 2, 1, 3)
        q = _apply_rope(q)
        k = _apply_rope(k)
        if cfg.num_heads != cfg.num_kv_heads:
            repeats = cfg.num_heads // cfg.num_kv_heads
            k = mx.repeat(k, repeats, axis=1)
            v = mx.repeat(v, repeats, axis=1)
        logits = mx.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(cfg.d_head)
        causal = mx.arange(length)[None, :] <= mx.arange(length)[:, None]
        logits = mx.where(causal[None, None, :, :], logits, -1e9)
        weights = mx.softmax(logits, axis=-1)
        attended = mx.matmul(weights, v).transpose(0, 2, 1, 3)
        attended = attended.reshape(batch, length, cfg.num_heads * cfg.d_head)
        attention_output = layer.out_proj(attended)
        residual_after_attention = residual + attention_output
        ffn_norm = _rms_norm(
            residual_after_attention, layer.norm2_weight, cfg.rms_norm_eps
        )
        ffn_output = layer.ffn_down(nn.silu(layer.ffn_up(ffn_norm)))
        hidden = residual_after_attention + ffn_output
        layer_stats.append({
            "residual_input_rms": _rms(residual),
            "normalized_input_rms": _rms(normalized),
            "q_projection_rms": _rms(q),
            "k_projection_rms": _rms(k),
            "v_projection_rms": _rms(v),
            "qk_logit_rms": _rms_valid_logits(logits, length),
            "qk_logit_absmax": _max_valid_logits(logits, length),
            "attended_value_rms": _rms(attended),
            "attention_raw_rms": _rms(attention_output),
            "attention_branch_rms": _rms(attention_output),
            "attention_gate_mean": mx.array(1.0),
            "attention_gate_rms": mx.array(1.0),
            "residual_after_attention_rms": _rms(residual_after_attention),
            "residual_after_ffn_rms": _rms(hidden),
            "ffn_output_rms": _rms(ffn_output),
        })
        attention_weights.append(weights)
    hidden = _rms_norm(hidden, model.norm_weight, cfg.rms_norm_eps)
    gather = mx.broadcast_to(
        positions[:, :, None], (hidden.shape[0], positions.shape[1], hidden.shape[2])
    )
    hidden = mx.take_along_axis(hidden, gather, axis=1)
    logits = model.lm_head(hidden)
    return logits, layer_stats, attention_weights


def _rms(x):
    return mx.sqrt(mx.mean(x * x))


def _rms_valid_logits(logits, length):
    positions = mx.arange(length)
    causal = positions[None, :] <= positions[:, None]
    valid = mx.where(causal[None, None, :, :], logits, 0.0)
    count = mx.sum(causal.astype(mx.float32)) * logits.shape[0] * logits.shape[1]
    return mx.sqrt(mx.sum(valid * valid) / mx.maximum(count, 1.0))


def _max_valid_logits(logits, length):
    positions = mx.arange(length)
    causal = positions[None, :] <= positions[:, None]
    valid = mx.where(causal[None, None, :, :], mx.abs(logits), 0.0)
    return mx.max(valid)


def _tree_arrays(tree, prefix=""):
    if isinstance(tree, dict):
        for key in sorted(tree):
            name = f"{prefix}.{key}" if prefix else str(key)
            yield from _tree_arrays(tree[key], name)
    elif isinstance(tree, (list, tuple)):
        for index, value in enumerate(tree):
            yield from _tree_arrays(value, f"{prefix}.{index}")
    elif hasattr(tree, "shape"):
        yield prefix, tree


def _eval_tree(*trees):
    arrays = [value for tree in trees for _, value in _tree_arrays(tree)]
    if arrays:
        mx.eval(*arrays)


def _as_float(value):
    return float(np.asarray(value).reshape(()))


def _attention_rows(weights, metadata, *, layer_index):
    """Summarize induction attention and entropy for one layer."""
    target_mass = []
    uniform_mass = []
    entropy = []
    normalized_entropy = []
    per_head_target_mass = [[] for _ in range(weights.shape[1])]
    for b, example in enumerate(metadata):
        for qi, (query_pos, _key, _value) in enumerate(example["queries"]):
            key_pos, value_pos = example["query_context_positions"][qi]
            if layer_index == 0:
                row_pos, target_pos = int(value_pos), int(key_pos)
            else:
                row_pos, target_pos = int(query_pos), int(value_pos)
            row_weights = weights[b, :, row_pos, :row_pos + 1]
            h = -np.sum(
                row_weights * np.log(np.maximum(row_weights, 1e-30)), axis=-1
            )
            entropy.extend(h.tolist())
            normalized_entropy.extend(
                (h / max(math.log(row_pos + 1), 1e-12)).tolist()
            )
            masses = weights[b, :, row_pos, target_pos]
            target_mass.extend(masses.tolist())
            for head, mass in enumerate(masses):
                per_head_target_mass[head].append(float(mass))
            uniform_mass.append(1.0 / (row_pos + 1))
    return {
        "induction_row": "value_to_key" if layer_index == 0 else "query_to_value",
        "paired_target_attention_mean": float(np.mean(target_mass)),
        "paired_target_attention_median": float(np.median(target_mass)),
        "causal_uniform_target_attention_mean": float(np.mean(uniform_mass)),
        "target_attention_over_uniform_ratio": float(
            np.mean(target_mass) / max(np.mean(uniform_mass), 1e-30)
        ),
        "attention_entropy_mean_nats": float(np.mean(entropy)),
        "attention_entropy_normalized_mean": float(np.mean(normalized_entropy)),
        "target_attention_mean_by_head": [float(np.mean(v)) for v in per_head_target_mass],
    }


def _topo_gate_energy(gates, raw):
    gate = np.asarray(gates, dtype=np.float32)
    raw = np.asarray(raw, dtype=np.float32)
    contribution = gate * raw
    element_bands = (("lt_0_1", gate < 0.1),
                     ("0_1_to_0_5", (gate >= 0.1) & (gate < 0.5)),
                     ("ge_0_5", gate >= 0.5))
    result = {
        "gate_element_quantiles": {
            str(q): float(np.quantile(gate, q)) for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
        },
        "gate_element_mean": float(np.mean(gate)),
        "gate_element_fraction_below_0_1": float(np.mean(gate < 0.1)),
        "gate_element_fraction_below_0_5": float(np.mean(gate < 0.5)),
        "gated_attention_rms_recomputed": float(np.sqrt(np.mean(contribution ** 2))),
        "raw_attention_rms_recomputed": float(np.sqrt(np.mean(raw ** 2))),
        "gate_bands": {},
    }
    for name, mask in element_bands:
        if np.any(mask):
            energy = float(np.sum(contribution[mask] ** 2))
            result["gate_bands"][name] = {
                "element_fraction": float(np.mean(mask)),
                "gated_branch_energy_fraction": energy / max(float(np.sum(contribution ** 2)), 1e-30),
                "raw_attention_rms_within_band": float(np.sqrt(np.mean(raw[mask] ** 2))),
                "gated_contribution_rms_within_band": float(np.sqrt(np.mean(contribution[mask] ** 2))),
            }
    # A gate is per feature, not a token scalar. Report a separate, explicit
    # token definition to test whether high-gate tokens dominate branch energy.
    token_gate = gate.mean(axis=-1)
    token_gate_max = gate.max(axis=-1)
    token_contribution_energy = np.mean(contribution ** 2, axis=-1)
    active_tokens = token_gate >= 0.5
    total_energy = float(np.sum(token_contribution_energy))
    active_energy = float(np.sum(token_contribution_energy[active_tokens]))
    result["token_gate_mean_quantiles"] = {
        str(q): float(np.quantile(token_gate, q)) for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
    }
    result["token_gate_max_quantiles"] = {
        str(q): float(np.quantile(token_gate_max, q)) for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
    }
    result["tokens_gate_mean_ge_0_5"] = {
        "token_fraction": float(np.mean(active_tokens)),
        "gated_branch_energy_fraction": active_energy / max(total_energy, 1e-30),
        "raw_attention_rms_on_active_tokens": (
            float(np.sqrt(np.mean(raw[active_tokens] ** 2))) if np.any(active_tokens) else None
        ),
        "gated_contribution_rms_on_active_tokens": (
            float(np.sqrt(np.mean(contribution[active_tokens] ** 2))) if np.any(active_tokens) else None
        ),
        "rms_from_concentration_identity": (
            float(result["gated_attention_rms_recomputed"] *
                  math.sqrt((active_energy / max(total_energy, 1e-30)) / max(float(np.mean(active_tokens)), 1e-30)))
            if np.any(active_tokens) else None
        ),
    }
    active_by_max = token_gate_max >= 0.5
    max_active_energy = float(np.sum(token_contribution_energy[active_by_max]))
    result["tokens_with_any_gate_ge_0_5"] = {
        "token_fraction": float(np.mean(active_by_max)),
        "gated_branch_energy_fraction": max_active_energy / max(total_energy, 1e-30),
        "raw_attention_rms_on_active_tokens": (
            float(np.sqrt(np.mean(raw[active_by_max] ** 2))) if np.any(active_by_max) else None
        ),
        "gated_contribution_rms_on_active_tokens": (
            float(np.sqrt(np.mean(contribution[active_by_max] ** 2))) if np.any(active_by_max) else None
        ),
    }
    return result


def _parameter_and_gradient_summaries(model, gradients):
    params = dict(_tree_arrays(model.trainable_parameters()))
    grads = dict(_tree_arrays(gradients))
    _eval_tree(params, grads)
    names = sorted(set(params) | set(grads))
    result = {}
    for name in names:
        entry = {}
        if name in params:
            array = np.asarray(params[name], dtype=np.float32)
            entry["shape"] = list(array.shape)
            entry["parameter_l2"] = float(np.linalg.norm(array.ravel()))
            entry["parameter_rms"] = float(np.sqrt(np.mean(array * array)))
        if name in grads:
            array = np.asarray(grads[name], dtype=np.float32)
            entry["gradient_l2"] = float(np.linalg.norm(array.ravel()))
            entry["gradient_rms"] = float(np.sqrt(np.mean(array * array)))
            entry["gradient_absmax"] = float(np.max(np.abs(array)))
        result[name] = entry
    return result


def _candidate_loss(model, inputs, targets, positions):
    logits = model(input_ids=inputs, logits_positions=positions)
    target_logits = mx.take_along_axis(logits, targets[..., None], axis=-1).squeeze(-1)
    return mx.mean(mx.logsumexp(logits, axis=-1) - target_logits)


def _scalar_aux(aux):
    result = {}
    for key, value in aux.items():
        if hasattr(value, "shape") and len(value.shape) == 0:
            result[key] = _as_float(value)
    return result


def _checkpoint_path(directory, step):
    return directory / "checkpoints" / f"step{step}.safetensors"


def _load_step(model, directory, step, *, is_plain):
    if step == 0:
        return "reconstructed_seed_42_initialization"
    path = _checkpoint_path(directory, step)
    if not path.exists():
        raise FileNotFoundError(path)
    model.load_weights(str(path))
    mx.eval(model.parameters())
    return str(path.relative_to(ROOT))


def _trace_plain(model, inputs, positions, targets, metadata):
    model.eval()
    logits, instrumented_stats, attention_weights = _plain_instrumented_forward(
        model, inputs, positions
    )
    official_logits = model(input_ids=inputs, logits_positions=positions)
    _eval_tree(logits, official_logits, instrumented_stats, attention_weights)
    parity = float(np.max(np.abs(np.asarray(logits) - np.asarray(official_logits))))
    query_logits = np.asarray(logits)
    candidate_metrics = _metrics_from_query_logits(query_logits, metadata)
    layer_results = []
    for i, (stats, weights) in enumerate(zip(instrumented_stats, attention_weights)):
        stats_scalar = _scalar_aux(stats)
        stats_scalar.update(_attention_rows(np.asarray(weights), metadata, layer_index=i))
        layer_results.append(stats_scalar)
    model.train()
    loss_fn = lambda m, x, y, p: _candidate_loss(m, x, y, p)
    value_and_grad = nn.value_and_grad(model, loss_fn)
    loss, grads = value_and_grad(model, inputs, targets, positions)
    _eval_tree(loss, grads)
    return {
        "train_batch_metrics": candidate_metrics,
        "official_vs_instrumented_max_logit_abs_diff": parity,
        "layers": layer_results,
        "parameter_and_gradient_norms": _parameter_and_gradient_summaries(model, grads),
        "full_vocab_query_ce_for_gradient_probe": _as_float(loss),
    }


def _trace_topo(model, inputs, positions, targets, metadata):
    model.eval()
    for layer in model.layers:
        layer.capture_branch_stats = True
        layer.capture_dt_stats = True
        layer.capture_attention_weights = True
        layer.capture_attention_diagnostics = True
    logits, aux_layers = model(
        input_ids=inputs,
        logits_positions=positions,
        return_aux_info=True,
    )
    _eval_tree(logits, aux_layers)
    query_logits = np.asarray(logits)
    candidate_metrics = _metrics_from_query_logits(query_logits, metadata)
    layer_results = []
    for i, aux in enumerate(aux_layers):
        weights = np.asarray(aux["attention_weights"], dtype=np.float32)
        order = np.asarray(aux["final_key_order"], dtype=np.int64)
        inverse = np.argsort(order, axis=1)
        weights = np.take_along_axis(weights, inverse[:, None, None, :], axis=-1)
        layer = _scalar_aux(aux)
        layer.update(_attention_rows(weights, metadata, layer_index=i))
        layer["gate_output_joint_energy"] = _topo_gate_energy(
            aux["attention_gate_values"], aux["attention_raw_values"]
        )
        layer_results.append(layer)

    # Turn off trace-only captures before differentiating, keeping this pass
    # close to the ordinary training graph and limiting retained activation RAM.
    for layer in model.layers:
        layer.capture_branch_stats = False
        layer.capture_dt_stats = False
        layer.capture_attention_weights = False
        layer.capture_attention_diagnostics = False
    model.eval()
    ordinary_logits = model(
        input_ids=inputs,
        logits_positions=positions,
        return_aux_info=False,
    )
    mx.eval(ordinary_logits)
    capture_parity = float(
        np.max(np.abs(np.asarray(logits) - np.asarray(ordinary_logits)))
    )
    model.train()
    value_and_grad = nn.value_and_grad(model, stateroute_loss)
    loss, grads = value_and_grad(model, inputs, targets, positions)
    _eval_tree(loss, grads)
    return {
        "train_batch_metrics": candidate_metrics,
        "capture_vs_ordinary_max_logit_abs_diff": capture_parity,
        "layers": layer_results,
        "parameter_and_gradient_norms": _parameter_and_gradient_summaries(model, grads),
        "full_vocab_query_ce_for_gradient_probe": _as_float(loss),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--topo-dir", type=Path, default=TOPO_DIR)
    parser.add_argument("--qk-rms-norm", action="store_true")
    parser.add_argument("--probe-seed", type=int, default=500042)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, nargs="+", default=list(CHECKPOINT_STEPS))
    args = parser.parse_args()
    if any(step not in CHECKPOINT_STEPS for step in args.steps):
        parser.error(f"steps must be selected from {CHECKPOINT_STEPS}")
    if args.batch_size != 16:
        parser.error("this trace is fixed to the matched training batch size 16")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _config()
    inputs, labels, metadata = generate_zoology_batch(
        vocab_size=2048,
        task_vocab_size=2048,
        filler_vocab_size=2048,
        input_seq_len=512,
        num_kv_pairs=8,
        batch_size=args.batch_size,
        seed=args.probe_seed,
        power_a=1.0,
        random_non_queries=True,
        placement_mode="variable",
    )
    positions, targets = _query_positions_and_targets(metadata)
    input_np = np.asarray(inputs)
    labels_np = np.asarray(labels)
    batch_digest = hashlib.sha256(
        np.ascontiguousarray(input_np).tobytes()
        + np.ascontiguousarray(labels_np).tobytes()
    ).hexdigest()

    plain_summary = json.loads((PLAIN_DIR / "summary.json").read_text())
    topo_dir = args.topo_dir.resolve()
    topo_summary = json.loads((topo_dir / "summary.json").read_text())
    mx.random.seed(42)
    plain = ZoologyPlainRoPEMQARLM(config, tie_embeddings=False)
    _plain_shared_hash = _shared_initialization_fingerprint(plain)["sha256"]
    topo, plain_hash, topo_shared_hash, topo_full_hash = _build_model(
        seed=42,
        config=config,
        dt_cap=5.0,
        qk_rms_norm=args.qk_rms_norm,
    )
    topo_full_init_hash = _full_model_fingerprint(topo)
    expected_shared_hash = topo_summary["initialization"]["plain_rope_shared_hash"]
    if plain_hash["sha256"] != expected_shared_hash:
        raise RuntimeError(
            "Reconstructed StateRoute common initialization does not match the saved L512 run"
        )
    if _plain_shared_hash != plain_summary["initialization"]["sha256"]:
        raise RuntimeError(
            "Reconstructed Plain RoPE initialization does not match the saved L512 run"
        )
    if plain_hash["sha256"] != _plain_shared_hash:
        raise RuntimeError("Plain and StateRoute shared step-0 weights differ")

    result = {
        "experiment": "L512 fixed-batch checkpoint activation and gradient trace",
        "training_performed": False,
        "device": str(mx.default_device()),
        "seed": 42,
        "probe": {
            "generator": "generate_zoology_batch(placement_mode='variable')",
            "data_seed": args.probe_seed,
            "batch_size": args.batch_size,
            "seq_len": 512,
            "num_kv_pairs_and_queries": 8,
            "input_and_labels_sha256": batch_digest,
            "query_target_count": int(np.asarray(targets).size),
            "independent_of_training_and_final_holdout": True,
        },
        "checkpoint_steps": args.steps,
        "initialization": {
            "plain_step0_shared_sha256": _plain_shared_hash,
            "topo_step0_shared_sha256": plain_hash["sha256"],
            "saved_run_expected_shared_sha256": expected_shared_hash,
            "shared_hashes_match": True,
            "reconstructed_stateroute_full_init_sha256": topo_full_init_hash["sha256"],
            "saved_stateroute_full_init_sha256": topo_summary["initialization"].get("full_stateroute_hash"),
            "saved_stateroute_full_hash_available": (
                topo_summary["initialization"].get("full_stateroute_hash") is not None
            ),
            "saved_stateroute_full_hash_reproduced": (
                None if topo_summary["initialization"].get("full_stateroute_hash") is None
                else topo_full_init_hash["sha256"]
                == topo_summary["initialization"].get("full_stateroute_hash")
            ),
            "stateroute_initialization_tensor_count": topo_full_init_hash["tensor_count"],
        },
        "run_flags": {
            "qk_rms_norm": args.qk_rms_norm,
            "stateroute_checkpoint_dir": str(topo_dir),
            "L512_stateroute_attention_gate": "learned_sigmoid",
            "L512_stateroute_post_scan_rmsnorm": False,
            "L64_prior_stateroute_attention_gate": "learned_sigmoid (trainer default)",
            "L64_prior_stateroute_post_scan_rmsnorm": False,
            "L64_vs_L512_schedules_matched": False,
            "L1024_stabilized_recipe_gate": "identity",
            "L1024_stabilized_recipe_post_scan_rmsnorm": True,
        },
        "checkpoints": {},
    }

    for step in args.steps:
        plain_path = _load_step(plain, PLAIN_DIR, step, is_plain=True)
        topo_path = _load_step(topo, topo_dir, step, is_plain=False)
        print(f"trace step={step}: running fixed-batch Plain RoPE", flush=True)
        plain_stats = _trace_plain(plain, inputs, positions, targets, metadata)
        print(f"trace step={step}: running fixed-batch StateRoute", flush=True)
        topo_stats = _trace_topo(topo, inputs, positions, targets, metadata)
        result["checkpoints"][str(step)] = {
            "plain_rope_checkpoint": plain_path,
            "stateroute_checkpoint": topo_path,
            "plain_rope": plain_stats,
            "stateroute": topo_stats,
        }
        (output_dir / "trace.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"  Plain acc={plain_stats['train_batch_metrics']['candidate_accuracy_pct']:.3f}% "
            f"Topo acc={topo_stats['train_batch_metrics']['candidate_accuracy_pct']:.3f}% "
            f"L1 Topo attn={topo_stats['layers'][1]['attention_branch_rms']:.3f} "
            f"raw={topo_stats['layers'][1]['attention_raw_rms']:.3f} "
            f"qk={topo_stats['layers'][1]['qk_logit_rms']:.3f}",
            flush=True,
        )
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    print(f"trace={output_dir / 'trace.json'}", flush=True)


if __name__ == "__main__":
    main()
