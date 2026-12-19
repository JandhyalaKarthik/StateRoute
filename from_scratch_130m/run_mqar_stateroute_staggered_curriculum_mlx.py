"""Matched dense StateRoute control for the four-stage MQAR curriculum."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import (
    ZoologyPlainRoPEMQARLM,
    _copy_plain_rope_weights,
    _derive_data_seed,
    _make_model,
    _metrics_from_query_logits,
    _query_positions_and_targets,
    _scheduled_learning_rate,
    _shared_initialization_fingerprint,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig


STAGE_BOUNDARIES = [2500, 5000, 8000, 10000]
STAT_NAMES = (
    "ssm_branch_rms",
    "attention_branch_rms",
    "attention_raw_rms",
    "attention_gate_rms",
    "q_projection_rms",
    "k_projection_rms",
    "q_projection_pre_qk_norm_rms",
    "k_projection_pre_qk_norm_rms",
    "v_projection_rms",
    "attended_value_rms",
    "ssm_to_attention_branch_rms",
    "ssm_input_rms",
    "attention_gate_mean",
    "attention_gate_min",
    "attention_gate_max",
    "attention_gate_fraction_below_0_1",
    "attention_gate_fraction_below_0_5",
    "ssm_scale_abs_mean",
    "router_activation_rate",
    "router_magnitude_mean",
    "router_magnitude_p99",
    "router_magnitude_max",
    "B_rms",
    "B_head_l2_mean",
    "B_head_l2_p99",
    "B_head_l2_max",
    "dt_min",
    "dt_mean",
    "dt_p50",
    "dt_p95",
    "dt_p99",
    "dt_max",
    "dt_precap_p99",
    "dt_precap_max",
    "scan_pre_norm_rms",
    "scan_pre_norm_token_rms_p99",
    "scan_pre_norm_token_rms_max",
    "raw_ssd_scan_rms",
    "raw_ssd_scan_token_rms_p99",
    "raw_ssd_scan_token_rms_max",
    "ssm_raw_output_rms",
    "attention_addition_rounded_away_fraction",
)


def _stage(step, num_kv_pairs, boundaries=STAGE_BOUNDARIES):
    fixed_span = 2 * num_kv_pairs
    random_span_1 = 4 * num_kv_pairs
    random_span_2 = 8 * num_kv_pairs
    if step <= boundaries[0]:
        return f"fixed_0_{fixed_span - 1}", "fixed_kv_late_queries", None
    if step <= boundaries[1]:
        return f"randomized_0_{random_span_1 - 1}", "prequery_randomized", random_span_1
    if step <= boundaries[2]:
        return f"randomized_0_{random_span_2 - 1}", "prequery_randomized", random_span_2
    return "staggered_variable", "variable", None


def _loss(model, inputs, targets, positions):
    logits = model(input_ids=inputs, logits_positions=positions)
    safe_targets = mx.maximum(targets, 0)
    target = mx.take_along_axis(logits, safe_targets[..., None], axis=-1).squeeze(-1)
    return mx.mean(mx.logsumexp(logits, axis=-1) - target)


def _build_model(
    seed, config, dt_cap, layer0_ssm_output_scale=1.0, qk_rms_norm=False
):
    random.seed(seed)
    mx.random.seed(seed)
    plain = ZoologyPlainRoPEMQARLM(config, tie_embeddings=False)
    mx.random.seed(seed)
    model = _make_model(
        "stateroute_dense_rope",
        config,
        tie_embeddings=False,
        qk_rms_norm=qk_rms_norm,
        capture_branch_stats=True,
        capture_dt_stats=True,
    )
    for layer in model.layers:
        layer.ssm.dt_cap = float(dt_cap)
    # Keep the branch-scale screen explicit and layer-local. The default model
    # has no trainable LayerScale parameter (ssm_scale_init=None), so this
    # fixed multiplier changes only Layer 0's SSM residual contribution.
    model.layers[0].ssm_output_scale = float(layer0_ssm_output_scale)
    _copy_plain_rope_weights(plain, model)
    plain_hash = _shared_initialization_fingerprint(plain)
    topo_hash = _shared_initialization_fingerprint(model)
    if plain_hash["sha256"] != topo_hash["sha256"]:
        raise RuntimeError("Toporoute shared weights do not match the Plain RoPE initialization")
    full_hash = _full_model_fingerprint(model)
    return model, plain_hash, topo_hash, full_hash


def _full_model_fingerprint(model):
    """Hash every initialized tensor, including StateRoute-only SSM weights."""
    mx.eval(model.parameters())
    digest = hashlib.sha256()
    tensor_count = 0

    def visit(name, node):
        nonlocal tensor_count
        if isinstance(node, dict):
            for key in sorted(node):
                visit(f"{name}.{key}" if name else str(key), node[key])
            return
        if isinstance(node, (list, tuple)):
            for index, value in enumerate(node):
                visit(f"{name}.{index}", value)
            return
        array = np.asarray(node)
        header = json.dumps(
            {"name": name, "shape": array.shape, "dtype": str(array.dtype)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(array.tobytes(order="C"))
        tensor_count += 1

    visit("", model.parameters())
    return {"sha256": digest.hexdigest(), "tensor_count": tensor_count}


def _evaluate(model, *, examples, batch_size, seed, placement_mode, span,
              seq_len, num_kv_pairs):
    totals = {"targets": 0, "correct": 0, "exact": 0, "candidate_nll": 0.0, "full_nll": 0.0}
    stat_sums = [dict() for _ in model.layers]
    dt_clip_counts = [0.0 for _ in model.layers]
    dt_element_counts = [0.0 for _ in model.layers]
    generation_batch = 250
    for start in range(0, examples, generation_batch):
        count = min(generation_batch, examples - start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=2048,
            task_vocab_size=2048,
            filler_vocab_size=2048,
            input_seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            batch_size=count,
            seed=seed + start,
            power_a=1.0,
            random_non_queries=True,
            placement_mode=placement_mode,
            kv_position_span=span,
        )
        for offset in range(0, count, batch_size):
            size = min(batch_size, count - offset)
            batch_meta = metadata[offset : offset + size]
            positions, _targets = _query_positions_and_targets(batch_meta)
            logits, aux = model(
                input_ids=inputs[offset : offset + size],
                logits_positions=positions,
                return_aux_info=True,
            )
            arrays = [a[name] for a in aux for name in STAT_NAMES if name in a]
            arrays += [a[k] for a in aux for k in ("dt_clip_count", "dt_element_count") if k in a]
            mx.eval(logits, *arrays)
            metrics = _metrics_from_query_logits(logits, batch_meta)
            n_targets = metrics["target_count"]
            totals["targets"] += n_targets
            totals["correct"] += metrics["candidate_correct_count"]
            totals["exact"] += metrics["sequence_exact_count"]
            totals["candidate_nll"] += metrics["candidate_ce"] * n_targets
            totals["full_nll"] += metrics["full_vocab_ce"] * n_targets
            for layer_idx, layer_aux in enumerate(aux):
                for name in STAT_NAMES:
                    if name in layer_aux:
                        stat_sums[layer_idx][name] = stat_sums[layer_idx].get(name, 0.0) + float(layer_aux[name].item()) * size
                if "dt_clip_count" in layer_aux:
                    dt_clip_counts[layer_idx] += float(layer_aux["dt_clip_count"].item())
                    dt_element_counts[layer_idx] += float(layer_aux["dt_element_count"].item())

    targets = totals["targets"]
    stats = []
    for layer_idx, layer_sums in enumerate(stat_sums):
        stats.append({
            **{name: value / examples for name, value in layer_sums.items()},
            "dt_clip_fraction": (
                dt_clip_counts[layer_idx] / dt_element_counts[layer_idx]
                if dt_element_counts[layer_idx] else None
            ),
        })
    return {
        "placement_mode": placement_mode,
        "kv_position_span": span,
        "examples": examples,
        "targets": targets,
        "candidate_correct_count": totals["correct"],
        "sequence_exact_count": totals["exact"],
        "candidate_accuracy_pct": 100.0 * totals["correct"] / targets,
        "candidate_ce": totals["candidate_nll"] / targets,
        "full_vocab_ce": totals["full_nll"] / targets,
        "sequence_exact_match_pct": 100.0 * totals["exact"] / examples,
        "branch_stats_by_layer": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--dt-cap", type=float, default=5.0)
    parser.add_argument(
        "--qk-rms-norm",
        action="store_true",
        help="Apply parameter-free per-head RMS normalization to Q and K.",
    )
    parser.add_argument("--layer0-ssm-output-scale", type=float, default=1.0)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-kv-pairs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument(
        "--staggered-final-steps",
        type=int,
        default=2000,
        help="Reserve this many final steps for staggered variable placement.",
    )
    parser.add_argument("--eval-examples", type=int, default=10000)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.steps < 4 or args.warmup_steps < 1 or args.steps <= args.warmup_steps:
        parser.error("steps must exceed warmup-steps >= 1")
    if args.staggered_final_steps < 1 or args.staggered_final_steps >= args.steps:
        parser.error("staggered-final-steps must be in [1, steps)")
    base_steps = args.steps - args.staggered_final_steps
    boundaries = [
        round(base_steps * 0.3125),
        round(base_steps * 0.625),
        base_steps,
        args.steps,
    ]
    if not (0 < boundaries[0] < boundaries[1] < boundaries[2] < boundaries[3]):
        parser.error("steps and staggered-final-steps produce empty curriculum stages")
    if args.eval_examples % 250:
        parser.error("eval-examples must be divisible by 250")
    if args.seq_len < 2 or args.seq_len % 2 or args.num_kv_pairs < 1:
        parser.error("seq-len must be positive and even, and num-kv-pairs must be positive")
    if 8 * args.num_kv_pairs > args.seq_len:
        parser.error("curriculum 8x-pair prefix span must fit within seq-len")
    if not np.isfinite(args.layer0_ssm_output_scale) or args.layer0_ssm_output_scale < 0.0:
        parser.error("layer0-ssm-output-scale must be a finite non-negative number")

    config = StateRoute130MConfig(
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
        w_nursery=args.seq_len,
        k_max=0,
        tie_word_embeddings=False,
    )
    model, plain_hash, topo_hash, full_init_hash = _build_model(
        args.seed,
        config,
        args.dt_cap,
        layer0_ssm_output_scale=args.layer0_ssm_output_scale,
        qk_rms_norm=args.qk_rms_norm,
    )
    model.train()
    optimizer = optim.AdamW(
        learning_rate=args.learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    )
    loss_and_grad = nn.value_and_grad(model, _loss)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    training_csv = output / "training.csv"
    started = time.perf_counter()
    stage_results = []
    fixed_span = 2 * args.num_kv_pairs
    random_span_1 = 4 * args.num_kv_pairs
    random_span_2 = 8 * args.num_kv_pairs
    stage_eval_modes = {
        boundaries[0]: [(f"fixed_0_{fixed_span - 1}", "fixed_kv_late_queries", None), ("staggered_variable", "variable", None)],
        boundaries[1]: [(f"randomized_0_{random_span_1 - 1}", "prequery_randomized", random_span_1), ("staggered_variable", "variable", None)],
        boundaries[2]: [(f"randomized_0_{random_span_2 - 1}", "prequery_randomized", random_span_2), ("randomized_before_first_query", "prequery_randomized", None), ("staggered_variable", "variable", None)],
        boundaries[3]: [
            (f"fixed_0_{fixed_span - 1}", "fixed_kv_late_queries", None),
            (f"randomized_0_{random_span_1 - 1}", "prequery_randomized", random_span_1),
            (f"randomized_0_{random_span_2 - 1}", "prequery_randomized", random_span_2),
            ("randomized_before_first_query", "prequery_randomized", None),
            ("staggered_variable", "variable", None),
        ],
    }
    print(
        f"architecture=stateroute_dense_rope seed={args.seed} steps={args.steps} "
        f"batch={args.batch_size} lr={args.learning_rate} warmup={args.warmup_steps} "
        f"dt_cap={args.dt_cap} k_max=0 "
        f"qk_rms_norm={args.qk_rms_norm} "
        f"seq_len={args.seq_len} pairs={args.num_kv_pairs} "
        f"layer0_ssm_output_scale={args.layer0_ssm_output_scale:g} "
        f"init_from_plain_rope_sha256={plain_hash['sha256']} "
        f"full_init_sha256={full_init_hash['sha256']} "
        f"stages={boundaries} common_hash_match={plain_hash['sha256']==topo_hash['sha256']}",
        flush=True,
    )

    with training_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "stage", "placement", "learning_rate", "train_loss", "elapsed_seconds"])
        writer.writeheader()
        for step in range(1, args.steps + 1):
            stage_name, placement_mode, span = _stage(step, args.num_kv_pairs, boundaries)
            lr = _scheduled_learning_rate(
                step, args.steps, args.warmup_steps, args.learning_rate, "cosine"
            )
            optimizer.learning_rate = lr
            inputs, _labels, metadata = generate_zoology_batch(
                vocab_size=2048,
                task_vocab_size=2048,
                filler_vocab_size=2048,
                input_seq_len=args.seq_len,
                num_kv_pairs=args.num_kv_pairs,
                batch_size=args.batch_size,
                seed=_derive_data_seed(args.seed, step),
                power_a=1.0,
                random_non_queries=True,
                placement_mode=placement_mode,
                kv_position_span=span,
            )
            positions, targets = _query_positions_and_targets(metadata)
            loss, gradients = loss_and_grad(model, inputs, targets, positions)
            gradients, _norm = optim.clip_grad_norm(gradients, max_norm=1.0)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
            loss_value = float(loss.item())
            if not np.isfinite(loss_value):
                raise FloatingPointError(f"non-finite loss at step {step}")
            elapsed = time.perf_counter() - started
            writer.writerow({
                "step": step,
                "stage": stage_name,
                "placement": f"0-{fixed_span - 1}" if placement_mode == "fixed_kv_late_queries" else "staggered" if placement_mode == "variable" else "full-prefix" if span is None else f"0-{span-1}",
                "learning_rate": lr,
                "train_loss": loss_value,
                "elapsed_seconds": elapsed,
            })
            if step % 400 == 0 or step in STAGE_BOUNDARIES:
                handle.flush()
                print(f"step={step}/{args.steps} stage={stage_name} loss={loss_value:.4f} lr={lr:.6g} elapsed={elapsed:.1f}s", flush=True)

            if step in (set(range(2000, args.steps + 1, 2000)) | set(boundaries)):
                checkpoint = checkpoint_dir / f"step{step}.safetensors"
                model.save_weights(str(checkpoint))
            if step in stage_eval_modes:
                model.eval()
                evaluations = []
                for name, eval_mode, eval_span in stage_eval_modes[step]:
                    result = _evaluate(
                        model,
                        examples=args.eval_examples,
                        batch_size=args.batch_size,
                        seed=args.eval_seed,
                        placement_mode=eval_mode,
                        span=eval_span,
                        seq_len=args.seq_len,
                        num_kv_pairs=args.num_kv_pairs,
                    )
                    result["distribution"] = name
                    evaluations.append(result)
                    s0 = result["branch_stats_by_layer"][0]
                    s1 = result["branch_stats_by_layer"][1]
                    print(
                        f"  eval={name} acc={result['candidate_accuracy_pct']:.3f}% "
                        f"CE={result['candidate_ce']:.5f} EM={result['sequence_exact_match_pct']:.3f}% "
                        f"L0 ssm/attn={s0.get('ssm_to_attention_branch_rms',float('nan')):.3f} "
                        f"dt99={s0.get('dt_precap_p99',float('nan')):.3f} clip={s0.get('dt_clip_fraction',float('nan')):.4f} "
                        f"L1 ssm/attn={s1.get('ssm_to_attention_branch_rms',float('nan')):.3f} "
                        f"dt99={s1.get('dt_precap_p99',float('nan')):.3f} clip={s1.get('dt_clip_fraction',float('nan')):.4f}",
                        flush=True,
                    )
                stage_results.append({
                    "step": step,
                    "active_stage": _stage(step, args.num_kv_pairs, boundaries)[0],
                    "evaluations": evaluations,
                })
                (output / "stage_evaluations.json").write_text(json.dumps(stage_results, indent=2) + "\n")
                model.train()

    summary = {
        "benchmark": "Zoology MQAR controlled four-stage curriculum",
        "architecture": "StateRoute dense RoPE, Zone 3 disabled",
        "qk_rms_norm": args.qk_rms_norm,
        "ssm_dt_cap": args.dt_cap,
        "ssm_scale_init": None,
        "ssm_output_scale_by_layer": [float(layer.ssm_output_scale) for layer in model.layers],
        "zone3": {"k_max": 0, "dense_causal_attention": True},
        "config": {
            "vocab_size": 2048,
            "seq_len": args.seq_len,
            "num_kv_pairs": args.num_kv_pairs,
            "num_queries": args.num_kv_pairs,
            "d_model": 128,
            "num_layers": 2,
            "num_heads": 4,
            "intermediate_size": 512,
            "parameters": model.num_parameters(),
        },
        "optimizer": {"name": "MLX AdamW", "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0, "gradient_clip_norm": 1.0, "peak_lr": args.learning_rate, "warmup_steps": args.warmup_steps, "schedule": f"{args.steps}-step cosine", "resets": 0},
        "training": {"seed": args.seed, "data_seed": args.seed, "holdout_seed": args.eval_seed, "batch_size": args.batch_size, "steps": args.steps, "staggered_final_steps": args.staggered_final_steps, "checkpoint_every": 2000, "stage_boundaries": boundaries, "stages": [f"fixed_0_{fixed_span - 1}", f"randomized_0_{random_span_1 - 1}", f"randomized_0_{random_span_2 - 1}", "staggered_variable"]},
        "initialization": {"plain_rope_shared_hash": plain_hash["sha256"], "stateroute_shared_hash": topo_hash["sha256"], "shared_hash_match": plain_hash["sha256"] == topo_hash["sha256"], "full_stateroute_hash": full_init_hash["sha256"], "full_tensor_count": full_init_hash["tensor_count"]},
        "capture_branch_stats": True,
        "capture_dt_stats": True,
        "outputs": {"training_csv": str(training_csv), "stage_evaluations": str(output / "stage_evaluations.json"), "checkpoint_dir": str(checkpoint_dir)},
        "elapsed_seconds": time.perf_counter() - started,
        "stage_results": stage_results,
    }
    print("running canonical final holdout (10,000 sequences / 80,000 queries)", flush=True)
    model.eval()
    final_holdout = _evaluate(
        model,
        examples=10000,
        batch_size=args.batch_size,
        seed=args.eval_seed,
        placement_mode="variable",
        span=None,
        seq_len=args.seq_len,
        num_kv_pairs=args.num_kv_pairs,
    )
    final_holdout.update({
        "holdout_seed": args.eval_seed,
        "qk_rms_norm": args.qk_rms_norm,
        "criterion_accuracy_pct": 71.815,
        "criterion_accuracy_min_hits": 57452,
        "criterion_exact_match_pct": 5.0,
        "criterion_exact_match_min_sequences": 500,
        "accuracy_gate_pass": final_holdout["candidate_accuracy_pct"] >= 71.815,
        "exact_match_gate_pass": final_holdout["sequence_exact_match_pct"] >= 5.0,
    })
    final_holdout["retrieval_gate_pass"] = (
        final_holdout["accuracy_gate_pass"] and final_holdout["exact_match_gate_pass"]
    )
    summary["final_holdout"] = final_holdout
    holdout_path = output / f"final_holdout_seed{args.eval_seed}.json"
    holdout_path.write_text(json.dumps(final_holdout, indent=2) + "\n")
    summary["outputs"]["final_holdout"] = str(holdout_path)
    summary["elapsed_before_final_holdout_seconds"] = summary["elapsed_seconds"]
    summary["elapsed_seconds"] = time.perf_counter() - started
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary={output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
