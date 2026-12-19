"""Inference-only dt-cap sweep for the matched dense Zoology MQAR checkpoints."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import (
    _derive_data_seed,
    _make_model,
    _metrics_from_query_logits,
    _query_positions_and_targets,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig


CAPS = (2.0, 1.0, 0.5, 0.1, 0.05)
SCOPES = ("l0_only", "both_layers")


def _scalar(value):
    return float(np.asarray(value).item())


def _load_seed(root, seed):
    run_dir = root / f"seed{seed}_active_ssm"
    summaries = sorted(run_dir.glob("*_summary.json"))
    if len(summaries) != 1:
        raise FileNotFoundError(f"expected one run summary in {run_dir}; found {len(summaries)}")
    run = json.loads(summaries[0].read_text())
    cfg = run["config"]
    checkpoint = run_dir / Path(run["checkpoint"]).name
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    config = StateRoute130MConfig(
        vocab_size=cfg["vocab_size"], d_model=128, num_hidden_layers=2,
        num_heads=4, num_kv_heads=4, d_head=32, d_state=16, d_conv=4,
        expand=2, intermediate_size=512, chunk_size=32,
        w_sink=4, w_nursery=cfg["input_seq_len"], k_max=0,
        tie_word_embeddings=cfg["tie_embeddings"],
        ssm_scale_init=cfg["ssm_scale_init"],
    )
    model = _make_model(
        "stateroute_dense_rope", config,
        tie_embeddings=cfg["tie_embeddings"],
        ssm_output_scale=cfg["ssm_output_scale"],
        ssm_scale_init=cfg["ssm_scale_init"],
        attention_gate_mode=cfg["attention_gate_mode"],
        attention_gate_constant=cfg["attention_gate_constant"],
        capture_branch_stats=True,
        post_scan_rmsnorm=cfg["post_scan_rmsnorm"],
    )
    model.load_weights(str(checkpoint))
    model.eval()
    return model, run, checkpoint


def _set_cap(model, cap, scope):
    for layer_idx, layer in enumerate(model.layers):
        layer.ssm.dt_cap = cap if scope == "both_layers" or layer_idx == 0 else None


def _forward(model, inputs, metadata, *, capture):
    positions, _targets = _query_positions_and_targets(metadata)
    if capture:
        logits, aux = model(
            input_ids=inputs,
            logits_positions=positions,
            return_aux_info=True,
        )
        arrays = [logits]
        names = (
            "dt_mean", "dt_max", "raw_ssd_scan_rms", "scan_pre_norm_rms",
            "ssm_branch_rms", "attention_branch_rms", "ssm_to_attention_branch_rms",
        )
        for layer_aux in aux:
            arrays.extend(layer_aux[name] for name in names)
        mx.eval(*arrays)
        metrics = _metrics_from_query_logits(logits, metadata)
        layer_stats = [
            {name: _scalar(layer_aux[name]) for name in names}
            for layer_aux in aux
        ]
        return metrics, layer_stats
    logits = model(input_ids=inputs, logits_positions=positions)
    mx.eval(logits)
    return _metrics_from_query_logits(logits, metadata), None


def _eval_validation(model, cfg, data_seed):
    seed = _derive_data_seed(data_seed, 1, validation=True)
    inputs, _labels, metadata = generate_zoology_batch(
        vocab_size=cfg["vocab_size"],
        task_vocab_size=cfg["task_vocab_size"],
        filler_vocab_size=cfg["filler_vocab_size"],
        input_seq_len=cfg["input_seq_len"],
        num_kv_pairs=cfg["num_kv_pairs"],
        batch_size=cfg["validation_examples"],
        seed=seed,
        power_a=cfg["power_a"],
        random_non_queries=cfg["random_non_queries"],
    )
    metrics, stats = _forward(model, inputs, metadata, capture=True)
    return seed, metrics, stats


def _eval_holdout(model, cfg, seed, examples, batch_size):
    totals = {"examples": 0, "targets": 0, "hits": 0, "exact": 0, "candidate_nll": 0.0}
    for start in range(0, examples, batch_size):
        size = min(batch_size, examples - start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=cfg["vocab_size"],
            task_vocab_size=cfg["task_vocab_size"],
            filler_vocab_size=cfg["filler_vocab_size"],
            input_seq_len=cfg["input_seq_len"],
            num_kv_pairs=cfg["num_kv_pairs"],
            batch_size=size,
            seed=seed + start,
            power_a=cfg["power_a"],
            random_non_queries=cfg["random_non_queries"],
        )
        metrics, _ = _forward(model, inputs, metadata, capture=False)
        totals["examples"] += size
        totals["targets"] += metrics["target_count"]
        totals["hits"] += metrics["candidate_correct_count"]
        totals["exact"] += metrics["sequence_exact_count"]
        totals["candidate_nll"] += metrics["candidate_ce"] * metrics["target_count"]
        mx.clear_cache()
    return {
        "examples": totals["examples"],
        "targets": totals["targets"],
        "candidate_accuracy_pct": 100.0 * totals["hits"] / totals["targets"],
        "candidate_ce": totals["candidate_nll"] / totals["targets"],
        "exact_match_pct": 100.0 * totals["exact"] / totals["examples"],
        "evaluation_seed": seed,
    }


def _sweep_seed(root, seed):
    model, run, checkpoint = _load_seed(root, seed)
    cfg = run["config"]
    validation_seed, baseline_metrics, baseline_stats = _eval_validation(
        model, cfg, cfg["data_seed"]
    )
    results = [{
        "scope": "uncapped",
        "dt_cap": None,
        "candidate_accuracy_pct": baseline_metrics["candidate_accuracy_pct"],
        "candidate_ce": baseline_metrics["candidate_ce"],
        "exact_match_pct": baseline_metrics["sequence_exact_match_pct"],
        "delta_candidate_accuracy_pp": 0.0,
        "layers": baseline_stats,
    }]
    for cap in CAPS:
        for scope in SCOPES:
            _set_cap(model, cap, scope)
            _validation_seed, metrics, stats = _eval_validation(
                model, cfg, cfg["data_seed"]
            )
            results.append({
                "scope": scope,
                "dt_cap": cap,
                "candidate_accuracy_pct": metrics["candidate_accuracy_pct"],
                "candidate_ce": metrics["candidate_ce"],
                "exact_match_pct": metrics["sequence_exact_match_pct"],
                "delta_candidate_accuracy_pp": (
                    metrics["candidate_accuracy_pct"] - baseline_metrics["candidate_accuracy_pct"]
                ),
                "layers": stats,
            })
            mx.clear_cache()
    _set_cap(model, None, "both_layers")
    return {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "validation_data_seed": validation_seed,
        "validation_examples": cfg["validation_examples"],
        "queries_per_example": cfg["num_kv_pairs"],
        "candidate_chance_pct": 100.0 / cfg["num_kv_pairs"],
        "uncapped_candidate_accuracy_pct": baseline_metrics["candidate_accuracy_pct"],
        "uncapped_candidate_ce": baseline_metrics["candidate_ce"],
        "uncapped_exact_match_pct": baseline_metrics["sequence_exact_match_pct"],
        "results": results,
    }


def _choose_common_caps(runs, tolerance_pp):
    selected = {}
    for scope in SCOPES:
        common = []
        for cap in CAPS[::-1]:
            if all(
                next(
                    item for item in run["results"]
                    if item["scope"] == scope and item["dt_cap"] == cap
                )["delta_candidate_accuracy_pp"] >= -tolerance_pp
                for run in runs
            ):
                common.append(cap)
        selected[scope] = min(common) if common else None
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        default="from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06",
    )
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06/dt_cap_sweep.json",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--accuracy-tolerance-pp", type=float, default=2.0)
    parser.add_argument("--holdout-examples", type=int, default=1000)
    parser.add_argument("--holdout-batch-size", type=int, default=125)
    args = parser.parse_args()

    root = Path(args.run_root)
    runs = [_sweep_seed(root, seed) for seed in args.seeds]
    selected_caps = _choose_common_caps(runs, args.accuracy_tolerance_pp)
    holdouts = []
    for run in runs:
        model, summary, checkpoint = _load_seed(root, run["seed"])
        cfg = summary["config"]
        base_seed = 700_000 + run["seed"]
        variants = [("uncapped", None, None, True)]
        candidates = [
            item for item in run["results"]
            if item["scope"] == "l0_only" and item["dt_cap"] is not None
        ]
        passing = [
            item for item in candidates
            if item["delta_candidate_accuracy_pp"] >= -args.accuracy_tolerance_pp
        ]
        if passing:
            selected = min(passing, key=lambda item: item["dt_cap"])
            passed_tolerance = True
        else:
            selected = max(candidates, key=lambda item: item["candidate_accuracy_pct"])
            passed_tolerance = False
        variants.append(("per_seed_l0_only_candidate", selected["dt_cap"], "l0_only", passed_tolerance))
        variants.extend(
            (scope, cap, scope, True)
            for scope, cap in selected_caps.items()
            if cap is not None
        )
        for name, cap, scope, passed in variants:
            _set_cap(model, cap, scope or "both_layers")
            result = _eval_holdout(
                model, cfg, base_seed, args.holdout_examples,
                args.holdout_batch_size,
            )
            holdouts.append({
                "seed": run["seed"], "scope": name, "dt_cap": cap,
                "within_validation_tolerance": passed,
                "checkpoint": str(checkpoint), **result,
            })
        del model
        mx.clear_cache()

    output_data = {
        "probe": "inference-only dt upper-cap counterfactual sweep",
        "device": str(mx.default_device()),
        "inference_only": True,
        "cap_grid": [None, *CAPS],
        "scopes": list(SCOPES),
        "selection_rule": (
            "For each scope, choose the smallest cap that keeps candidate accuracy "
            f"within {args.accuracy_tolerance_pp:g} pp below uncapped on every seed's 32-example validation batch."
        ),
        "selected_common_caps": selected_caps,
        "holdout_protocol": (
            "Fresh 1,000-example holdout, same seed per checkpoint across cap variants; "
            "sequences generated in batches with seed_base + batch_start, matching evaluate_checkpoint."
        ),
        "holdouts": holdouts,
        "runs": runs,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_data, indent=2) + "\n")
    print(json.dumps(output_data, indent=2))
    print(f"saved={output}")


if __name__ == "__main__":
    main()
