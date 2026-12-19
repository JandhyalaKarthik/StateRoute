"""Measure SSM output components and router scores in saved MQAR checkpoints.

This is an inference-only probe. It reconstructs each run's fixed 32-example
validation batch, loads the step-8,000 active-SSM checkpoint, and reports raw
SSD scan, D-skip, bypass, and actual/predictive EMA router-score summaries.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import (
    _derive_data_seed,
    _make_model,
    _query_positions_and_targets,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig


def _scalar(value):
    return float(np.asarray(value).item())


def _distribution(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def _component_stats(aux):
    names = (
        "raw_ssd_scan_rms",
        "raw_ssd_scan_token_rms_p99",
        "raw_ssd_scan_token_rms_max",
        "d_skip_rms",
        "d_skip_token_rms_p99",
        "d_skip_token_rms_max",
        "bypass_rms",
        "bypass_token_rms_p99",
        "bypass_token_rms_max",
        "recurrent_scan_plus_d_rms",
        "recurrent_scan_plus_d_token_rms_p99",
        "recurrent_scan_plus_d_token_rms_max",
        "scan_pre_norm_rms",
        "scan_pre_norm_token_rms_p99",
        "scan_pre_norm_token_rms_max",
        "dt_mean",
        "dt_max",
        "B_rms",
        "C_rms",
        "B_head_l2_mean",
        "B_head_l2_p99",
        "B_head_l2_max",
        "C_router_magnitude_mean",
        "C_router_magnitude_p99",
        "C_router_magnitude_max",
        "x_conv_token_rms_p99",
        "A_min",
        "A_mean",
        "A_max",
        "effective_decay_min",
        "effective_decay_p50",
        "effective_decay_p99",
        "effective_decay_max",
        "hidden_state_max_head_frobenius_mean",
        "hidden_state_max_head_frobenius_p99",
        "hidden_state_max_head_frobenius_max",
        "input_drive_max_head_frobenius_mean",
        "input_drive_max_head_frobenius_p99",
        "input_drive_max_head_frobenius_max",
        "reconstructed_scan_rms_error",
        "reconstructed_scan_absmax_error",
        "ssm_branch_rms",
        "attention_branch_rms",
        "ssm_to_attention_branch_rms",
    )
    return {name: _scalar(aux[name]) for name in names}


def _probe_seed(root: Path, seed: int):
    run_dir = root / f"seed{seed}_active_ssm"
    summaries = sorted(run_dir.glob("*_summary.json"))
    if len(summaries) != 1:
        raise FileNotFoundError(f"expected one run summary in {run_dir}, found {len(summaries)}")
    run = json.loads(summaries[0].read_text())
    cfg = run["config"]
    checkpoint = run_dir / Path(run["checkpoint"]).name
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    model_config = StateRoute130MConfig(
        vocab_size=cfg["vocab_size"],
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
        # These are the actual model settings from run(); the graduated metric
        # scope (0,16) is only used to select evaluation queries.
        w_sink=4,
        w_nursery=cfg["input_seq_len"],
        k_max=0,
        tie_word_embeddings=cfg["tie_embeddings"],
        ssm_scale_init=cfg["ssm_scale_init"],
    )
    model = _make_model(
        "stateroute_dense_rope",
        model_config,
        tie_embeddings=cfg["tie_embeddings"],
        ssm_output_scale=cfg["ssm_output_scale"],
        ssm_scale_init=cfg["ssm_scale_init"],
        attention_gate_mode=cfg["attention_gate_mode"],
        attention_gate_constant=cfg["attention_gate_constant"],
        capture_branch_stats=True,
        post_scan_rmsnorm=cfg["post_scan_rmsnorm"],
    )
    # Reproduce any train-time recurrence cap recorded in this run's manifest.
    # Without this, a capped checkpoint would be probed with uncapped dynamics.
    if cfg.get("ssm_dt_cap") is not None:
        for layer in model.layers:
            layer.ssm.dt_cap = float(cfg["ssm_dt_cap"])
    model.load_weights(str(checkpoint))
    model.eval()

    data_seed = _derive_data_seed(cfg["data_seed"], 1, validation=True)
    inputs, _labels, metadata = generate_zoology_batch(
        vocab_size=cfg["vocab_size"],
        task_vocab_size=cfg["task_vocab_size"],
        filler_vocab_size=cfg["filler_vocab_size"],
        input_seq_len=cfg["input_seq_len"],
        num_kv_pairs=cfg["num_kv_pairs"],
        batch_size=cfg["validation_examples"],
        seed=data_seed,
        power_a=cfg["power_a"],
        random_non_queries=cfg["random_non_queries"],
    )
    positions, _targets = _query_positions_and_targets(metadata)
    logits, aux_layers = model(
        input_ids=inputs,
        logits_positions=positions,
        return_aux_info=True,
    )
    needed = []
    stat_names = (
        "raw_ssd_scan_rms", "raw_ssd_scan_token_rms_p99", "raw_ssd_scan_token_rms_max",
        "d_skip_rms", "d_skip_token_rms_p99", "d_skip_token_rms_max",
        "bypass_rms", "bypass_token_rms_p99", "bypass_token_rms_max",
        "recurrent_scan_plus_d_rms", "recurrent_scan_plus_d_token_rms_p99",
        "recurrent_scan_plus_d_token_rms_max", "scan_pre_norm_rms",
        "scan_pre_norm_token_rms_p99", "scan_pre_norm_token_rms_max", "dt_mean",
        "dt_max", "B_rms", "C_rms", "ssm_branch_rms", "attention_branch_rms",
        "ssm_to_attention_branch_rms", "B_head_l2_mean", "B_head_l2_p99",
        "B_head_l2_max", "C_router_magnitude_mean", "C_router_magnitude_p99",
        "C_router_magnitude_max", "x_conv_token_rms_p99", "A_min", "A_mean",
        "A_max", "effective_decay_min", "effective_decay_p50", "effective_decay_p99",
        "effective_decay_max", "hidden_state_max_head_frobenius_mean",
        "hidden_state_max_head_frobenius_p99", "hidden_state_max_head_frobenius_max",
        "input_drive_max_head_frobenius_mean", "input_drive_max_head_frobenius_p99",
        "input_drive_max_head_frobenius_max", "reconstructed_scan_rms_error",
        "reconstructed_scan_absmax_error",
    )
    for aux in aux_layers:
        needed.extend(aux[name] for name in ("router_magnitude", "router_scores", *stat_names))
    mx.eval(logits, *needed)

    prefix_end = int(run["config"]["num_kv_pairs"] * 2)
    seq_len = int(cfg["input_seq_len"])
    layer_results = []
    for layer_idx, aux in enumerate(aux_layers):
        magnitude = np.asarray(aux["router_magnitude"], dtype=np.float64)
        trained_scores = np.asarray(aux["router_scores"], dtype=np.float64)
        predictive_scores_mx, _, _ = model.layers[layer_idx].stationarity.normalize_sequence(
            aux["router_magnitude"], predictive=True
        )
        mx.eval(predictive_scores_mx)
        predictive_scores = np.asarray(predictive_scores_mx, dtype=np.float64)

        query_mask = np.zeros((len(metadata), seq_len), dtype=bool)
        for row, item in enumerate(metadata):
            for query_pos, _key, _value in item["queries"]:
                query_mask[row, query_pos] = True
        filler_mask = (~query_mask) & (np.arange(seq_len)[None, :] >= prefix_end)
        regions = {
            "kv_context_prefix_0_to_31": np.broadcast_to(
                np.arange(seq_len)[None, :] < prefix_end, magnitude.shape
            ),
            "pure_filler_post_context_excluding_query_keys": filler_mask,
            "all_post_context_positions_including_query_keys": np.broadcast_to(
                np.arange(seq_len)[None, :] >= prefix_end, magnitude.shape
            ),
        }
        region_stats = {}
        for region, region_mask in regions.items():
            region_stats[region] = {
                "router_magnitude": _distribution(magnitude[region_mask]),
                "trained_post_update_ema_score": _distribution(trained_scores[region_mask]),
                "predictive_pre_update_ema_score": _distribution(predictive_scores[region_mask]),
            }

        prefix_pred_mean = region_stats["kv_context_prefix_0_to_31"][
            "predictive_pre_update_ema_score"
        ]["mean"]
        tail_pred_mean = region_stats["pure_filler_post_context_excluding_query_keys"][
            "predictive_pre_update_ema_score"
        ]["mean"]
        layer_results.append(
            {
                "layer": layer_idx,
                "components": _component_stats(aux),
                "router_regions": region_stats,
                "predictive_score_prefix_minus_pure_filler_mean": prefix_pred_mean - tail_pred_mean,
                "predictive_score_prefix_to_pure_filler_mean_ratio": (
                    prefix_pred_mean / tail_pred_mean if tail_pred_mean else None
                ),
            }
        )

    return {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "checkpoint_step": 8000,
        "validation_examples": cfg["validation_examples"],
        "validation_data_seed": data_seed,
        "sequence_length": seq_len,
        "context_prefix_length": prefix_end,
        "router_note": (
            "The checkpointed training run used predictive_router_scores=false; "
            "trained_post_update_ema_score reflects that path. "
            "predictive_pre_update_ema_score is recomputed inference-only for comparison."
        ),
        "layers": layer_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        default="from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06",
    )
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06/ssm_scale_decomposition.json",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    args = parser.parse_args()

    root = Path(args.run_root)
    results = {
        "probe": "step-8000 SSM component and router-score decomposition",
        "device": str(mx.default_device()),
        "inference_only": True,
        "runs": [_probe_seed(root, seed) for seed in args.seeds],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"saved={output}")


if __name__ == "__main__":
    main()
