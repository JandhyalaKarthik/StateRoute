"""Measure learned attention-gate values at Zoology MQAR query positions."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import (
    _make_model,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import _rms_norm


def _make_config():
    return StateRoute130MConfig(
        vocab_size=256,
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
        w_nursery=128,
        k_max=0,
        tie_word_embeddings=False,
        ssm_scale_init=0.1,
    )


def _new_stats():
    return {
        "sum": 0.0,
        "sumsq": 0.0,
        "count": 0,
        "minimum": float("inf"),
        "maximum": float("-inf"),
        "above_one": 0,
        "above_1_25": 0,
        "below_0_5": 0,
        "query_mean_sum": 0.0,
        "query_count": 0,
        "query_mean_minimum": float("inf"),
        "query_mean_maximum": float("-inf"),
    }


def _update_stats(stats, gate_values, per_query_means):
    stats["sum"] += float(gate_values.sum())
    stats["sumsq"] += float(np.square(gate_values).sum())
    stats["count"] += int(gate_values.size)
    stats["minimum"] = min(stats["minimum"], float(gate_values.min()))
    stats["maximum"] = max(stats["maximum"], float(gate_values.max()))
    stats["above_one"] += int((gate_values > 1.0).sum())
    stats["above_1_25"] += int((gate_values > 1.25).sum())
    stats["below_0_5"] += int((gate_values < 0.5).sum())
    stats["query_mean_sum"] += float(per_query_means.sum())
    stats["query_count"] += int(per_query_means.size)
    stats["query_mean_minimum"] = min(
        stats["query_mean_minimum"], float(per_query_means.min())
    )
    stats["query_mean_maximum"] = max(
        stats["query_mean_maximum"], float(per_query_means.max())
    )


def inspect_checkpoint(checkpoint, seed, *, examples, batch_size, eval_seed):
    config = _make_config()
    model = _make_model(
        "stateroute_dense_rope",
        config,
        tie_embeddings=False,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
    )
    model.load_weights(str(checkpoint))
    model.eval()
    stats = [_new_stats() for _ in model.layers]

    for start in range(0, examples, batch_size):
        size = min(batch_size, examples - start)
        inputs, _, metadata = generate_zoology_batch(
            vocab_size=256,
            input_seq_len=128,
            num_kv_pairs=16,
            batch_size=size,
            seed=eval_seed + start,
            random_non_queries=True,
        )
        hidden = model.embed_tokens(inputs)
        for layer_index, layer in enumerate(model.layers):
            x_norm = _rms_norm(hidden, layer.norm.weight, config.rms_norm_eps)
            gate = 1.0 + mx.tanh(layer.gate_proj(x_norm))
            hidden, _ = layer(hidden)
            mx.eval(gate, hidden)
            gate_np = np.asarray(gate)
            query_gate = np.concatenate(
                [
                    gate_np[row, [query[0] for query in item["queries"]], :]
                    for row, item in enumerate(metadata)
                ],
                axis=0,
            )
            _update_stats(
                stats[layer_index],
                query_gate.reshape(-1),
                query_gate.mean(axis=-1),
            )

    layer_results = []
    for layer_index, state in enumerate(stats):
        mean = state["sum"] / state["count"]
        variance = max(0.0, state["sumsq"] / state["count"] - mean * mean)
        layer_results.append(
            {
                "layer": layer_index,
                "query_gate_mean": mean,
                "query_gate_std": variance**0.5,
                "query_gate_min": state["minimum"],
                "query_gate_max": state["maximum"],
                "fraction_gt_1": state["above_one"] / state["count"],
                "fraction_gt_1_25": state["above_1_25"] / state["count"],
                "fraction_lt_0_5": state["below_0_5"] / state["count"],
                "per_query_channel_mean_min": state["query_mean_minimum"],
                "per_query_channel_mean_max": state["query_mean_maximum"],
                "mean_per_query_channel_mean": (
                    state["query_mean_sum"] / state["query_count"]
                ),
            }
        )

    del model
    mx.clear_cache()
    return {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "holdout_examples": examples,
        "query_targets": examples * 16,
        "eval_seed": eval_seed,
        "layers": layer_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-dir",
        default="from_scratch_130m/metrics/zoology_mqar_identity_tanh_native16_lr2e3_warmup300",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=200_042)
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    results = []
    for seed in args.seeds:
        matches = list(metrics_dir.glob(f"*model{seed}_data{seed}*.safetensors"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected one checkpoint for seed {seed} in {metrics_dir}, found {len(matches)}"
            )
        results.append(
            inspect_checkpoint(
                matches[0],
                seed,
                examples=args.examples,
                batch_size=args.batch_size,
                eval_seed=args.eval_seed,
            )
        )
    serialized = json.dumps(results, indent=2)
    print(serialized)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n")


if __name__ == "__main__":
    main()
