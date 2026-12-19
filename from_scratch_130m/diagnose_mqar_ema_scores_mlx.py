"""Compare posterior and predictive EMA scores on a saved Zone-3 MQAR model."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from from_scratch_130m.run_mqar_isolation_mlx import ARMS, _fixed_batch
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX, _build_active_mask


def _config():
    return StateRoute130MConfig(
        vocab_size=288,
        d_model=128,
        num_hidden_layers=2,
        num_heads=4,
        d_head=32,
        d_state=16,
        d_conv=4,
        expand=2,
        intermediate_size=128,
        chunk_size=32,
        w_sink=4,
        w_nursery=ARMS["zone3"]["w_nursery"],
        k_max=ARMS["zone3"]["k_max"],
        tau_init=0.5,
        temp=0.5,
        target_density=0.10,
        lambda_dual_init=0.01,
    )


def _predictive_scores(values, beta, eps):
    """Score each sample against the state before incorporating that sample."""
    batch, length = values.shape
    mean = values[:, :1].copy()
    variance = (0.10 * np.abs(mean) + 1e-4) ** 2
    scores = []
    for position in range(length):
        sample = values[:, position : position + 1]
        denominator = np.maximum(
            np.sqrt(variance + eps), 0.10 * np.abs(mean) + 1e-4
        )
        scores.append(np.abs(sample - mean) / denominator)
        residual_pre = sample - mean
        mean_next = beta * mean + (1.0 - beta) * sample
        residual_post = sample - mean_next
        variance = beta * variance + (1.0 - beta) * residual_pre * residual_post
        mean = mean_next
    return np.concatenate(scores, axis=1)


def _target_pairs(inputs, metadata):
    inputs_np = np.asarray(inputs)
    targets = []
    for row, row_meta in enumerate(metadata["batch_meta"]):
        for key, _value, query_key_pos in row_meta["queries"]:
            key_pos = next(
                pos for pos in row_meta["pair_positions"]
                if int(inputs_np[row, pos]) == key
            )
            targets.append(
                {
                    "row": row,
                    "key_pos": key_pos,
                    "value_pos": key_pos + 1,
                    "query_pos": query_key_pos,
                }
            )
    return targets


def _score_stats(scores, targets, threshold):
    keys = np.asarray([scores[t["row"], t["key_pos"]] for t in targets])
    values = np.asarray([scores[t["row"], t["value_pos"]] for t in targets])
    return {
        "target_key_mean_score": float(keys.mean()),
        "target_key_p90_score": float(np.percentile(keys, 90)),
        "target_key_above_threshold_pct": 100.0 * float(np.mean(keys > threshold)),
        "target_value_mean_score": float(values.mean()),
        "target_value_p90_score": float(np.percentile(values, 90)),
        "target_value_above_threshold_pct": 100.0 * float(np.mean(values > threshold)),
    }


def _retention(scores, threshold, targets, config):
    order = np.argsort(-scores, axis=1, kind="stable")
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    query_positions = sorted({t["query_pos"] for t in targets})
    query_active = {}
    for query_pos in query_positions:
        mask = _build_active_mask(
            mx.array(sorted_scores),
            mx.array(order),
            query_pos,
            query_pos + 1,
            config.w_sink,
            config.w_nursery,
            config.k_max,
            mx.array([threshold], dtype=mx.float32),
        )
        mx.eval(mask)
        mask_np = np.asarray(mask[:, 0, :]).astype(bool)
        query_active[query_pos] = [
            set(int(index) for index in order[row][mask_np[row]])
            for row in range(scores.shape[0])
        ]
    return {
        "query_target_key_retention_pct": 100.0 * float(np.mean([
            t["key_pos"] in query_active[t["query_pos"]][t["row"]]
            for t in targets
        ])),
        "query_target_value_retention_pct": 100.0 * float(np.mean([
            t["value_pos"] in query_active[t["query_pos"]][t["row"]]
            for t in targets
        ])),
    }


def diagnose(checkpoint, batch_size=256, seed=42, output=None):
    config = _config()
    np.random.seed(seed)
    torch.manual_seed(seed)
    mx.random.seed(seed)
    model = StateRoute130MCausalLMMLX(config, query_chunk_size=32)
    model.load_weights(str(checkpoint))
    model.eval()
    inputs, labels, metadata = _fixed_batch(
        config, 128, batch_size, 16, 4, seed + 100_003
    )
    logits, _loss, aux = model(
        input_ids=inputs,
        labels=labels,
        target_density=config.target_density,
        return_aux_info=True,
    )
    mx.eval(logits, *[layer["router_magnitude"] for layer in aux])
    targets = _target_pairs(inputs, metadata)
    result = {
        "checkpoint": str(checkpoint),
        "validation_sequences": batch_size,
        "validation_targets": len(targets),
        "beta": 0.95,
        "posterior_score_ceiling": float(np.sqrt(0.95 / 0.05)),
        "layers": [],
    }
    for layer_index, layer_aux in enumerate(aux):
        order = np.asarray(layer_aux["final_key_order"])
        posterior_sorted = np.asarray(layer_aux["sorted_router_scores"])
        posterior = np.empty_like(posterior_sorted)
        posterior[np.arange(batch_size)[:, None], order] = posterior_sorted
        threshold = float(np.asarray(layer_aux["router_threshold"]).reshape(-1)[0])
        raw_magnitude = np.asarray(layer_aux["router_magnitude"])
        predictive = _predictive_scores(raw_magnitude, beta=0.95, eps=1e-5)
        layer_result = {
            "layer": layer_index,
            "threshold": threshold,
            "posterior_max_score": float(posterior.max()),
            "predictive_max_score": float(predictive.max()),
            "posterior": {
                **_score_stats(posterior, targets, threshold),
                **_retention(posterior, threshold, targets, config),
            },
            "predictive_same_threshold": {
                **_score_stats(predictive, targets, threshold),
                **_retention(predictive, threshold, targets, config),
            },
        }
        result["layers"].append(layer_result)
    payload = json.dumps(result, indent=2) + "\n"
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(payload)
    print(payload, end="")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="/private/tmp/stateroute_mlx_isolation/mqar_isolation_zone3.safetensors",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    diagnose(args.checkpoint, batch_size=args.batch_size, seed=args.seed, output=args.output)


if __name__ == "__main__":
    main()
