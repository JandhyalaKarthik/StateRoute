"""Matched three-seed Stage 2A Zone-3 MQAR experiment on Apple MLX.

Without ``--prepend-bos``, the dense arm reuses the already-trained dense
identity_tanh checkpoints. The other arms train from scratch with identical
data streams and optimizer settings: local-only, random-priority Zone 3 with
successor-span admission, and learned Zone 3 with pre-update causal EMA scores
plus class-balanced anchor BCE. ``--prepend-bos`` selects the BOS-prefixed
protocol; by default it uses one sink token.

For controlled mask-adaptation experiments, ``--warm-start-checkpoint`` loads
the same Dense weights into each sparse arm, and ``--mask-ramp-steps`` gradually
reduces the nursery from 128 to the arm's target size while increasing Zone-3
capacity from zero to its target.
"""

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

from from_scratch_130m.run_zoology_mqar_mlx import (
    _derive_data_seed,
    _metrics,
    _scheduled_learning_rate,
    _masked_loss,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import (
    StateRoute130MCausalLMMLX,
    _build_active_mask,
)


DEFAULT_DENSE_DIR = Path(
    "from_scratch_130m/metrics/zoology_mqar_identity_tanh_native16_lr2e3_warmup300"
)
TASK_VOCAB_SIZE = 256
BOS_TOKEN_ID = TASK_VOCAB_SIZE


def _config(
    arm,
    *,
    ssm_scale_init=0.1,
    prepend_bos=False,
    w_sink=None,
    learned_admission_span=1,
):
    if arm == "dense":
        nursery, k_max, span = 128, 0, 0
    elif arm == "local":
        nursery, k_max, span = 16, 0, 0
    elif arm in {"random", "learned"}:
        nursery, k_max, span = 16, 32, 1
        if arm == "learned":
            if learned_admission_span not in (0, 1):
                raise ValueError("learned_admission_span must be 0 or 1")
            span = learned_admission_span
    else:
        raise ValueError(f"unknown Stage 2A arm: {arm}")
    return StateRoute130MConfig(
        vocab_size=TASK_VOCAB_SIZE + int(prepend_bos),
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
        w_sink=int(prepend_bos) if w_sink is None else int(w_sink),
        w_nursery=nursery,
        k_max=k_max,
        zone3_admission_span=span,
        tau_init=0.5,
        temp=0.5,
        target_density=0.10,
        tie_word_embeddings=False,
        ssm_scale_init=ssm_scale_init,
    )


def _generate_stage2a_batch(*, batch_size, seed, prepend_bos=False):
    """Generate the fixed-length Stage 2A task, optionally prefixed by BOS.

    The base Zoology task uses vocabulary IDs [0, 256). In the BOS variant,
    ID 256 is reserved for a distinct BOS token; it is prepended while the
    final unsupervised filler position is dropped, keeping model input length
    at 128 and preserving every key, value, query, and supervised label.
    """
    inputs, labels, metadata = generate_zoology_batch(
        vocab_size=TASK_VOCAB_SIZE,
        input_seq_len=128,
        num_kv_pairs=16,
        batch_size=batch_size,
        seed=seed,
        random_non_queries=True,
    )
    if not prepend_bos:
        return inputs, labels, metadata

    inputs_np = np.asarray(inputs)
    labels_np = np.asarray(labels)
    if np.any(labels_np[:, -1] != -100):
        raise AssertionError("the final input slot must be unsupervised before BOS prepend")
    bos_column = np.full((batch_size, 1), BOS_TOKEN_ID, dtype=np.int32)
    shifted_inputs = np.concatenate((bos_column, inputs_np[:, :-1]), axis=1)
    ignored_label = np.full((batch_size, 1), -100, dtype=np.int32)
    shifted_labels = np.concatenate((ignored_label, labels_np[:, :-1]), axis=1)
    shifted_metadata = []
    for item in metadata:
        shifted = dict(item)
        shifted["queries"] = [
            (int(pos) + 1, key, value) for pos, key, value in item["queries"]
        ]
        shifted["query_context_positions"] = [
            (int(key_pos) + 1, int(value_pos) + 1)
            for key_pos, value_pos in item["query_context_positions"]
        ]
        shifted_metadata.append(shifted)

    for row, item in enumerate(shifted_metadata):
        query_positions = np.flatnonzero(shifted_labels[row] != -100).tolist()
        expected_positions = [query[0] for query in item["queries"]]
        if query_positions != expected_positions:
            raise AssertionError("BOS prepend shifted query labels inconsistently")
        for pos, key, value in item["queries"]:
            if shifted_inputs[row, pos] != key or shifted_labels[row, pos] != value:
                raise AssertionError("BOS prepend corrupted an MQAR query/target pair")

    return mx.array(shifted_inputs), mx.array(shifted_labels), shifted_metadata


def _router_supervision_masks(
    inputs, metadata, config, *, exclude_position_one_positive=False
):
    """Mark graduated, queried context keys as positive router anchors."""
    shape = tuple(inputs.shape)
    positive = np.zeros(shape, dtype=np.float32)
    eligible = np.zeros(shape, dtype=bool)
    for row, item in enumerate(metadata):
        for (query_pos, _key, _value), (key_pos, value_pos) in zip(
            item["queries"], item["query_context_positions"]
        ):
            nursery_start = max(
                config.w_sink, int(query_pos) - config.w_nursery + 1
            )
            graduated_end = int(query_pos) - config.w_nursery
            if int(value_pos) < config.w_sink or int(value_pos) >= nursery_start:
                continue
            if graduated_end < config.w_sink:
                continue
            eligible[row, config.w_sink : graduated_end + 1] = True
            # Predictive EMA initializes mu[-1] from m[0], so score[0] is
            # exactly zero. With a positive threshold, position 0 cannot be a
            # useful positive routing anchor; do not train the router to admit
            # it as Zone 3. It remains in the eligible negative set.
            if max(config.w_sink, 1) <= int(key_pos) <= graduated_end:
                positive[row, int(key_pos)] = 1.0
    if exclude_position_one_positive and shape[1] > 1:
        # BOS-prefixed probe: position 1 is the first key, immediately after
        # the BOS whose norm seeds the predictive EMA state. Exclude this
        # anchor from both classes so the ablation removes only its BCE term.
        positive[:, 1] = 0.0
        eligible[:, 1] = False
    negative = eligible & (positive == 0.0)
    return (
        mx.array(positive, dtype=mx.float32),
        mx.array(negative.astype(np.float32), dtype=mx.float32),
        int(positive.sum()),
        int(negative.sum()),
    )


def _router_supervision_loss(
    aux_list,
    positive,
    negative,
    positive_count,
    negative_count,
    config,
    layer_weights=None,
):
    """Class-balanced BCE on causal EMA scores at target-key anchor positions."""
    if not aux_list or positive_count == 0 or negative_count == 0:
        return mx.array(0.0, dtype=mx.float32)
    losses = _router_supervision_losses(
        aux_list, positive, negative, positive_count, negative_count, config
    )
    return _weighted_layer_mean(losses, layer_weights)


def _router_supervision_losses(
    aux_list, positive, negative, positive_count, negative_count, config
):
    """Return the existing class-balanced anchor BCE separately per layer."""
    if not aux_list or positive_count == 0 or negative_count == 0:
        return [mx.array(0.0, dtype=mx.float32) for _ in aux_list]
    temperature = max(float(config.temp), 1e-4)
    losses = []
    for aux in aux_list:
        logits = (aux["router_scores"] - aux["router_threshold"]) / temperature
        logits = mx.clip(logits, -20.0, 20.0)
        zeros = mx.zeros_like(logits)
        positive_loss = mx.sum(
            mx.where(positive > 0, mx.logaddexp(zeros, -logits), 0.0)
        ) / positive_count
        negative_loss = mx.sum(
            mx.where(negative > 0, mx.logaddexp(zeros, logits), 0.0)
        ) / negative_count
        losses.append(0.5 * (positive_loss + negative_loss))
    return losses


def _weighted_layer_mean(losses, layer_weights=None):
    if not losses:
        return mx.array(0.0, dtype=mx.float32)
    if layer_weights is None:
        return sum(losses, mx.array(0.0, dtype=mx.float32)) / len(losses)
    if len(layer_weights) != len(losses):
        raise ValueError("router layer weights must have one entry per model layer")
    weights = [float(weight) for weight in layer_weights]
    if any(weight <= 0.0 for weight in weights):
        raise ValueError("router layer weights must be positive")
    return sum(
        (loss * weight for loss, weight in zip(losses, weights)),
        mx.array(0.0, dtype=mx.float32),
    ) / sum(weights)


def _router_pairwise_hard_negative_loss(
    aux, positive, negative, config, *, top_m=16, margin=0.1
):
    """Rank each positive anchor above its row's highest-scoring negatives.

    Indices are a discrete hard-negative selection; gathered score values stay
    differentiable. Rows with fewer than ``top_m`` negatives are safely masked.
    """
    if top_m <= 0:
        raise ValueError("pairwise top_m must be positive")
    scores = aux["router_scores"]
    batch_size, length = scores.shape
    top_m = min(int(top_m), int(length))
    negative_mask = negative > 0
    ranked_candidates = mx.where(negative_mask, scores, -1e9)
    hard_indices = mx.stop_gradient(mx.argsort(ranked_candidates, axis=1)[:, -top_m:])
    hard_scores = mx.take_along_axis(scores, hard_indices, axis=1)
    hard_mask = mx.take_along_axis(negative_mask, hard_indices, axis=1).astype(mx.float32)

    pair_mask = positive[:, :, None] * hard_mask[:, None, :]
    temperature = max(float(config.temp), 1e-4)
    pair_logits = (
        hard_scores[:, None, :] - scores[:, :, None] + float(margin)
    ) / temperature
    pair_losses = mx.logaddexp(mx.zeros_like(pair_logits), pair_logits)
    pair_count = mx.sum(pair_mask)
    return mx.sum(mx.where(pair_mask > 0, pair_losses, 0.0)) / mx.maximum(
        pair_count, 1.0
    )


def _router_training_objective(
    aux_list,
    positive,
    negative,
    positive_count,
    negative_count,
    config,
    *,
    objective="bce",
    layer_weights=None,
    pairwise_top_m=16,
    pairwise_margin=0.1,
    threshold_anchor_weight=0.2,
):
    """Compute the BCE baseline or Layer-0 ranking plus BCE anchor objective."""
    per_layer_bce = _router_supervision_losses(
        aux_list, positive, negative, positive_count, negative_count, config
    )
    bce = _weighted_layer_mean(per_layer_bce, layer_weights)
    pairwise = mx.array(0.0, dtype=mx.float32)
    if objective == "bce" or not aux_list:
        return bce, bce, pairwise
    if objective != "l0_pairwise":
        raise ValueError(f"unknown router objective: {objective}")
    pairwise = _router_pairwise_hard_negative_loss(
        aux_list[0], positive, negative, config,
        top_m=pairwise_top_m, margin=pairwise_margin,
    )
    layer_losses = [pairwise + float(threshold_anchor_weight) * per_layer_bce[0]]
    layer_losses.extend(per_layer_bce[1:])
    return _weighted_layer_mean(layer_losses, layer_weights), bce, pairwise


def _dense_checkpoint(seed, dense_dir):
    candidates = list(dense_dir.glob(f"*model{seed}_data{seed}*_gatemodeidentity_tanh.safetensors"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected one dense identity_tanh checkpoint for seed {seed} in {dense_dir}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _apply_mask_ramp(model, arm, step, ramp_steps, *, dense_nursery=128):
    """Linearly move a warm-started arm from dense context to its final mask."""
    targets = {
        "dense": (128, 0),
        "local": (16, 0),
        "random": (16, 32),
        "learned": (16, 32),
    }
    target_nursery, target_k_max = targets[arm]
    progress = 1.0 if ramp_steps <= 0 else min(1.0, max(0.0, step / ramp_steps))
    nursery = int(round(dense_nursery + progress * (target_nursery - dense_nursery)))
    k_max = int(round(progress * target_k_max))
    if arm == "local":
        k_max = 0
    for layer in model.layers:
        layer.config.w_nursery = nursery
        layer.config.k_max = k_max
    return nursery, k_max


def _make_model(
    arm,
    config,
    *,
    seed,
    capture_attention_stats=False,
    capture_attention_weights=False,
    capture_attention_importance=False,
    route_ce_ste=False,
    mask_bos_attention=False,
):
    mx.random.seed(seed)
    random.seed(seed)
    return StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=32,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=(arm == "learned"),
        zone3_routing_policy=("random" if arm == "random" else "learned"),
        capture_attention_stats=capture_attention_stats,
        capture_attention_weights=capture_attention_weights,
        capture_attention_importance=capture_attention_importance,
        route_ce_ste=route_ce_ste,
        mask_bos_attention=mask_bos_attention,
    )


def _active_masks_original(aux_list, config, *, seq_len):
    """Build per-query active masks and undo score-sorted token ordering."""
    active_by_layer = []
    for aux in aux_list:
        active_sorted = _build_active_mask(
            aux["sorted_router_scores"],
            aux["final_key_order"],
            0,
            seq_len,
            config.w_sink,
            config.w_nursery,
            config.k_max,
            aux["active_threshold"],
            admission_span=config.zone3_admission_span,
        )
        mx.eval(active_sorted)
        sorted_mask = np.asarray(active_sorted).astype(bool)
        order = np.asarray(aux["final_key_order"])
        original_mask = np.zeros_like(sorted_mask)
        np.put_along_axis(
            original_mask,
            np.broadcast_to(order[:, None, :], sorted_mask.shape),
            sorted_mask,
            axis=2,
        )
        active_by_layer.append(original_mask)
    return active_by_layer


def _retention_counts(
    aux_list,
    metadata,
    config,
    active_by_layer,
    *,
    graduated_w_sink=0,
    graduated_w_nursery=16,
):
    layers = len(aux_list)
    per_layer = [
        {"key_kept": 0, "value_kept": 0, "pair_kept": 0, "targets": 0}
        for _ in range(layers)
    ]
    all_layers = {"key_kept": 0, "value_kept": 0, "pair_kept": 0, "targets": 0}
    any_layer = {"key_kept": 0, "value_kept": 0, "pair_kept": 0, "targets": 0}
    graduated = 0
    pair_position_groups = {
        name: {
            "per_layer": [
                {"key_kept": 0, "value_kept": 0, "pair_kept": 0, "targets": 0}
                for _ in range(layers)
            ],
            "all_layers": {"key_kept": 0, "value_kept": 0, "pair_kept": 0, "targets": 0},
            "any_layer": {"key_kept": 0, "value_kept": 0, "pair_kept": 0, "targets": 0},
        }
        for name in ("position0", "boundary_pair", "other_positions")
    }
    if not aux_list:
        return {"graduated_targets": 0}

    for row, item in enumerate(metadata):
        for (query_pos, _key, _value), (key_pos, value_pos) in zip(
            item["queries"], item["query_context_positions"]
        ):
            nursery_start = max(
                graduated_w_sink, int(query_pos) - graduated_w_nursery + 1
            )
            if int(value_pos) < graduated_w_sink or int(value_pos) >= nursery_start:
                continue
            graduated += 1
            groups = []
            if int(key_pos) == 0:
                groups.append(pair_position_groups["position0"])
            if int(key_pos) == config.w_sink:
                groups.append(pair_position_groups["boundary_pair"])
            elif int(key_pos) != 0:
                groups.append(pair_position_groups["other_positions"])
            layer_key, layer_value, layer_pair = [], [], []
            for layer_idx, aux in enumerate(aux_list):
                active_positions = active_by_layer[layer_idx][row, int(query_pos)]
                key_kept = int(active_positions[int(key_pos)])
                value_kept = int(active_positions[int(value_pos)])
                pair_kept = key_kept and value_kept
                row_metric = per_layer[layer_idx]
                row_metric["targets"] += 1
                row_metric["key_kept"] += key_kept
                row_metric["value_kept"] += value_kept
                row_metric["pair_kept"] += int(pair_kept)
                layer_key.append(key_kept)
                layer_value.append(value_kept)
                layer_pair.append(pair_kept)
                for group in groups:
                    group_layer = group["per_layer"][layer_idx]
                    group_layer["targets"] += 1
                    group_layer["key_kept"] += key_kept
                    group_layer["value_kept"] += value_kept
                    group_layer["pair_kept"] += int(pair_kept)
            all_layers["targets"] += 1
            all_layers["key_kept"] += int(all(layer_key))
            all_layers["value_kept"] += int(all(layer_value))
            all_layers["pair_kept"] += int(all(layer_pair))
            any_layer["key_kept"] += int(any(layer_key))
            any_layer["value_kept"] += int(any(layer_value))
            any_layer["pair_kept"] += int(any(layer_pair))
            any_layer["targets"] += 1
            for group in groups:
                for scope, reducer in (("all_layers", all), ("any_layer", any)):
                    for metric, layer_values in (
                        ("key_kept", layer_key),
                        ("value_kept", layer_value),
                        ("pair_kept", layer_pair),
                    ):
                        group[scope][metric] += int(reducer(layer_values))
                    group[scope]["targets"] += 1

    def finalize(item):
        denom = max(1, item["targets"])
        return {
            "targets": item["targets"],
            "key_kept": item["key_kept"],
            "value_kept": item["value_kept"],
            "pair_kept": item["pair_kept"],
            "key_retention_pct": 100.0 * item["key_kept"] / denom,
            "value_retention_pct": 100.0 * item["value_kept"] / denom,
            "pair_retention_pct": 100.0 * item["pair_kept"] / denom,
        }

    return {
        "graduated_targets": graduated,
        "per_layer": [finalize(item) for item in per_layer],
        "all_layers": finalize(all_layers),
        "any_layer": finalize(any_layer),
        "pair_position_groups": {
            name: {
                "per_layer": [finalize(item) for item in stats["per_layer"]],
                "all_layers": finalize(stats["all_layers"]),
                "any_layer": finalize(stats["any_layer"]),
            }
            for name, stats in pair_position_groups.items()
        },
    }


def _router_admission_diagnostics(
    aux_list,
    inputs,
    metadata,
    config,
    active_by_layer,
    *,
    graduated_w_sink=0,
    graduated_w_nursery=16,
):
    """Separate Layer-0 threshold misses from top-k evictions on eval queries."""
    if not aux_list:
        return None
    aux0 = aux_list[0]
    mx.eval(aux0["router_scores"], aux0["router_threshold"])
    scores = np.asarray(aux0["router_scores"])
    threshold = float(np.asarray(aux0["router_threshold"]).reshape(()))
    positive, negative, _, _ = _router_supervision_masks(
        inputs, metadata, config
    )
    positive = np.asarray(positive) > 0
    negative = np.asarray(negative) > 0

    threshold_misses = 0
    rank_eviction_misses = 0
    graduated_targets = 0
    margins = []
    for row in range(len(metadata)):
        if positive[row].any() and negative[row].any():
            margins.append(
                float(np.min(scores[row][positive[row]]) - np.max(scores[row][negative[row]]))
            )
        for (query_pos, _key, _value), (key_pos, value_pos) in zip(
            metadata[row]["queries"], metadata[row]["query_context_positions"]
        ):
            nursery_start = max(
                graduated_w_sink, int(query_pos) - graduated_w_nursery + 1
            )
            if int(value_pos) < graduated_w_sink or int(value_pos) >= nursery_start:
                continue
            graduated_targets += 1
            if active_by_layer[0][row, int(query_pos), int(key_pos)]:
                continue
            if scores[row, int(key_pos)] <= threshold:
                threshold_misses += 1
            else:
                rank_eviction_misses += 1

    misses = threshold_misses + rank_eviction_misses
    return {
        "graduated_key_queries": graduated_targets,
        "threshold_misses": threshold_misses,
        "rank_eviction_misses": rank_eviction_misses,
        "total_key_misses": misses,
        "threshold_miss_pct_of_queries": 100.0 * threshold_misses / max(1, graduated_targets),
        "rank_eviction_miss_pct_of_queries": 100.0 * rank_eviction_misses / max(1, graduated_targets),
        "threshold_miss_pct_of_misses": 100.0 * threshold_misses / max(1, misses),
        "rank_eviction_miss_pct_of_misses": 100.0 * rank_eviction_misses / max(1, misses),
        "threshold": threshold,
        "positive_minus_max_negative_margin": {
            "rows": len(margins),
            "mean": float(np.mean(margins)) if margins else None,
            "median": float(np.median(margins)) if margins else None,
            "positive_fraction": float(np.mean(np.asarray(margins) > 0)) if margins else None,
        },
    }


def evaluate_model(model, arm, config, *, examples, batch_size, seed, prepend_bos=False):
    model.eval()
    totals = {
        "targets": 0,
        "candidate_correct": 0,
        "candidate_nll": 0.0,
        "position0_pair_targets": 0,
        "position0_pair_correct": 0,
        "position0_pair_nll": 0.0,
        "sequence_exact": 0,
        "graduated_targets": 0,
        "graduated_correct": 0,
        "graduated_nll": 0.0,
        "graduated_sequence_exact": 0,
        "graduated_sequences": 0,
        "retention": None,
    }
    retention_layer_sums = None
    retention_all_sums = {key: 0 for key in ("key_kept", "value_kept", "pair_kept", "targets")}
    retention_any_sums = {key: 0 for key in ("key_kept", "value_kept", "pair_kept", "targets")}
    retention_pair_groups = {
        name: {
            scope: (
                [
                    {key: 0 for key in ("key_kept", "value_kept", "pair_kept", "targets")}
                    for _ in range(2)
                ]
                if scope == "per_layer"
                else {key: 0 for key in ("key_kept", "value_kept", "pair_kept", "targets")}
            )
            for scope in ("per_layer", "all_layers", "any_layer")
        }
        for name in ("position0", "boundary_pair", "other_positions")
    }
    router_threshold_misses = 0
    router_rank_eviction_misses = 0
    router_diag_queries = 0
    router_margin_values = []

    for start in range(0, examples, batch_size):
        size = min(batch_size, examples - start)
        inputs, labels, metadata = _generate_stage2a_batch(
            batch_size=size,
            seed=seed + start,
            prepend_bos=prepend_bos,
        )
        logits, aux = model(input_ids=inputs, return_aux_info=True)
        mx.eval(logits)
        active_by_layer = _active_masks_original(aux, config, seq_len=128)
        metrics = _metrics(
            logits,
            labels,
            metadata,
            graduated_w_sink=config.w_sink,
            graduated_w_nursery=16,
        )
        totals["targets"] += metrics["target_count"]
        totals["candidate_correct"] += metrics["candidate_correct_count"]
        totals["candidate_nll"] += metrics["candidate_ce"] * metrics["target_count"]
        pair0_count = metrics["position0_pair_query_count"]
        totals["position0_pair_targets"] += pair0_count
        totals["position0_pair_correct"] += metrics["position0_pair_correct_count"]
        if pair0_count:
            totals["position0_pair_nll"] += (
                metrics["position0_pair_candidate_ce"] * pair0_count
            )
        totals["sequence_exact"] += metrics["sequence_exact_count"]
        totals["graduated_targets"] += metrics["graduated_query_count"]
        totals["graduated_correct"] += metrics["graduated_correct_count"]
        totals["graduated_nll"] += (
            (metrics["graduated_candidate_ce"] or 0.0) * metrics["graduated_query_count"]
        )
        totals["graduated_sequence_exact"] += metrics["graduated_sequence_exact_count"]
        totals["graduated_sequences"] += metrics["graduated_sequence_count"]

        retention = _retention_counts(
            aux,
            metadata,
            config,
            active_by_layer,
            graduated_w_sink=config.w_sink,
            graduated_w_nursery=16,
        )
        if retention["graduated_targets"] != metrics["graduated_query_count"]:
            raise AssertionError("retention and graduated-query metric scopes disagree")
        if arm == "learned":
            diag = _router_admission_diagnostics(
                aux,
                inputs,
                metadata,
                config,
                active_by_layer,
                graduated_w_sink=config.w_sink,
                graduated_w_nursery=16,
            )
            expected_l0_misses = (
                retention["per_layer"][0]["targets"]
                - retention["per_layer"][0]["key_kept"]
            )
            if diag["total_key_misses"] != expected_l0_misses:
                raise AssertionError(
                    "Layer-0 threshold/rank miss split does not match measured key retention"
                )
            router_threshold_misses += diag["threshold_misses"]
            router_rank_eviction_misses += diag["rank_eviction_misses"]
            router_diag_queries += diag["graduated_key_queries"]
            # The margin statistic is per sequence, so weight it by the number
            # of examples in this batch rather than retaining tensor objects.
            margin = diag["positive_minus_max_negative_margin"]["mean"]
            if margin is not None:
                router_margin_values.append((margin, size))
        if retention_layer_sums is None:
            retention_layer_sums = [
                {key: 0 for key in ("key_kept", "value_kept", "pair_kept", "targets")}
                for _ in retention["per_layer"]
            ]
        for layer_idx, layer in enumerate(retention["per_layer"]):
            for key in retention_layer_sums[layer_idx]:
                if key == "targets":
                    retention_layer_sums[layer_idx][key] += layer["targets"]
                else:
                    retention_layer_sums[layer_idx][key] += round(
                        layer[f"{key.removesuffix('_kept')}_retention_pct"]
                        * layer["targets"] / 100.0
                    )
        for metric, source in (
            ("key_kept", "key_retention_pct"),
            ("value_kept", "value_retention_pct"),
            ("pair_kept", "pair_retention_pct"),
        ):
            retention_all_sums[metric] += round(
                retention["all_layers"][source] * retention["all_layers"]["targets"] / 100.0
            )
        retention_all_sums["targets"] += retention["all_layers"]["targets"]
        for metric, source in (
            ("key_kept", "key_retention_pct"),
            ("value_kept", "value_retention_pct"),
            ("pair_kept", "pair_retention_pct"),
        ):
            retention_any_sums[metric] += round(
                retention["any_layer"][source] * retention["any_layer"]["targets"] / 100.0
            )
        retention_any_sums["targets"] += retention["any_layer"]["targets"]
        for name, group_stats in retention["pair_position_groups"].items():
            for scope in ("per_layer", "all_layers", "any_layer"):
                sources = group_stats[scope]
                destinations = retention_pair_groups[name][scope]
                if scope == "per_layer":
                    for layer_idx, source in enumerate(sources):
                        for key in destinations[layer_idx]:
                            destinations[layer_idx][key] += source[key]
                else:
                    for key in destinations:
                        destinations[key] += sources[key]

    def pct(count, denom):
        return 100.0 * count / max(1, denom)

    def finalize_retention(item):
        denom = max(1, item["targets"])
        return {
            "targets": item["targets"],
            "key_retention_pct": pct(item["key_kept"], denom),
            "value_retention_pct": pct(item["value_kept"], denom),
            "pair_retention_pct": pct(item["pair_kept"], denom),
        }

    def finalize_pair_group(item):
        return {
            "per_layer": [finalize_retention(layer) for layer in item["per_layer"]],
            "all_layers": finalize_retention(item["all_layers"]),
            "any_layer": finalize_retention(item["any_layer"]),
        }

    router_misses = router_threshold_misses + router_rank_eviction_misses
    router_diagnostics = None
    if arm == "learned":
        margins = [value for value, _weight in router_margin_values]
        weights = [weight for _value, weight in router_margin_values]
        router_diagnostics = {
            "graduated_key_queries": router_diag_queries,
            "threshold_misses": router_threshold_misses,
            "rank_eviction_misses": router_rank_eviction_misses,
            "total_key_misses": router_misses,
            "threshold_miss_pct_of_queries": 100.0 * router_threshold_misses / max(1, router_diag_queries),
            "rank_eviction_miss_pct_of_queries": 100.0 * router_rank_eviction_misses / max(1, router_diag_queries),
            "threshold_miss_pct_of_misses": 100.0 * router_threshold_misses / max(1, router_misses),
            "rank_eviction_miss_pct_of_misses": 100.0 * router_rank_eviction_misses / max(1, router_misses),
            "positive_minus_max_negative_margin": {
                "mean": (
                    float(np.average(margins, weights=weights)) if margins else None
                ),
                "median_of_batch_means": float(np.median(margins)) if margins else None,
                "batches": len(margins),
            },
        }
    return {
        "arm": arm,
        "evaluation_examples": examples,
        "evaluation_targets": totals["targets"],
        "candidate_chance_pct": 6.25,
        "candidate_accuracy_pct": pct(totals["candidate_correct"], totals["targets"]),
        "candidate_ce": totals["candidate_nll"] / max(1, totals["targets"]),
        "position0_pair_query_count": totals["position0_pair_targets"],
        "position0_pair_candidate_accuracy_pct": pct(
            totals["position0_pair_correct"], totals["position0_pair_targets"]
        ),
        "position0_pair_candidate_ce": (
            totals["position0_pair_nll"] / totals["position0_pair_targets"]
            if totals["position0_pair_targets"]
            else None
        ),
        "sequence_exact_match_pct": pct(totals["sequence_exact"], examples),
        "graduated_query_count": totals["graduated_targets"],
        "graduated_candidate_accuracy_pct": pct(
            totals["graduated_correct"], totals["graduated_targets"]
        ),
        "graduated_candidate_ce": totals["graduated_nll"] / max(1, totals["graduated_targets"]),
        "graduated_sequence_exact_match_pct": pct(
            totals["graduated_sequence_exact"], totals["graduated_sequences"]
        ),
        "graduated_sequence_count": totals["graduated_sequences"],
        "retention": {
            "per_layer": [finalize_retention(item) for item in (retention_layer_sums or [])],
            "all_layers": finalize_retention(retention_all_sums),
            "any_layer": finalize_retention(retention_any_sums),
            "pair_position_groups": {
                name: finalize_pair_group(stats)
                for name, stats in retention_pair_groups.items()
            },
        },
        "router_admission_diagnostics": router_diagnostics,
    }


def _aggregate_metrics(
    model, inputs, labels, metadata, *, batch_size, graduated_w_sink=0
):
    totals = {
        "examples": 0,
        "targets": 0,
        "candidate_correct": 0,
        "candidate_nll": 0.0,
        "sequence_exact": 0,
        "graduated_targets": 0,
        "graduated_correct": 0,
        "graduated_nll": 0.0,
        "graduated_sequence_exact": 0,
        "graduated_sequences": 0,
    }
    for start in range(0, int(inputs.shape[0]), batch_size):
        end = min(int(inputs.shape[0]), start + batch_size)
        logits = model(input_ids=inputs[start:end])
        mx.eval(logits)
        metrics = _metrics(
            logits,
            labels[start:end],
            metadata[start:end],
            graduated_w_sink=graduated_w_sink,
            graduated_w_nursery=16,
        )
        n_targets = metrics["target_count"]
        n_graduated = metrics["graduated_query_count"]
        totals["examples"] += end - start
        totals["targets"] += n_targets
        totals["candidate_correct"] += metrics["candidate_correct_count"]
        totals["candidate_nll"] += metrics["candidate_ce"] * n_targets
        totals["sequence_exact"] += metrics["sequence_exact_count"]
        totals["graduated_targets"] += n_graduated
        totals["graduated_correct"] += metrics["graduated_correct_count"]
        totals["graduated_nll"] += (metrics["graduated_candidate_ce"] or 0.0) * n_graduated
        totals["graduated_sequence_exact"] += metrics["graduated_sequence_exact_count"]
        totals["graduated_sequences"] += metrics["graduated_sequence_count"]

    return {
        "candidate_accuracy_pct": 100.0 * totals["candidate_correct"] / max(1, totals["targets"]),
        "candidate_ce": totals["candidate_nll"] / max(1, totals["targets"]),
        "sequence_exact_match_pct": 100.0 * totals["sequence_exact"] / max(1, totals["examples"]),
        "graduated_candidate_accuracy_pct": 100.0 * totals["graduated_correct"] / max(1, totals["graduated_targets"]),
        "graduated_candidate_ce": totals["graduated_nll"] / max(1, totals["graduated_targets"]),
        "graduated_sequence_exact_match_pct": 100.0 * totals["graduated_sequence_exact"] / max(1, totals["graduated_sequences"]),
    }


def train_arm(
    arm,
    *,
    seed,
    steps,
    batch_size,
    eval_every,
    learning_rate,
    warmup_steps,
    val_examples,
    val_batch_size,
    router_loss_weight,
    output_dir,
    prepend_bos=False,
    w_sink=None,
    mask_bos_attention=False,
    route_ce_ste=False,
    exclude_position_one_positive=False,
    warm_start_checkpoint=None,
    mask_ramp_steps=0,
    router_layer_weights=None,
    learned_admission_span=1,
    router_objective="bce",
    router_pairwise_top_m=16,
    router_pairwise_margin=0.1,
    router_threshold_anchor_weight=0.2,
):
    config = _config(
        arm,
        prepend_bos=prepend_bos,
        w_sink=w_sink,
        learned_admission_span=learned_admission_span,
    )
    mx.random.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = _make_model(
        arm,
        config,
        seed=seed,
        route_ce_ste=(route_ce_ste and arm == "learned"),
        mask_bos_attention=mask_bos_attention,
    ).train()
    if warm_start_checkpoint is not None:
        model.load_weights(str(warm_start_checkpoint))
        _apply_mask_ramp(model, arm, 0, mask_ramp_steps)
    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    )

    def loss_fn(current_model, input_ids, labels, metadata):
        logits, aux = current_model(input_ids=input_ids, return_aux_info=True)
        loss = _masked_loss(logits, labels)
        if arm == "learned":
            positive, negative, positive_count, negative_count = _router_supervision_masks(
                input_ids,
                metadata,
                config,
                exclude_position_one_positive=exclude_position_one_positive,
            )
            route_loss, _route_bce, _route_pairwise = _router_training_objective(
                aux,
                positive,
                negative,
                positive_count,
                negative_count,
                config,
                objective=router_objective,
                layer_weights=router_layer_weights,
                pairwise_top_m=router_pairwise_top_m,
                pairwise_margin=router_pairwise_margin,
                threshold_anchor_weight=router_threshold_anchor_weight,
            )
            loss = loss + router_loss_weight * route_loss
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    val_inputs, val_labels, val_metadata = _generate_stage2a_batch(
        batch_size=val_examples,
        seed=_derive_data_seed(seed, 1, validation=True),
        prepend_bos=prepend_bos,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_name = f"zoology_mqar_stage2a_{arm}_model{seed}_data{seed}"
    csv_path = output / f"{run_name}.csv"
    checkpoint_path = output / f"{run_name}.safetensors"
    started = time.perf_counter()
    with csv_path.open("w", newline="") as handle:
        fields = [
            "step", "learning_rate", "optimization_loss", "train_lm_ce",
            "train_router_bce", "train_router_pairwise", "train_router_objective",
            "router_loss_weight", "train_grad_norm",
            "train_layer0_tau", "train_layer1_tau",
            "train_layer0_gate_mean", "train_layer1_gate_mean",
            "train_layer0_ssm_scale_mean", "train_layer1_ssm_scale_mean",
            "train_layer0_pair_retention_pct", "train_layer1_pair_retention_pct",
            "train_layer0_nonboundary_pair_retention_pct",
            "train_layer1_nonboundary_pair_retention_pct",
            "mask_w_nursery", "mask_k_max",
            "train_candidate_accuracy_pct",
            "train_graduated_accuracy_pct", "train_sequence_exact_match_pct",
            "val_candidate_ce", "val_candidate_accuracy_pct",
            "val_graduated_candidate_ce", "val_graduated_candidate_accuracy_pct",
            "val_sequence_exact_match_pct", "val_graduated_sequence_exact_match_pct",
            "elapsed_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            mask_w_nursery, mask_k_max = _apply_mask_ramp(
                model,
                arm,
                step,
                mask_ramp_steps if warm_start_checkpoint is not None else 0,
            )
            lr = _scheduled_learning_rate(step, steps, warmup_steps, learning_rate, "cosine")
            optimizer.learning_rate = lr
            inputs, labels, metadata = _generate_stage2a_batch(
                batch_size=batch_size,
                seed=_derive_data_seed(seed, step),
                prepend_bos=prepend_bos,
            )
            loss, gradients = loss_and_grad(model, inputs, labels, metadata)
            gradients, grad_norm = optim.clip_grad_norm(gradients, max_norm=1.0)
            optimizer.update(model, gradients)
            should_log = step == 1 or step % eval_every == 0 or step == steps
            if should_log:
                mx.eval(loss, grad_norm, model.parameters(), optimizer.state)
                optimization_loss = float(loss.item())
                if not math.isfinite(optimization_loss):
                    raise FloatingPointError(f"non-finite {arm} loss at step {step}")
                model.eval()
                train_logits, train_aux = model(input_ids=inputs, return_aux_info=True)
                train_lm_ce = _masked_loss(train_logits, labels)
                if arm == "learned":
                    positive, negative, positive_count, negative_count = _router_supervision_masks(
                        inputs,
                        metadata,
                        config,
                        exclude_position_one_positive=exclude_position_one_positive,
                    )
                    train_router_objective, train_router_bce, train_router_pairwise = _router_training_objective(
                        train_aux,
                        positive,
                        negative,
                        positive_count,
                        negative_count,
                        config,
                        objective=router_objective,
                        layer_weights=router_layer_weights,
                        pairwise_top_m=router_pairwise_top_m,
                        pairwise_margin=router_pairwise_margin,
                        threshold_anchor_weight=router_threshold_anchor_weight,
                    )
                else:
                    train_router_bce = mx.array(0.0, dtype=mx.float32)
                    train_router_pairwise = mx.array(0.0, dtype=mx.float32)
                    train_router_objective = mx.array(0.0, dtype=mx.float32)
                mx.eval(
                    train_logits, train_lm_ce, train_router_bce,
                    train_router_pairwise, train_router_objective,
                )
                train_active_by_layer = _active_masks_original(
                    train_aux, config, seq_len=int(inputs.shape[1])
                )
                train_retention = _retention_counts(
                    train_aux,
                    metadata,
                    config,
                    train_active_by_layer,
                    graduated_w_sink=config.w_sink,
                    graduated_w_nursery=16,
                )
                mx.eval(
                    *[
                        train_aux[layer][field]
                        for layer in range(len(train_aux))
                        for field in (
                            "router_threshold",
                            "attention_gate_mean",
                            "ssm_scale_mean",
                        )
                    ]
                )
                train_metrics = _metrics(
                    train_logits,
                    labels,
                    metadata,
                    graduated_w_sink=config.w_sink,
                    graduated_w_nursery=16,
                )
                val_metrics = _aggregate_metrics(
                    model,
                    val_inputs,
                    val_labels,
                    val_metadata,
                    batch_size=val_batch_size,
                    graduated_w_sink=config.w_sink,
                )
                model.train()
                elapsed = time.perf_counter() - started
                row = {
                    "step": step,
                    "learning_rate": lr,
                    "optimization_loss": optimization_loss,
                    "train_lm_ce": float(train_lm_ce.item()),
                    "train_router_bce": float(train_router_bce.item()),
                    "train_router_pairwise": float(train_router_pairwise.item()),
                    "train_router_objective": float(train_router_objective.item()),
                    "router_loss_weight": router_loss_weight if arm == "learned" else 0.0,
                    "train_grad_norm": float(grad_norm.item()),
                    "train_layer0_tau": float(train_aux[0]["router_threshold"].item()),
                    "train_layer1_tau": float(train_aux[1]["router_threshold"].item()),
                    "train_layer0_gate_mean": float(train_aux[0]["attention_gate_mean"].item()),
                    "train_layer1_gate_mean": float(train_aux[1]["attention_gate_mean"].item()),
                    "train_layer0_ssm_scale_mean": float(train_aux[0]["ssm_scale_mean"].item()),
                    "train_layer1_ssm_scale_mean": float(train_aux[1]["ssm_scale_mean"].item()),
                    "train_layer0_pair_retention_pct": train_retention["per_layer"][0]["pair_retention_pct"],
                    "train_layer1_pair_retention_pct": train_retention["per_layer"][1]["pair_retention_pct"],
                    "train_layer0_nonboundary_pair_retention_pct": train_retention["pair_position_groups"]["other_positions"]["per_layer"][0]["pair_retention_pct"],
                    "train_layer1_nonboundary_pair_retention_pct": train_retention["pair_position_groups"]["other_positions"]["per_layer"][1]["pair_retention_pct"],
                    "mask_w_nursery": mask_w_nursery,
                    "mask_k_max": mask_k_max,
                    "train_candidate_accuracy_pct": train_metrics["candidate_accuracy_pct"],
                    "train_graduated_accuracy_pct": train_metrics["graduated_candidate_accuracy_pct"],
                    "train_sequence_exact_match_pct": train_metrics["sequence_exact_match_pct"],
                    "val_candidate_ce": val_metrics["candidate_ce"],
                    "val_candidate_accuracy_pct": val_metrics["candidate_accuracy_pct"],
                    "val_graduated_candidate_ce": val_metrics["graduated_candidate_ce"],
                    "val_graduated_candidate_accuracy_pct": val_metrics["graduated_candidate_accuracy_pct"],
                    "val_sequence_exact_match_pct": val_metrics["sequence_exact_match_pct"],
                    "val_graduated_sequence_exact_match_pct": val_metrics["graduated_sequence_exact_match_pct"],
                    "elapsed_seconds": elapsed,
                }
                writer.writerow(row)
                handle.flush()
                print(
                    f"arm={arm} seed={seed} step={step}/{steps} loss={optimization_loss:.5f} "
                    f"val_candidate={val_metrics['candidate_accuracy_pct']:.2f}% "
                    f"val_graduated={val_metrics['graduated_candidate_accuracy_pct']:.2f}% "
                    f"val_grad_em={val_metrics['graduated_sequence_exact_match_pct']:.2f}% "
                    f"grad_norm={float(grad_norm.item()):.4f} elapsed={elapsed:.1f}s",
                    flush=True,
                )
            else:
                mx.eval(loss, model.parameters(), optimizer.state)
    model.save_weights(str(checkpoint_path))
    return model, checkpoint_path, csv_path


def run(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    all_arms = ["dense", "local", "random", "learned"]
    for seed in args.seeds:
        for arm in all_arms:
            if arm not in args.arms:
                continue
            config = _config(
                arm,
                prepend_bos=args.prepend_bos,
                w_sink=args.w_sink,
                learned_admission_span=args.learned_admission_span,
            )
            if args.eval_only:
                if arm == "dense" and not args.prepend_bos:
                    checkpoint = _dense_checkpoint(seed, Path(args.dense_dir))
                else:
                    checkpoint = output_dir / f"zoology_mqar_stage2a_{arm}_model{seed}_data{seed}.safetensors"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"missing Stage 2A checkpoint: {checkpoint}")
                model = _make_model(
                    arm, config, seed=seed,
                    route_ce_ste=(args.route_ce_ste and arm == "learned"),
                    mask_bos_attention=args.mask_bos_attention,
                )
                model.load_weights(str(checkpoint))
                model.eval()
                train_metrics_path = None
                print(f"arm={arm} seed={seed} evaluating_checkpoint={checkpoint}", flush=True)
            elif (
                arm == "dense"
                and not args.prepend_bos
                and args.warm_start_checkpoint is None
            ):
                checkpoint = _dense_checkpoint(seed, Path(args.dense_dir))
                model = _make_model(
                    arm, config, seed=seed,
                    route_ce_ste=(args.route_ce_ste and arm == "learned"),
                    mask_bos_attention=args.mask_bos_attention,
                )
                model.load_weights(str(checkpoint))
                model.eval()
                train_metrics_path = None
                print(f"arm=dense seed={seed} reusing_checkpoint={checkpoint}", flush=True)
            else:
                model, checkpoint, train_metrics_path = train_arm(
                    arm,
                    seed=seed,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    eval_every=args.eval_every,
                    learning_rate=args.learning_rate,
                    warmup_steps=args.warmup_steps,
                    val_examples=args.val_examples,
                    val_batch_size=args.val_batch_size,
                    router_loss_weight=args.router_loss_weight,
                    output_dir=output_dir,
                    prepend_bos=args.prepend_bos,
                    w_sink=args.w_sink,
                    mask_bos_attention=args.mask_bos_attention,
                    route_ce_ste=args.route_ce_ste,
                    exclude_position_one_positive=args.exclude_position_one_positive,
                    warm_start_checkpoint=(
                        Path(args.warm_start_checkpoint.format(seed=seed))
                        if args.warm_start_checkpoint
                        else None
                    ),
                    mask_ramp_steps=args.mask_ramp_steps,
                    router_layer_weights=args.router_layer_weights,
                    learned_admission_span=args.learned_admission_span,
                    router_objective=args.router_objective,
                    router_pairwise_top_m=args.router_pairwise_top_m,
                    router_pairwise_margin=args.router_pairwise_margin,
                    router_threshold_anchor_weight=args.router_threshold_anchor_weight,
                )
            evaluation = evaluate_model(
                model,
                arm,
                config,
                examples=args.eval_examples,
                batch_size=args.eval_batch_size,
                seed=args.eval_seed,
                prepend_bos=args.prepend_bos,
            )
            record = {
                **evaluation,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "training_metrics_csv": str(train_metrics_path) if train_metrics_path else None,
                "config": {
                    "vocab_size": config.vocab_size,
                    "task_vocab_size": TASK_VOCAB_SIZE,
                    "bos_token_id": BOS_TOKEN_ID if args.prepend_bos else None,
                    "mask_bos_attention": args.mask_bos_attention,
                    "route_ce_ste": bool(args.route_ce_ste and arm == "learned"),
                    "exclude_position_one_positive": bool(
                        args.exclude_position_one_positive and arm == "learned"
                    ),
                    "seq_len": 128,
                    "num_kv_pairs": 16,
                    "num_queries": 16,
                    "w_sink": config.w_sink,
                    "w_nursery": config.w_nursery,
                    "k_max": config.k_max,
                    "admission_span": config.zone3_admission_span,
                    "routing_policy": (
                        "random_priority" if arm == "random"
                        else "ema_threshold" if arm == "learned"
                        else "disabled"
                    ),
                    "predictive_ema_scores": arm == "learned",
                    "router_loss": (
                        "layer0_hard_negative_pairwise_plus_bce_anchor_layer1_bce"
                        if arm == "learned" and args.router_objective == "l0_pairwise"
                        else "class_balanced_target_key_anchor_bce" if arm == "learned"
                        else None
                    ),
                    "router_loss_weight": args.router_loss_weight if arm == "learned" else 0.0,
                    "router_objective": args.router_objective if arm == "learned" else None,
                    "router_pairwise_top_m": (
                        args.router_pairwise_top_m if arm == "learned" and args.router_objective == "l0_pairwise" else None
                    ),
                    "router_pairwise_margin": (
                        args.router_pairwise_margin if arm == "learned" and args.router_objective == "l0_pairwise" else None
                    ),
                    "router_threshold_anchor_weight": (
                        args.router_threshold_anchor_weight if arm == "learned" and args.router_objective == "l0_pairwise" else None
                    ),
                    "router_layer_weights": (
                        args.router_layer_weights if arm == "learned" else None
                    ),
                    "attention_gate_mode": "identity_tanh",
                    "ssm_scale_init": 0.1,
                    "learning_rate": (
                        args.learning_rate
                        if arm != "dense"
                        or args.prepend_bos
                        or args.warm_start_checkpoint is not None
                        else None
                    ),
                    "warmup_steps": (
                        args.warmup_steps
                        if arm != "dense"
                        or args.prepend_bos
                        or args.warm_start_checkpoint is not None
                        else None
                    ),
                    "training_steps": (
                        args.steps
                        if arm != "dense"
                        or args.prepend_bos
                        or args.warm_start_checkpoint is not None
                        else 8000
                    ),
                    "warm_start_checkpoint": (
                        args.warm_start_checkpoint.format(seed=seed)
                        if args.warm_start_checkpoint
                        else None
                    ),
                    "mask_ramp_steps": (
                        args.mask_ramp_steps
                        if args.warm_start_checkpoint
                        else 0
                    ),
                },
            }
            result_suffix = "_retention_refresh" if args.eval_only else ""
            result_path = output_dir / f"zoology_mqar_stage2a_{arm}_seed{seed}_holdout{result_suffix}.json"
            result_path.write_text(json.dumps(record, indent=2) + "\n")
            results.append(record)
            print(json.dumps(record, indent=2), flush=True)
            del model
            mx.clear_cache()

    aggregate = {}
    for arm in all_arms:
        selected = [item for item in results if item["arm"] == arm]
        if not selected:
            continue
        fields = (
            "candidate_accuracy_pct",
            "candidate_ce",
            "sequence_exact_match_pct",
            "graduated_candidate_accuracy_pct",
            "graduated_candidate_ce",
            "graduated_sequence_exact_match_pct",
        )
        aggregate[arm] = {
            "seeds": [item["seed"] for item in selected],
            **{
                metric: {
                    "per_seed": [item[metric] for item in selected],
                    "mean": float(np.mean([item[metric] for item in selected])),
                    "std_population": float(np.std([item[metric] for item in selected])),
                }
                for metric in fields
            },
            "per_seed_retention": [item["retention"] for item in selected],
        }
    learned_by_seed = {
        item["seed"]: item for item in results if item["arm"] == "learned"
    }
    dense_by_seed = {item["seed"]: item for item in results if item["arm"] == "dense"}
    local_by_seed = {item["seed"]: item for item in results if item["arm"] == "local"}
    random_by_seed = {item["seed"]: item for item in results if item["arm"] == "random"}
    complete_four_arm_comparison = all(
        seed in learned_by_seed
        and seed in dense_by_seed
        and seed in local_by_seed
        and seed in random_by_seed
        for seed in args.seeds
    )
    complete_three_arm_comparison = all(
        seed in learned_by_seed and seed in local_by_seed and seed in random_by_seed
        for seed in args.seeds
    )
    retention_pass = len(learned_by_seed) == len(args.seeds) and all(
        learned_by_seed[seed]["retention"]["all_layers"]["pair_retention_pct"] > 90.0
        for seed in args.seeds
    )
    any_layer_retention_pass = len(learned_by_seed) == len(args.seeds) and all(
        learned_by_seed[seed]["retention"]["any_layer"]["pair_retention_pct"] > 90.0
        for seed in args.seeds
    )
    graduated_accuracy_pass = complete_three_arm_comparison and all(
        learned_by_seed[seed]["graduated_candidate_accuracy_pct"]
        >= max(
            local_by_seed[seed]["graduated_candidate_accuracy_pct"],
            random_by_seed[seed]["graduated_candidate_accuracy_pct"],
        ) + 10.0
        for seed in args.seeds
    )
    summary = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "stage": "2A mechanics and fresh-mapping generalization",
        "holdout_seed": args.eval_seed,
        "holdout_examples_per_arm_seed": args.eval_examples,
        "candidate_chance_pct": 6.25,
        "protocol": {
            "seeds": args.seeds,
            "training_steps_per_trained_run": args.steps,
            "dense_checkpoint_reused_without_training": (
                args.warm_start_checkpoint is None and not args.prepend_bos
            ),
            "batch_size": args.batch_size,
            "peak_learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "evaluation_graduated_scope": {
                "w_sink": config.w_sink, "w_nursery": 16
            },
            "prepended_bos": args.prepend_bos,
            "mask_bos_attention": args.mask_bos_attention,
            "route_ce_ste": args.route_ce_ste,
            "exclude_position_one_positive": args.exclude_position_one_positive,
            "warm_start_checkpoint_pattern": args.warm_start_checkpoint,
            "mask_ramp_steps": args.mask_ramp_steps,
            "router_layer_weights": args.router_layer_weights,
            "bos_token_id": BOS_TOKEN_ID if args.prepend_bos else None,
            "pass_margin_percentage_points": 10.0,
        },
        "aggregate": aggregate,
        "pass_gate": {
            "all_four_arms_present_for_each_seed": complete_four_arm_comparison,
            "learned_any_layer_pair_retention_over_90_percent_each_seed": any_layer_retention_pass,
            "learned_all_layers_pair_retention_over_90_percent_each_seed": retention_pass,
            "learned_graduated_accuracy_exceeds_local_and_random_by_10pp_each_seed": graduated_accuracy_pass,
        },
        "records": [
            f"zoology_mqar_stage2a_{item['arm']}_seed{item['seed']}_holdout"
            f"{'_retention_refresh' if args.eval_only else ''}.json"
            for item in results
        ],
    }
    summary_path = output_dir / (
        "zoology_mqar_stage2a_retention_refresh_summary.json"
        if args.eval_only
        else "zoology_mqar_stage2a_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary={summary_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=("dense", "local", "random", "learned"), default=["dense", "local", "random", "learned"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument(
        "--w-sink", type=int, choices=(0, 1), default=None,
        help="Override sink count independently of BOS prefixing (for controlled ablations).",
    )
    parser.add_argument("--val-examples", type=int, default=1000)
    parser.add_argument("--val-batch-size", type=int, default=250)
    parser.add_argument(
        "--router-loss-weight",
        type=float,
        default=0.1,
        help="Weight for learned-router anchor BCE; 0.1 is the validated Stage 2A recipe.",
    )
    parser.add_argument(
        "--router-layer-weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional positive BCE weights per layer (for example, 4 1 weights Layer 0 four times Layer 1).",
    )
    parser.add_argument(
        "--router-objective",
        choices=("bce", "l0_pairwise"),
        default="bce",
        help="Use existing class-balanced BCE, or hard-negative Layer-0 ranking plus a BCE threshold anchor.",
    )
    parser.add_argument(
        "--router-pairwise-top-m",
        type=int,
        default=16,
        help="Number of highest-scoring eligible negatives per sequence for the Layer-0 pairwise objective.",
    )
    parser.add_argument(
        "--router-pairwise-margin",
        type=float,
        default=0.1,
        help="Desired Layer-0 score margin between positive anchors and hard negatives.",
    )
    parser.add_argument(
        "--router-threshold-anchor-weight",
        type=float,
        default=0.2,
        help="Layer-0 BCE multiplier retained as a fixed-threshold anchor for pairwise ranking.",
    )
    parser.add_argument(
        "--learned-admission-span",
        type=int,
        choices=(0, 1),
        default=1,
        help="Learned-router successor span: 1 admits the following token; 0 admits key anchors only.",
    )
    parser.add_argument(
        "--prepend-bos",
        action="store_true",
        help="Prepend distinct BOS ID 256, reserve one sink slot, and use model vocab 257.",
    )
    parser.add_argument(
        "--mask-bos-attention",
        action="store_true",
        help="For BOS runs, preserve BOS in the SSM input but mask KV position 0 from later attention queries.",
    )
    parser.add_argument(
        "--route-ce-ste",
        action="store_true",
        help="For Learned Zone 3, use a hard-forward/soft-backward attention-weight surrogate so task CE reaches router scores.",
    )
    parser.add_argument(
        "--exclude-position-one-positive",
        action="store_true",
        help="Ablation: omit the BOS-adjacent first-key anchor from learned-router BCE.",
    )
    parser.add_argument("--eval-examples", type=int, default=10_000)
    parser.add_argument("--eval-batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument("--eval-only", action="store_true", help="Re-evaluate saved Stage 2A checkpoints without retraining")
    parser.add_argument("--dense-dir", default=str(DEFAULT_DENSE_DIR))
    parser.add_argument("--output-dir", default="from_scratch_130m/metrics/zoology_mqar_stage2a")
    parser.add_argument(
        "--warm-start-checkpoint",
        default=None,
        help="Optional Dense checkpoint path; '{seed}' is expanded per run seed.",
    )
    parser.add_argument(
        "--mask-ramp-steps",
        type=int,
        default=0,
        help="For warm starts, ramp w_nursery 128->arm target and k_max 0->arm target over this many steps.",
    )
    args = parser.parse_args()
    if args.mask_bos_attention and not args.prepend_bos:
        parser.error("--mask-bos-attention requires --prepend-bos")
    if args.route_ce_ste and "learned" not in args.arms:
        parser.error("--route-ce-ste requires the learned arm")
    if args.exclude_position_one_positive and (not args.prepend_bos or "learned" not in args.arms):
        parser.error("--exclude-position-one-positive requires --prepend-bos and the learned arm")
    if args.router_objective != "bce" and "learned" not in args.arms:
        parser.error("--router-objective l0_pairwise requires the learned arm")
    if args.router_pairwise_top_m <= 0:
        parser.error("--router-pairwise-top-m must be positive")
    if args.router_pairwise_margin < 0.0:
        parser.error("--router-pairwise-margin must be nonnegative")
    if args.router_threshold_anchor_weight < 0.0:
        parser.error("--router-threshold-anchor-weight must be nonnegative")
    if args.mask_ramp_steps < 0:
        parser.error("--mask-ramp-steps must be nonnegative")
    if args.mask_ramp_steps and not args.warm_start_checkpoint:
        parser.error("--mask-ramp-steps requires --warm-start-checkpoint")
    if args.router_layer_weights is not None:
        if len(args.router_layer_weights) != 2:
            parser.error("--router-layer-weights must provide one weight for each model layer")
        if any(weight <= 0 for weight in args.router_layer_weights):
            parser.error("--router-layer-weights values must be positive")
        if "learned" not in args.arms:
            parser.error("--router-layer-weights requires the learned arm")
    run(args)


if __name__ == "__main__":
    main()
