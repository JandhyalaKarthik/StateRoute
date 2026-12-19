"""Three-arm tiny MLX MQAR diagnostic for dense, local-only, and Zone-3 paths.

This is a controlled synthetic task experiment, not a model benchmark. It keeps
AdamW state within each arm and evaluates only at fixed intervals so validation
does not run in the training-step inner loop.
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
import torch

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.data.mqar_dataset import MQARTaskConfig, generate_mqar_batch
from from_scratch_130m.src.mlx_model import (
    StateRoute130MCausalLMMLX,
    _build_active_mask,
)


ARMS = {
    "dense": {"num_kv_pairs": 8, "w_nursery": 128, "k_max": 0},
    "local": {"num_kv_pairs": 16, "w_nursery": 8, "k_max": 0},
    "zone3": {"num_kv_pairs": 16, "w_nursery": 8, "k_max": 32},
}


def _task(config, seq_len, pairs, queries):
    return MQARTaskConfig(
        vocab_size=config.vocab_size,
        seq_len=seq_len,
        num_kv_pairs=pairs,
        num_queries=queries,
        device="cpu",
    )


def _generate(config, seq_len, batch_size, pairs, queries):
    input_ids, labels, metadata = generate_mqar_batch(
        _task(config, seq_len, pairs, queries), batch_size=batch_size, device="cpu"
    )
    return (
        mx.array(input_ids.numpy().astype(np.int32), dtype=mx.int32),
        mx.array(labels.numpy().astype(np.int32), dtype=mx.int32),
        metadata,
    )


def _fixed_batch(config, seq_len, batch_size, pairs, queries, seed):
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        np.random.seed(seed)
        torch.manual_seed(seed)
        return _generate(config, seq_len, batch_size, pairs, queries)
    finally:
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def _validate(logits, inputs, labels, metadata, aux, config):
    logits_np = np.asarray(logits)
    labels_np = np.asarray(labels)
    inputs_np = np.asarray(inputs)
    valid = labels_np[:, 1:] != -100
    pred = logits_np[:, :-1, :].argmax(axis=-1)
    shifted_labels = labels_np[:, 1:]
    full_correct = (pred == shifted_labels) & valid
    full_nll = np.logaddexp.reduce(logits_np[:, :-1, :], axis=-1) - np.take_along_axis(
        logits_np[:, :-1, :], np.maximum(shifted_labels, 0)[..., None], axis=-1
    ).squeeze(-1)
    full_ce = float(np.where(valid, full_nll, 0.0).sum() / max(1, valid.sum()))
    full_accuracy = float(full_correct.sum() / max(1, valid.sum()))

    candidate_nll = []
    candidate_correct = []
    candidate_sequence_exact = []
    full_sequence_exact = []
    for row, row_meta in enumerate(metadata["batch_meta"]):
        candidate_ids = sorted(
            {int(inputs_np[row, pos + 1]) for pos in row_meta["pair_positions"]}
        )
        row_hits = []
        row_full_hits = []
        for _key, target, query_key_pos in row_meta["queries"]:
            scores = logits_np[row, query_key_pos]
            candidate_scores = scores[candidate_ids]
            target_slot = candidate_ids.index(target)
            log_denom = np.logaddexp.reduce(candidate_scores)
            candidate_nll.append(float(log_denom - candidate_scores[target_slot]))
            hit = int(candidate_ids[int(candidate_scores.argmax())] == target)
            candidate_correct.append(hit)
            row_hits.append(hit)
            row_full_hits.append(int(pred[row, query_key_pos] == target))
        candidate_sequence_exact.append(bool(row_hits) and all(row_hits))
        full_sequence_exact.append(bool(row_full_hits) and all(row_full_hits))

    active_lengths = []
    zone3_lengths = []
    final_pair_value_retention = []
    target_key_retention = []
    target_value_retention = []
    if aux:
        last_order_mx = aux[-1]["final_key_order"]
        last_order = np.asarray(last_order_mx)
        last_mask = np.asarray(aux[-1]["final_active_mask"]).astype(bool)
        sorted_scores = aux[-1]["sorted_router_scores"]
        threshold = aux[-1]["router_threshold"]
        query_positions = sorted(
            {int(query[2]) for row in metadata["batch_meta"] for query in row["queries"]}
        )
        query_masks = {}
        for query_pos in query_positions:
            mask = _build_active_mask(
                sorted_scores,
                last_order_mx,
                query_pos,
                query_pos + 1,
                config.w_sink,
                config.w_nursery,
                config.k_max,
                threshold,
                admission_span=config.zone3_admission_span,
            )
            mx.eval(mask)
            sorted_mask = np.asarray(mask[:, 0, :]).astype(bool)
            query_masks[query_pos] = [
                set(int(index) for index in last_order[row][sorted_mask[row]])
                for row in range(len(metadata["batch_meta"]))
            ]
        seq_len = inputs_np.shape[1]
        sink = config.w_sink
        zone3_end = seq_len - config.w_nursery
        for row, row_meta in enumerate(metadata["batch_meta"]):
            active = last_order[row][last_mask[row]]
            active_lengths.append(len(active))
            zone3_lengths.append(int(((active >= sink) & (active < zone3_end)).sum()))
            active_set = set(int(index) for index in active)
            for pos in row_meta["pair_positions"]:
                final_pair_value_retention.append(int(pos + 1 in active_set))
            for key, target, query_key_pos in row_meta["queries"]:
                matching_pair = next(
                    pos for pos in row_meta["pair_positions"]
                    if int(inputs_np[row, pos]) == key
                )
                query_active = query_masks[query_key_pos][row]
                target_key_retention.append(int(matching_pair in query_active))
                target_value_retention.append(int(matching_pair + 1 in query_active))

    target_count = len(candidate_nll)
    return {
        "full_ce": full_ce,
        "full_accuracy_pct": 100.0 * full_accuracy,
        "full_exact_match_pct": 100.0 * float(np.mean(full_sequence_exact)),
        "candidate_ce": float(np.mean(candidate_nll)) if candidate_nll else math.nan,
        "candidate_accuracy_pct": 100.0 * float(np.mean(candidate_correct)) if candidate_correct else math.nan,
        "candidate_exact_match_pct": 100.0 * float(np.mean(candidate_sequence_exact)),
        "candidate_chance_pct": 100.0 / len(metadata["batch_meta"][0]["pair_positions"]),
        "target_count": target_count,
        "mean_active_tokens": float(np.mean(active_lengths)) if active_lengths else math.nan,
        "mean_zone3_tokens": float(np.mean(zone3_lengths)) if zone3_lengths else math.nan,
        "final_pair_value_retention_pct": (
            100.0 * float(np.mean(final_pair_value_retention))
            if final_pair_value_retention else math.nan
        ),
        "query_target_key_retention_pct": (
            100.0 * float(np.mean(target_key_retention))
            if target_key_retention else math.nan
        ),
        "query_target_value_retention_pct": (
            100.0 * float(np.mean(target_value_retention))
            if target_value_retention else math.nan
        ),
    }


def _learning_rate(step, total_steps, warmup_steps, peak):
    if step <= warmup_steps:
        return peak * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def evaluate_checkpoint(
    arm,
    checkpoint,
    seq_len=128,
    queries=4,
    val_batch_size=256,
    seed=42,
    zone3_admission_span=0,
    output_dir="/private/tmp/stateroute_mlx_isolation",
):
    """Re-evaluate a saved arm with query-position-specific cache metrics."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {tuple(ARMS)}")
    spec = ARMS[arm]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mx.random.seed(seed)
    config = StateRoute130MConfig(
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
        w_nursery=spec["w_nursery"],
        k_max=spec["k_max"],
        zone3_admission_span=zone3_admission_span,
        tau_init=0.5,
        temp=0.5,
        target_density=0.10,
        lambda_dual_init=0.01,
    )
    model = StateRoute130MCausalLMMLX(config, query_chunk_size=32)
    model.load_weights(str(checkpoint))
    model.eval()
    val_inputs, val_labels, val_metadata = _fixed_batch(
        config,
        seq_len,
        val_batch_size,
        spec["num_kv_pairs"],
        queries,
        seed + 100_003,
    )
    logits, _loss, aux = model(
        input_ids=val_inputs,
        labels=val_labels,
        return_aux_info=True,
        target_density=config.target_density,
    )
    mx.eval(logits, aux[-1]["sorted_router_scores"], aux[-1]["router_threshold"])
    values = _validate(
        logits, val_inputs, val_labels, val_metadata, aux, config
    )
    result = {
        "arm": arm,
        "checkpoint": str(checkpoint),
        "validation_sequences": val_batch_size,
        "validation_targets": values["target_count"],
        "retention_layer": "final_layer",
        "query_retention_positions": "each supervised query position",
        "final_position_zone3_count": "final sequence position",
        "candidate_chance_pct": values["candidate_chance_pct"],
        "candidate_ce": values["candidate_ce"],
        "candidate_accuracy_pct": values["candidate_accuracy_pct"],
        "candidate_exact_match_pct": values["candidate_exact_match_pct"],
        "mean_zone3_tokens_at_final_position": values["mean_zone3_tokens"],
        "query_target_key_retention_pct": values["query_target_key_retention_pct"],
        "query_target_value_retention_pct": values["query_target_value_retention_pct"],
        "final_pair_value_retention_pct": values["final_pair_value_retention_pct"],
        "zone3_admission_span": zone3_admission_span,
    }
    output_path = Path(output_dir) / f"mqar_isolation_{arm}_query_retention.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"query_retention_json={output_path}")
    return result


def run_arm(
    arm,
    steps=2000,
    batch_size=32,
    seq_len=128,
    queries=4,
    learning_rate=1e-3,
    warmup_steps=100,
    eval_every=100,
    val_batch_size=256,
    seed=42,
    zone3_admission_span=0,
    output_dir="/private/tmp/stateroute_mlx_isolation",
):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {tuple(ARMS)}")
    if steps < 1 or not 1 <= warmup_steps < steps:
        raise ValueError("require steps > warmup_steps >= 1")

    spec = ARMS[arm]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mx.random.seed(seed)

    # vocab_size=288 gives this generator 62 key IDs and 62 value IDs.
    # vocab_size=128 would provide only 22 of each with its fixed namespaces.
    config = StateRoute130MConfig(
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
        w_nursery=spec["w_nursery"],
        k_max=spec["k_max"],
        zone3_admission_span=zone3_admission_span,
        tau_init=0.5,
        temp=0.5,
        target_density=0.10,
        lambda_dual_init=0.01,
    )
    model = StateRoute130MCausalLMMLX(config, query_chunk_size=32)
    model.train()
    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.01,
        bias_correction=True,
    )

    def loss_fn(current_model, input_ids, labels):
        return current_model(input_ids=input_ids, labels=labels)[1]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    val_inputs, val_labels, val_metadata = _fixed_batch(
        config,
        seq_len,
        val_batch_size,
        spec["num_kv_pairs"],
        queries,
        seed + 100_003,
    )
    metrics_path = Path(output_dir) / f"mqar_isolation_{arm}_metrics.csv"
    checkpoint_path = Path(output_dir) / f"mqar_isolation_{arm}.safetensors"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "step", "learning_rate", "train_loss", "val_full_ce",
        "val_full_accuracy_pct", "val_full_exact_match_pct", "val_candidate_ce",
        "val_candidate_accuracy_pct", "val_candidate_exact_match_pct",
        "candidate_chance_pct", "val_target_count", "mean_active_tokens",
        "mean_zone3_tokens", "final_pair_value_retention_pct",
        "query_target_key_retention_pct", "query_target_value_retention_pct",
        "elapsed_seconds",
    ]

    print(
        f"arm={arm} pairs={spec['num_kv_pairs']} queries={queries} batch={batch_size} "
        f"seq={seq_len} vocab=288 (62 keys/62 values) layers=2 d_model=128 "
        f"nursery={spec['w_nursery']} k_max={spec['k_max']} steps={steps} "
        f"zone3_span={zone3_admission_span} lr={learning_rate} "
        f"warmup={warmup_steps} seed={seed}"
    )
    start = time.perf_counter()
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            lr = _learning_rate(step, steps, warmup_steps, learning_rate)
            optimizer.learning_rate = lr
            input_ids, labels, _ = _generate(
                config, seq_len, batch_size, spec["num_kv_pairs"], queries
            )
            loss, gradients = loss_and_grad(model, input_ids, labels)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"non-finite loss at {arm} step {step}")

            if step == 1 or step % eval_every == 0 or step == steps:
                model.eval()
                logits, _loss, aux = model(
                    input_ids=val_inputs,
                    labels=val_labels,
                    return_aux_info=True,
                    target_density=config.target_density,
                )
                mx.eval(
                    logits,
                    aux[-1]["sorted_router_scores"],
                    aux[-1]["router_threshold"],
                )
                values = _validate(
                    logits,
                    val_inputs,
                    val_labels,
                    val_metadata,
                    aux,
                    config,
                )
                elapsed = time.perf_counter() - start
                row = {
                    "step": step,
                    "learning_rate": lr,
                    "train_loss": loss_value,
                    "val_full_ce": values["full_ce"],
                    "val_full_accuracy_pct": values["full_accuracy_pct"],
                    "val_full_exact_match_pct": values["full_exact_match_pct"],
                    "val_candidate_ce": values["candidate_ce"],
                    "val_candidate_accuracy_pct": values["candidate_accuracy_pct"],
                    "val_candidate_exact_match_pct": values["candidate_exact_match_pct"],
                    "candidate_chance_pct": values["candidate_chance_pct"],
                    "val_target_count": values["target_count"],
                    "mean_active_tokens": values["mean_active_tokens"],
                    "mean_zone3_tokens": values["mean_zone3_tokens"],
                    "final_pair_value_retention_pct": values["final_pair_value_retention_pct"],
                    "query_target_key_retention_pct": values["query_target_key_retention_pct"],
                    "query_target_value_retention_pct": values["query_target_value_retention_pct"],
                    "elapsed_seconds": elapsed,
                }
                writer.writerow(row)
                handle.flush()
                print(
                    f"{arm} step={step}/{steps} lr={lr:.3g} train={loss_value:.4f} "
                    f"val={values['full_ce']:.4f} full_acc={values['full_accuracy_pct']:.2f}% "
                    f"cand_ce={values['candidate_ce']:.4f} "
                    f"cand_acc={values['candidate_accuracy_pct']:.2f}% "
                    f"cand_em={values['candidate_exact_match_pct']:.2f}% "
                    f"zone3={values['mean_zone3_tokens']:.2f} "
                    f"query_key_retention={values['query_target_key_retention_pct']:.1f}% "
                    f"query_value_retention={values['query_target_value_retention_pct']:.1f}% "
                    f"elapsed={elapsed:.1f}s"
                )
                model.train()

    model.save_weights(str(checkpoint_path))
    print(f"metrics_csv={metrics_path}")
    print(f"checkpoint={checkpoint_path}")
    del model, optimizer, loss_and_grad
    mx.clear_cache()
    return str(metrics_path), str(checkpoint_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--eval-checkpoint", help="Evaluate this saved checkpoint without training")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--num-queries", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zone3-admission-span", type=int, default=0)
    parser.add_argument(
        "--output-dir", default="/private/tmp/stateroute_mlx_isolation"
    )
    args = parser.parse_args()
    if args.eval_checkpoint:
        evaluate_checkpoint(
            arm=args.arm,
            checkpoint=args.eval_checkpoint,
            seq_len=args.seq_len,
            queries=args.num_queries,
            val_batch_size=args.val_batch_size,
            seed=args.seed,
            zone3_admission_span=args.zone3_admission_span,
            output_dir=args.output_dir,
        )
        return
    run_arm(
        arm=args.arm,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        queries=args.num_queries,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        val_batch_size=args.val_batch_size,
        seed=args.seed,
        zone3_admission_span=args.zone3_admission_span,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
