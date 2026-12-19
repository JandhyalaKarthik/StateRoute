"""Train a metadata-free Zone-3 router from frozen Dense attention targets.

The task loss remains ordinary Zoology MQAR answer supervision. Router targets
are produced only from a frozen Dense teacher's attention weights; MQAR
metadata is used for evaluation metrics, never to construct training targets.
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

from from_scratch_130m.diagnose_zoology_teacher_targets_mlx import (
    dense_attention_importance,
    _teacher_checkpoint,
)
from from_scratch_130m.run_zoology_mqar_mlx import (
    _derive_data_seed,
    _masked_loss,
    _scheduled_learning_rate,
    generate_zoology_batch,
)
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _aggregate_metrics,
    _apply_mask_ramp,
    _config,
    _make_model,
    _router_training_objective,
    evaluate_model,
)


def _batch(*, batch_size, seed):
    return generate_zoology_batch(
        vocab_size=256,
        input_seq_len=128,
        num_kv_pairs=16,
        batch_size=batch_size,
        seed=seed,
        random_non_queries=True,
    )


def _eligible_mask(batch_size, length, *, w_sink, w_nursery):
    positions = mx.arange(length)
    eligible = (positions >= w_sink) & (positions + w_nursery < length)
    return mx.broadcast_to(eligible.reshape(1, length), (batch_size, length))


def _attention_targets(
    teacher, inputs, *, w_sink, w_nursery, query_count=None
):
    length = int(inputs.shape[1])
    eligible_queries = np.arange(min(length, w_sink + w_nursery), length)
    query_positions = None
    if query_count is not None and query_count < len(eligible_queries):
        sampled = np.linspace(
            0, len(eligible_queries) - 1, num=query_count, dtype=np.int64
        )
        query_positions = mx.array(eligible_queries[sampled], dtype=mx.int32)
    else:
        query_positions = mx.array(eligible_queries, dtype=mx.int32)
    logits, teacher_aux = teacher(
        input_ids=inputs,
        return_aux_info=True,
        teacher_query_positions=query_positions,
        teacher_importance_w_sink=w_sink,
        teacher_importance_w_nursery=w_nursery,
    )
    targets = []
    for aux in teacher_aux:
        if "attention_importance" in aux:
            target = aux["attention_importance"]
        else:
            # Compatibility path for older teacher models/checkpoints.
            target = dense_attention_importance(
                aux["attention_weights"],
                aux["final_key_order"],
                w_sink=w_sink,
                w_nursery=w_nursery,
            )
        targets.append(mx.stop_gradient(target))
    mx.eval(logits, *targets)
    return targets


def _thresholded_router_loss(student_aux, teacher_targets, config, gamma):
    eligible = _eligible_mask(
        int(teacher_targets[0].shape[0]),
        int(teacher_targets[0].shape[1]),
        w_sink=config.w_sink,
        w_nursery=16,
    )
    layer_losses = []
    for layer_idx, (aux, target) in enumerate(zip(student_aux, teacher_targets)):
        positive = (target >= gamma) & eligible
        negative = (~positive) & eligible
        positive_count = int(np.asarray(mx.sum(positive.astype(mx.int32))).item())
        negative_count = int(np.asarray(mx.sum(negative.astype(mx.int32))).item())
        objective = "l0_pairwise" if layer_idx == 0 else "bce"
        loss, _bce, _pairwise = _router_training_objective(
            [aux],
            positive.astype(mx.float32),
            negative.astype(mx.float32),
            positive_count,
            negative_count,
            config,
            objective=objective,
            pairwise_top_m=16,
            pairwise_margin=0.1,
            threshold_anchor_weight=0.2,
        )
        layer_losses.append(loss)
    return sum(layer_losses, mx.array(0.0, dtype=mx.float32)) / max(1, len(layer_losses))


def _soft_kl_router_loss(student_aux, teacher_targets, config, teacher_temperature):
    batch_size, length = teacher_targets[0].shape
    eligible = _eligible_mask(
        int(batch_size),
        int(length),
        w_sink=config.w_sink,
        w_nursery=config.w_nursery,
    )
    valid = eligible.astype(mx.float32)
    student_temperature = max(float(config.temp), 1e-4)
    losses = []
    for aux, target in zip(student_aux, teacher_targets):
        teacher_logits = target / max(float(teacher_temperature), 1e-4)
        teacher_logits = mx.where(eligible, teacher_logits, -1e9)
        teacher_logp = teacher_logits - mx.logsumexp(
            teacher_logits, axis=-1, keepdims=True
        )
        teacher_prob = mx.exp(teacher_logp) * valid

        student_logits = (
            aux["router_scores"] - aux["router_threshold"]
        ) / student_temperature
        student_logits = mx.where(eligible, student_logits, -1e9)
        student_logp = student_logits - mx.logsumexp(
            student_logits, axis=-1, keepdims=True
        )
        per_row_kl = mx.sum(
            teacher_prob * (teacher_logp - student_logp), axis=-1
        )
        losses.append(mx.mean(per_row_kl))
    return sum(losses, mx.array(0.0, dtype=mx.float32)) / max(1, len(losses))


def train_one(
    *, seed, objective, teacher_checkpoint, output_dir, steps, batch_size,
    eval_every, learning_rate, warmup_steps, router_loss_weight, gamma,
    teacher_temperature, mask_ramp_steps, eval_examples, eval_batch_size,
    eval_seed, teacher_query_count=None,
):
    if objective not in {"thresholded", "soft_kl"}:
        raise ValueError("objective must be 'thresholded' or 'soft_kl'")
    if steps <= warmup_steps or warmup_steps < 1:
        raise ValueError("require steps > warmup_steps >= 1")
    if teacher_query_count is not None and teacher_query_count < 1:
        raise ValueError("teacher_query_count must be positive")

    mx.random.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    student_config = _config("learned", w_sink=1)
    teacher_config = _config("dense", w_sink=1)
    teacher = _make_model(
        "dense", teacher_config, seed=seed, capture_attention_importance=True
    )
    teacher.load_weights(str(teacher_checkpoint))
    teacher.eval()

    student = _make_model("learned", student_config, seed=seed).train()
    student.load_weights(str(teacher_checkpoint))
    _apply_mask_ramp(student, "learned", 0, mask_ramp_steps)
    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    )

    def loss_fn(current_model, inputs, labels):
        teacher_targets = _attention_targets(
            teacher,
            inputs,
            w_sink=1,
            w_nursery=16,
            query_count=teacher_query_count,
        )
        logits, aux = current_model(input_ids=inputs, return_aux_info=True)
        lm_loss = _masked_loss(logits, labels)
        if objective == "thresholded":
            route_loss = _thresholded_router_loss(
                aux, teacher_targets, current_model.config, gamma
            )
        else:
            route_loss = _soft_kl_router_loss(
                aux,
                teacher_targets,
                current_model.config,
                teacher_temperature,
            )
        return lm_loss + router_loss_weight * route_loss

    loss_and_grad = nn.value_and_grad(student, loss_fn)
    val_inputs, val_labels, val_metadata = _batch(
        batch_size=eval_examples,
        seed=_derive_data_seed(seed, 1, validation=True),
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_stem = f"zoology_mqar_stage2b_{objective}_seed{seed}"
    csv_path = output_dir / f"{run_stem}.csv"
    checkpoint_path = output_dir / f"{run_stem}.safetensors"
    metrics = []
    started = time.perf_counter()

    with csv_path.open("w", newline="") as handle:
        fields = [
            "step", "learning_rate", "optimization_loss", "train_lm_ce",
            "train_router_loss", "train_grad_norm", "val_candidate_ce",
            "val_candidate_accuracy_pct", "val_graduated_candidate_ce",
            "val_graduated_candidate_accuracy_pct",
            "val_graduated_sequence_exact_match_pct", "elapsed_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            _apply_mask_ramp(student, "learned", step, mask_ramp_steps)
            lr = _scheduled_learning_rate(
                step, steps, warmup_steps, learning_rate, "cosine"
            )
            optimizer.learning_rate = lr
            inputs, labels, _metadata = _batch(
                batch_size=batch_size,
                seed=_derive_data_seed(seed, step),
            )
            loss, gradients = loss_and_grad(student, inputs, labels)
            gradients, grad_norm = optim.clip_grad_norm(gradients, max_norm=1.0)
            optimizer.update(student, gradients)
            if step == 1 or step % eval_every == 0 or step == steps:
                mx.eval(loss, grad_norm, student.parameters(), optimizer.state)
                train_loss = float(loss.item())
                if not math.isfinite(train_loss):
                    raise FloatingPointError(
                        f"non-finite Stage 2B loss at seed={seed}, step={step}"
                    )
                student.eval()
                train_targets = _attention_targets(
                    teacher,
                    inputs,
                    w_sink=1,
                    w_nursery=16,
                    query_count=teacher_query_count,
                )
                train_logits, train_aux = student(
                    input_ids=inputs, return_aux_info=True
                )
                train_lm_ce = _masked_loss(train_logits, labels)
                if objective == "thresholded":
                    train_route_loss = _thresholded_router_loss(
                        train_aux, train_targets, student.config, gamma
                    )
                else:
                    train_route_loss = _soft_kl_router_loss(
                        train_aux,
                        train_targets,
                        student.config,
                        teacher_temperature,
                    )
                mx.eval(train_lm_ce, train_route_loss)
                val_metrics = _aggregate_metrics(
                    student,
                    val_inputs,
                    val_labels,
                    val_metadata,
                    batch_size=eval_batch_size,
                    graduated_w_sink=1,
                )
                student.train()
                row = {
                    "step": step,
                    "learning_rate": lr,
                    "optimization_loss": train_loss,
                    "train_lm_ce": float(train_lm_ce.item()),
                    "train_router_loss": float(train_route_loss.item()),
                    "train_grad_norm": float(grad_norm.item()),
                    "val_candidate_ce": val_metrics["candidate_ce"],
                    "val_candidate_accuracy_pct": val_metrics["candidate_accuracy_pct"],
                    "val_graduated_candidate_ce": val_metrics["graduated_candidate_ce"],
                    "val_graduated_candidate_accuracy_pct": val_metrics["graduated_candidate_accuracy_pct"],
                    "val_graduated_sequence_exact_match_pct": val_metrics["graduated_sequence_exact_match_pct"],
                    "elapsed_seconds": time.perf_counter() - started,
                }
                writer.writerow(row)
                handle.flush()
                metrics.append(row)
                print(
                    f"stage2b={objective} seed={seed} step={step}/{steps} "
                    f"loss={train_loss:.5f} val_grad={row['val_graduated_candidate_accuracy_pct']:.2f}% "
                    f"val_em={row['val_graduated_sequence_exact_match_pct']:.2f}% "
                    f"grad_norm={row['train_grad_norm']:.3f} "
                    f"elapsed={row['elapsed_seconds']:.1f}s",
                    flush=True,
                )
            else:
                mx.eval(loss, student.parameters(), optimizer.state)

    student.save_weights(str(checkpoint_path))
    heldout = evaluate_model(
        student,
        "learned",
        student_config,
        examples=eval_examples,
        batch_size=eval_batch_size,
        seed=eval_seed,
        prepend_bos=False,
    )
    record = {
        "stage": "2B metadata-free router self-distillation",
        "objective": objective,
        "seed": seed,
        "teacher_checkpoint": str(teacher_checkpoint),
        "student_checkpoint": str(checkpoint_path),
        "router_training_targets_use_mqar_metadata": False,
        "task_ce_uses_mqar_answers": True,
        "teacher_target": "stop-gradient max over heads and downstream query positions q >= key_pos + 16",
        "gamma": gamma if objective == "thresholded" else None,
        "teacher_temperature": teacher_temperature if objective == "soft_kl" else None,
        "teacher_query_count": teacher_query_count,
        "teacher_target_query_sampling": "uniform over eligible query positions; targets are approximate when count is smaller than eligible rows",
        "router_loss_weight": router_loss_weight,
        "steps": steps,
        "batch_size": batch_size,
        "peak_learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "mask_ramp_steps": mask_ramp_steps,
        "w_sink": 1,
        "w_nursery": 16,
        "k_max": 32,
        "max_active_slots": 49,
        "validation_curve": metrics,
        "heldout": heldout,
    }
    result_path = output_dir / f"{run_stem}_summary.json"
    result_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)
    print(f"summary={result_path}", flush=True)
    del student, teacher
    mx.clear_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--objective", choices=("thresholded", "soft_kl"), required=True)
    parser.add_argument("--teacher-checkpoint", default=None)
    parser.add_argument("--teacher-dir", default=None)
    parser.add_argument("--output-dir", default="from_scratch_130m/metrics/zoology_mqar_stage2b")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--router-loss-weight", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument(
        "--teacher-query-count",
        type=int,
        default=None,
        help=(
            "Optionally sample at most this many eligible teacher query rows. "
            "Sampling approximates the max-attention target on longer sequences; "
            "the default processes every eligible row in chunks for the exact target."
        ),
    )
    parser.add_argument("--mask-ramp-steps", type=int, default=1000)
    parser.add_argument("--eval-examples", type=int, default=1000)
    parser.add_argument("--eval-batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    args = parser.parse_args()
    if args.teacher_checkpoint:
        teacher_checkpoint = Path(args.teacher_checkpoint)
    else:
        from from_scratch_130m.run_zoology_zone3_stage2a_mlx import DEFAULT_DENSE_DIR
        teacher_checkpoint = _teacher_checkpoint(
            args.seed, args.teacher_dir or DEFAULT_DENSE_DIR
        )
    if not teacher_checkpoint.is_file():
        parser.error(f"teacher checkpoint does not exist: {teacher_checkpoint}")
    train_one(
        seed=args.seed,
        objective=args.objective,
        teacher_checkpoint=teacher_checkpoint,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        router_loss_weight=args.router_loss_weight,
        gamma=args.gamma,
        teacher_temperature=args.teacher_temperature,
        mask_ramp_steps=args.mask_ramp_steps,
        eval_examples=args.eval_examples,
        eval_batch_size=args.eval_batch_size,
        eval_seed=args.eval_seed,
        teacher_query_count=args.teacher_query_count,
    )


if __name__ == "__main__":
    main()
