"""Train and probe a staged KV-position curriculum on the Metal MLX backend."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from from_scratch_130m.run_mqar_rope_controls_mlx import PlainRoPEBlock
from from_scratch_130m.run_zoology_mqar_mlx import (
    _derive_data_seed,
    _metrics_from_query_logits,
    _query_positions_and_targets,
    _scheduled_learning_rate,
    _shared_initialization_fingerprint,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig


class CurriculumPlainRoPELM(nn.Module):
    """The matched two-layer Plain RoPE MQAR model with optional attention capture."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_tokens.weight = mx.random.normal(self.embed_tokens.weight.shape) * 0.02
        self.layers = [PlainRoPEBlock(config) for _ in range(config.num_hidden_layers)]
        self.norm_weight = mx.ones((config.d_model,), dtype=mx.float32)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Reproduce the exact initialization sequence of ZoologyPlainRoPEMQARLM.
        from from_scratch_130m.run_zoology_mqar_mlx import _linear_init

        _linear_init(self.lm_head)

    def num_parameters(self):
        from mlx.utils import tree_flatten

        return sum(int(value.size) for _, value in tree_flatten(self.trainable_parameters()))

    def __call__(self, input_ids, logits_positions=None, *, return_attentions=False):
        from from_scratch_130m.run_mqar_rope_controls_mlx import _rms_norm

        hidden = self.embed_tokens(input_ids)
        attentions = []
        for layer in self.layers:
            if return_attentions:
                hidden, attention = layer(hidden, return_attention=True)
                attentions.append(attention)
            else:
                hidden = layer(hidden)
        hidden = _rms_norm(hidden, self.norm_weight, self.config.rms_norm_eps)
        if logits_positions is not None:
            positions = mx.array(logits_positions, dtype=mx.int32)
            gather_indices = mx.broadcast_to(
                positions[:, :, None],
                (hidden.shape[0], positions.shape[1], hidden.shape[2]),
            )
            hidden = mx.take_along_axis(hidden, gather_indices, axis=1)
        logits = self.lm_head(hidden)
        return (logits, attentions) if return_attentions else logits


def _loss(model, inputs, targets, positions):
    logits = model(input_ids=inputs, logits_positions=positions)
    safe_targets = mx.maximum(targets, 0)
    target_logits = mx.take_along_axis(logits, safe_targets[..., None], axis=-1).squeeze(-1)
    return mx.mean(mx.logsumexp(logits, axis=-1) - target_logits)


def _curriculum_spans(num_kv_pairs):
    """Fixed support and two randomized-prefix supports sized by pair count."""
    return 2 * num_kv_pairs, 4 * num_kv_pairs, 8 * num_kv_pairs


def _stage_for_step(step, boundaries, num_kv_pairs):
    fixed_span, random_span_1, random_span_2 = _curriculum_spans(num_kv_pairs)
    if step <= boundaries[0]:
        return f"fixed_0_{fixed_span - 1}", "fixed_kv_late_queries", None
    if step <= boundaries[1]:
        return f"randomized_0_{random_span_1 - 1}", "prequery_randomized", random_span_1
    if len(boundaries) > 2 and step <= boundaries[2]:
        return f"randomized_0_{random_span_2 - 1}", "prequery_randomized", random_span_2
    if len(boundaries) > 2:
        return "staggered_variable", "variable", None
    return f"randomized_0_{random_span_2 - 1}", "prequery_randomized", random_span_2


def _make_data(*, examples, batch_size, seed, placement_mode, span, vocab_size,
               task_vocab_size, filler_vocab_size, seq_len, num_kv_pairs,
               power_a, random_non_queries):
    inputs, _labels, metadata = generate_zoology_batch(
        vocab_size=vocab_size,
        task_vocab_size=task_vocab_size,
        filler_vocab_size=filler_vocab_size,
        input_seq_len=seq_len,
        num_kv_pairs=num_kv_pairs,
        batch_size=examples,
        seed=seed,
        power_a=power_a,
        random_non_queries=random_non_queries,
        placement_mode=placement_mode,
        kv_position_span=span,
    )
    return inputs, metadata


def _evaluate(model, *, examples, batch_size, seed, placement_mode, span,
              vocab_size, task_vocab_size, filler_vocab_size, seq_len,
              num_kv_pairs, power_a, random_non_queries):
    """Evaluate candidate metrics and two mechanistic attention edges."""
    totals = {
        "targets": 0,
        "correct": 0,
        "exact": 0,
        "candidate_nll": 0.0,
        "full_nll": 0.0,
        "query0_correct": 0,
        "query0_nll": 0.0,
    }
    per_sequence_correct = []
    per_sequence_exact = []
    l0_value_to_key = []
    l1_query_to_value = []
    generation_batch = 250
    for start in range(0, examples, generation_batch):
        count = min(generation_batch, examples - start)
        inputs, metadata = _make_data(
            examples=count,
            batch_size=batch_size,
            seed=seed + start,
            placement_mode=placement_mode,
            span=span,
            vocab_size=vocab_size,
            task_vocab_size=task_vocab_size,
            filler_vocab_size=filler_vocab_size,
            seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            power_a=power_a,
            random_non_queries=random_non_queries,
        )
        for offset in range(0, count, batch_size):
            size = min(batch_size, count - offset)
            batch_meta = metadata[offset : offset + size]
            positions, _targets = _query_positions_and_targets(batch_meta)
            logits, attention = model(
                input_ids=inputs[offset : offset + size],
                logits_positions=positions,
                return_attentions=True,
            )
            mx.eval(logits, *attention)
            metrics = _metrics_from_query_logits(logits, batch_meta)
            n_targets = metrics["target_count"]
            totals["targets"] += n_targets
            totals["correct"] += metrics["candidate_correct_count"]
            totals["exact"] += metrics["sequence_exact_count"]
            totals["candidate_nll"] += metrics["candidate_ce"] * n_targets
            totals["full_nll"] += metrics["full_vocab_ce"] * n_targets
            totals["query0_correct"] += metrics["query0_correct_count"]
            totals["query0_nll"] += metrics["query0_candidate_ce"] * size
            per_sequence_correct.extend(metrics["sequence_candidate_correct_counts"])
            per_sequence_exact.extend(metrics["sequence_exact_flags"])

            attn_np = [np.asarray(value) for value in attention]
            for row, item in enumerate(batch_meta):
                for query_idx, (query_pos, _key, _value) in enumerate(item["queries"]):
                    key_pos, value_pos = item["query_context_positions"][query_idx]
                    l0_value_to_key.append(
                        float(attn_np[0][row, :, value_pos, key_pos].mean())
                    )
                    l1_query_to_value.append(
                        float(attn_np[1][row, :, query_pos, value_pos].mean())
                    )
    targets = totals["targets"]
    return {
        "placement_mode": placement_mode,
        "kv_position_span": span,
        "examples": examples,
        "targets": targets,
        "candidate_accuracy_pct": 100.0 * totals["correct"] / targets,
        "candidate_ce": totals["candidate_nll"] / targets,
        "full_vocab_ce": totals["full_nll"] / targets,
        "query0_accuracy_pct": 100.0 * totals["query0_correct"] / examples,
        "query0_candidate_ce": totals["query0_nll"] / examples,
        "sequence_exact_match_pct": 100.0 * totals["exact"] / examples,
        "sequence_correct_counts": per_sequence_correct,
        "sequence_exact_flags": per_sequence_exact,
        "l0_value_to_paired_key_attention_mean": float(np.mean(l0_value_to_key)),
        "l1_query_to_paired_value_attention_mean": float(np.mean(l1_query_to_value)),
    }


def _paired_bootstrap(left, right, *, reps=5000, seed=20261209):
    """Paired sequence-level percentile interval for right minus left, in pp."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("paired bootstrap arrays must have identical shape")
    rng = np.random.default_rng(seed)
    n = len(left)
    deltas = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        sample = rng.integers(0, n, size=n)
        deltas[i] = 100.0 * np.mean(right[sample] - left[sample])
    return [float(x) for x in np.percentile(deltas, [2.5, 97.5])]


def _clean_eval(result):
    return {key: value for key, value in result.items()
            if key not in {"sequence_correct_counts", "sequence_exact_flags"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-kv-pairs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--eval-examples", type=int, default=10000)
    parser.add_argument("--eval-seed", type=int, default=700042)
    parser.add_argument(
        "--staggered-final-steps",
        type=int,
        default=0,
        help="Append this many final steps using staggered variable placement; optimizer state remains continuous.",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.steps < 3 or args.warmup_steps < 1 or args.steps <= args.warmup_steps:
        parser.error("steps must exceed warmup-steps >= 1")
    if args.eval_examples % 250:
        parser.error("eval-examples must be divisible by the canonical generation batch size 250")
    if args.staggered_final_steps < 0 or args.staggered_final_steps >= args.steps:
        parser.error("staggered-final-steps must be in [0, steps)")

    # Match the replicated Plain RoPE setup exactly.
    vocab_size = task_vocab_size = filler_vocab_size = 2048
    seq_len, num_kv_pairs, power_a = args.seq_len, args.num_kv_pairs, 1.0
    if seq_len < 2 or seq_len % 2 or num_kv_pairs < 1:
        parser.error("seq-len must be positive and even, and num-kv-pairs must be positive")
    fixed_span, random_span_1, random_span_2 = _curriculum_spans(num_kv_pairs)
    if random_span_2 > seq_len:
        parser.error("curriculum 8x-pair prefix span must fit within seq-len")
    random_non_queries = True
    random.seed(args.seed)
    mx.random.seed(args.seed)
    config = StateRoute130MConfig(
        vocab_size=vocab_size, d_model=128, num_hidden_layers=2,
        num_heads=4, num_kv_heads=4, d_head=32, d_state=16,
        d_conv=4, expand=2, intermediate_size=512, chunk_size=32,
        w_sink=0, w_nursery=seq_len, k_max=0,
        tie_word_embeddings=False,
    )
    model = CurriculumPlainRoPELM(config)
    init_fingerprint = _shared_initialization_fingerprint(model)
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
    if args.staggered_final_steps:
        base_steps = args.steps - args.staggered_final_steps
        boundaries = [
            round(base_steps * 0.3125),
            round(base_steps * 0.625),
            base_steps,
            args.steps,
        ]
    else:
        boundaries = [round(args.steps * 0.3125), round(args.steps * 0.625), args.steps]
    total_started = time.perf_counter()
    training_csv = output / "training.csv"
    stage_results = []
    distributions = [
        (f"fixed_0_{fixed_span - 1}", "fixed_kv_late_queries", None),
        (f"randomized_0_{random_span_1 - 1}", "prequery_randomized", random_span_1),
        (f"randomized_0_{random_span_2 - 1}", "prequery_randomized", random_span_2),
        ("randomized_before_first_query", "prequery_randomized", None),
    ]
    if args.staggered_final_steps:
        distributions.append(("staggered_variable", "variable", None))
    print(
        f"seed={args.seed} steps={args.steps} batch={args.batch_size} "
        f"lr={args.learning_rate} warmup={args.warmup_steps} "
        f"AdamW(beta=(0.9,0.95), wd=0), clip=1.0; "
        f"stages=(fixed0..{fixed_span - 1}:{boundaries[0]}, "
        f"random0..{random_span_1 - 1}:{boundaries[1]}, "
        f"random0..{random_span_2 - 1}:{boundaries[2]}) "
        f"seq_len={seq_len} pairs={num_kv_pairs} init_sha256={init_fingerprint['sha256']}",
        flush=True,
    )

    with training_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["step", "stage", "placement_span", "learning_rate", "train_loss", "elapsed_seconds"],
        )
        writer.writeheader()
        for step in range(1, args.steps + 1):
            stage_name, placement_mode, span = _stage_for_step(
                step, boundaries[:-1], num_kv_pairs
            )
            lr = _scheduled_learning_rate(
                step, args.steps, args.warmup_steps, args.learning_rate, "cosine"
            )
            optimizer.learning_rate = lr
            inputs, metadata = _make_data(
                examples=args.batch_size,
                batch_size=args.batch_size,
                seed=_derive_data_seed(args.seed, step),
                placement_mode=placement_mode,
                span=span,
                vocab_size=vocab_size,
                task_vocab_size=task_vocab_size,
                filler_vocab_size=filler_vocab_size,
                seq_len=seq_len,
                num_kv_pairs=num_kv_pairs,
                power_a=power_a,
                random_non_queries=random_non_queries,
            )
            positions, targets = _query_positions_and_targets(metadata)
            loss, gradients = loss_and_grad(model, inputs, targets, positions)
            gradients, _grad_norm = optim.clip_grad_norm(gradients, max_norm=1.0)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
            loss_value = float(loss.item())
            if not np.isfinite(loss_value):
                raise FloatingPointError(f"non-finite loss at optimizer step {step}")
            elapsed = time.perf_counter() - total_started
            writer.writerow({
                "step": step,
                "stage": stage_name,
                "placement_span": (
                    f"0-{fixed_span - 1}" if placement_mode == "fixed_kv_late_queries"
                    else "staggered" if placement_mode == "variable"
                    else "full-prefix" if span is None
                    else f"0-{span - 1}"
                ),
                "learning_rate": lr,
                "train_loss": loss_value,
                "elapsed_seconds": elapsed,
            })
            if step % 400 == 0 or step in boundaries:
                handle.flush()
                print(f"step={step}/{args.steps} stage={stage_name} loss={loss_value:.4f} lr={lr:.6g} elapsed={elapsed:.1f}s", flush=True)

            if step in boundaries:
                model.eval()
                checkpoint = checkpoint_dir / f"step{step}.safetensors"
                model.save_weights(str(checkpoint))
                checkpoint_evaluations = []
                for dist_name, dist_mode, dist_span in distributions:
                    result = _evaluate(
                        model,
                        examples=args.eval_examples,
                        batch_size=args.batch_size,
                        seed=args.eval_seed,
                        placement_mode=dist_mode,
                        span=dist_span,
                        vocab_size=vocab_size,
                        task_vocab_size=task_vocab_size,
                        filler_vocab_size=filler_vocab_size,
                        seq_len=seq_len,
                        num_kv_pairs=num_kv_pairs,
                        power_a=power_a,
                        random_non_queries=random_non_queries,
                    )
                    result["distribution"] = dist_name
                    checkpoint_evaluations.append(result)
                    print(
                        f"  eval={dist_name} acc={result['candidate_accuracy_pct']:.3f}% "
                        f"CE={result['candidate_ce']:.5f} EM={result['sequence_exact_match_pct']:.3f}% "
                        f"L0(v->k)={result['l0_value_to_paired_key_attention_mean']:.4f} "
                        f"L1(q->v)={result['l1_query_to_paired_value_attention_mean']:.4f}",
                        flush=True,
                    )
                # Paired sequence bootstrap by identical maps/query positions.
                bootstrap = {}
                by_name = {entry["distribution"]: entry for entry in checkpoint_evaluations}
                fixed_name = f"fixed_0_{fixed_span - 1}"
                reference = by_name[fixed_name]
                for dist_name in [
                    f"randomized_0_{random_span_1 - 1}",
                    f"randomized_0_{random_span_2 - 1}",
                    "randomized_before_first_query",
                ]:
                    other = by_name[dist_name]
                    bootstrap[dist_name] = {
                        "accuracy_delta_pp_randomized_minus_fixed": float(
                            100.0 * (np.mean(other["sequence_correct_counts"]) - np.mean(reference["sequence_correct_counts"])) / num_kv_pairs
                        ),
                        "accuracy_delta_95pct_ci_pp": _paired_bootstrap(
                            np.asarray(reference["sequence_correct_counts"]) / num_kv_pairs,
                            np.asarray(other["sequence_correct_counts"]) / num_kv_pairs,
                            seed=args.eval_seed + step,
                        ),
                        "exact_match_delta_pp": 100.0 * (
                            np.mean(other["sequence_exact_flags"]) - np.mean(reference["sequence_exact_flags"])
                        ),
                        "exact_match_delta_95pct_ci_pp": _paired_bootstrap(
                            np.asarray(reference["sequence_exact_flags"], dtype=np.float64),
                            np.asarray(other["sequence_exact_flags"], dtype=np.float64),
                            seed=args.eval_seed + step + 1,
                        ),
                    }
                stage_results.append({
                    "step": step,
                    "active_stage": _stage_for_step(
                        step, boundaries[:-1], num_kv_pairs
                    )[0],
                    "checkpoint": str(checkpoint),
                    "evaluations": [_clean_eval(entry) for entry in checkpoint_evaluations],
                    "paired_vs_fixed": bootstrap,
                })
                (output / "stage_evaluations.json").write_text(
                    json.dumps(stage_results, indent=2) + "\n"
                )
                model.train()

    summary = {
        "benchmark": "Zoology MQAR controlled KV-position curriculum",
        "architecture": "2-layer Plain RoPE Transformer",
        "sequence_length": seq_len,
        "kv_pairs_and_queries": num_kv_pairs,
        "model_config": {
            "vocab_size": vocab_size,
            "d_model": 128,
            "heads": 4,
            "intermediate_size": 512,
            "parameters": model.num_parameters(),
            "tied_embeddings": False,
        },
        "optimizer": {
            "name": "MLX AdamW",
            "betas": [0.9, 0.95],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "schedule": "linear warmup then cosine over full uninterrupted horizon",
            "optimizer_state_resets": 0,
        },
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "fresh_batch_each_step": True,
            "model_seed": args.seed,
            "data_seed": args.seed,
            "holdout_seed": args.eval_seed,
            "holdout_examples_per_distribution": args.eval_examples,
            "stage_boundaries": boundaries,
            "stages": [
                {"name": f"fixed_0_{fixed_span - 1}", "steps": [1, boundaries[0]], "positions": f"paired keys/values at fixed positions 0-{fixed_span - 1}"},
                {"name": f"randomized_0_{random_span_1 - 1}", "steps": [boundaries[0] + 1, boundaries[1]], "positions": f"random non-overlapping KV pairs in prefix 0-{random_span_1 - 1}"},
                {"name": f"randomized_0_{random_span_2 - 1}", "steps": [boundaries[1] + 1, boundaries[2]], "positions": f"random non-overlapping KV pairs in prefix 0-{random_span_2 - 1}"},
            ] + ([
                {"name": "staggered_variable", "steps": [boundaries[2] + 1, boundaries[3]], "positions": "each KV pair is written before its own query; later pairs may follow earlier queries"}
            ] if args.staggered_final_steps else []),
        },
        "initialization": init_fingerprint,
        "artifacts": {
            "training_csv": str(training_csv),
            "stage_evaluations_json": str(output / "stage_evaluations.json"),
            "checkpoints": [entry["checkpoint"] for entry in stage_results],
        },
        "elapsed_seconds": time.perf_counter() - total_started,
        "stage_results": stage_results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary={output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
