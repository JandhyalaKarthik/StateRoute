"""Paired sequence-level comparison of two dense StateRoute MQAR checkpoints."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_mqar_stateroute_staggered_curriculum_mlx import _build_model
from from_scratch_130m.run_zoology_mqar_mlx import (
    _metrics_from_query_logits,
    _query_positions_and_targets,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig


def _evaluate_checkpoint(checkpoint, *, seed, eval_seed, scale, examples, batch_size, dt_cap):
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
        w_nursery=64,
        k_max=0,
        tie_word_embeddings=False,
    )
    model, _, _ = _build_model(seed, config, dt_cap, layer0_ssm_output_scale=scale)
    model.load_weights(str(checkpoint))
    model.eval()

    sequence_correct_counts = []
    sequence_exact_flags = []
    candidate_nll_sum = 0.0
    full_nll_sum = 0.0
    target_count = 0
    generation_batch = 250
    for start in range(0, examples, generation_batch):
        count = min(generation_batch, examples - start)
        inputs, _, metadata = generate_zoology_batch(
            vocab_size=2048,
            task_vocab_size=2048,
            filler_vocab_size=2048,
            input_seq_len=64,
            num_kv_pairs=4,
            batch_size=count,
            seed=eval_seed + start,
            power_a=1.0,
            random_non_queries=True,
            placement_mode="variable",
            kv_position_span=None,
        )
        for offset in range(0, count, batch_size):
            size = min(batch_size, count - offset)
            batch_meta = metadata[offset : offset + size]
            positions, _ = _query_positions_and_targets(batch_meta)
            logits = model(
                input_ids=inputs[offset : offset + size],
                logits_positions=positions,
            )
            mx.eval(logits)
            metrics = _metrics_from_query_logits(logits, batch_meta)
            sequence_correct_counts.extend(metrics["sequence_candidate_correct_counts"])
            sequence_exact_flags.extend(metrics["sequence_exact_flags"])
            batch_targets = metrics["target_count"]
            candidate_nll_sum += metrics["candidate_ce"] * batch_targets
            full_nll_sum += metrics["full_vocab_ce"] * batch_targets
            target_count += batch_targets

    correct_counts = np.asarray(sequence_correct_counts, dtype=np.int16)
    exact_flags = np.asarray(sequence_exact_flags, dtype=np.int8)
    return {
        "checkpoint": str(checkpoint),
        "layer0_ssm_output_scale": float(scale),
        "examples": int(examples),
        "targets": int(target_count),
        "candidate_accuracy_pct": 100.0 * float(correct_counts.sum()) / target_count,
        "candidate_ce": candidate_nll_sum / target_count,
        "full_vocab_ce": full_nll_sum / target_count,
        "sequence_exact_match_pct": 100.0 * float(exact_flags.mean()),
        "sequence_correct_counts": correct_counts.tolist(),
        "sequence_exact_flags": exact_flags.tolist(),
    }


def _paired_cluster_bootstrap(base, candidate, *, replicates, seed):
    base_counts = np.asarray(base["sequence_correct_counts"], dtype=np.float64)
    candidate_counts = np.asarray(candidate["sequence_correct_counts"], dtype=np.float64)
    base_exact = np.asarray(base["sequence_exact_flags"], dtype=np.float64)
    candidate_exact = np.asarray(candidate["sequence_exact_flags"], dtype=np.float64)
    if len(base_counts) != len(candidate_counts):
        raise ValueError("checkpoint evaluations must contain identical sequence counts")

    delta_query_counts = candidate_counts - base_counts
    delta_exact = candidate_exact - base_exact
    rng = np.random.default_rng(seed)
    n = len(base_counts)
    acc_samples = []
    em_samples = []
    chunk_size = min(128, replicates)
    remaining = replicates
    while remaining:
        current = min(chunk_size, remaining)
        indices = rng.integers(0, n, size=(current, n))
        acc_samples.extend((100.0 * delta_query_counts[indices].mean(axis=1) / 4.0).tolist())
        em_samples.extend((100.0 * delta_exact[indices].mean(axis=1)).tolist())
        remaining -= current

    return {
        "delta_accuracy_pp": 100.0 * float(delta_query_counts.mean()) / 4.0,
        "delta_exact_match_pp": 100.0 * float(delta_exact.mean()),
        "paired_accuracy_95ci_pp": np.percentile(acc_samples, [2.5, 97.5]).tolist(),
        "paired_exact_match_95ci_pp": np.percentile(em_samples, [2.5, 97.5]).tolist(),
        "sequences_candidate_improved": int(np.sum(delta_query_counts > 0)),
        "sequences_candidate_worsened": int(np.sum(delta_query_counts < 0)),
        "sequences_candidate_tied": int(np.sum(delta_query_counts == 0)),
        "sequences_em_improved": int(np.sum(delta_exact > 0)),
        "sequences_em_worsened": int(np.sum(delta_exact < 0)),
        "sequences_em_tied": int(np.sum(delta_exact == 0)),
        "bootstrap_replicates": int(replicates),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--baseline-scale", type=float, default=1.0)
    parser.add_argument("--candidate-scale", type=float, required=True)
    parser.add_argument("--dt-cap", type=float, default=5.0)
    parser.add_argument("--examples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=170042)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.examples % 250:
        parser.error("examples must be divisible by 250")

    base = _evaluate_checkpoint(
        args.baseline_checkpoint,
        seed=args.seed,
        eval_seed=args.eval_seed,
        scale=args.baseline_scale,
        examples=args.examples,
        batch_size=args.batch_size,
        dt_cap=args.dt_cap,
    )
    candidate = _evaluate_checkpoint(
        args.candidate_checkpoint,
        seed=args.seed,
        eval_seed=args.eval_seed,
        scale=args.candidate_scale,
        examples=args.examples,
        batch_size=args.batch_size,
        dt_cap=args.dt_cap,
    )
    result = {
        "benchmark": "paired sequence-level dense StateRoute staggered MQAR checkpoint comparison",
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "placement_mode": "variable",
        "baseline": base,
        "candidate": candidate,
        "paired_delta": _paired_cluster_bootstrap(
            base,
            candidate,
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed,
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "baseline" and k != "candidate"}, indent=2))
    for label, arm in (("baseline", base), ("candidate", candidate)):
        print(
            f"{label}: acc={arm['candidate_accuracy_pct']:.5f}% "
            f"CE={arm['candidate_ce']:.7f} EM={arm['sequence_exact_match_pct']:.5f}%"
        )
    print(f"results={output}")


if __name__ == "__main__":
    main()
