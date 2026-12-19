"""Zero-shot evaluate curriculum checkpoints on staggered variable MQAR."""

import json
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_mqar_position_curriculum_mlx import CurriculumPlainRoPELM
from from_scratch_130m.run_zoology_mqar_mlx import generate_zoology_batch
from from_scratch_130m.src.config import StateRoute130MConfig


def _cluster_bootstrap_accuracy(correct, counts, *, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = correct.shape[0]
    estimates = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        sample = rng.integers(0, n, size=n)
        denominator = counts[sample].sum()
        estimates[i] = 100.0 * correct[sample].sum() / denominator if denominator else np.nan
    return [float(x) for x in np.nanpercentile(estimates, [2.5, 97.5])]


def evaluate_seed(seed, *, examples=10000, inference_batch=64, root=None,
                  run_prefix="zoology_mqar_kv_position_curriculum_plain_rope",
                  run_date="2026-12-09", checkpoint_step=8000):
    holdout_seed = 700000 + seed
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
        w_sink=0,
        w_nursery=64,
        k_max=0,
        tie_word_embeddings=False,
    )
    mx.random.seed(seed)
    model = CurriculumPlainRoPELM(config)
    checkpoint = (
        Path(root)
        / f"{run_prefix}_seed{seed}_{run_date}"
        / "checkpoints"
        / f"step{checkpoint_step}.safetensors"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    model.load_weights(str(checkpoint))
    model.eval()

    groups = {
        "pair_value_position_0_31": {"correct": [], "nll": [], "l0_heads": [], "l1_heads": [], "l0_uniform": [], "l1_uniform": [], "value_positions": []},
        "pair_value_position_32_plus": {"correct": [], "nll": [], "l0_heads": [], "l1_heads": [], "l0_uniform": [], "l1_uniform": [], "value_positions": []},
    }
    sequence_counts = {name: [] for name in groups}
    sequence_correct = {name: [] for name in groups}
    sequence_exact = []
    all_correct = []
    all_nll = []
    query_count = 0
    generation_batch = 250

    for start in range(0, examples, generation_batch):
        count = min(generation_batch, examples - start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=2048,
            task_vocab_size=2048,
            filler_vocab_size=2048,
            input_seq_len=64,
            num_kv_pairs=4,
            batch_size=count,
            seed=holdout_seed + start,
            power_a=1.0,
            random_non_queries=True,
            placement_mode="variable",
        )
        for offset in range(0, count, inference_batch):
            size = min(inference_batch, count - offset)
            batch_meta = metadata[offset : offset + size]
            positions = np.asarray(
                [[int(q[0]) for q in row["queries"]] for row in batch_meta],
                dtype=np.int32,
            )
            logits, attentions = model(
                input_ids=inputs[offset : offset + size],
                logits_positions=positions,
                return_attentions=True,
            )
            mx.eval(logits, *attentions)
            logits_np = np.asarray(logits)
            attn_np = [np.asarray(a) for a in attentions]

            for row_index, item in enumerate(batch_meta):
                row_hits = []
                local_counts = {name: 0 for name in groups}
                local_correct = {name: 0 for name in groups}
                for qi, (query_pos, _key, target) in enumerate(item["queries"]):
                    key_pos, value_pos = item["query_context_positions"][qi]
                    group_name = (
                        "pair_value_position_0_31"
                        if value_pos <= 31
                        else "pair_value_position_32_plus"
                    )
                    group = groups[group_name]
                    candidates = np.asarray(item["candidate_values"], dtype=np.int64)
                    scores = logits_np[row_index, qi]
                    candidate_scores = scores[candidates]
                    target_slot = int(np.flatnonzero(candidates == target)[0])
                    nll = float(np.logaddexp.reduce(candidate_scores) - candidate_scores[target_slot])
                    hit = int(candidates[int(candidate_scores.argmax())] == target)
                    row_hits.append(hit)
                    all_correct.append(hit)
                    all_nll.append(nll)
                    local_counts[group_name] += 1
                    local_correct[group_name] += hit
                    group["correct"].append(hit)
                    group["nll"].append(nll)
                    group["value_positions"].append(int(value_pos))

                    l0_heads = np.asarray(attn_np[0][row_index, :, value_pos, key_pos], dtype=np.float64)
                    l1_heads = np.asarray(attn_np[1][row_index, :, query_pos, value_pos], dtype=np.float64)
                    group["l0_heads"].append(l0_heads)
                    group["l1_heads"].append(l1_heads)
                    group["l0_uniform"].append(1.0 / (value_pos + 1))
                    group["l1_uniform"].append(1.0 / (query_pos + 1))
                    query_count += 1

                sequence_exact.append(int(all(row_hits)))
                for name in groups:
                    sequence_counts[name].append(local_counts[name])
                    sequence_correct[name].append(local_correct[name])

    results = {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step,
        "holdout_seed": holdout_seed,
        "examples": examples,
        "query_count": query_count,
        "placement_mode": "variable: each KV pair is placed before its corresponding query",
        "overall": {
            "candidate_accuracy_pct": 100.0 * float(np.mean(all_correct)),
            "candidate_ce": float(np.mean(all_nll)),
            "sequence_exact_match_pct": 100.0 * float(np.mean(sequence_exact)),
            "exact_sequences": int(np.sum(sequence_exact)),
        },
        "position_groups": {},
    }
    for group_index, (name, group) in enumerate(groups.items()):
        correct = np.asarray(group["correct"], dtype=np.float64)
        nll = np.asarray(group["nll"], dtype=np.float64)
        seq_correct = np.asarray(sequence_correct[name], dtype=np.float64)
        seq_counts = np.asarray(sequence_counts[name], dtype=np.float64)
        l0 = np.asarray(group["l0_heads"], dtype=np.float64)
        l1 = np.asarray(group["l1_heads"], dtype=np.float64)
        results["position_groups"][name] = {
            "target_count": int(len(correct)),
            "target_fraction_pct": 100.0 * len(correct) / query_count,
            "candidate_accuracy_pct": 100.0 * float(correct.mean()) if len(correct) else None,
            "candidate_accuracy_cluster_bootstrap_95pct_ci_pct": (
                _cluster_bootstrap_accuracy(
                    seq_correct, seq_counts, seed=holdout_seed + group_index
                )
                if seq_counts.sum() else None
            ),
            "candidate_ce": float(nll.mean()) if len(nll) else None,
            "mean_value_position": float(np.mean(group["value_positions"])) if group["value_positions"] else None,
            "l0_value_to_key_attention_mean_by_head": np.mean(l0, axis=0).tolist() if len(l0) else None,
            "l0_value_to_key_attention_mean_max_head": float(np.max(np.mean(l0, axis=0))) if len(l0) else None,
            "l0_mean_per_query_max_head_mass": float(np.mean(np.max(l0, axis=1))) if len(l0) else None,
            "l0_causal_uniform_reference_pct": 100.0 * float(np.mean(group["l0_uniform"])) if group["l0_uniform"] else None,
            "l1_query_to_value_attention_mean_by_head": np.mean(l1, axis=0).tolist() if len(l1) else None,
            "l1_query_to_value_attention_mean_max_head": float(np.max(np.mean(l1, axis=0))) if len(l1) else None,
            "l1_mean_per_query_max_head_mass": float(np.mean(np.max(l1, axis=1))) if len(l1) else None,
            "l1_causal_uniform_reference_pct": 100.0 * float(np.mean(group["l1_uniform"])) if group["l1_uniform"] else None,
        }
    del model
    mx.clear_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-prefix", default="zoology_mqar_kv_position_curriculum_plain_rope")
    parser.add_argument("--run-date", default="2026-12-09")
    parser.add_argument("--checkpoint-step", type=int, default=8000)
    parser.add_argument("--output-dir", default="from_scratch_130m/metrics/zoology_mqar_curriculum_staggered_zero_shot_2026-12-10")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = [
        evaluate_seed(
            seed,
            root="from_scratch_130m/metrics",
            run_prefix=args.run_prefix,
            run_date=args.run_date,
            checkpoint_step=args.checkpoint_step,
        )
        for seed in (42, 43, 44)
    ]
    payload = {
        "benchmark": "Zoology MQAR controlled staggered-variable zero-shot transfer",
        "description": "Each query asks for a key-value pair whose write precedes that query; pairs may be written after earlier queries.",
        "position_split": "in-range when paired value position <= 31; out-of-range when paired value position >= 32 (includes a pair crossing the 31/32 boundary).",
        "results": results,
    }
    path = output / "results.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)
    print(f"saved={path}", flush=True)


if __name__ == "__main__":
    main()
