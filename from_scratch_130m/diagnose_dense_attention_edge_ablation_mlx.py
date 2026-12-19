"""Causally ablate attention edges for graduated queries in the Dense MQAR reader."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import _metrics
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _generate_stage2a_batch,
    _make_model,
)


DEFAULT_CHECKPOINT = Path(
    "from_scratch_130m/metrics/zoology_mqar_dense_bos_attn_masked/"
    "zoology_mqar_stage2a_dense_model42_data42.safetensors"
)
VARIANTS = (
    "dense_baseline",
    "remove_target_key_all_layers",
    "remove_target_key_layer0",
    "remove_target_key_layer1",
    "remove_target_value_all_layers",
    "remove_value_plus_1_all_layers",
    "remove_value_plus_2_all_layers",
    "remove_other_kv_prefix_all_layers",
    "remove_post_prefix_fillers_all_layers",
    "remove_random_edges_count_matched_to_fillers_all_layers",
)


def _allowed_mask(
    variant,
    metadata,
    *,
    length=128,
    n_layers=2,
    w_sink=1,
    w_nursery=16,
    random_seed=0,
    example_offset=0,
):
    if variant == "dense_baseline":
        return None
    layer_specific = variant.endswith("layer0") or variant.endswith("layer1")
    if layer_specific:
        allowed = np.ones((n_layers, len(metadata), length, length), dtype=bool)
    else:
        allowed = np.ones((len(metadata), length, length), dtype=bool)

    for row, item in enumerate(metadata):
        pairs = [
            (int(key_pos), int(value_pos))
            for key_pos, value_pos in item["query_context_positions"]
        ]
        kv_positions = {p for pair in pairs for p in pair}
        query_positions = {int(record[0]) for record in item["queries"]}
        for (query_pos, _key, _target), (key_pos, value_pos) in zip(
            item["queries"], pairs
        ):
            query_pos, key_pos, value_pos = (
                int(query_pos), int(key_pos), int(value_pos)
            )
            nursery_start = max(w_sink, query_pos - w_nursery + 1)
            if value_pos < w_sink or value_pos >= nursery_start:
                continue

            if variant.startswith("remove_target_key"):
                positions = [key_pos]
            elif variant == "remove_target_value_all_layers":
                positions = [value_pos]
            elif variant == "remove_value_plus_1_all_layers":
                positions = [value_pos + 1]
            elif variant == "remove_value_plus_2_all_layers":
                positions = [value_pos + 2]
            elif variant == "remove_other_kv_prefix_all_layers":
                positions = sorted(
                    kv_positions
                    - {key_pos, value_pos, value_pos + 1, value_pos + 2}
                )
            elif variant == "remove_post_prefix_fillers_all_layers":
                positions = [
                    p for p in range(33, query_pos)
                    if p not in query_positions
                ]
            elif variant == "remove_random_edges_count_matched_to_fillers_all_layers":
                n_remove = sum(
                    p not in query_positions for p in range(33, query_pos)
                )
                choices = [p for p in range(1, query_pos + 1) if p != key_pos]
                rng_seed = (
                    int(random_seed)
                    + int(example_offset) * 104_729
                    + row * 1_009
                    + query_pos * 9_176
                ) % (2**32 - 1)
                rng = np.random.RandomState(rng_seed)
                positions = (
                    rng.choice(choices, size=n_remove, replace=False).tolist()
                    if n_remove
                    else []
                )
            else:
                raise ValueError(f"unknown attention-edge variant: {variant}")

            positions = [p for p in positions if 0 <= p <= query_pos]
            if not positions:
                continue
            if variant == "remove_target_key_layer0":
                allowed[0, row, query_pos, positions] = False
            elif variant == "remove_target_key_layer1":
                allowed[1, row, query_pos, positions] = False
            elif layer_specific:
                raise ValueError(f"unexpected layer-specific variant: {variant}")
            else:
                allowed[row, query_pos, positions] = False
    return mx.array(allowed)


def _evaluate_variant(
    model,
    variant,
    *,
    examples,
    batch_size,
    seed,
    prepend_bos,
    config,
):
    totals = {
        "targets": 0,
        "candidate_correct": 0,
        "candidate_nll": 0.0,
        "sequences_exact": 0,
        "graduated_targets": 0,
        "graduated_correct": 0,
        "graduated_nll": 0.0,
        "graduated_sequences_exact": 0,
        "graduated_sequences": 0,
    }
    for start in range(0, examples, batch_size):
        size = min(batch_size, examples - start)
        inputs, labels, metadata = _generate_stage2a_batch(
            batch_size=size,
            seed=seed + start,
            prepend_bos=prepend_bos,
        )
        allowed = _allowed_mask(
            variant,
            metadata,
            length=int(inputs.shape[1]),
            n_layers=len(model.layers),
            w_sink=config.w_sink,
            w_nursery=16,
            random_seed=seed,
            example_offset=start,
        )
        logits = model(input_ids=inputs, attention_allow_mask=allowed)
        mx.eval(logits)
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
        totals["sequences_exact"] += metrics["sequence_exact_count"]
        n_graduated = metrics["graduated_query_count"]
        totals["graduated_targets"] += n_graduated
        totals["graduated_correct"] += metrics["graduated_correct_count"]
        totals["graduated_nll"] += (metrics["graduated_candidate_ce"] or 0.0) * n_graduated
        totals["graduated_sequences_exact"] += metrics["graduated_sequence_exact_count"]
        totals["graduated_sequences"] += metrics["graduated_sequence_count"]

    return {
        "candidate_accuracy_pct": 100.0 * totals["candidate_correct"] / max(1, totals["targets"]),
        "candidate_ce": totals["candidate_nll"] / max(1, totals["targets"]),
        "sequence_exact_match_pct": 100.0 * totals["sequences_exact"] / max(1, examples),
        "graduated_query_count": totals["graduated_targets"],
        "graduated_candidate_accuracy_pct": 100.0 * totals["graduated_correct"] / max(1, totals["graduated_targets"]),
        "graduated_candidate_ce": totals["graduated_nll"] / max(1, totals["graduated_targets"]),
        "graduated_sequence_exact_match_pct": 100.0 * totals["graduated_sequences_exact"] / max(1, totals["graduated_sequences"]),
    }


def diagnose(
    checkpoint,
    *,
    seed=42,
    examples=10_000,
    batch_size=250,
    eval_seed=700_042,
    variants=VARIANTS,
):
    config = _config("dense", prepend_bos=True, w_sink=1)
    model = _make_model(
        "dense", config, seed=seed, mask_bos_attention=True
    )
    model.load_weights(str(checkpoint))
    model.eval()
    results = {}
    for variant in variants:
        results[variant] = _evaluate_variant(
            model,
            variant,
            examples=examples,
            batch_size=batch_size,
            seed=eval_seed,
            prepend_bos=True,
            config=config,
        )
        result = results[variant]
        print(
            f"{variant}: graduated_acc={result['graduated_candidate_accuracy_pct']:.3f}% "
            f"ce={result['graduated_candidate_ce']:.4f} "
            f"em={result['graduated_sequence_exact_match_pct']:.3f}%",
            flush=True,
        )
    return {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "checkpoint": str(checkpoint),
        "seed": seed,
        "holdout_seed": eval_seed,
        "examples": examples,
        "attention_context": "Dense causal context; BOS is masked as a key for later queries.",
        "intervention": "Remove selected query-to-key attention edges only for graduated supervised queries; apply to both layers except the layer-specific target-key controls. SSM and residual inputs remain unchanged.",
        "variants": results,
        "interpretation_limit": "This tests attention-edge necessity in this checkpoint. It does not test whether the router can learn the policy, and key/value representations can still reach the query through SSM/residual paths.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(VARIANTS),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_attention_use_mlx/"
            "dense_attention_edge_ablation.json"
        ),
    )
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint,
        seed=args.seed,
        examples=args.examples,
        batch_size=args.batch_size,
        eval_seed=args.eval_seed,
        variants=tuple(args.variants),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
