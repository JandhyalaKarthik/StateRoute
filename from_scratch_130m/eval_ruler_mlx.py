"""Run the repository's synthetic Gaussian-needle diagnostic with an MLX LM.

This is deliberately named and reported as RULER-style. It is not the official
RULER text benchmark: the local fixture uses Gaussian vectors and checks the
attention mass assigned to synthetic value spans.
"""

import argparse
import random

import mlx.core as mx
import numpy as np
import torch

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX
from from_scratch_130m.eval_metrics import (
    RULER_KEY_LEN,
    RULER_VALUE_LEN,
    uniform_span_mass,
)
from stateroute.eval.ruler_benchmark import RULERBenchmarkSuite


def _host(value):
    return np.asarray(value)


def evaluate(
    checkpoint: str,
    seq_lengths=(256, 512, 1024),
    trials: int = 4,
    num_needles: int = 4,
    seed: int = 123,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mx.random.seed(seed)

    config = StateRoute130MConfig(intermediate_size=704)
    model = StateRoute130MCausalLMMLX(config, query_chunk_size=32)
    model.load_weights(checkpoint)
    model.eval()
    suite = RULERBenchmarkSuite(d_model=config.d_model, device="cpu")
    bytes_per_kv_token = 2 * config.num_kv_heads * config.d_head * 4

    print(
        "Synthetic RULER-style MLX evaluation (Gaussian vectors; "
        "no forced needle insertion; not official text RULER)"
    )
    print("seq_len trials attn_top1_pct target_key_retention_pct target_value_retention_pct mean_active kv_mib")

    all_results = []
    for length in seq_lengths:
        if length < 32:
            raise ValueError("seq_len must be at least 32 for the synthetic needle fixture")
        correct = key_hits = value_hits = active_total = 0
        for trial in range(trials):
            target = trial % num_needles
            x_torch, _, needle_starts = suite.generate_ruler_sequence(
                task_type="mniah",
                seq_len=length,
                num_needles=num_needles,
                target_needle_idx=target,
            )
            x = mx.array(x_torch.numpy().astype(np.float32))
            logits, layer_aux = model(inputs_embeds=x, return_aux_info=True)
            # Force model execution before extracting the last-layer diagnostics.
            mx.eval(logits)
            aux = layer_aux[-1]
            sorted_indices = _host(aux["final_key_order"])[0].astype(np.int64)
            sorted_active = _host(aux["final_active_mask"])[0].astype(bool)
            active_indices = sorted_indices[sorted_active]
            attention = _host(aux["final_attention"])[0][:, sorted_active]
            active_total += len(active_indices)

            candidate_mass = []
            for start in needle_starts:
                value_positions = np.arange(
                    start + RULER_KEY_LEN,
                    start + RULER_KEY_LEN + RULER_VALUE_LEN,
                )
                selected = np.isin(active_indices, value_positions)
                candidate_mass.append(float(attention[:, selected].sum()) if selected.any() else 0.0)

            target_start = needle_starts[target]
            key_positions = np.arange(target_start, target_start + RULER_KEY_LEN)
            value_positions = np.arange(
                target_start + RULER_KEY_LEN,
                target_start + RULER_KEY_LEN + RULER_VALUE_LEN,
            )
            key_hits += int(np.isin(active_indices, key_positions).any())
            value_hits += int(np.isin(active_indices, value_positions).any())

            other_mass = max((m for i, m in enumerate(candidate_mass) if i != target), default=0.0)
            # candidate_mass scores the 12-token value payload, so its uniform
            # baseline must use that same span (not the 16-token key+value needle).
            expected_uniform = uniform_span_mass(
                config.num_heads, RULER_VALUE_LEN, len(active_indices)
            )
            correct += int(candidate_mass[target] > other_mass and candidate_mass[target] > expected_uniform)
            del logits, layer_aux, x

        total = trials
        mean_active = active_total / total
        kv_mib = mean_active * bytes_per_kv_token / (1024 * 1024)
        result = {
            "seq_len": length,
            "trials": total,
            "attention_top1_accuracy_pct": 100.0 * correct / total,
            "target_key_retention_pct": 100.0 * key_hits / total,
            "target_value_retention_pct": 100.0 * value_hits / total,
            "mean_active_tokens": mean_active,
            "mean_kv_mib": kv_mib,
        }
        all_results.append(result)
        print(
            f"{length:7d} {total:6d} {result['attention_top1_accuracy_pct']:13.1f} "
            f"{result['target_key_retention_pct']:24.1f} "
            f"{result['target_value_retention_pct']:26.1f} {mean_active:12.1f} {kv_mib:7.2f}"
        )
    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--num-needles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    evaluate(
        checkpoint=args.checkpoint,
        seq_lengths=args.seq_lengths,
        trials=args.trials,
        num_needles=args.num_needles,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
