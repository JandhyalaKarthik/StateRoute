"""Probe which trained path supports retrieval of Zoology's position-zero pair.

The diagnostic evaluates one query per example: the query whose context pair is
at positions (0, 1). It records ordinary candidate accuracy, attention mass on
positions 1-3, and inference-time ablations of each block's SSM output scale.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import generate_zoology_batch
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import _config, _make_model


def diagnose(
    checkpoint: Path, *, model_seed: int, holdout_seed: int, examples: int,
    w_sink: int = 0,
):
    config = _config("learned", prepend_bos=False, w_sink=w_sink)

    def load_model():
        model = _make_model("learned", config, seed=model_seed)
        model.load_weights(str(checkpoint))
        model.eval()
        return model

    models = {
        "baseline": load_model(),
        "ssm_output_scale_zero_both_layers": load_model(),
        "ssm_output_scale_zero_layer0_only": load_model(),
        "ssm_output_scale_zero_layer1_only": load_model(),
        "remove_target_key0_attention_layer0": load_model(),
        "remove_target_key0_attention_both_layers": load_model(),
        "remove_target_value1_attention_both_layers": load_model(),
        "remove_target_pair_attention_both_layers": load_model(),
    }
    models["ssm_output_scale_zero_both_layers"].layers[0].ssm_scale = mx.zeros_like(
        models["ssm_output_scale_zero_both_layers"].layers[0].ssm_scale
    )
    models["ssm_output_scale_zero_both_layers"].layers[1].ssm_scale = mx.zeros_like(
        models["ssm_output_scale_zero_both_layers"].layers[1].ssm_scale
    )
    models["ssm_output_scale_zero_layer0_only"].layers[0].ssm_scale = mx.zeros_like(
        models["ssm_output_scale_zero_layer0_only"].layers[0].ssm_scale
    )
    models["ssm_output_scale_zero_layer1_only"].layers[1].ssm_scale = mx.zeros_like(
        models["ssm_output_scale_zero_layer1_only"].layers[1].ssm_scale
    )

    inputs, _labels, metadata = generate_zoology_batch(
        vocab_size=256,
        input_seq_len=128,
        num_kv_pairs=16,
        batch_size=examples,
        seed=holdout_seed,
        random_non_queries=True,
    )
    inputs = np.asarray(inputs)
    pair0_records = []
    for row, item in enumerate(metadata):
        for query_index, context_pair in enumerate(item["query_context_positions"]):
            if tuple(context_pair) == (0, 1):
                position, key, target = item["queries"][query_index]
                pair0_records.append((row, int(position), int(key), int(target)))
                break
    if len(pair0_records) != examples:
        raise AssertionError("failed to find exactly one position-zero pair query per example")

    groups = defaultdict(list)
    for record in pair0_records:
        groups[record[1]].append(record)
    correct = {name: 0 for name in models}
    candidate_ce = {name: 0.0 for name in models}
    attention_mass = {position: [] for position in (1, 2, 3)}
    edge_interventions = {
        "remove_target_key0_attention_layer0": [(0, 0)],
        "remove_target_key0_attention_both_layers": [(0, 0), (1, 0)],
        "remove_target_value1_attention_both_layers": [(0, 1), (1, 1)],
        "remove_target_pair_attention_both_layers": [
            (0, 0), (0, 1), (1, 0), (1, 1)
        ],
    }

    for query_position, group in sorted(groups.items()):
        rows = np.asarray([record[0] for record in group])
        prefix = mx.array(inputs[rows, : query_position + 1].astype(np.int32))
        outputs = {}
        baseline_aux = None
        for name, model in models.items():
            attention_allow_mask = None
            if name in edge_interventions:
                length = int(prefix.shape[1])
                batch_size = int(prefix.shape[0])
                allow = np.ones((2, batch_size, length, length), dtype=bool)
                for layer_idx, key_pos in edge_interventions[name]:
                    allow[layer_idx, :, query_position, key_pos] = False
                attention_allow_mask = mx.array(allow)
            logits, aux = model(
                input_ids=prefix,
                return_aux_info=True,
                attention_allow_mask=attention_allow_mask,
            )
            outputs[name] = logits
            if name == "baseline":
                baseline_aux = aux
        mx.eval(*outputs.values(), baseline_aux[1]["final_attention"], baseline_aux[1]["final_key_order"])

        logits_by_model = {
            name: np.asarray(logits)[:, query_position, :]
            for name, logits in outputs.items()
        }
        layer1_attention = np.asarray(baseline_aux[1]["final_attention"])
        sorted_positions = np.asarray(baseline_aux[1]["final_key_order"])
        for local_row, (original_row, _position, _key, target) in enumerate(group):
            candidates = np.asarray(metadata[original_row]["candidate_values"], dtype=np.int64)
            target_slot = int(np.flatnonzero(candidates == target)[0])
            for name in models:
                candidate_logits = logits_by_model[name][local_row, candidates]
                correct[name] += int(candidates[int(candidate_logits.argmax())] == target)
                candidate_ce[name] += float(
                    np.logaddexp.reduce(candidate_logits) - candidate_logits[target_slot]
                )
            for position in attention_mass:
                slots = np.flatnonzero(sorted_positions[local_row] == position)
                if len(slots) != 1:
                    raise AssertionError(f"attention routing order lost position {position}")
                attention_mass[position].append(
                    float(layer1_attention[local_row, :, slots[0]].mean())
                )

    return {
        "checkpoint": str(checkpoint),
        "model_seed": model_seed,
        "holdout_seed": holdout_seed,
        "w_sink": w_sink,
        "pair0_queries": len(pair0_records),
        "candidate_chance_pct": 6.25,
        "pair0_candidate_accuracy_pct": {
            name: 100.0 * value / examples for name, value in correct.items()
        },
        "pair0_candidate_ce": {
            name: value / examples for name, value in candidate_ce.items()
        },
        "layer1_mean_attention_mass_at_original_positions": {
            str(position): float(np.mean(values))
            for position, values in attention_mass.items()
        },
        "note": (
            "Queries are selected by metadata context_positions=(0,1) and each "
            "forward pass ends at its query position. SSM ablation zeroes the "
            "selected output LayerScale(s); B-projection router scoring remains active. "
            "Attention-edge ablations remove only the query-position attention edge; "
            "SSM and residual inputs remain unchanged."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_stage2a_anchorfix_bce01/"
            "zoology_mqar_stage2a_learned_model43_data43.safetensors"
        ),
    )
    parser.add_argument("--model-seed", type=int, default=43)
    parser.add_argument("--holdout-seed", type=int, default=700042)
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--w-sink", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/zoology_mqar_stage2a_anchorfix_bce01/"
            "pair0_path_diagnostic.json"
        ),
    )
    args = parser.parse_args()
    result = diagnose(
        args.checkpoint,
        model_seed=args.model_seed,
        holdout_seed=args.holdout_seed,
        examples=args.examples,
        w_sink=args.w_sink,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
