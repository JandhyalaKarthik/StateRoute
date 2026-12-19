"""Inspect attention and residual-branch use on saved Zoology MQAR checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from from_scratch_130m.run_zoology_mqar_mlx import (
    _query_positions_and_targets,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX

def _model(
    checkpoint: Path,
    *,
    ssm_scale_init: float,
    capture: bool,
    seq_len: int = 1024,
    attention_gate_mode: str = "identity",
    post_scan_rmsnorm: bool = False,
):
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
        w_nursery=seq_len,
        k_max=0,
        tie_word_embeddings=False,
        ssm_scale_init=ssm_scale_init,
    )
    model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=32,
        use_rope=True,
        ssm_output_scale=1.0,
        ssm_scale_init=ssm_scale_init,
        attention_gate_mode=attention_gate_mode,
        capture_attention_weights=capture,
        capture_branch_stats=capture,
        post_scan_rmsnorm=post_scan_rmsnorm,
    )
    model.load_weights(str(checkpoint))
    model.eval()
    return model


def _attention_summary(values: dict[str, list[float]]) -> dict[str, float]:
    return {name: float(np.mean(samples)) for name, samples in values.items()}


def diagnose_checkpoint(
    *,
    name: str,
    checkpoint: Path,
    ssm_scale_init: float,
    examples: int,
    batch_size: int,
    data_seed: int,
    verify_capture_parity: bool,
    seq_len: int = 1024,
    attention_gate_mode: str = "identity",
    post_scan_rmsnorm: bool = False,
) -> dict:
    if examples <= 0 or batch_size <= 0:
        raise ValueError("examples and batch_size must be positive")
    capture_model = _model(
        checkpoint,
        ssm_scale_init=ssm_scale_init,
        capture=True,
        seq_len=seq_len,
        attention_gate_mode=attention_gate_mode,
        post_scan_rmsnorm=post_scan_rmsnorm,
    )
    reference_model = None
    max_capture_logit_diff = None
    if verify_capture_parity:
        reference_model = _model(
            checkpoint,
            ssm_scale_init=ssm_scale_init,
            capture=False,
            seq_len=seq_len,
            attention_gate_mode=attention_gate_mode,
            post_scan_rmsnorm=post_scan_rmsnorm,
        )

    layer_stats = [
        {
            key: []
            for key in (
                "entropy_nats",
                "normalized_entropy",
                "max_attention_weight",
                "target_key_mass",
                "target_value_mass",
                "target_pair_mass",
                "causal_uniform_pair_mass",
                "top1_on_key_or_value",
            )
        }
        for _ in range(2)
    ]
    branch_stats = [
        {
            "ssm_branch_rms": [],
            "attention_branch_rms": [],
            "ssm_to_attention_branch_rms": [],
            "scan_pre_norm_rms": [],
            "scan_pre_norm_absmax": [],
            "scan_pre_norm_token_rms_p95": [],
            "scan_pre_norm_token_rms_p99": [],
            "scan_pre_norm_token_rms_p999": [],
            "scan_pre_norm_token_rms_max": [],
            "scan_post_norm_rms": [],
            "scan_post_norm_absmax": [],
            "scan_post_norm_token_rms_p95": [],
            "scan_post_norm_token_rms_p99": [],
            "scan_post_norm_token_rms_p999": [],
            "scan_post_norm_token_rms_max": [],
            "post_scan_norm_weight_rms": [],
            "ssm_raw_output_rms": [],
            "ssm_raw_output_absmax": [],
            "ssm_out_proj_weight_rms": [],
            "ssm_out_proj_weight_absmax": [],
        }
        for _ in range(2)
    ]
    addition_stats = [
        {
            "attention_nonzero_fraction": [],
            "attention_addition_rounded_away_fraction": [],
        }
        for _ in range(2)
    ]
    candidate_nll: list[float] = []
    candidate_hits: list[int] = []
    sequence_exact: list[int] = []
    query0_hits: list[int] = []

    for start in range(0, examples, batch_size):
        size = min(batch_size, examples - start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=2048,
            task_vocab_size=2048,
            filler_vocab_size=2048,
            input_seq_len=seq_len,
            num_kv_pairs=16,
            batch_size=size,
            seed=data_seed + start,
            power_a=1.0,
            random_non_queries=True,
        )
        positions, _targets = _query_positions_and_targets(metadata)
        logits, aux = capture_model(
            input_ids=inputs,
            logits_positions=positions,
            return_aux_info=True,
        )
        eval_values = [logits]
        for layer in aux:
            eval_values.extend(
                [layer["attention_weights"], layer["final_key_order"]]
            )
            eval_values.extend(
                layer[key]
                for key in (
                    "ssm_branch_rms",
                    "attention_branch_rms",
                    "ssm_to_attention_branch_rms",
                    "scan_pre_norm_rms",
                    "scan_pre_norm_absmax",
                    "scan_pre_norm_token_rms_p95",
                    "scan_pre_norm_token_rms_p99",
                    "scan_pre_norm_token_rms_p999",
                    "scan_pre_norm_token_rms_max",
                    "scan_post_norm_rms",
                    "scan_post_norm_absmax",
                    "scan_post_norm_token_rms_p95",
                    "scan_post_norm_token_rms_p99",
                    "scan_post_norm_token_rms_p999",
                    "scan_post_norm_token_rms_max",
                    "post_scan_norm_weight_rms",
                    "ssm_raw_output_rms",
                    "ssm_raw_output_absmax",
                    "ssm_out_proj_weight_rms",
                    "ssm_out_proj_weight_absmax",
                )
            )
        mx.eval(*eval_values)
        logits_np = np.asarray(logits, dtype=np.float32)
        if reference_model is not None and max_capture_logit_diff is None:
            reference_logits = reference_model(
                input_ids=inputs, logits_positions=positions
            )
            mx.eval(reference_logits)
            max_capture_logit_diff = float(
                np.max(np.abs(logits_np - np.asarray(reference_logits, dtype=np.float32)))
            )

        attentions = [
            np.asarray(layer["attention_weights"], dtype=np.float32)
            for layer in aux
        ]
        orders = [
            np.asarray(layer["final_key_order"], dtype=np.int32)
            for layer in aux
        ]
        for layer_idx, layer in enumerate(aux):
            for metric in branch_stats[layer_idx]:
                branch_stats[layer_idx][metric].append(float(layer[metric].item()))
            for metric in addition_stats[layer_idx]:
                addition_stats[layer_idx][metric].append(float(layer[metric].item()))

        for row, item in enumerate(metadata):
            candidates = np.asarray(item["candidate_values"], dtype=np.int64)
            row_hits = []
            for query_idx, ((qpos, _key, target), (key_pos, value_pos)) in enumerate(
                zip(item["queries"], item["query_context_positions"])
            ):
                scores = logits_np[row, query_idx, candidates]
                target_slot = int(np.flatnonzero(candidates == target)[0])
                candidate_nll.append(
                    float(np.logaddexp.reduce(scores) - scores[target_slot])
                )
                hit = int(candidates[int(scores.argmax())] == target)
                candidate_hits.append(hit)
                row_hits.append(hit)
                if query_idx == 0:
                    query0_hits.append(hit)
                for layer_idx in range(2):
                    inverse_order = np.argsort(orders[layer_idx][row])
                    # The block stores weights in score-sorted key order.
                    probs = attentions[layer_idx][row, :, int(qpos), :][
                        :, inverse_order
                    ]
                    entropy = -np.sum(
                        probs * np.log(np.maximum(probs, np.finfo(np.float32).tiny)),
                        axis=-1,
                    )
                    top_pos = probs.argmax(axis=-1)
                    stats = layer_stats[layer_idx]
                    stats["entropy_nats"].append(float(entropy.mean()))
                    stats["normalized_entropy"].append(
                        float(entropy.mean() / max(np.log(int(qpos) + 1), 1e-12))
                    )
                    stats["max_attention_weight"].append(float(probs.max(axis=-1).mean()))
                    stats["target_key_mass"].append(float(probs[:, int(key_pos)].mean()))
                    stats["target_value_mass"].append(float(probs[:, int(value_pos)].mean()))
                    stats["target_pair_mass"].append(
                        float((probs[:, int(key_pos)] + probs[:, int(value_pos)]).mean())
                    )
                    stats["causal_uniform_pair_mass"].append(
                        float(2.0 / (int(qpos) + 1))
                    )
                    stats["top1_on_key_or_value"].append(
                        float(np.mean((top_pos == int(key_pos)) | (top_pos == int(value_pos))))
                    )
            sequence_exact.append(int(all(row_hits)))

    # A small matched candidate-loss gradient probe audits whether a large
    # residual branch is associated with weak attention-projection gradients.
    grad_examples = min(8, examples)
    grad_inputs, _grad_labels, grad_metadata = generate_zoology_batch(
        vocab_size=2048,
        task_vocab_size=2048,
        filler_vocab_size=2048,
        input_seq_len=seq_len,
        num_kv_pairs=16,
        batch_size=grad_examples,
        seed=data_seed,
        power_a=1.0,
        random_non_queries=True,
    )
    grad_positions = np.asarray(
        [[int(q[0]) for q in item["queries"]] for item in grad_metadata],
        dtype=np.int32,
    )
    grad_candidates = np.asarray(
        [item["candidate_values"] for item in grad_metadata], dtype=np.int32
    )
    grad_targets = np.asarray(
        [[int(q[2]) for q in item["queries"]] for item in grad_metadata],
        dtype=np.int32,
    )
    grad_target_slots = np.asarray(
        [
            [int(np.flatnonzero(grad_candidates[row] == target)[0]) for target in row_targets]
            for row, row_targets in enumerate(grad_targets)
        ],
        dtype=np.int32,
    )
    for layer in capture_model.layers:
        layer.capture_attention_weights = False
        layer.capture_branch_stats = False

    def candidate_loss(model, input_ids, positions, candidates, target_slots):
        query_logits = model(input_ids=input_ids, logits_positions=positions)
        candidate_indices = mx.broadcast_to(
            candidates[:, None, :],
            (candidates.shape[0], query_logits.shape[1], candidates.shape[1]),
        )
        selected_logits = mx.take_along_axis(
            query_logits, candidate_indices, axis=-1
        )
        correct_logits = mx.take_along_axis(
            selected_logits, target_slots[..., None], axis=-1
        ).squeeze(-1)
        return mx.mean(mx.logsumexp(selected_logits, axis=-1) - correct_logits)

    grad_loss, gradients = nn.value_and_grad(capture_model, candidate_loss)(
        capture_model,
        grad_inputs,
        mx.array(grad_positions),
        mx.array(grad_candidates),
        mx.array(grad_target_slots),
    )
    flat_gradients = dict(tree_flatten(gradients))
    mx.eval(grad_loss, *flat_gradients.values())
    gradient_norms = []
    for layer_idx in range(2):
        layer_result = {}
        for parameter_name in (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "out_proj.weight",
            "ssm_scale",
            "ssm.b_proj.weight",
            "ssm.c_proj.weight",
            "ssm.dt_proj.weight",
            "ssm.out_proj.weight",
        ):
            match = [
                value
                for path, value in flat_gradients.items()
                if path.endswith(f"layers.{layer_idx}.{parameter_name}")
            ]
            if match:
                array = np.asarray(match[0], dtype=np.float64)
                layer_result[parameter_name] = float(np.linalg.norm(array))
        gradient_norms.append(layer_result)
    grad_logits = capture_model(
        input_ids=grad_inputs, logits_positions=mx.array(grad_positions)
    )
    mx.eval(grad_logits)
    grad_logits_np = np.asarray(grad_logits, dtype=np.float32)
    grad_hits = []
    grad_nll = []
    for row, item in enumerate(grad_metadata):
        candidates = np.asarray(item["candidate_values"], dtype=np.int64)
        for query_idx, (_pos, _key, target) in enumerate(item["queries"]):
            scores = grad_logits_np[row, query_idx, candidates]
            target_idx = int(np.flatnonzero(candidates == target)[0])
            grad_nll.append(
                float(np.logaddexp.reduce(scores) - scores[target_idx])
            )
            grad_hits.append(int(candidates[int(scores.argmax())] == target))
    gradient_probe = {
        "examples": grad_examples,
        "targets": len(grad_hits),
        "data_seed_base": data_seed,
        "candidate_accuracy_pct": 100.0 * float(np.mean(grad_hits)),
        "candidate_ce": float(np.mean(grad_nll)),
        "candidate_loss_for_gradients": float(grad_loss.item()),
        "per_layer_parameter_gradient_l2": gradient_norms,
        "note": "One matched minibatch at the final checkpoint; not the training-time gradient trajectory.",
    }

    result = {
        "name": name,
        "checkpoint": str(checkpoint),
        "sequence_length": seq_len,
        "examples": examples,
        "targets": len(candidate_hits),
        "data_seed_base": data_seed,
        "candidate_accuracy_pct": 100.0 * float(np.mean(candidate_hits)),
        "candidate_ce": float(np.mean(candidate_nll)),
        "query0_accuracy_pct": 100.0 * float(np.mean(query0_hits)),
        "sequence_exact_match_pct": 100.0 * float(np.mean(sequence_exact)),
        "layer_attention": [_attention_summary(metrics) for metrics in layer_stats],
        "layer_branch_rms": [_attention_summary(metrics) for metrics in branch_stats],
        "layer_attention_addition_rounding": [
            _attention_summary(metrics) for metrics in addition_stats
        ],
        "candidate_gradient_probe": gradient_probe,
        "capture_vs_non_capture_max_abs_logit_diff": max_capture_logit_diff,
        "scope_note": (
            "Descriptive diagnostic on the first configured held-out examples; "
            "not a substitute for the 10,000-sequence holdout evaluation."
        ),
    }
    del capture_model
    if reference_model is not None:
        del reference_model
    mx.clear_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--data-seed", type=int, default=700042)
    parser.add_argument("--context-length", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--post-scan-rmsnorm", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.context_length == 512:
        base = "zoology_mqar_context_ladder_2026-12-03/L512"
        seeds = tuple(
            {
                "name": f"seed{seed}_l512_trainable_ssm",
                "path": f"{base}/stateroute_dense_rope_v2048_l512_p16_power1_lr0.002_wd0_model{seed}_data{seed}_untied_clip1_cosine_gate0_ssm1_gatemodeidentity_tanh.safetensors",
                "scale": 0.1,
                "gate": "identity_tanh",
            }
            for seed in (42, 43, 44)
        )
        default_output = Path(
            "from_scratch_130m/metrics/zoology_mqar_l512_branch_diagnostic_2026-12-05/attention_diagnostic.json"
        )
    else:
        seeds = (
            {
                "name": "seed44_arm1_trainable_ssm",
                "path": "zoology_mqar_arm1_gain1_ssm_trainable_l1024_seed44_8k_2026-12-04/stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model44_data44_untied_clip1_cosine_gate0_ssm1_gatemodeidentity.safetensors",
                "scale": 0.1,
                "gate": "identity",
            },
            {
                "name": "seed44_arm3_ssm_zero",
                "path": "zoology_mqar_arm3_gain1_ssm0_l1024_seed44_8k_2026-12-04/stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model44_data44_untied_clip1_cosine_gate0_ssm1_gatemodeidentity_ssmscalefrozen.safetensors",
                "scale": 0.0,
                "gate": "identity",
            },
            {
                "name": "seed43_arm1_trainable_ssm",
                "path": "zoology_mqar_arm1_gain1_ssm_trainable_l1024_seed43_8k_2026-12-04/stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model43_data43_untied_clip1_cosine_gate0_ssm1_gatemodeidentity.safetensors",
                "scale": 0.1,
                "gate": "identity",
            },
            {
                "name": "seed43_arm3_ssm_zero",
                "path": "zoology_mqar_arm3_gain1_ssm0_l1024_seed43_8k_2026-12-04/stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model43_data43_untied_clip1_cosine_gate0_ssm1_gatemodeidentity_ssmscalefrozen.safetensors",
                "scale": 0.0,
                "gate": "identity",
            },
            {
                "name": "seed42_arm3_success_reference",
                "path": "zoology_mqar_topo_ssmoff_fixedgain1_l1024_seed42_8k_2026-12-04/stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model42_data42_untied_clip1_cosine_gate0_ssm1_gatemodeidentity_ssmscalefrozen.safetensors",
                "scale": 0.0,
                "gate": "identity",
            },
        )
        default_output = Path(
            "from_scratch_130m/metrics/zoology_mqar_seed44_attention_diagnostic_2026-12-05/attention_diagnostic.json"
        )
    results = []
    for spec in seeds:
        checkpoint = ROOT / "from_scratch_130m/metrics" / spec["path"]
        if not checkpoint.exists():
            print(f"skip missing checkpoint: {checkpoint}", flush=True)
            continue
        result = diagnose_checkpoint(
            name=spec["name"],
            checkpoint=checkpoint,
            ssm_scale_init=spec["scale"],
            examples=args.examples,
            batch_size=args.batch_size,
            data_seed=args.data_seed,
            verify_capture_parity=(not results),
            seq_len=args.context_length,
            attention_gate_mode=spec["gate"],
            post_scan_rmsnorm=args.post_scan_rmsnorm,
        )
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    payload = {
        "benchmark": "Zoology MQAR L=1024, 16 pairs",
        "diagnostic": "attention target-pair focus and actual residual branch RMS",
        "results": results,
    }
    output = args.output or default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved={output}", flush=True)


if __name__ == "__main__":
    main()
