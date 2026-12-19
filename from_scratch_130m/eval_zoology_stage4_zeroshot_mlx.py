"""Matched-budget Stage 4 zero-shot mask evaluation for the two Seed-42 checkpoints."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from from_scratch_130m.run_zoology_mqar_mlx import (
    _query_positions_and_targets,
    generate_zoology_batch,
)
from from_scratch_130m.run_zoology_zone3_stage2a_mlx import _active_masks_original
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX


DEFAULT_UNCAPPED = Path(
    "from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06/"
    "seed42_active_ssm/stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model42_data42_"
    "untied_clip1_cosine_gatem1_ssm1_gatemodeidentity_postscanrmsnorm_initplain.safetensors"
)
DEFAULT_CAPPED = Path(
    "from_scratch_130m/metrics/zoology_mqar_dtcap5_seed42_full_2026-12-07/"
    "stateroute_dense_rope_v2048_l1024_p16_power1_lr0.002_wd0_model42_data42_untied_clip1_"
    "cosine_gatem1_ssm1_gatemodeidentity_postscanrmsnorm_initplain_dtcap5.safetensors"
)

LENGTH = 1024
PAIRS = 16
VOCAB = 2048
W_SINK = 0
NURSERY = 64
K_MAX = 64
SPAN = 1


def _config(arm):
    if arm == "dense":
        nursery, k_max, span = LENGTH, 0, 0
    elif arm == "local":
        nursery, k_max, span = 128, 0, 0
    elif arm in {"random", "ssm"}:
        nursery, k_max, span = NURSERY, K_MAX, SPAN
    else:
        raise ValueError(arm)
    return StateRoute130MConfig(
        vocab_size=VOCAB,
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
        w_sink=W_SINK,
        w_nursery=nursery,
        k_max=k_max,
        zone3_admission_span=span,
        tau_init=0.5,
        temp=0.5,
        target_density=0.10,
        tie_word_embeddings=False,
        ssm_scale_init=0.1,
    )


def _make_model(checkpoint, cap, arm, router_score_source="ssm_b_norm"):
    cfg = _config(arm)
    model = StateRoute130MCausalLMMLX(
        cfg,
        query_chunk_size=32,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity",
        predictive_router_scores=(arm == "ssm"),
        router_score_source=(router_score_source if arm == "ssm" else "ssm_b_norm"),
        zone3_routing_policy="random" if arm == "random" else "learned",
        post_scan_rmsnorm=True,
    )
    if cap is not None:
        for layer in model.layers:
            layer.ssm.dt_cap = float(cap)
    model.load_weights(str(checkpoint), strict=(arm != "ssm" or router_score_source == "ssm_b_norm"))
    model.eval()
    return model, cfg


def _mask_metrics(active_by_layer, metadata):
    bsz = len(metadata)
    qcount = len(metadata[0]["queries"])
    rows = np.arange(bsz)[:, None]
    qpos = np.empty((bsz, qcount), dtype=np.int32)
    kpos = np.empty_like(qpos)
    vpos = np.empty_like(qpos)
    for row, item in enumerate(metadata):
        qpos[row] = [int(q[0]) for q in item["queries"]]
        kpos[row] = [int(pair[0]) for pair in item["query_context_positions"]]
        vpos[row] = [int(pair[1]) for pair in item["query_context_positions"]]
    kept_k = [mask[rows, qpos, kpos] for mask in active_by_layer]
    kept_v = [mask[rows, qpos, vpos] for mask in active_by_layer]
    outside64 = vpos < np.maximum(W_SINK, qpos - NURSERY + 1)
    outside128 = vpos < np.maximum(W_SINK, qpos - 128 + 1)
    return {
        "qpos": qpos,
        "kpos": kpos,
        "vpos": vpos,
        "outside64": outside64,
        "outside128": outside128,
        "kept_k": kept_k,
        "kept_v": kept_v,
    }


def _run_arm(checkpoint, cap, arm, *, examples, batch_size, eval_seed,
             router_score_source="ssm_b_norm"):
    model, cfg = _make_model(checkpoint, cap, arm, router_score_source)
    if arm == "random":
        # Same deterministic priority stream for capped/uncapped and all batches.
        mx.random.seed(870_042)
    per_seq_correct, per_seq_exact = [], []
    per_seq_h64_correct, per_seq_h64_count = [], []
    per_seq_h128_correct, per_seq_h128_count = [], []
    sums = {
        "full_nll": 0.0, "candidate_nll": 0.0, "queries": 0,
        "correct": 0, "full_exact": 0,
        "hard64_nll": 0.0, "hard64_correct": 0, "hard64_count": 0,
        "hard128_nll": 0.0, "hard128_correct": 0, "hard128_count": 0,
    }
    retained = {
        scope: {name: np.zeros(1, dtype=np.int64) for name in (
            "l0_key", "l1_value", "l0_pair", "l1_pair", "both_layer_pair", "cross_l0_key_l1_value"
        )}
        for scope in ("all", "outside64", "outside128")
    }
    conditioned = {
        scope: {
            name: {
                "retained": {"queries": 0, "correct": 0, "candidate_nll_sum": 0.0},
                "not_retained": {"queries": 0, "correct": 0, "candidate_nll_sum": 0.0},
            }
            for name in ("l0_key", "l1_value", "l0_pair", "cross_l0_key_l1_value")
        }
        for scope in ("all", "outside64", "outside128")
    }
    score_prefix, score_context = [[], []], [[], []]

    # Canonical holdout is generated in historical 250-sequence seed blocks,
    # then subdivided for inference so batch size cannot change examples.
    for data_start in range(0, examples, 250):
        data_size = min(250, examples - data_start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=VOCAB,
            task_vocab_size=VOCAB,
            filler_vocab_size=VOCAB,
            input_seq_len=LENGTH,
            num_kv_pairs=PAIRS,
            batch_size=data_size,
            seed=eval_seed + data_start,
            power_a=1.0,
            random_non_queries=True,
        )
        for offset in range(0, data_size, batch_size):
            size = min(batch_size, data_size - offset)
            in_batch = inputs[offset:offset + size]
            batch_meta = metadata[offset:offset + size]
            q_positions, targets = _query_positions_and_targets(batch_meta)
            logits, aux = model(
                input_ids=in_batch,
                logits_positions=q_positions,
                return_aux_info=True,
            )
            mx.eval(logits)
            active = _active_masks_original(aux, cfg, seq_len=LENGTH)
            logits_np = np.asarray(logits, dtype=np.float64)
            target_np = np.asarray(targets, dtype=np.int64)
            correct = np.zeros(target_np.shape, dtype=bool)
            cand_nll = np.zeros(target_np.shape, dtype=np.float64)
            full_nll = np.zeros(target_np.shape, dtype=np.float64)
            for row, item in enumerate(batch_meta):
                candidates = np.asarray(item["candidate_values"], dtype=np.int64)
                cand_logits = logits_np[row][:, candidates]
                target_slot = np.asarray([
                    int(np.flatnonzero(candidates == target)[0])
                    for _pos, _key, target in item["queries"]
                ])
                target_logits = cand_logits[np.arange(PAIRS), target_slot]
                cand_nll[row] = np.logaddexp.reduce(cand_logits, axis=-1) - target_logits
                correct[row] = np.argmax(cand_logits, axis=-1) == target_slot
                full_nll[row] = (
                    np.logaddexp.reduce(logits_np[row], axis=-1)
                    - logits_np[row, np.arange(PAIRS), target_np[row]]
                )

            mm = _mask_metrics(active, batch_meta)
            retention_conditions = {
                "l0_key": mm["kept_k"][0],
                "l1_value": mm["kept_v"][1],
                "l0_pair": mm["kept_k"][0] & mm["kept_v"][0],
                "cross_l0_key_l1_value": mm["kept_k"][0] & mm["kept_v"][1],
            }
            for scope, scope_mask in (
                ("all", np.ones(correct.shape, dtype=bool)),
                ("outside64", mm["outside64"]),
                ("outside128", mm["outside128"]),
            ):
                for name, retained_mask in retention_conditions.items():
                    for label, condition in (
                        ("retained", retained_mask),
                        ("not_retained", ~retained_mask),
                    ):
                        selected = scope_mask & condition
                        dst = conditioned[scope][name][label]
                        dst["queries"] += int(selected.sum())
                        dst["correct"] += int(correct[selected].sum())
                        dst["candidate_nll_sum"] += float(cand_nll[selected].sum())
            for row in range(size):
                for qi, (q, _key, _value) in enumerate(batch_meta[row]["queries"]):
                    key_pos, val_pos = batch_meta[row]["query_context_positions"][qi]
                    k0 = bool(mm["kept_k"][0][row, qi])
                    v0 = bool(mm["kept_v"][0][row, qi])
                    k1 = bool(mm["kept_k"][1][row, qi])
                    v1 = bool(mm["kept_v"][1][row, qi])
                    vals = {
                        "l0_key": k0,
                        "l1_value": v1,
                        "l0_pair": k0 and v0,
                        "l1_pair": k1 and v1,
                        "both_layer_pair": k0 and v0 and k1 and v1,
                        "cross_l0_key_l1_value": k0 and v1,
                    }
                    scopes = ["all"]
                    if mm["outside64"][row, qi]:
                        scopes.append("outside64")
                    if mm["outside128"][row, qi]:
                        scopes.append("outside128")
                    for scope in scopes:
                        retained[scope]["targets"] = retained[scope].get(
                            "targets", np.zeros(1, dtype=np.int64)
                        )
                        retained[scope]["targets"] += 1
                        for name, value in vals.items():
                            retained[scope][name] += int(value)
            for layer_idx, layer_aux in enumerate(aux):
                sc = np.asarray(layer_aux["router_scores"])
                score_prefix[layer_idx].append(sc[:, :32].reshape(-1))
                score_context[layer_idx].append(sc[:, 32:].reshape(-1))

            out64 = mm["outside64"]
            out128 = mm["outside128"]
            sums["full_nll"] += float(full_nll.sum())
            sums["candidate_nll"] += float(cand_nll.sum())
            sums["queries"] += int(correct.size)
            sums["correct"] += int(correct.sum())
            sums["full_exact"] += int(correct.all(axis=1).sum())
            sums["hard64_nll"] += float(cand_nll[out64].sum())
            sums["hard64_correct"] += int(correct[out64].sum())
            sums["hard64_count"] += int(out64.sum())
            sums["hard128_nll"] += float(cand_nll[out128].sum())
            sums["hard128_correct"] += int(correct[out128].sum())
            sums["hard128_count"] += int(out128.sum())
            per_seq_correct.extend(correct.sum(axis=1).tolist())
            per_seq_exact.extend(correct.all(axis=1).tolist())
            per_seq_h64_correct.extend((correct & out64).sum(axis=1).tolist())
            per_seq_h64_count.extend(out64.sum(axis=1).tolist())
            per_seq_h128_correct.extend((correct & out128).sum(axis=1).tolist())
            per_seq_h128_count.extend(out128.sum(axis=1).tolist())

    del model
    mx.clear_cache()

    def quantiles(chunks):
        vals = np.concatenate(chunks)
        q = np.quantile(vals, [0.5, 0.9, 0.99])
        return {"median": float(q[0]), "p90": float(q[1]), "p99": float(q[2])}

    def retained_rates(scope):
        denom = int(retained[scope].get("targets", np.zeros(1, dtype=np.int64))[0])
        return {
            key: {"count": int(value[0]), "pct": 100.0 * int(value[0]) / max(1, denom)}
            for key, value in retained[scope].items() if key != "targets"
        } | {"targets": denom}

    def conditional_rates(scope):
        result = {}
        for name, statuses in conditioned[scope].items():
            result[name] = {}
            for status, values in statuses.items():
                count = values["queries"]
                result[name][status] = {
                    "queries": count,
                    "candidate_accuracy_pct": 100.0 * values["correct"] / max(1, count),
                    "candidate_ce": values["candidate_nll_sum"] / max(1, count),
                }
        return result

    qn = sums["queries"]
    return {
        "checkpoint": str(checkpoint),
        "dt_cap": cap,
        "arm": arm,
        "predictive_router_scores": arm == "ssm",
        "w_sink": W_SINK,
        "w_nursery": cfg.w_nursery,
        "k_max": cfg.k_max,
        "zone3_admission_span": cfg.zone3_admission_span,
        "total_slot_budget": cfg.w_sink + cfg.w_nursery + cfg.k_max,
        "examples": examples,
        "queries": qn,
        "candidate_accuracy_pct": 100.0 * sums["correct"] / qn,
        "candidate_ce": sums["candidate_nll"] / qn,
        "full_vocab_ce": sums["full_nll"] / qn,
        "sequence_exact_match_pct": 100.0 * sums["full_exact"] / examples,
        "outside_nursery_64": {
            "queries": sums["hard64_count"],
            "candidate_accuracy_pct": 100.0 * sums["hard64_correct"] / max(1, sums["hard64_count"]),
            "candidate_ce": sums["hard64_nll"] / max(1, sums["hard64_count"]),
        },
        "outside_matched_local_128": {
            "queries": sums["hard128_count"],
            "candidate_accuracy_pct": 100.0 * sums["hard128_correct"] / max(1, sums["hard128_count"]),
            "candidate_ce": sums["hard128_nll"] / max(1, sums["hard128_count"]),
        },
        "retention": {scope: retained_rates(scope) for scope in ("all", "outside64", "outside128")},
        "accuracy_conditioned_on_retention": {
            scope: conditional_rates(scope) for scope in ("all", "outside64", "outside128")
        },
        "router_score_quantiles": {
            f"layer{idx}": {
                "prefix_0_31": quantiles(score_prefix[idx]),
                "post_context_32_1023": quantiles(score_context[idx]),
            }
            for idx in range(2)
        },
        "_bootstrap": {
            "candidate_correct_per_sequence": np.asarray(per_seq_correct, dtype=np.float64) / PAIRS,
            "exact_per_sequence": np.asarray(per_seq_exact, dtype=np.float64),
            "outside64_correct_per_sequence": np.asarray(per_seq_h64_correct, dtype=np.float64),
            "outside64_count_per_sequence": np.asarray(per_seq_h64_count, dtype=np.float64),
            "outside128_correct_per_sequence": np.asarray(per_seq_h128_correct, dtype=np.float64),
            "outside128_count_per_sequence": np.asarray(per_seq_h128_count, dtype=np.float64),
        },
    }


def _paired_bootstrap(a, b, *, reps=10_000, seed=12345):
    """Cluster bootstrap of paired sequences; return percentage-point 95% CIs."""
    rng = np.random.default_rng(seed)
    aa, bb = a["_bootstrap"], b["_bootstrap"]
    n = len(aa["exact_per_sequence"])
    outcomes = {name: [] for name in ("candidate", "exact", "outside64", "outside128")}
    for start in range(0, reps, 100):
        take = rng.integers(0, n, size=(min(100, reps - start), n))
        a_candidate = aa["candidate_correct_per_sequence"][take].mean(axis=1)
        b_candidate = bb["candidate_correct_per_sequence"][take].mean(axis=1)
        a_exact = aa["exact_per_sequence"][take].mean(axis=1)
        b_exact = bb["exact_per_sequence"][take].mean(axis=1)
        outcomes["candidate"].extend((100 * (a_candidate - b_candidate)).tolist())
        outcomes["exact"].extend((100 * (a_exact - b_exact)).tolist())
        for scope in ("outside64", "outside128"):
            ac = aa[f"{scope}_correct_per_sequence"][take].sum(axis=1)
            an = aa[f"{scope}_count_per_sequence"][take].sum(axis=1)
            bc = bb[f"{scope}_correct_per_sequence"][take].sum(axis=1)
            bn = bb[f"{scope}_count_per_sequence"][take].sum(axis=1)
            outcomes[scope].extend((100 * (ac / an - bc / bn)).tolist())
    return {
        name: [float(x) for x in np.quantile(values, [0.025, 0.975])]
        for name, values in outcomes.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncapped", type=Path, default=DEFAULT_UNCAPPED)
    parser.add_argument("--capped", type=Path, default=DEFAULT_CAPPED)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=700_042)
    parser.add_argument("--router-score-source", choices=("ssm_b_norm", "linear_hidden"), default="ssm_b_norm")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("from_scratch_130m/metrics/stage4_seed42_64plus64_zeroshot.json"),
    )
    args = parser.parse_args()
    for ckpt in (args.uncapped, args.capped):
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
    variants = {}
    for ckpt_name, checkpoint, cap in (
        ("uncapped", args.uncapped, None),
        ("dtcap5", args.capped, 5.0),
    ):
        variants[ckpt_name] = {}
        for arm in ("dense", "local", "random", "ssm"):
            print(f"start checkpoint={ckpt_name} arm={arm}", flush=True)
            variants[ckpt_name][arm] = _run_arm(
                checkpoint,
                cap,
                arm,
                examples=args.examples,
                batch_size=args.batch_size,
                eval_seed=args.eval_seed,
                router_score_source=args.router_score_source,
            )
            print(
                f"done checkpoint={ckpt_name} arm={arm} "
                f"acc={variants[ckpt_name][arm]['candidate_accuracy_pct']:.3f}% "
                f"em={variants[ckpt_name][arm]['sequence_exact_match_pct']:.3f}% "
                f"outside64={variants[ckpt_name][arm]['outside_nursery_64']['candidate_accuracy_pct']:.3f}%",
                flush=True,
            )

    comparisons = {}
    for ckpt_name in ("uncapped", "dtcap5"):
        for baseline in ("random", "local"):
            comparisons[f"{ckpt_name}_ssm_minus_{baseline}"] = _paired_bootstrap(
                variants[ckpt_name]["ssm"], variants[ckpt_name][baseline], seed=700042
            )
    comparisons["dtcap5_ssm_minus_uncapped_ssm"] = _paired_bootstrap(
        variants["dtcap5"]["ssm"], variants["uncapped"]["ssm"], seed=700043
    )

    # Remove large per-sequence bootstrap arrays from the saved JSON.
    for checkpoint_arms in variants.values():
        for result in checkpoint_arms.values():
            del result["_bootstrap"]
    output = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "protocol": {
            "ssm_router_score_source": args.router_score_source,
            "holdout_seed": args.eval_seed,
            "generation_block_size": 250,
            "inference_batch_size": args.batch_size,
            "examples": args.examples,
            "queries_per_sequence": PAIRS,
            "sequence_length": LENGTH,
            "power_a": 1.0,
            "random_non_queries": True,
            "budget": {"w_sink": W_SINK, "w_nursery": NURSERY, "k_max": K_MAX, "span": SPAN},
            "random_priority_seed": 870042,
            "paired_bootstrap_replicates": 10_000,
            "bootstrap_unit": "sequence; hard-slice accuracy uses pooled query counts within resampled sequences",
            "random_uncertainty_note": "One deterministic random-priority realization; bootstrap intervals do not include mask-seed variance.",
        },
        "arms": variants,
        "paired_95pct_bootstrap_ci_pp": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
