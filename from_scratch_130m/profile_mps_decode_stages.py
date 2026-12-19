"""Profile StateRoute's MPS 1-token decode stages without changing model code.

The forced synchronization around each stage gives stage-attributed device
times. Those timings are diagnostic and should not be summed as if they were
an uninstrumented end-to-end latency. A separate synchronized decode pass
reports the uninstrumented per-token wall time.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from from_scratch_130m.benchmark_decode_systems_mps import _arm_config, _base_state
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM


def _sync() -> None:
    torch.mps.synchronize()


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _patch_cache(cache, stage_data: dict, attention_state: dict) -> None:
    original_get = cache.get_attention_kv
    original_append = cache._append_one

    def timed_get(*args, **kwargs):
        start = time.perf_counter()
        result = original_get(*args, **kwargs)
        stage_data["active_kv_materialization_ms"].append(
            (time.perf_counter() - start) * 1000.0
        )
        stage_data["active_kv_shapes"].append(int(result[0].shape[2]))
        attention_state["phase"] = "qk_matmul"
        attention_state["start"] = time.perf_counter()
        return result

    def timed_append(*args, **kwargs):
        _sync()
        start = time.perf_counter()
        result = original_append(*args, **kwargs)
        _sync()
        stage_data["cache_update_ms"].append(
            (time.perf_counter() - start) * 1000.0
        )
        return result

    cache.get_attention_kv = timed_get
    cache._append_one = timed_append


def _profile_stages(model, past, tokens, steps: int) -> tuple[dict, list[float]]:
    stage_data = {
        "cache_update_ms": [],
        "active_kv_materialization_ms": [],
        "attention_core_ms": [],
        "active_kv_shapes": [],
        "item_calls": 0,
        "cat_calls": 0,
    }
    attention_state = {"phase": None}

    for _ssm_state, _conv_state, cache in past:
        if cache is not None:
            _patch_cache(cache, stage_data, attention_state)

    original_matmul = torch.matmul
    original_softmax = F.softmax
    original_cat = torch.cat
    original_item = torch.Tensor.item

    def timed_matmul(input, other, *args, **kwargs):
        phase = attention_state["phase"]
        if phase not in {"qk_matmul", "pv_matmul"}:
            return original_matmul(input, other, *args, **kwargs)
        result = original_matmul(input, other, *args, **kwargs)
        if phase == "qk_matmul":
            attention_state["phase"] = "softmax"
        else:
            _sync()
            stage_data["attention_core_ms"].append(
                (time.perf_counter() - attention_state["start"]) * 1000.0
            )
            attention_state["phase"] = None
        return result

    def timed_softmax(input, *args, **kwargs):
        if attention_state["phase"] != "softmax":
            return original_softmax(input, *args, **kwargs)
        result = original_softmax(input, *args, **kwargs)
        attention_state["phase"] = "pv_matmul"
        return result

    def counted_cat(*args, **kwargs):
        stage_data["cat_calls"] += 1
        return original_cat(*args, **kwargs)

    def counted_item(self, *args, **kwargs):
        stage_data["item_calls"] += 1
        return original_item(self, *args, **kwargs)

    torch.matmul = timed_matmul
    F.softmax = timed_softmax
    torch.cat = counted_cat
    torch.Tensor.item = counted_item

    full_step_ms = []
    try:
        with torch.inference_mode():
            for index in range(steps):
                token = tokens[:, index : index + 1]
                _sync()
                start = time.perf_counter()
                _logits, past = model(token, past_key_values=past, use_cache=True)
                _sync()
                full_step_ms.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.matmul = original_matmul
        F.softmax = original_softmax
        torch.cat = original_cat
        torch.Tensor.item = original_item
        # Remove instance-level wrappers before measuring the ordinary decode
        # path below; otherwise the purported baseline still synchronizes at
        # every cache call and materialization.
        for _ssm_state, _conv_state, cache in past:
            if cache is not None:
                cache.__dict__.pop("get_attention_kv", None)
                cache.__dict__.pop("_append_one", None)

    update_ms = [
        value for value in stage_data["cache_update_ms"]
    ]
    result = {
        "timed_decode_steps": steps,
        "layer_count": len(past),
        "mean_cache_update_ms_per_layer": _mean(update_ms),
        "mean_active_kv_materialization_ms_per_layer": _mean(
            stage_data["active_kv_materialization_ms"]
        ),
        "mean_attention_core_ms_per_layer": _mean(stage_data["attention_core_ms"]),
        "mean_instrumented_full_decode_ms": _mean(full_step_ms),
        "mean_item_calls_per_decode_token": stage_data["item_calls"] / steps,
        "mean_cat_calls_per_decode_token": stage_data["cat_calls"] / steps,
        "unique_active_kv_shapes": sorted(set(stage_data["active_kv_shapes"])),
        "raw_stage_data": stage_data,
    }
    return result, full_step_ms


def _measure_uninstrumented(model, past, tokens, warmup: int, steps: int) -> tuple[dict, object]:
    timings = []
    with torch.inference_mode():
        for index in range(warmup + steps):
            token = tokens[:, index : index + 1]
            _sync()
            start = time.perf_counter()
            _logits, past = model(token, past_key_values=past, use_cache=True)
            _sync()
            elapsed = (time.perf_counter() - start) * 1000.0
            if index >= warmup:
                timings.append(elapsed)
    return {
        "warmup_steps": warmup,
        "timed_steps": steps,
        "decode_step_ms": timings,
        "mean_decode_ms_per_token": _mean(timings),
        "min_decode_ms_per_token": min(timings) if timings else 0.0,
        "max_decode_ms_per_token": max(timings) if timings else 0.0,
    }, past


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--stage-steps", type=int, default=4)
    parser.add_argument("--baseline-warmup", type=int, default=2)
    parser.add_argument("--baseline-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/mps_decode_stages_32k.json",
    )
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise SystemExit("PyTorch MPS is unavailable in this process")
    if args.context < 1 or args.stage_steps < 1 or args.baseline_steps < 1:
        raise SystemExit("context, stage steps, and baseline steps must be positive")

    device = torch.device("mps")
    state_dict, _parameter_count = _base_state(args.seed)
    config, disable_attention = _arm_config("stateroute", args.context)
    model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        attention_query_chunk_size=64,
        disable_attention=disable_attention,
        num_meta_tokens=4,
        use_meta_tokens=False,
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()
    with torch.no_grad():
        for layer in model.layers:
            layer.tau.fill_(-1.0)

    generator = torch.Generator(device=device).manual_seed(args.seed + args.context)
    prompt = torch.randint(0, config.vocab_size, (1, args.context), generator=generator, device=device)
    token_count = args.stage_steps + args.baseline_warmup + args.baseline_steps
    tokens = torch.randint(0, config.vocab_size, (1, token_count), generator=generator, device=device)

    print(f"prefill begin: context={args.context}", flush=True)
    with torch.inference_mode():
        _logits, past = model(prompt, use_cache=True)
        _sync()
    print("prefill complete", flush=True)

    stage_profile, _ = _profile_stages(model, past, tokens, args.stage_steps)
    baseline, _past = _measure_uninstrumented(
        model,
        past,
        tokens[:, args.stage_steps :],
        args.baseline_warmup,
        args.baseline_steps,
    )
    payload = {
        "benchmark": "StateRoute MPS decode stage profile",
        "device": str(device),
        "context_length": args.context,
        "parameter_count": model.num_parameters(),
        "dtype": "float32",
        "cache": {"w_sink": config.w_sink, "w_nursery": config.w_nursery, "k_max": config.k_max,
                  "admission_span": config.zone3_admission_span},
        "timing_note": "Stage timings force MPS synchronization around each operation and are diagnostic; use uninstrumented decode timing for end-to-end comparison.",
        "stage_profile": stage_profile,
        "uninstrumented_decode": baseline,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k not in {"stage_profile"}}, indent=2))
    print(json.dumps(stage_profile, indent=2))
    print(f"results={output_path}")


if __name__ == "__main__":
    main()
