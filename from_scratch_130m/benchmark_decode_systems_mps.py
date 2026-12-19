"""MPS systems benchmark for bounded, dense, meta-window, and SSM-only paths.

This measures the repository's PyTorch reference implementation on Apple
Metal. The meta-window arm is a Hymba-inspired parallel SSM + sliding-window
baseline with four learned attention K/V meta slots; it is not a full Hymba
reproduction.
"""

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import torch

from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.config import StateRoute130MConfig


CONTEXT_LENGTHS = (2048, 4096, 8192, 16384, 32768)
ARMS = (
    "stateroute",
    "dense_hybrid",
    "meta_window_hybrid",
    "ssm_only",
)


def _base_state(seed: int):
    torch.manual_seed(seed)
    model = StateRoute130MCausalLM(
        StateRoute130MConfig(intermediate_size=704),
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        attention_query_chunk_size=64,
        num_meta_tokens=4,
    )
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    parameter_count = model.num_parameters()
    del model
    return state, parameter_count


def _arm_config(
    arm: str, length: int, decode_steps: int, decode_warmup: int
) -> tuple[StateRoute130MConfig, bool]:
    config = StateRoute130MConfig(intermediate_size=704)
    if arm == "stateroute":
        config.w_sink = 4
        config.w_nursery = 256
        config.k_max = 256
        config.zone3_admission_span = 1
        return config, False
    if arm == "dense_hybrid":
        config.w_sink = 4
        # Preserve every prompt token throughout the full measured decode
        # horizon so this arm remains a true dense-attention reference.
        config.w_nursery = length + decode_steps + decode_warmup
        config.k_max = 0
        config.zone3_admission_span = 0
        return config, False
    if arm == "meta_window_hybrid":
        config.w_sink = 0
        config.w_nursery = 512
        config.k_max = 0
        config.zone3_admission_span = 0
        return config, False
    if arm == "ssm_only":
        config.w_sink = 0
        config.w_nursery = 1
        config.k_max = 0
        config.zone3_admission_span = 0
        return config, True
    raise ValueError(f"unknown benchmark arm {arm!r}")


def _active_cache_metrics(past_key_values, config, dtype, meta_tokens_per_layer=0):
    if not past_key_values or past_key_values[0][2] is None:
        return 0.0, float(meta_tokens_per_layer), 0, 0
    counts = [
        float(cache.get_active_token_counts().float().mean().item())
        for _ssm, _conv, cache in past_key_values
        if cache is not None
    ]
    active_per_layer = sum(counts) / max(1, len(counts))
    bytes_per_token = (
        config.num_kv_heads * config.d_head * 2 * torch.tensor([], dtype=dtype).element_size()
    )
    total_bytes = sum(count + meta_tokens_per_layer for count in counts) * bytes_per_token
    allocated_content_bytes = sum(
        config.w_sink + config.w_nursery + config.k_max for _ in counts
    ) * bytes_per_token
    effective_slots = active_per_layer + meta_tokens_per_layer
    return (
        active_per_layer,
        effective_slots,
        int(total_bytes),
        int(allocated_content_bytes),
    )


def _quartiles(values):
    """Return median, Q1, and Q3 without assuming a third-party stats package."""
    if len(values) == 1:
        only = float(values[0])
        return only, only, only
    q1, _median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return statistics.median(values), q1, q3


def _measure_one(
    *, arm, length, decode_steps, decode_warmup, decode_repeats, state_dict, device,
    seed, warmup, repeats
):
    config, disable_attention = _arm_config(
        arm, length, decode_steps, decode_warmup
    )
    model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        attention_query_chunk_size=64,
        disable_attention=disable_attention,
        num_meta_tokens=4,
        use_meta_tokens=(arm == "meta_window_hybrid"),
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()
    if arm == "stateroute":
        # Fill the configured router budget so this reports the target cache
        # cost rather than the random-init model's incidental low occupancy.
        with torch.no_grad():
            for layer in model.layers:
                layer.tau.fill_(-1.0)

    generator = torch.Generator(device=device)
    generator.manual_seed(seed + length)
    prompt = torch.randint(
        0, config.vocab_size, (1, length), generator=generator, device=device
    )
    decode = torch.randint(
        0,
        config.vocab_size,
        (1, decode_steps + decode_warmup),
        generator=generator,
        device=device,
    )

    with torch.inference_mode():
        for _ in range(warmup):
            _warm_logits, _warm_past = model(prompt, use_cache=True)
            torch.mps.synchronize()
            del _warm_logits, _warm_past
        torch.mps.empty_cache()

        prefill_times = []
        peak_bytes = [torch.mps.driver_allocated_memory()]
        stop_sampling = threading.Event()

        def sample_mps_memory():
            while not stop_sampling.wait(0.005):
                try:
                    peak_bytes[0] = max(
                        peak_bytes[0], torch.mps.driver_allocated_memory()
                    )
                except RuntimeError:
                    pass

        sampler = threading.Thread(target=sample_mps_memory, daemon=True)
        sampler.start()
        last_past = None
        for _ in range(repeats):
            start = time.perf_counter()
            _logits, last_past = model(prompt, use_cache=True)
            torch.mps.synchronize()
            prefill_times.append((time.perf_counter() - start) * 1000.0)
            del _logits

        decode_step_trials = []
        decode_trial_means = []
        past = None
        for _trial in range(decode_repeats):
            # Each timing trial starts from the same prompt/cache state. Refill
            # outside the timed decode region because decoding mutates its cache.
            _reset_logits, past = model(prompt, use_cache=True)
            torch.mps.synchronize()
            del _reset_logits
            for index in range(decode_warmup):
                _warm_logits, past = model(
                    decode[:, index : index + 1],
                    past_key_values=past,
                    use_cache=True,
                )
                torch.mps.synchronize()
                del _warm_logits

            torch.mps.synchronize()
            trial_step_ms = []
            for index in range(decode_warmup, decode_warmup + decode_steps):
                start = time.perf_counter()
                _logits, past = model(
                    decode[:, index : index + 1],
                    past_key_values=past,
                    use_cache=True,
                )
                torch.mps.synchronize()
                trial_step_ms.append((time.perf_counter() - start) * 1000.0)
                del _logits
            torch.mps.synchronize()
            decode_step_trials.append(trial_step_ms)
            decode_trial_means.append(sum(trial_step_ms) / len(trial_step_ms))

        decode_times = [time_ms for trial in decode_step_trials for time_ms in trial]
        decode_median, decode_q1, decode_q3 = _quartiles(decode_trial_means)

        stop_sampling.set()
        sampler.join()
        peak_bytes[0] = max(peak_bytes[0], torch.mps.driver_allocated_memory())
        active_per_layer, effective_slots, kv_bytes, allocated_kv_bytes = _active_cache_metrics(
            past,
            config,
            torch.float32,
            meta_tokens_per_layer=4 if arm == "meta_window_hybrid" else 0,
        )

    record = {
        "arm": arm,
        "context_length": length,
        "decode_steps": decode_steps,
        "decode_warmup_steps": decode_warmup,
        "decode_repeats": decode_repeats,
        "prefill_ms": sum(prefill_times) / len(prefill_times),
        "prefill_repeats_ms": prefill_times,
        "decode_ms_per_token": sum(decode_times) / len(decode_times),
        "decode_trial_mean_ms_per_token": decode_trial_means,
        "decode_median_ms_per_token": decode_median,
        "decode_p25_ms_per_token": decode_q1,
        "decode_p75_ms_per_token": decode_q3,
        "decode_iqr_ms_per_token": decode_q3 - decode_q1,
        "decode_step_ms_trials": decode_step_trials,
        "decode_step_ms": decode_times,
        "active_kv_tokens_per_layer": active_per_layer,
        "effective_attention_slots_per_layer": effective_slots,
        "active_kv_payload_mib": kv_bytes / (1024**2),
        "allocated_content_kv_slab_mib": allocated_kv_bytes / (1024**2),
        "sampled_peak_mps_driver_allocated_gib": peak_bytes[0] / (1024**3),
        "parameter_count": model.num_parameters(),
        "attention_query_chunk_size": 64,
        "dtype": "float32",
        "device": str(device),
    }
    del model, last_past, past
    torch.mps.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contexts",
        default=",".join(str(length) for length in CONTEXT_LENGTHS),
        help="Comma-separated context lengths (default: 2K, 4K, 8K, 16K, 32K).",
    )
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--decode-warmup", type=int, default=1)
    parser.add_argument("--decode-repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        default="from_scratch_130m/metrics/systems_microbenchmark_mps.json",
    )
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise SystemExit("PyTorch MPS is unavailable in this process")
    if (args.decode_steps < 1 or args.decode_repeats < 1 or args.repeats < 1
            or args.warmup < 0 or args.decode_warmup < 0):
        raise SystemExit("decode_steps/decode_repeats/repeats must be positive and warmups non-negative")
    contexts = [int(item) for item in args.contexts.split(",") if item.strip()]
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}; choose from {ARMS}")

    device = torch.device("mps")
    state_dict, parameter_count = _base_state(args.seed)
    records = []
    for length in contexts:
        for arm in arms:
            print(f"running arm={arm} context={length}", flush=True)
            try:
                record = _measure_one(
                    arm=arm,
                    length=length,
                    decode_steps=args.decode_steps,
                    decode_warmup=args.decode_warmup,
                    decode_repeats=args.decode_repeats,
                    state_dict=state_dict,
                    device=device,
                    seed=args.seed,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
            except (RuntimeError, MemoryError) as exc:
                message = str(exc).splitlines()[0]
                record = {
                    "arm": arm,
                    "context_length": length,
                    "error": message,
                }
                torch.mps.empty_cache()
            records.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    {
                        "benchmark": "StateRoute PyTorch MPS inference microbenchmark",
                        "hardware": "Apple M5 Max, 128 GB unified memory",
                        "parameter_count": parameter_count,
                        "seed": args.seed,
                        "arms": arms,
                        "contexts": contexts,
                        "decode_steps": args.decode_steps,
                        "decode_warmup_steps": args.decode_warmup,
                        "decode_repeats": args.decode_repeats,
                        "decode_trial_reset": "unmeasured prompt prefill before every independent decode trial; seeded prompt and continuation reused",
                        "warmup": args.warmup,
                        "repeats": args.repeats,
                        "meta_window_note": "Hymba-inspired hybrid sliding window with 4 learned K/V meta slots; not a full Hymba reproduction.",
                        "memory_measurement_note": "MPS driver allocation sampled every 5 ms; not a hardware peak-memory counter.",
                        "records": records,
                    },
                    indent=2,
                )
                + "\n"
            )
    print(f"results={args.output}", flush=True)


if __name__ == "__main__":
    main()
