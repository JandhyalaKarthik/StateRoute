"""Streaming & Telemetry Benchmarking Suite: NetBurst + StateRoute Tandem.

Measures:
  1. Causal Streaming Step Latency distributions (Mean, P50, P90, P99) and aggregate
     throughput (events/sec) across batch sizes B in {1, 8, 32, 128}.
  2. Parallel Sequence Forward Ingestion Throughput (tokens/sec) across sequence lengths
     L in {256, 1024, 4096} and batch sizes B in {1, 8, 32}.
  3. Topological Eventization Line-Rate Kernel Throughput (Mpps).
  4. Memory Bounds: Capped active KV slots (O(1)) vs uncompressed full attention (O(L))
     and peak process RSS memory.
"""

import argparse
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any, Dict, List, Optional
import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from netburst_stateroute_tandem.src.config import NetBurstStateRouteConfig
from netburst_stateroute_tandem.src.tandem_model import NetBurstStateRouteTandemModel
from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
    StateRouteEventizer,
    exact_cartesian_elder_rule_persistence,
    multiscale_directional_prominence,
)
from netburst_stateroute_tandem.src.telemetry_generator import (
    generate_wild_regime_telemetry,
)


def get_peak_rss_mb() -> float:
    """Returns peak resident set size in megabytes."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)  # macOS reports bytes
    return usage / 1024.0  # Linux reports kilobytes


def synchronize_device(device: torch.device):
    """Synchronizes device execution queue for accurate latency profiling."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def benchmark_streaming_step_latency(
    model: NetBurstStateRouteTandemModel,
    batch_sizes: List[int],
    steps: int = 100,
    warmup_steps: int = 20,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> List[Dict[str, Any]]:
    """Profiles token-by-token causal streaming step latency and throughput."""
    results = []
    model.eval()

    print("\n" + "=" * 80)
    print(" 1. CAUSAL STREAMING STEP INFERENCE LATENCY & THROUGHPUT ")
    print("=" * 80)
    print(f"{'Batch B':<10} | {'Mean (ms)':<10} | {'P50 (ms)':<10} | {'P90 (ms)':<10} | {'P99 (ms)':<10} | {'Events/sec':<14} | {'KV Slots':<10}")
    print("-" * 80)

    for B in batch_sizes:
        ssm_s, conv_s, cache = model.init_streaming_state(batch_size=B, device=device, dtype=dtype)
        # Random telemetry rate tensor
        x_t = torch.randn(B, 1, device=device, dtype=dtype).abs() * 100.0
        # Telemetry burst mask (e.g. 15% bursts)
        is_burst_t = (torch.rand(B, 1, device=device) < 0.15).to(dtype=dtype)

        # Warmup
        for _ in range(warmup_steps):
            _ = model.step(x_t, ssm_s, conv_s, cache, is_burst_t=is_burst_t)
        synchronize_device(device)

        # Timed benchmark steps
        latencies_ms = []
        for _ in range(steps):
            t0 = time.perf_counter()
            _ = model.step(x_t, ssm_s, conv_s, cache, is_burst_t=is_burst_t)
            synchronize_device(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_lat = float(np.mean(latencies_ms))
        p50_lat = float(np.percentile(latencies_ms, 50))
        p90_lat = float(np.percentile(latencies_ms, 90))
        p99_lat = float(np.percentile(latencies_ms, 99))
        throughput_ev_s = float((B * 1000.0) / mean_lat)
        slots = cache.total_allocated_kv_slots

        print(f"{B:<10} | {mean_lat:<10.2f} | {p50_lat:<10.2f} | {p90_lat:<10.2f} | {p99_lat:<10.2f} | {throughput_ev_s:<14.1f} | {slots:<10}")

        results.append({
            "batch_size": B,
            "mean_latency_ms": mean_lat,
            "p50_latency_ms": p50_lat,
            "p90_latency_ms": p90_lat,
            "p99_latency_ms": p99_lat,
            "throughput_events_per_sec": throughput_ev_s,
            "total_allocated_kv_slots": slots,
            "tenured_bursts": cache.zone3_tokens_tenured,
            "suppressed_ebbs": cache.ebb_tokens_suppressed,
        })

    return results


def benchmark_parallel_forward_throughput(
    model: NetBurstStateRouteTandemModel,
    batch_sizes: List[int],
    seq_lens: List[int],
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    num_runs: int = 5,
) -> List[Dict[str, Any]]:
    """Profiles batched parallel sequence forward ingestion throughput."""
    results = []
    model.eval()

    print("\n" + "=" * 80)
    print(" 2. PARALLEL SEQUENCE FORWARD INGESTION THROUGHPUT ")
    print("=" * 80)
    print(f"{'Batch B':<8} | {'Seq L':<8} | {'Tokens':<10} | {'Mean Time (ms)':<15} | {'Tokens/sec':<15}")
    print("-" * 80)

    for B in batch_sizes:
        for L in seq_lens:
            x_seq = torch.randn(B, L, device=device, dtype=dtype).abs() * 100.0

            # Warmup
            with torch.no_grad():
                _ = model(x_seq, use_exact_inference=False)
            synchronize_device(device)

            times_ms = []
            for _ in range(num_runs):
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model(x_seq, use_exact_inference=False)
                synchronize_device(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

            mean_ms = float(np.mean(times_ms))
            total_tokens = B * L
            throughput_tok_s = float((total_tokens * 1000.0) / mean_ms)

            print(f"{B:<8} | {L:<8} | {total_tokens:<10} | {mean_ms:<15.2f} | {throughput_tok_s:<15.1f}")

            results.append({
                "batch_size": B,
                "seq_len": L,
                "total_tokens": total_tokens,
                "mean_time_ms": mean_ms,
                "throughput_tokens_per_sec": throughput_tok_s,
            })

    return results


def benchmark_eventizer_throughput(
    batch_size: int = 32,
    seq_len: int = 4096,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Profiles topological eventization line-rate packet throughput (Mpps)."""
    print("\n" + "=" * 80)
    print(" 3. TOPOLOGICAL EVENTIZER LINE-RATE KERNEL THROUGHPUT ")
    print("=" * 80)

    total_packets = batch_size * seq_len
    x = torch.randn(batch_size, seq_len, device=device, dtype=dtype).abs() * 50.0

    # 1. GPU/MPS Multi-scale PyTorch kernel
    synchronize_device(device)
    for _ in range(5):
        _ = multiscale_directional_prominence(x)
    synchronize_device(device)

    times_gpu = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = multiscale_directional_prominence(x)
        synchronize_device(device)
        times_gpu.append(time.perf_counter() - t0)

    mean_sec_gpu = float(np.mean(times_gpu))
    mpps_gpu = float((total_packets / mean_sec_gpu) / 1e6)
    print(f"[*] GPU/Accelerator Multi-scale Kernel: {mean_sec_gpu*1000.0:.2f} ms ({mpps_gpu:.2f} Mpps)")

    # 2. Cartesian Monotonic Stack Elder-Rule (NumPy CPU loop)
    x_cpu = x.cpu()
    for _ in range(2):
        _ = exact_cartesian_elder_rule_persistence(x_cpu[:2])

    times_cpu = []
    # Profile on smaller batch slice to keep benchmark runtime fast
    test_b = min(4, batch_size)
    for _ in range(5):
        t0 = time.perf_counter()
        _ = exact_cartesian_elder_rule_persistence(x_cpu[:test_b])
        times_cpu.append(time.perf_counter() - t0)

    mean_sec_cpu = float(np.mean(times_cpu)) * (batch_size / test_b)
    mpps_cpu = float((total_packets / mean_sec_cpu) / 1e6)
    print(f"[*] Exact Monotonic Stack Elder Rule:  {mean_sec_cpu*1000.0:.2f} ms ({mpps_cpu:.2f} Mpps)")

    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_packets": total_packets,
        "gpu_kernel_ms": mean_sec_gpu * 1000.0,
        "gpu_throughput_mpps": mpps_gpu,
        "exact_elder_rule_ms": mean_sec_cpu * 1000.0,
        "exact_elder_rule_mpps": mpps_cpu,
    }


def main():
    parser = argparse.ArgumentParser(description="Streaming & Telemetry Benchmarks for NetBurst + StateRoute Tandem")
    parser.add_argument("--batch-sizes", type=str, default="1,8,32,128", help="Comma-separated batch sizes for streaming")
    parser.add_argument("--seq-lens", type=str, default="256,1024,4096", help="Comma-separated sequence lengths for forward")
    parser.add_argument("--steps", type=int, default=100, help="Streaming benchmark steps")
    parser.add_argument("--warmup-steps", type=int, default=20, help="Warmup steps")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"], help="Execution device")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"], help="Model precision")
    parser.add_argument("--output-json", type=str, default=str(repo_root / "netburst_stateroute_tandem" / "benchmark_results.json"),
                        help="Path to export benchmark JSON")
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    dt_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dt_map[args.dtype]

    batch_sizes = [int(b.strip()) for b in args.batch_sizes.split(",") if b.strip()]
    seq_lens = [int(l.strip()) for l in args.seq_lens.split(",") if l.strip()]

    print("=" * 80)
    print("       NETBURST + TOPOROUTE-SSM STREAMING BENCHMARK HARNESS       ")
    print("=" * 80)
    print(f"[*] Hardware Accelerator: {device}")
    print(f"[*] Precision:            {dtype}")
    print(f"[*] Stream Batch Sizes:   {batch_sizes}")
    print(f"[*] Sequence Lengths:     {seq_lens}")
    print(f"[*] Initial Process RSS:  {get_peak_rss_mb():.2f} MB")

    config = NetBurstStateRouteConfig(
        d_model=128,
        d_state=32,
        num_heads=4,
        d_head=32,
        num_layers=2,
        w_sink=4,
        w_nursery=32,
        k_max=256,
        tau_topo=6.0,
    )
    model = NetBurstStateRouteTandemModel(config).to(device=device, dtype=dtype)

    # 1. Streaming Step Latency
    streaming_results = benchmark_streaming_step_latency(
        model=model,
        batch_sizes=batch_sizes,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        device=device,
        dtype=dtype,
    )

    # 2. Parallel Forward Throughput
    forward_results = benchmark_parallel_forward_throughput(
        model=model,
        batch_sizes=[b for b in batch_sizes if b <= 32],
        seq_lens=seq_lens,
        device=device,
        dtype=dtype,
    )

    # 3. Topological Eventizer Throughput
    eventizer_results = benchmark_eventizer_throughput(
        batch_size=32,
        seq_len=4096,
        device=device,
        dtype=dtype,
    )

    # 4. Memory Bounds Comparison
    max_active_kv_slots = config.w_sink + config.w_nursery + config.k_max
    peak_rss = get_peak_rss_mb()

    print("\n" + "=" * 80)
    print(" 4. MEMORY BOUNDS & FOOTPRINT ANALYSIS ")
    print("=" * 80)
    print(f"[*] StateRoute Active KV Cache Cap:  C = {max_active_kv_slots} slots (O(1))")
    print(f"[*] Standard Transformer at L=100k:    C = 100,000 slots (O(L))")
    print(f"[*] Theoretical Cache Compression:     {100000 / max_active_kv_slots:.1f}x reduction")
    print(f"[*] Peak Process RSS Memory:           {peak_rss:.2f} MB")

    output_data = {
        "device": str(device),
        "dtype": str(dtype),
        "config": {
            "d_model": config.d_model,
            "d_state": config.d_state,
            "num_heads": config.num_heads,
            "d_head": config.d_head,
            "num_layers": config.num_layers,
            "w_sink": config.w_sink,
            "w_nursery": config.w_nursery,
            "k_max": config.k_max,
            "max_active_kv_slots": max_active_kv_slots,
        },
        "streaming_step_benchmarks": streaming_results,
        "parallel_forward_benchmarks": forward_results,
        "eventizer_benchmarks": eventizer_results,
        "peak_rss_mb": peak_rss,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[✓] Exported benchmark results to: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
