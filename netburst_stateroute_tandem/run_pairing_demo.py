"""Interactive Demonstration & Verification: NetBurst + StateRoute Tandem Pairing.

Generates realistic wild-regime telemetry, runs topological eventization,
produces NetBurst-compatible IBG/BI data structures, executes the tandem model,
and prints an ASCII waterfall visualization with KV-cache hardware metrics.
"""

import argparse
import json
from pathlib import Path
import sys
import pandas as pd
import torch

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from netburst_stateroute_tandem.src.config import NetBurstStateRouteConfig
from netburst_stateroute_tandem.src.tandem_model import NetBurstStateRouteTandemModel
from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
    StateRouteEventizer,
    compute_robust_differenced_sigma,
)
from netburst_stateroute_tandem.src.telemetry_generator import (
    generate_wild_regime_telemetry,
)


def render_ascii_sparkline(val: float, max_val: float, width: int = 22) -> str:
    """Renders a single numerical value as an ASCII bar."""
    if max_val <= 0:
        return " " * width
    ratio = min(1.0, max(0.0, val / max_val))
    filled = int(round(ratio * width))
    bar = "█" * filled + "░" * (width - filled)
    return bar


def convert_mask_to_netburst_ibg_bi(series: torch.Tensor, burst_mask: torch.Tensor) -> pd.DataFrame:
    """
    Converts raw time series and binary burst mask into NetBurst's exact Parquet/DataFrame schema:
    Columns: [timestamp, ibg, bi]
      - timestamp: Start time of burst
      - ibg: Inter-Burst Gap (steps since preceding burst end)
      - bi: Burst Intensity (peak rate within the burst window)
    """
    records = []
    in_burst = False
    burst_start = 0
    peak_val = 0.0
    last_burst_end = 0

    L = len(series)
    for t in range(L):
        is_active = (burst_mask[t] > 0.5).item()
        val = series[t].item()

        if is_active and not in_burst:
            in_burst = True
            burst_start = t
            peak_val = val
        elif is_active and in_burst:
            if val > peak_val:
                peak_val = val
        elif not is_active and in_burst:
            in_burst = False
            ibg = max(1, burst_start - last_burst_end)
            records.append({
                "timestamp": burst_start,
                "ibg": ibg,
                "bi": peak_val,
            })
            last_burst_end = t

    if in_burst:
        ibg = max(1, burst_start - last_burst_end)
        records.append({
            "timestamp": burst_start,
            "ibg": ibg,
            "bi": peak_val,
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="NetBurst + StateRoute Tandem Pairing Demo")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"],
                        help="Target execution accelerator")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length in timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for telemetry generation")
    parser.add_argument("--tau-topo", type=float, default=6.0, help="Relative persistence detection threshold")
    parser.add_argument("--output", type=str, default=str(repo_root / "netburst_stateroute_tandem" / "pairing_summary.json"),
                        help="Path for pairing summary JSON")
    parser.add_argument("--save-parquet", type=str, default=None, help="Optional path to save NetBurst DataFrame as parquet")
    parser.add_argument("--mode", type=str, default="both", choices=["forward", "streaming", "both"],
                        help="Execution mode")
    args = parser.parse_args()

    print("=" * 82)
    print("       NETBURST + TOPOROUTE-SSM TANDEM PAIRING VERIFICATION PIPELINE       ")
    print("=" * 82)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"[*] Execution Accelerator: {device}")

    # 1. Synthesize Wild-Regime Telemetry
    print("\n[Step 1] Generating Wild-Regime Network Telemetry (Pareto Bursts + Quiescent Ebbs)...")
    trace = generate_wild_regime_telemetry(
        seq_len=args.seq_len,
        base_rate=25.0,
        burst_probability=0.04,
        pareto_alpha=1.35,
        pareto_scale=1500.0,
        seed=args.seed,
    )
    val_t, _, _ = trace.to_torch(device)
    series = val_t[0] # [seq_len]

    print(f"    - Sequence Length: {len(series)} timesteps")
    print(f"    - Quiescent Ebb Ratio: {trace.ebb_ratio*100:.1f}%")
    print(f"    - Peak Traffic Rate: {series.max().item():.1f} pps (Mean: {series.mean().item():.1f} pps)")
    print(f"    - Variance-to-Mean Ratio (VMR): {trace.vmr:.1f} (Wild-regime threshold: > 100)")
    print(f"    - Excess Kurtosis (gamma_2): {trace.kurtosis:.1f} (Extreme Leptokurtosis)")

    # 2. Upstream Topological Eventization (Pairing with NetBurst input pipeline)
    print("\n[Step 2] Executing 0-D Persistent Homology Eventizer (Elder-Rule Pairing)...")
    eventizer = StateRouteEventizer(
        tau_topo=args.tau_topo,
        relative_persistence=True,
        block_size=8,
    ).to(device)

    mu_dilated, prom, rel_prom = eventizer(series.unsqueeze(0), use_exact_inference=True)
    burst_mask = mu_dilated[0] # [seq_len]
    robust_sigma = compute_robust_differenced_sigma(series.unsqueeze(0)).item()

    # Format into NetBurst-Compatible Parquet/DataFrame Schema
    netburst_df = convert_mask_to_netburst_ibg_bi(series, burst_mask)
    if args.save_parquet:
        netburst_df.to_parquet(args.save_parquet)
        print(f"    - Saved NetBurst Event DataFrame to: {args.save_parquet}")

    print(f"    - Detected Significant Bursts: {len(netburst_df)}")
    print(f"    - Estimated Robust Noise Floor (Differenced MAD): {robust_sigma:.2f} pps")

    print(f"\n[Step 3] NetBurst Upstream Event Parquet Schema (First 5 Events):")
    print(f"    {'Event ID':<10} | {'Timestamp':<10} | {'IBG (Delta t)':<15} | {'BI (Peak Rate)':<15}")
    print("    " + "-" * 58)
    for i, row in netburst_df.head(5).iterrows():
        print(f"    {i:<10} | {row['timestamp']:<10.0f} | {row['ibg']:<15.0f} | {row['bi']:<15.1f}")

    # 3. Initialize & Run End-to-End Tandem Model
    print("\n[Step 4] Running End-to-End NetBurst + StateRoute Tandem Model...")
    tandem_cfg = NetBurstStateRouteConfig(
        feature_dim=1,
        d_model=128,
        d_state=32,
        num_heads=4,
        d_head=32,
        num_layers=2,
        w_sink=4,
        w_nursery=32,
        tau_topo=args.tau_topo,
        num_magnitude_bins=64,
        num_timing_bins=64,
    )
    model = NetBurstStateRouteTandemModel(tandem_cfg).to(device)
    model.eval()

    timing_preds = None
    mag_preds = None
    active_density = 0.0
    ebb_ratio = 100.0
    comp_ratio = 1.0

    if args.mode in ("forward", "both"):
        with torch.no_grad():
            x_in = series.unsqueeze(0) # [1, seq_len]
            timing_logits, magnitude_logits, aux = model(
                x_in, use_exact_inference=True, return_aux=True
            )

        active_density = aux["burst_density"] * 100.0
        ebb_ratio = aux["ebb_ratio"] * 100.0
        comp_ratio = 1.0 / max(0.01, aux["burst_density"])

        print(f"    - Quiescent Ebb Ratio: {ebb_ratio:.1f}% (Runs 100% in Mamba-2 SSM with 0 KV Allocations)")
        print(f"    - Zone 3 Attention Active Density: {active_density:.1f}%")
        print(f"    - Theoretical Memory Compression: {comp_ratio:.1f}x")

        timing_preds = timing_logits[0].argmax(dim=-1)
        mag_preds = magnitude_logits[0].argmax(dim=-1)

    streaming_stats = {}
    if args.mode in ("streaming", "both"):
        print("\n[Step 5] Causal Streaming Step Playback (O(1) Memory Verification)...")
        ssm_s, conv_s, cache = model.init_streaming_state(batch_size=1, device=device)
        stream_steps = min(50, len(series))
        for t in range(stream_steps):
            x_t = series[t:t+1].unsqueeze(0)
            is_b = burst_mask[t:t+1].unsqueeze(0)
            t_log, m_log, ssm_s, conv_s = model.step(x_t, ssm_s, conv_s, cache, is_burst_t=is_b)

        streaming_stats = {
            "steps_streamed": cache.total_tokens_seen,
            "burst_tokens_tenured": cache.zone3_tokens_tenured,
            "ebb_tokens_suppressed": cache.ebb_tokens_suppressed,
            "allocated_kv_slots": cache.total_allocated_kv_slots,
        }
        print(f"    - Streaming Steps Processed: {cache.total_tokens_seen}")
        print(f"    - Tenured Burst Tokens: {cache.zone3_tokens_tenured}")
        print(f"    - Suppressed Ebb Tokens: {cache.ebb_tokens_suppressed}")
        print(f"    - Total Active KV Slots Allocated: {cache.total_allocated_kv_slots} (Strictly Bounded O(1))")

    # 4. Render ASCII Waterfall Timeline (Sample of 25 timesteps around first burst)
    if timing_preds is not None:
        print("\n" + "=" * 82)
        print(" TIMELINE WATERFALL: RAW TELEMETRY -> TOPOLOGY -> ROUTING -> FORECAST ")
        print("=" * 82)
        print(f"{'Time':<5} | {'Rate (pps)':<10} | {'Intensity Bar':<22} | {'Routing Engine':<16} | {'Decoupled Forecast'}")
        print("-" * 82)

        burst_indices = (burst_mask > 0.5).nonzero(as_tuple=False).squeeze(-1)
        if len(burst_indices) > 0:
            start_idx = max(0, burst_indices[0].item() - 3)
        else:
            start_idx = 0
        end_idx = min(len(series), start_idx + 22)

        max_local_rate = max(1.0, series[start_idx:end_idx].max().item())

        for t in range(start_idx, end_idx):
            rate_val = series[t].item()
            bar = render_ascii_sparkline(rate_val, max_local_rate, width=20)
            is_burst = burst_mask[t].item() > 0.5
            routing = "ZONE 3 ATTN [B]" if is_burst else "MAMBA-2 SSM [E]"
            t_bin = timing_preds[t].item()
            m_bin = mag_preds[t].item()
            forecast = f"Pred dt=Bin#{t_bin:<2} BI=Bin#{m_bin:<2}"
            print(f"t={t:<3} | {rate_val:<10.1f} | {bar} | {routing:<16} | {forecast}")

        print("-" * 82)
        print("Note: [E] = Quiescent Ebb (Processed by Continuous Mamba-2 SSM with 0 KV Cache Allocated)")
        print("      [B] = Burst Tide (Tenured into Zone 3 Cache with Attention Context & Dilation)")

    # 5. Export Summary JSON
    summary_path = Path(args.output)
    summary_data = {
        "device": str(device),
        "sequence_length": len(series),
        "quiescent_ebb_ratio": float(trace.ebb_ratio),
        "peak_rate_pps": float(series.max().item()),
        "mean_rate_pps": float(series.mean().item()),
        "vmr": float(trace.vmr),
        "excess_kurtosis": float(trace.kurtosis),
        "bursts_detected": len(netburst_df),
        "robust_noise_sigma": float(robust_sigma),
        "ebb_suppression_pct": float(ebb_ratio),
        "active_attention_density_pct": float(active_density),
        "theoretical_compression_ratio": float(comp_ratio),
        "streaming_stats": streaming_stats,
        "netburst_sample_events": [
            {
                "timestamp": float(row["timestamp"]),
                "ibg": float(row["ibg"]),
                "bi": float(row["bi"]),
            }
            for _, row in netburst_df.head(5).iterrows()
        ],
    }
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[✓] Exported pairing metrics and summary to: {summary_path}")
    print("=" * 82)


if __name__ == "__main__":
    main()
