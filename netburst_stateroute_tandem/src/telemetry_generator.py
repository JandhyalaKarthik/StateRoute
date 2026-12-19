"""Synthetic & Wild-Regime Bursty Network Telemetry Generators.

Generates realistic network telemetry time series (packet rates, byte volume, NetFlow counters)
characterized by:
  1. Wild-Regime Overdispersion: Variance-to-Mean Ratio (VMR = Var / Mean > 100).
  2. Heavy-Tailed Extremes: High kurtosis (gamma_2 >> 10) with Pareto/lognormal distributed bursts.
  3. Quiescent Ebbs vs Tidal Bursts: Long idle periods (>90% time) interspersed with sudden microbursts.
  4. Baseline Drift: Diurnal sinusoidal and diurnal step drifts to verify scale-invariant eventization.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch


@dataclass
class TelemetryTrace:
    """Encapsulates a synthetic or real-like network telemetry trace with ground truth."""
    timestamps: np.ndarray             # [L] time index
    values: np.ndarray                 # [L] continuous telemetry rates (e.g., packets/sec)
    is_burst: np.ndarray               # [L] ground truth binary burst mask
    burst_amplitudes: np.ndarray       # [L] burst peak values
    inter_burst_gaps: np.ndarray       # [L] ground truth IBG intervals Delta t
    vmr: float                         # Variance-to-Mean Ratio
    kurtosis: float                    # Excess kurtosis
    ebb_ratio: float                   # Percentage of time in quiescent ebb state

    def to_torch(self, device: torch.device = torch.device("cpu")) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Converts values, burst mask, and IBG to PyTorch tensors."""
        val = torch.tensor(self.values, dtype=torch.float32, device=device).unsqueeze(0)  # [1, L]
        burst = torch.tensor(self.is_burst, dtype=torch.float32, device=device).unsqueeze(0)  # [1, L]
        ibg = torch.tensor(self.inter_burst_gaps, dtype=torch.float32, device=device).unsqueeze(0)  # [1, L]
        return val, burst, ibg


def compute_vmr(x: np.ndarray) -> float:
    """Computes Variance-to-Mean Ratio (VMR): Var(x) / E[x]."""
    x = np.asarray(x, dtype=np.float64)
    mean_val = np.mean(x)
    if mean_val <= 1e-8:
        return 0.0
    var_val = np.var(x)
    return float(var_val / mean_val)


def compute_kurtosis(x: np.ndarray) -> float:
    """Computes Pearson excess kurtosis: E[(x - mu)^4] / sigma^4 - 3."""
    x = np.asarray(x, dtype=np.float64)
    std_val = np.std(x)
    if std_val <= 1e-8:
        return 0.0
    mean_val = np.mean(x)
    excess_kurt = np.mean(((x - mean_val) / std_val) ** 4) - 3.0
    return float(excess_kurt)


def generate_wild_regime_telemetry(
    seq_len: int = 1000,
    base_rate: float = 50.0,
    burst_probability: float = 0.02,
    pareto_alpha: float = 1.3,
    pareto_scale: float = 2000.0,
    burst_decay: float = 0.65,
    burst_duration_max: int = 8,
    diurnal_amplitude: float = 30.0,
    diurnal_period: int = 500,
    seed: Optional[int] = 42,
) -> TelemetryTrace:
    """
    Generates a realistic wild-regime telemetry stream with VMR > 100.

    Args:
        seq_len: length of trace
        base_rate: mean background ebb packet rate (pps)
        burst_probability: per-step probability of initiating a new burst
        pareto_alpha: Pareto shape parameter for heavy-tailed amplitudes (alpha in [1.1, 1.8])
        pareto_scale: scale parameter for Pareto burst intensity
        burst_decay: geometric decay factor of packet train within a burst
        burst_duration_max: maximum duration of a single burst cascade
        diurnal_amplitude: amplitude of slow sinusoidal baseline oscillation
        diurnal_period: period of diurnal cycle in steps
        seed: random seed for reproducibility
    Returns:
        trace: TelemetryTrace dataclass
    """
    if seed is not None:
        np.random.seed(seed)

    timestamps = np.arange(seq_len)

    # 1. Quiescent Ebb: baseline + diurnal drift + low-amplitude Poisson/Gaussian noise
    diurnal_shift = diurnal_amplitude * np.sin(2 * np.pi * timestamps / diurnal_period)
    ebb_noise = np.random.poisson(lam=max(5.0, base_rate), size=seq_len).astype(np.float64)
    values = np.maximum(5.0, base_rate + diurnal_shift + (ebb_noise - base_rate) * 0.5)

    is_burst = np.zeros(seq_len, dtype=bool)
    burst_amplitudes = np.zeros(seq_len, dtype=np.float64)
    inter_burst_gaps = np.zeros(seq_len, dtype=np.float64)

    # 2. Intermittent Heavy-Tailed Bursts
    last_burst_time = 0
    t = 0
    while t < seq_len:
        # Check for burst initiation (enforce minimum gap of 5 steps)
        if t - last_burst_time >= 5 and np.random.rand() < burst_probability:
            # Pareto distributed burst intensity: X = scale / (U^(1/alpha))
            u = np.random.uniform(0.01, 1.0)
            burst_mag = pareto_scale / (u ** (1.0 / pareto_alpha))
            burst_len = np.random.randint(2, burst_duration_max + 1)

            ibg = float(t - last_burst_time)
            last_burst_time = t

            # Inject decaying burst packet train
            for step in range(burst_len):
                if t + step < seq_len:
                    cur_mag = burst_mag * (burst_decay ** step)
                    values[t + step] += cur_mag
                    is_burst[t + step] = True
                    burst_amplitudes[t + step] = cur_mag
                    inter_burst_gaps[t + step] = ibg

            t += burst_len
        else:
            t += 1

    # Backfill inter-burst gaps for remaining steps
    cur_ibg = 0.0
    for i in range(seq_len):
        if is_burst[i]:
            cur_ibg = inter_burst_gaps[i]
        else:
            inter_burst_gaps[i] = cur_ibg

    vmr = compute_vmr(values)
    kurt = compute_kurtosis(values)
    ebb_ratio = float(np.mean(~is_burst))

    return TelemetryTrace(
        timestamps=timestamps,
        values=values,
        is_burst=is_burst,
        burst_amplitudes=burst_amplitudes,
        inter_burst_gaps=inter_burst_gaps,
        vmr=vmr,
        kurtosis=kurt,
        ebb_ratio=ebb_ratio,
    )


def generate_multi_baseline_telemetry(
    seq_len: int = 500,
    burst_times: Tuple[int, ...] = (50, 150, 280, 410),
    burst_heights: Tuple[float, ...] = (5000.0, 12000.0, 7500.0, 15000.0),
    baseline_low: float = 20.0,
    baseline_high: float = 20000.0,
) -> Tuple[TelemetryTrace, TelemetryTrace]:
    """
    Generates two traces with IDENTICAL relative bursts but RADICALLY DIFFERENT baselines.
    Used to formally test scale-invariance of 0-D persistent homology vs static T_act failure.
    """
    timestamps = np.arange(seq_len)

    # Low-baseline trace (e.g. 1 Gbps edge branch)
    vals_low = np.full(seq_len, baseline_low, dtype=np.float64) + np.random.normal(0, 2.0, seq_len)
    # High-baseline trace (e.g. 100 Gbps core aggregation router)
    vals_high = np.full(seq_len, baseline_high, dtype=np.float64) + np.random.normal(0, 100.0, seq_len)

    is_burst = np.zeros(seq_len, dtype=bool)
    amps = np.zeros(seq_len, dtype=np.float64)
    ibgs = np.zeros(seq_len, dtype=np.float64)

    last_t = 0
    for bt, bh in zip(burst_times, burst_heights):
        for k in range(5):
            if bt + k < seq_len:
                decay = 0.7 ** k
                vals_low[bt + k] += bh * decay
                # Proportional burst height for high baseline
                vals_high[bt + k] += (bh * 5.0) * decay
                is_burst[bt + k] = True
                amps[bt + k] = bh * decay
                ibgs[bt + k] = float(bt - last_t)
        last_t = bt

    trace_low = TelemetryTrace(
        timestamps=timestamps,
        values=vals_low,
        is_burst=is_burst,
        burst_amplitudes=amps,
        inter_burst_gaps=ibgs,
        vmr=compute_vmr(vals_low),
        kurtosis=compute_kurtosis(vals_low),
        ebb_ratio=float(np.mean(~is_burst)),
    )

    trace_high = TelemetryTrace(
        timestamps=timestamps,
        values=vals_high,
        is_burst=is_burst,
        burst_amplitudes=amps * 5.0,
        inter_burst_gaps=ibgs,
        vmr=compute_vmr(vals_high),
        kurtosis=compute_kurtosis(vals_high),
        ebb_ratio=float(np.mean(~is_burst)),
    )

    return trace_low, trace_high


def generate_sparse_packet_telemetry(
    seq_len: int = 1000,
    burst_probability: float = 0.015,
    ping_noise_probability: float = 0.02,
    pareto_alpha: float = 1.25,
    pareto_scale: float = 3000.0,
    seed: Optional[int] = 42,
) -> TelemetryTrace:
    """
    Generates sparse, zero-inflated discrete packet telemetry (>90% idle zeros)
    with occasional 1-packet ping noise and catastrophic Pareto microbursts.
    Used to test scale-invariance and ebb suppression on true intermittent packet telemetry.
    """
    if seed is not None:
        np.random.seed(seed)

    timestamps = np.arange(seq_len)
    values = np.zeros(seq_len, dtype=np.float64)
    is_burst = np.zeros(seq_len, dtype=bool)
    amps = np.zeros(seq_len, dtype=np.float64)
    ibgs = np.zeros(seq_len, dtype=np.float64)

    # 1. Add occasional 1-packet ping noise (these are NOT bursts!)
    ping_mask = np.random.rand(seq_len) < ping_noise_probability
    values[ping_mask] = 1.0

    # 2. Inject heavy-tailed Pareto burst packet trains
    last_burst_t = 0
    t = 0
    while t < seq_len:
        if t - last_burst_t >= 8 and np.random.rand() < burst_probability:
            u = np.random.uniform(0.01, 1.0)
            burst_mag = pareto_scale / (u ** (1.0 / pareto_alpha))
            burst_len = np.random.randint(3, 7)
            ibg = float(t - last_burst_t)
            last_burst_t = t

            for k in range(burst_len):
                if t + k < seq_len:
                    decay = 0.6 ** k
                    val = burst_mag * decay
                    values[t + k] += val
                    is_burst[t + k] = True
                    amps[t + k] = val
                    ibgs[t + k] = ibg
            t += burst_len
        else:
            t += 1

    cur_ibg = 0.0
    for i in range(seq_len):
        if is_burst[i]:
            cur_ibg = ibgs[i]
        else:
            ibgs[i] = cur_ibg

    return TelemetryTrace(
        timestamps=timestamps,
        values=values,
        is_burst=is_burst,
        burst_amplitudes=amps,
        inter_burst_gaps=ibgs,
        vmr=compute_vmr(values),
        kurtosis=compute_kurtosis(values),
        ebb_ratio=float(np.mean(~is_burst)),
    )
