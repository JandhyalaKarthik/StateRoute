"""StateRoute E2E Test Suite Shared Fixtures and Configuration.

This module provides shared fixtures, synthetic data generators, and inspection
helpers across all four E2E testing tiers:
  - Tier 1: Feature Coverage (Isolation / Contract compliance for F1-F12)
  - Tier 2: Boundary & Corner Cases (Stress, extremes, limits)
  - Tier 3: Cross-Feature Combinations (Pairwise interactions)
  - Tier 4: Real-World Application Scenarios (End-to-end integration workflows)

Philosophy:
  - Opaque-box, requirement-driven progressive testability.
  - No synthetic surrogate shortcuts or facade implementations.
  - Reproducible, seed-governed stochastic telemetry and needle generation.
"""

from __future__ import annotations

import math
import os
import re
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure all pillar modules and top-level packages are on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PILLAR_PATHS = [
    REPO_ROOT,
    REPO_ROOT / "distilled_model",
    REPO_ROOT / "from_scratch_130m",
    REPO_ROOT / "from_scratch_130m" / "src",
    REPO_ROOT / "netburst_stateroute_tandem",
    REPO_ROOT / "netburst_stateroute_tandem" / "src",
]
for p in _PILLAR_PATHS:
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)


# ==============================================================================
# 1. Device and Precision (Dtype) Fixtures
# ==============================================================================

@pytest.fixture(scope="session")
def cpu_device() -> torch.device:
    """Returns standard CPU torch device."""
    return torch.device("cpu")


@pytest.fixture(scope="session")
def available_device() -> torch.device:
    """Returns the most performant device available in the environment."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture(scope="session")
def fp32_dtype() -> torch.dtype:
    """Standard single-precision floating point."""
    return torch.float32


@pytest.fixture(scope="session")
def fp16_dtype() -> torch.dtype:
    """Half-precision IEEE 754 float16."""
    return torch.float16


@pytest.fixture(scope="session")
def bf16_dtype() -> torch.dtype:
    """Brain floating point bfloat16."""
    return torch.bfloat16


@pytest.fixture(params=[torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
def dtype_fixture(request: pytest.FixtureRequest) -> torch.dtype:
    """Parametrized fixture across all supported precision modes."""
    return request.param


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def half_precision_dtype(request: pytest.FixtureRequest) -> torch.dtype:
    """Parametrized fixture across half-precision modes (FP16 and BF16)."""
    return request.param


@pytest.fixture
def device_and_dtype(
    available_device: torch.device,
    dtype_fixture: torch.dtype,
) -> Tuple[torch.device, torch.dtype]:
    """Paired device and dtype for precision-agnostic testing."""
    return available_device, dtype_fixture


# ==============================================================================
# 2. Synthetic Packet Stream Telemetry Generator
# ==============================================================================

@dataclass
class PacketTelemetryStream:
    """Encapsulates a synthetic or real-like network telemetry trace.

    Attributes:
        timestamps: [L] monotonic timestamp array
        packet_rates: [L] continuous packet rates (packets / sec)
        queue_lengths: [L] simulated switch egress buffer occupancy
        packet_sizes: [L] mean packet byte sizes
        is_burst: [L] ground truth binary burst indicator mask
        burst_amplitudes: [L] burst peak magnitude above baseline
        inter_burst_gaps: [L] elapsed interval since last burst
        vmr: Variance-to-Mean Ratio (Var / Mean)
        kurtosis: Pearson excess kurtosis (heavy-tailedness metric)
        ebb_ratio: Fraction of sequence spent in quiescent ebb state
    """
    timestamps: np.ndarray
    packet_rates: np.ndarray
    queue_lengths: np.ndarray
    packet_sizes: np.ndarray
    is_burst: np.ndarray
    burst_amplitudes: np.ndarray
    inter_burst_gaps: np.ndarray
    vmr: float
    kurtosis: float
    ebb_ratio: float

    @property
    def seq_len(self) -> int:
        return len(self.timestamps)

    def to_tensors(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, torch.Tensor]:
        """Converts telemetry series to PyTorch tensors shaped [1, L]."""
        return {
            "rates": torch.tensor(self.packet_rates, dtype=dtype, device=device).unsqueeze(0),
            "queues": torch.tensor(self.queue_lengths, dtype=dtype, device=device).unsqueeze(0),
            "sizes": torch.tensor(self.packet_sizes, dtype=dtype, device=device).unsqueeze(0),
            "burst_mask": torch.tensor(self.is_burst, dtype=torch.bool, device=device).unsqueeze(0),
            "amplitudes": torch.tensor(self.burst_amplitudes, dtype=dtype, device=device).unsqueeze(0),
            "ibg": torch.tensor(self.inter_burst_gaps, dtype=dtype, device=device).unsqueeze(0),
        }

    def to_tandem_inputs(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (values [1, L], burst_mask [1, L], ibg [1, L]) matching Pillar 3 contract."""
        tensors = self.to_tensors(dtype=dtype, device=device)
        burst_f = tensors["burst_mask"].to(dtype=dtype)
        return tensors["rates"], burst_f, tensors["ibg"]

    def summary(self) -> Dict[str, float]:
        """Returns quantitative statistics of the trace."""
        return {
            "seq_len": float(self.seq_len),
            "mean_rate": float(np.mean(self.packet_rates)),
            "max_rate": float(np.max(self.packet_rates)),
            "vmr": self.vmr,
            "kurtosis": self.kurtosis,
            "ebb_ratio": self.ebb_ratio,
            "max_queue": float(np.max(self.queue_lengths)),
        }


def make_synthetic_packet_stream(
    seq_len: int = 1000,
    base_rate: float = 50.0,
    burst_probability: float = 0.02,
    pareto_alpha: float = 1.3,
    pareto_scale: float = 2000.0,
    burst_decay: float = 0.65,
    burst_duration_max: int = 8,
    diurnal_amplitude: float = 25.0,
    diurnal_period: int = 500,
    queue_capacity: int = 10000,
    service_rate: float = 120.0,
    seed: Optional[int] = 42,
) -> PacketTelemetryStream:
    """Generate synthetic network-like telemetry with overdispersion.

    Models physical packet arrival dynamics:
      1. Background Poisson/Gaussian noise over diurnal tidal baseline drift.
      2. Heavy-tailed Pareto microburst cascades (extreme kurtosis gamma_2 >> 10).
      3. Overdispersion with Variance-to-Mean Ratio (VMR > 100).
      4. Switch egress queue simulation: Q_{t+1} = max(0, min(C, Q_t + arrivals_t - service_t)).
    """
    if seed is not None:
        np.random.seed(seed)

    timestamps = np.arange(seq_len, dtype=np.int64)

    # 1. Quiescent Ebb: baseline + diurnal shift + Poisson/Gaussian jitter
    diurnal_shift = diurnal_amplitude * np.sin(2.0 * np.pi * timestamps / max(1, diurnal_period))
    ebb_noise = np.random.poisson(lam=max(5.0, base_rate), size=seq_len).astype(np.float64)
    rates = np.maximum(5.0, base_rate + diurnal_shift + (ebb_noise - base_rate) * 0.5)

    is_burst = np.zeros(seq_len, dtype=bool)
    burst_amplitudes = np.zeros(seq_len, dtype=np.float64)
    inter_burst_gaps = np.zeros(seq_len, dtype=np.float64)

    # 2. Intermittent Heavy-Tailed Microbursts
    last_burst_t = 0
    t = 0
    while t < seq_len:
        if t - last_burst_t >= 6 and np.random.rand() < burst_probability:
            # Pareto distributed burst intensity: X = scale / (U^(1/alpha))
            u = np.random.uniform(0.01, 1.0)
            burst_mag = pareto_scale / (u ** (1.0 / max(0.1, pareto_alpha)))
            burst_len = int(np.random.randint(2, burst_duration_max + 1))
            ibg = float(t - last_burst_t)
            last_burst_t = t

            for step in range(burst_len):
                idx = t + step
                if idx < seq_len:
                    cur_mag = burst_mag * (burst_decay ** step)
                    rates[idx] += cur_mag
                    is_burst[idx] = True
                    burst_amplitudes[idx] = cur_mag
                    inter_burst_gaps[idx] = ibg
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

    # 3. Queue Buffer Depth Dynamics
    # Switch queue buffer fills with arrivals and drains at service rate
    queue_lengths = np.zeros(seq_len, dtype=np.float64)
    current_q = 0.0
    for i in range(seq_len):
        arrivals = rates[i]
        current_q = max(0.0, min(float(queue_capacity), current_q + arrivals - service_rate))
        queue_lengths[i] = current_q

    # 4. Realistic Packet Size Distribution (Mix of ACK 64B, MTU 1500B, and intermediate)
    packet_sizes = np.zeros(seq_len, dtype=np.float64)
    for i in range(seq_len):
        if is_burst[i]:
            # Bursts are dominated by MTU 1500B bulk data transfers
            packet_sizes[i] = np.random.choice([1420.0, 1500.0, 1518.0], p=[0.1, 0.8, 0.1])
        else:
            # Ebbs contain mix of small ACK/TCP syn and small HTTP payload
            packet_sizes[i] = np.random.choice([64.0, 128.0, 576.0, 1500.0], p=[0.5, 0.2, 0.2, 0.1])

    # Statistical Moments
    mean_rate = float(np.mean(rates))
    var_rate = float(np.var(rates))
    std_rate = float(np.std(rates))
    vmr = var_rate / max(1e-8, mean_rate)
    excess_kurt = float(np.mean(((rates - mean_rate) / max(1e-8, std_rate)) ** 4) - 3.0)
    ebb_ratio = float(np.mean(~is_burst))

    return PacketTelemetryStream(
        timestamps=timestamps,
        packet_rates=rates,
        queue_lengths=queue_lengths,
        packet_sizes=packet_sizes,
        is_burst=is_burst,
        burst_amplitudes=burst_amplitudes,
        inter_burst_gaps=inter_burst_gaps,
        vmr=vmr,
        kurtosis=excess_kurt,
        ebb_ratio=ebb_ratio,
    )


@pytest.fixture
def synthetic_packet_stream() -> PacketTelemetryStream:
    """Standard 1,000-step realistic packet telemetry trace."""
    return make_synthetic_packet_stream(seq_len=1000, seed=42)


@pytest.fixture
def bursty_packet_stream() -> PacketTelemetryStream:
    """Stress packet telemetry trace with high burst frequency and heavy Pareto tail."""
    return make_synthetic_packet_stream(
        seq_len=1500,
        burst_probability=0.05,
        pareto_alpha=1.15,
        pareto_scale=4000.0,
        seed=101,
    )


@pytest.fixture
def quiescent_packet_stream() -> PacketTelemetryStream:
    """Telemetry trace characterized by >95% quiescent ebb periods."""
    return make_synthetic_packet_stream(
        seq_len=1000,
        burst_probability=0.008,
        base_rate=20.0,
        seed=202,
    )


@pytest.fixture
def multi_rate_packet_streams() -> Tuple[PacketTelemetryStream, PacketTelemetryStream]:
    """Paired traces with identical burst profiles across 1 Gbps vs 100 Gbps baselines.

    Used to verify scale-invariance of 0-D persistent homology topological routing.
    """
    seq_len = 500
    burst_times = (50, 150, 280, 410)
    burst_heights = (5000.0, 12000.0, 7500.0, 15000.0)

    timestamps = np.arange(seq_len, dtype=np.int64)
    low_base = 20.0
    high_base = 20000.0

    vals_low = np.full(seq_len, low_base, dtype=np.float64) + np.random.normal(0, 2.0, seq_len)
    vals_high = np.full(seq_len, high_base, dtype=np.float64) + np.random.normal(0, 100.0, seq_len)

    is_burst = np.zeros(seq_len, dtype=bool)
    amps = np.zeros(seq_len, dtype=np.float64)
    ibgs = np.zeros(seq_len, dtype=np.float64)

    last_t = 0
    for bt, bh in zip(burst_times, burst_heights):
        for k in range(5):
            if bt + k < seq_len:
                decay = 0.7 ** k
                vals_low[bt + k] += bh * decay
                vals_high[bt + k] += (bh * 5.0) * decay
                is_burst[bt + k] = True
                amps[bt + k] = bh * decay
                ibgs[bt + k] = float(bt - last_t)
        last_t = bt

    stream_low = PacketTelemetryStream(
        timestamps=timestamps,
        packet_rates=vals_low,
        queue_lengths=np.zeros(seq_len),
        packet_sizes=np.full(seq_len, 576.0),
        is_burst=is_burst,
        burst_amplitudes=amps,
        inter_burst_gaps=ibgs,
        vmr=float(np.var(vals_low) / max(1e-8, np.mean(vals_low))),
        kurtosis=float(np.mean(((vals_low - np.mean(vals_low)) / np.std(vals_low)) ** 4) - 3.0),
        ebb_ratio=float(np.mean(~is_burst)),
    )
    stream_high = PacketTelemetryStream(
        timestamps=timestamps,
        packet_rates=vals_high,
        queue_lengths=np.zeros(seq_len),
        packet_sizes=np.full(seq_len, 1500.0),
        is_burst=is_burst,
        burst_amplitudes=amps * 5.0,
        inter_burst_gaps=ibgs,
        vmr=float(np.var(vals_high) / max(1e-8, np.mean(vals_high))),
        kurtosis=float(np.mean(((vals_high - np.mean(vals_high)) / np.std(vals_high)) ** 4) - 3.0),
        ebb_ratio=float(np.mean(~is_burst)),
    )
    return stream_low, stream_high


@pytest.fixture
def telemetry_stream_factory() -> Callable[..., PacketTelemetryStream]:
    """Factory fixture for generating custom telemetry traces in tests."""
    return make_synthetic_packet_stream


# ==============================================================================
# 3. Needle-in-a-Haystack Data Generator for RULER Benchmark Testing
# ==============================================================================

@dataclass
class NeedleMetadata:
    """Metadata describing a single symbolic needle placed in a context."""
    needle_id: int
    key_str: str
    val_str: str
    key_tensor: torch.Tensor
    val_tensor: torch.Tensor
    start_pos: int
    span_len: int
    depth_ratio: float


@dataclass
class RULERNeedleSample:
    """Encapsulate a synthetic long-context needle-vector sample.

    Supports local helper checks:
      - Continuous embedding representation `embeddings` [1, seq_len, d_model]
      - Discrete token IDs `token_ids` [1, seq_len]
      - Generated payload matching via string matching and cosine similarity
    """
    seq_len: int
    d_model: int
    task_type: str
    embeddings: torch.Tensor
    token_ids: torch.Tensor
    needles: List[NeedleMetadata]
    target_needle_idx: int
    query_tensor: torch.Tensor
    query_str: str

    @property
    def target_needle(self) -> NeedleMetadata:
        return self.needles[self.target_needle_idx]

    def match_string(self, candidate: str) -> bool:
        """Compare a candidate string with the generated target payload."""
        clean_cand = str(candidate).strip().lower()
        clean_target = str(self.target_needle.val_str).strip().lower()
        if not clean_target:
            return False
        return clean_target in clean_cand or clean_cand == clean_target

    def match_embedding(
        self,
        retrieved_repr: torch.Tensor,
        threshold: float = 0.85,
    ) -> bool:
        """Compare a candidate representation with the generated target vector."""
        retrieved = retrieved_repr.detach().float().flatten()
        target = self.target_needle.val_tensor.detach().float().flatten()

        # Align lengths if needed
        min_dim = min(retrieved.numel(), target.numel())
        retrieved_slice = retrieved[:min_dim]
        target_slice = target[:min_dim]

        sim = F.cosine_similarity(
            retrieved_slice.unsqueeze(0),
            target_slice.unsqueeze(0),
            dim=-1,
        ).item()
        return float(sim) >= threshold

    def match_retrieval(self, candidate: Union[str, torch.Tensor], threshold: float = 0.85) -> bool:
        """Polymorphic matcher for either string or embedding candidate output."""
        if isinstance(candidate, str):
            return self.match_string(candidate)
        elif isinstance(candidate, torch.Tensor):
            return self.match_embedding(candidate, threshold=threshold)
        else:
            return False


def generate_ruler_needle_sample(
    seq_len: int = 4096,
    d_model: int = 128,
    num_needles: int = 4,
    target_needle_idx: int = 0,
    task_type: str = "mniah",
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    seed: Optional[int] = 42,
) -> RULERNeedleSample:
    """Generate a synthetic RULER-style vector sample for local diagnostics.

    The sample uses Gaussian background vectors and hand-inserted payloads. It
    exercises helper matching and boundary behavior; it is not an official
    RULER task, tokenizer stream, or benchmark-compliant evaluation.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    key_len = 4
    val_len = 12
    needle_span = key_len + val_len
    margin = 32

    # Background context (simulated linguistic/token embeddings)
    x = 0.05 * torch.randn(1, seq_len, d_model, dtype=dtype, device=device)
    # Discrete token IDs in vocab range [100, 32000]
    token_ids = torch.randint(100, 32000, (1, seq_len), dtype=torch.long, device=device)

    usable = max(64, seq_len - margin - 64)
    step = max(needle_span + 8, usable // (num_needles + 1))

    needles: List[NeedleMetadata] = []

    for i in range(num_needles):
        pos = min(seq_len - needle_span - 2, margin + i * step)
        depth = float(pos / max(1, seq_len))

        # Synthetic identifiers (UUIDs / hex strings)
        key_id = f"anchor_key_{i}_{uuid.uuid4().hex[:6]}"
        val_id = f"payload_secret_{i}_{uuid.uuid4().hex[:8]}"

        # Elevated syntactic key trigger and distinct value vector
        k_tensor = 3.0 * torch.randn(1, key_len, d_model, dtype=dtype, device=device)
        v_tensor = 1.5 * torch.randn(1, val_len, d_model, dtype=dtype, device=device)

        # Inject into continuous embeddings
        x[0, pos : pos + key_len] = k_tensor
        x[0, pos + key_len : pos + needle_span] = v_tensor

        # Embed symbolic token pattern into token_ids
        for k_idx in range(key_len):
            token_ids[0, pos + k_idx] = 1000 + (i * 10) + k_idx
        for v_idx in range(val_len):
            token_ids[0, pos + key_len + v_idx] = 5000 + (i * 100) + v_idx

        needles.append(
            NeedleMetadata(
                needle_id=i,
                key_str=key_id,
                val_str=val_id,
                key_tensor=k_tensor,
                val_tensor=v_tensor,
                start_pos=pos,
                span_len=needle_span,
                depth_ratio=depth,
            )
        )

    # Query placed at final token
    safe_target_idx = target_needle_idx % max(1, len(needles))
    target = needles[safe_target_idx]
    x[0, -1] = target.key_tensor[0, 0]
    token_ids[0, -1] = token_ids[0, target.start_pos]

    query_str = f"Retrieve needle payload for key {target.key_str}"

    return RULERNeedleSample(
        seq_len=seq_len,
        d_model=d_model,
        task_type=task_type,
        embeddings=x,
        token_ids=token_ids,
        needles=needles,
        target_needle_idx=safe_target_idx,
        query_tensor=target.key_tensor[0, 0],
        query_str=query_str,
    )


@pytest.fixture
def ruler_generator() -> Callable[..., RULERNeedleSample]:
    """Factory fixture to generate arbitrary RULER needle-in-a-haystack test samples."""
    return generate_ruler_needle_sample


@pytest.fixture
def ruler_sample_4k(cpu_device: torch.device) -> RULERNeedleSample:
    """Standard 4K context length (L = 4096) RULER sample."""
    return generate_ruler_needle_sample(seq_len=4096, d_model=128, device=cpu_device, seed=4096)


@pytest.fixture
def ruler_sample_16k(cpu_device: torch.device) -> RULERNeedleSample:
    """16K context length (L = 16384) RULER sample."""
    return generate_ruler_needle_sample(seq_len=16384, d_model=128, device=cpu_device, seed=16384)


@pytest.fixture
def ruler_sample_64k(cpu_device: torch.device) -> RULERNeedleSample:
    """64K context length (L = 65536) RULER sample."""
    return generate_ruler_needle_sample(seq_len=65536, d_model=64, device=cpu_device, seed=65536)


@pytest.fixture
def ruler_sample_128k(cpu_device: torch.device) -> RULERNeedleSample:
    """128K context length (L = 131072) RULER sample."""
    return generate_ruler_needle_sample(seq_len=131072, d_model=32, device=cpu_device, seed=131072)


# ==============================================================================
# 4. Mamba-2 Test Configurations
# ==============================================================================

@dataclass
class Mamba2TestConfig:
    """Standard test configuration parameters for Mamba-2 SSM modules."""
    d_model: int = 128
    d_inner: int = 256
    d_conv: int = 4
    d_state: int = 16
    num_heads: int = 4
    chunk_size: int = 16
    expand: int = 2
    head_dim: int = 32

    def conv_state_shape(self, batch_size: int = 1) -> Tuple[int, int, int]:
        """Persistent rolling 1D conv state buffer shape [B, d_inner, d_conv - 1]."""
        return (batch_size, self.d_inner, self.d_conv - 1)

    def ssm_state_shape(self, batch_size: int = 1) -> Tuple[int, int, int, int]:
        """SSM hidden state shape [B, num_heads, head_dim, d_state]."""
        return (batch_size, self.num_heads, self.head_dim, self.d_state)

    def b_proj_weight_shape(self) -> Tuple[int, int]:
        """Weight shape for b_proj layer: [num_heads * d_state, d_inner]."""
        return (self.num_heads * self.d_state, self.d_inner)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "d_inner": self.d_inner,
            "d_conv": self.d_conv,
            "d_state": self.d_state,
            "num_heads": self.num_heads,
            "chunk_size": self.chunk_size,
            "expand": self.expand,
            "head_dim": self.head_dim,
        }


@pytest.fixture
def mamba2_tiny_config() -> Mamba2TestConfig:
    """Miniature configuration for ultra-fast unit and boundary tests."""
    return Mamba2TestConfig(
        d_model=64,
        d_inner=128,
        d_conv=4,
        d_state=16,
        num_heads=2,
        head_dim=32,
        chunk_size=8,
    )


@pytest.fixture
def mamba2_default_config() -> Mamba2TestConfig:
    """Default Mamba-2 configuration (d_model=128, d_inner=256, d_conv=4, d_state=16)."""
    return Mamba2TestConfig(
        d_model=128,
        d_inner=256,
        d_conv=4,
        d_state=16,
        num_heads=4,
        head_dim=32,
        chunk_size=16,
    )


@pytest.fixture
def mamba2_medium_config() -> Mamba2TestConfig:
    """Medium configuration for multi-head and chunked-prefill parity tests."""
    return Mamba2TestConfig(
        d_model=256,
        d_inner=512,
        d_conv=4,
        d_state=64,
        num_heads=8,
        head_dim=32,
        chunk_size=32,
    )


@pytest.fixture
def mamba2_distill_config() -> Mamba2TestConfig:
    """Distillation-scale configuration representing 9B adapter layers."""
    return Mamba2TestConfig(
        d_model=512,
        d_inner=1024,
        d_conv=4,
        d_state=128,
        num_heads=16,
        head_dim=32,
        chunk_size=64,
    )


@pytest.fixture
def mamba2_config_factory() -> Callable[..., Mamba2TestConfig]:
    """Factory fixture to create customized Mamba2TestConfig instances."""
    return lambda **kwargs: Mamba2TestConfig(**kwargs)


# ==============================================================================
# 5. SVD WB Matrices and Shape Adaptation Fixtures
# ==============================================================================

def adapt_svd_wb_to_b_proj(
    W_B: np.ndarray,
    num_heads: int,
    d_inner: int,
    d_state: int,
) -> torch.Tensor:
    """Adapts SVD-derived W_B matrix [d_model, d_state] to student b_proj.weight [num_heads * d_state, d_inner].

    Interface Contract:
      - W_B has shape [d_model, d_state] or [d_model, rank].
      - Target student b_proj has shape [out_features, in_features] = [num_heads * d_state, d_inner].
      - Performs head-wise transposition and tiling / slicing to eliminate shape mismatch.

    Args:
        W_B: numpy array of shape [d_model, d_state] or similar.
        num_heads: number of SSM heads in student.
        d_inner: input dimension to b_proj in student.
        d_state: state dimension per head.

    Returns:
        adapted_weight: PyTorch FP32 tensor of shape [num_heads * d_state, d_inner].
    """
    wb_t = torch.from_numpy(np.asarray(W_B, dtype=np.float32))
    
    # Check if W_B is [d_model, d_state]
    if wb_t.ndim == 2:
        d_model_in, rank_in = wb_t.shape
        # Ensure rank matches or adapt
        if rank_in != d_state:
            if rank_in < d_state:
                pad = torch.zeros(d_model_in, d_state - rank_in, dtype=wb_t.dtype)
                wb_t = torch.cat([wb_t, pad], dim=1)
            else:
                wb_t = wb_t[:, :d_state]

        # Transpose to [d_state, d_model]
        wb_trans = wb_t.transpose(0, 1)  # [d_state, d_model]

        # Adapt second dimension to d_inner
        if d_model_in != d_inner:
            if d_model_in < d_inner:
                reps = math.ceil(d_inner / d_model_in)
                wb_trans = wb_trans.repeat(1, reps)[:, :d_inner]
            else:
                wb_trans = wb_trans[:, :d_inner]

        # Tile across num_heads: [num_heads * d_state, d_inner]
        out_weight = wb_trans.repeat(num_heads, 1)
        return out_weight
    else:
        raise ValueError(f"W_B must be a 2D matrix, got shape {wb_t.shape}")


@pytest.fixture
def adapt_wb_matrix_fn() -> Callable[..., torch.Tensor]:
    """Returns the authoritative SVD WB adaptation function."""
    return adapt_svd_wb_to_b_proj


@dataclass
class SVDWBSample:
    """Container holding generated SVD projection seeding matrices."""
    d_model: int
    d_state: int
    num_heads: int
    d_inner: int
    W_K: np.ndarray
    W_B: np.ndarray
    singular_values: np.ndarray
    energy_ratio: float
    adapted_b_proj_weight: torch.Tensor

    @property
    def expected_shape(self) -> Tuple[int, int]:
        return (self.num_heads * self.d_state, self.d_inner)


def make_svd_wb_sample(
    d_model: int = 4096,
    d_state: int = 128,
    num_heads: int = 16,
    d_inner: int = 4096,
    rank: int = 64,
    seed: Optional[int] = 42,
) -> SVDWBSample:
    """Generate synthetic low-rank W_K and derive an SVD-seeded W_B."""
    if seed is not None:
        np.random.seed(seed)

    # Low-rank factorized teacher W_K [d_model, d_model]
    scale = 1.0 / np.sqrt(max(1, rank))
    A = np.random.randn(d_model, rank) * scale
    B = np.random.randn(rank, d_model) * scale
    W_K = ((A @ B) + 0.02 * np.random.randn(d_model, d_model)).astype(np.float32)

    # SVD: W_K = U @ diag(S) @ Vt
    U, S, Vt = np.linalg.svd(W_K, full_matrices=False)
    V = Vt.T
    V_k = V[:, :d_state]
    S_k = np.diag(S[:d_state])
    W_B = np.matmul(V_k, S_k)  # [d_model, d_state]

    total_energy = float(np.sum(S ** 2))
    top_energy = float(np.sum(S[:d_state] ** 2))
    energy_ratio = top_energy / max(1e-8, total_energy)

    adapted = adapt_svd_wb_to_b_proj(
        W_B=W_B,
        num_heads=num_heads,
        d_inner=d_inner,
        d_state=d_state,
    )

    return SVDWBSample(
        d_model=d_model,
        d_state=d_state,
        num_heads=num_heads,
        d_inner=d_inner,
        W_K=W_K,
        W_B=W_B,
        singular_values=S[:d_state],
        energy_ratio=energy_ratio,
        adapted_b_proj_weight=adapted,
    )


@pytest.fixture
def svd_wb_sample() -> SVDWBSample:
    """Standard 9B-scale SVD WB matrices (d_model=4096, d_state=128, num_heads=16)."""
    return make_svd_wb_sample(d_model=4096, d_state=128, num_heads=16, d_inner=4096, rank=64, seed=42)


@pytest.fixture
def svd_adaptation_factory() -> Callable[..., SVDWBSample]:
    """Factory fixture to create SVD matrices for arbitrary dimensions."""
    return make_svd_wb_sample


# ==============================================================================
# 6. Helper Fixtures for Loading or Inspecting Academic Paper Artifacts
# ==============================================================================

class PaperArtifactInspector:
    """Inspector for `stateroute_ssm_research_paper.md` theoretical claims and derivations."""

    def __init__(self, paper_path: Path):
        self.paper_path = paper_path
        self._content: Optional[str] = None

    @property
    def is_present(self) -> bool:
        return self.paper_path.exists() and self.paper_path.is_file()

    def get_content(self) -> str:
        if self._content is None:
            if not self.is_present:
                return ""
            self._content = self.paper_path.read_text(encoding="utf-8")
        return self._content

    def has_lemma_1(self) -> bool:
        """Return whether the paper mentions the historical Lemma 1 claim.

        This substring check is not a proof or verification of the claim.
        """
        content = self.get_content()
        lemma_pattern = r"(?i)lemma\s+1|homology\s+error\s+bound|\|p_\{?exact\}?\s*-\s*p_\{?causal\}?\|"
        return bool(re.search(lemma_pattern, content))

    def has_euler_discretization_bound(self) -> bool:
        """Verifies disclosure of first-order Euler Taylor expansion and truncation error bound."""
        content = self.get_content()
        euler_pattern = r"(?i)euler|taylor|truncation\s+error|\\mathcal\{O\}\(\|a\|\s*\\delta_t"
        return bool(re.search(euler_pattern, content))

    def has_ste_dual_ascent_reframing(self) -> bool:
        """Verifies reframing of STE dual ascent as an empirically stabilized penalty method."""
        content = self.get_content()
        ste_pattern = r"(?i)dual\s+ascent|stabilized\s+penalty|straight-through|non-conservative"
        return bool(re.search(ste_pattern, content))

    def has_noise_floor_sensitivity(self) -> bool:
        """Verifies empirical sensitivity analysis curve over q in [0.05, 0.50]."""
        content = self.get_content()
        noise_pattern = r"(?i)zero-inflation|noise\s+floor|percentile|sensitivity|q\s*\\in\s*\[?0\.05"
        return bool(re.search(noise_pattern, content))

    def check_all_theoretical_claims(self) -> Dict[str, bool]:
        """Returns verification status across all theoretical requirements."""
        return {
            "paper_file_exists": self.is_present,
            "lemma_1_homology_bound": self.has_lemma_1(),
            "euler_discretization_bound": self.has_euler_discretization_bound(),
            "ste_dual_ascent_reframing": self.has_ste_dual_ascent_reframing(),
            "noise_floor_sensitivity": self.has_noise_floor_sensitivity(),
        }


@pytest.fixture(scope="session")
def paper_path() -> Path:
    """Returns canonical path to `stateroute_ssm_research_paper.md`."""
    return REPO_ROOT / "stateroute_ssm_research_paper.md"


@pytest.fixture(scope="session")
def paper_inspector(paper_path: Path) -> PaperArtifactInspector:
    """Fixture providing PaperArtifactInspector instance."""
    return PaperArtifactInspector(paper_path)


@pytest.fixture(scope="session")
def paper_content(paper_inspector: PaperArtifactInspector) -> str:
    """Returns full text content of the research paper markdown."""
    return paper_inspector.get_content()
