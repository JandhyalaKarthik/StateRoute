"""Configuration for NetBurst + StateRoute Tandem Architecture.

Combines the event-centric decomposition of NetBurst (Guthula et al., arXiv:2510.22397)
with StateRoute's 0-D persistent homology superlevel filtration, continuous Mamba-2 SSM
streaming backbone, and three-zone sparse memory hierarchy.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import torch


@dataclass
class NetBurstStateRouteConfig:
    """Configuration class for the NetBurst + StateRoute Tandem architecture."""

    # --- Architectural Dimensions ---
    feature_dim: int = 1                  # Input telemetry features (e.g., packet rate, byte volume)
    d_model: int = 256                    # Latent representation dimension
    d_state: int = 64                     # Continuous Mamba-2 SSM recurrent state size
    num_heads: int = 8                    # Multi-head attention heads
    d_head: int = 32                      # Dimension per attention head (num_heads * d_head = d_model)
    num_layers: int = 4                   # Number of Tandem hybrid layers
    d_conv: int = 4                       # Causal 1D depthwise conv kernel for noise filtration
    expand: int = 2                       # SSM inner expansion factor (d_inner = expand * d_model)
    chunk_size: int = 64                  # Chunk size for SSD associative scan
    dropout: float = 0.05

    # --- StateRoute 0-D Persistent Homology Eventizer ---
    pyramid_scales: Tuple[int, ...] = (4, 16, 64)  # Multi-scale half-window radii (W in {8, 32, 128})
    tau_topo: float = 6.0                          # Topological persistence SNR threshold (P_t / sigma_robust)
    relative_persistence: bool = True              # Use scale-invariant persistence ratio P_t / sigma_robust
    block_size: int = 8                            # Morse watershed causal forward-dilation window (+K steps)
    temp: float = 0.5                              # Sigmoid temperature for Straight-Through Estimator (STE)
    baseline_window: int = 32                      # Window for local baseline & noise estimation

    # --- NetBurst Quantile Codebook & Distance-Aware Loss ---
    num_magnitude_bins: int = 128         # Quantile codebook bins for burst intensity (BI)
    num_timing_bins: int = 64             # Quantile codebook bins for inter-burst gap timing (IBG / Delta t)
    magnitude_min: float = 0.0            # Minimum physical value (e.g., 0 pps)
    magnitude_max: float = 1e6            # Maximum physical value (e.g., 1M pps)
    timing_min: float = 1.0               # Minimum inter-burst gap (e.g. 1 tick)
    timing_max: float = 1000.0            # Maximum inter-burst gap (e.g. 1000 ticks)
    soft_ce_tau: float = 1.0              # Temperature for distance-aware soft label distribution
    soft_ce_power: float = 1.0            # Exponent beta in distance penalty |i - j|^beta
    soft_ce_radius: int = 8               # Radius around true bin for soft label smoothing

    # --- Three-Zone Sparse Memory Hierarchy ---
    w_sink: int = 4                       # Zone 1: Permanently pinned attention sinks
    w_nursery: int = 32                   # Zone 2: Rolling FIFO local nursery window
    k_max: int = 256                      # Zone 3: Maximum tenured Eidetic burst pool capacity
    target_density: float = 0.15          # Expected KV cache density (< 15% under wild regime)

    # --- Decoupled Twin Head Projections ---
    mlp_ratio: int = 2                    # Expansion ratio for projection heads
    timing_loss_weight: float = 1.0       # Weight for IBG timing loss
    magnitude_loss_weight: float = 1.0    # Weight for BI intensity magnitude loss

    # --- Runtime Hardware Settings ---
    device_str: str = "auto"              # "auto", "mps", "cuda", or "cpu"

    def __post_init__(self):
        if self.d_head * self.num_heads != self.d_model:
            self.d_model = self.num_heads * self.d_head

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    def get_torch_device(self) -> torch.device:
        if self.device_str == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            elif torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        return torch.device(self.device_str)
