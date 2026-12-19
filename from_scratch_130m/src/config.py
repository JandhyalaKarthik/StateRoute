"""Configuration for StateRoute 130M from-scratch architecture."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class StateRoute130MConfig:
    """Configuration class for the 130M parameter StateRoute model."""
    
    # Model Dimensions (Canonical 130M spec)
    vocab_size: int = 32000
    d_model: int = 768
    num_hidden_layers: int = 12
    num_heads: int = 12
    d_head: int = 64
    num_kv_heads: Optional[int] = None
    d_state: int = 64
    d_conv: int = 4
    expand: int = 2                       # SSM inner expansion factor (d_inner = 1536)
    intermediate_size: int = 704          # FFN intermediate dimension for exact 130M budget (129.91M params)
    chunk_size: int = 64                  # 1-Semiseparable Block SSD scan chunk size
    
    # Legacy offline-prominence and dilation settings. The causal model router
    # currently uses the EMA-normalized innovation directly.
    pyramid_scales: Tuple[int, ...] = (8, 32, 128)
    block_size: int = 16                  # Kept for cache/API compatibility; no active BSR kernel uses it
    tau_init: float = 0.5                 # Straight-Through Estimator activation threshold
    temp: float = 0.5                     # Sigmoid relaxation temperature for router gradients
    
    # Three-Zone Memory Hierarchy (Inference)
    w_sink: int = 4                       # Zone 1: Permanent attention sinks
    w_nursery: int = 128                  # Zone 2: Rolling local FIFO window
    k_max: int = 1024                     # Zone 3: Maximum tenured Eidetic HBM capacity
    zone3_admission_span: int = 0          # Retain this many following tokens per admitted anchor
    
    # Target Sparsity & Dual Optimization
    target_density: float = 0.10          # Upper-budget hinge target; not an exact density guarantee
    lambda_dual_init: float = 0.01        # Lagrangian dual multiplier
    alpha_dual: float = 0.01              # Projected ascent step size for lambda
    
    # Model Structure Options
    tie_word_embeddings: bool = True      # Tie input embedding and output LM head weights
    ssm_scale_init: Optional[float] = None # Optional trainable per-channel SSM residual LayerScale
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 4096
    
    def __post_init__(self):
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        if self.zone3_admission_span < 0:
            raise ValueError("zone3_admission_span must be non-negative")

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model
