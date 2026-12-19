"""Stage 1-7: Complete StateRoute Fused Block with Gated Synthesis."""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from stateroute.core.prominence import soft_prominence_mask
from stateroute.core.stationarity import CausalEMANormalizer
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy, build_prefix_active_mask
from stateroute.models.mamba2_ssd import Mamba2BlockSSD


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x * x, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class StateRouteSSMBlock(nn.Module):
    """
    Fused StateRoute Layer Block.
    Combines:
      1. Pre-RMSNorm
      2. Mamba-2 Block-SSD Continuous Backbone
      3. GQA Consensus Norm Extraction & Causal Stationarity Normalization
      4. Causal innovation routing with a learned threshold
      5. Three-Zone Eidetic Attention
      7. Learned Gated Synthesis: y_final = y_ssm + g * y_attn
    """

    def __init__(
        self,
        d_model: int = 5120,
        d_state: int = 128,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        head_dim: int = 128,
        half_w: int = 32,
        block_size: int = 16,
        tau_init: float = 0.5,
        temp: float = 0.5,
        w_sink: int = 4,
        w_nursery: int = 128,
        k_max: int = 2048,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.num_heads = num_heads
        self.num_kv_heads = min(num_kv_heads, num_heads)
        self.head_dim = head_dim
        self.half_w = half_w
        self.block_size = block_size
        self.temp = temp
        self.w_sink = w_sink
        self.w_nursery = w_nursery
        self.k_max = k_max

        # Pre-Norm
        self.norm = RMSNorm(d_model)

        # Continuous Mamba-2 Backbone
        self.ssm = Mamba2BlockSSD(
            d_model=d_model,
            d_state=d_state,
            d_conv=4,
            num_heads=num_heads,
            head_dim=head_dim,
        )

        # Stationarity Normalizer (with absolute deviation)
        self.stationarity = CausalEMANormalizer(use_abs=True)

        # Trainable Router Threshold tau
        self.tau = nn.Parameter(torch.tensor([tau_init], dtype=torch.float32))

        # Dual Multiplier lambda_dual (Lagrangian coordinate, updated via projected ascent)
        self.register_buffer("lambda_dual", torch.tensor([0.01], dtype=torch.float32))

        # Eidetic Attention Projections (frozen when inheriting from Teacher)
        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * head_dim, d_model, bias=False)

        # Learned Gated Synthesis Projection: g = sigmoid(W_g * x_tilde)
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        # Initialize gate bias to slightly negative so model starts mostly SSM-driven
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -1.0)

    def _cache_telemetry(self, kv_cache: ThreeZoneMemoryHierarchy) -> Dict[str, Union[int, float]]:
        """Return cache occupancy and history-retention metrics with distinct denominators."""
        counts = kv_cache.get_active_token_counts().to(dtype=torch.float32)
        tokens_seen = max(1, int(kv_cache.total_tokens_seen))
        capacity = max(1, min(
            tokens_seen,
            self.w_sink + self.w_nursery + self.k_max,
        ))
        return {
            "active_token_count_mean": float(counts.mean().item()),
            "cache_capacity_tokens": capacity,
            "cache_capacity_utilization": float((counts / capacity).mean().item()),
            "active_history_fraction": float((counts / tokens_seen).mean().item()),
            "tokens_seen": int(kv_cache.total_tokens_seen),
        }

    def forward(
        self,
        x: torch.Tensor,
        target_density: float = 0.10,
        return_loss_terms: bool = False,
        prev_state: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        kv_cache: Optional[ThreeZoneMemoryHierarchy] = None,
        use_cache: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[dict]],
        Tuple[torch.Tensor, Optional[dict], Tuple[torch.Tensor, Optional[torch.Tensor], ThreeZoneMemoryHierarchy]],
    ]:
        """
        Forward pass through the StateRoute block.
        
        Args:
            x: [B, L, D]
            target_density: rho (e.g. 0.10 for 10% sparse attention budget)
            return_loss_terms: if True, returns Lagrangian sparsity penalty
            prev_state: Optional SSM recurrent state
            conv_state: Optional rolling conv buffer
            kv_cache: Optional ThreeZoneMemoryHierarchy
            use_cache: whether to use/update KV cache during generation
        Returns:
            out: [B, L, D]
            aux_info: dictionary of router telemetry & sparsity loss
            presents: (next_ssm_state, next_conv_state, kv_cache) if use_cache is True
        """
        B, L, D = x.shape
        x_norm = self.norm(x)

        # --- Stage 3: Continuous Mamba-2 Backbone ---
        y_ssm, B_norm, next_ssm_state, next_conv_state = self.ssm(
            x_norm, prev_state=prev_state, conv_state=conv_state
        )

        if use_cache and kv_cache is None:
            kv_cache = ThreeZoneMemoryHierarchy(
                w_sink=self.w_sink,
                w_nursery=self.w_nursery,
                k_max=self.k_max,
                block_size=self.block_size,
                head_dim=self.head_dim,
                num_heads=self.num_kv_heads,
                device=x.device,
                dtype=x.dtype,
            )

        initial_mu = kv_cache.stationarity_mu if use_cache and kv_cache is not None else None
        initial_var = kv_cache.stationarity_var if use_cache and kv_cache is not None else None

        # Fast path for single-step autoregressive generation with cache
        if use_cache and L == 1:
            m_hat, next_mu, next_var = self.stationarity.normalize_sequence(
                B_norm, initial_mu=initial_mu, initial_var=initial_var
            )
            kv_cache.stationarity_mu = next_mu.detach()
            kv_cache.stationarity_var = next_var.detach()
            mu_token, _ = soft_prominence_mask(
                m_hat, tau=self.tau, temp=self.temp, hard_forward=True
            )
            Q = self.q_proj(x_norm).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
            K = self.k_proj(x_norm).view(B, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            V = self.v_proj(x_norm).view(B, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

            active_k, active_v, active_indices = kv_cache.step(
                K, V, prominence_t=m_hat, threshold=self.tau
            )

            repeats = self.num_heads // self.num_kv_heads
            if repeats > 1:
                active_k = active_k.repeat_interleave(repeats, dim=1)
                active_v = active_v.repeat_interleave(repeats, dim=1)

            scores = torch.matmul(Q, active_k.transpose(-1, -2)) / (self.head_dim ** 0.5)
            scores = scores.masked_fill(active_indices[:, None, None, :] < 0, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

            y_attn_heads = torch.matmul(attn_weights.to(active_v.dtype), active_v)
            y_attn_flat = y_attn_heads.transpose(1, 2).reshape(B, 1, self.num_heads * self.head_dim)
            y_attn = self.out_proj(y_attn_flat)

            g = torch.sigmoid(self.gate_proj(x_norm))
            y_final = y_ssm + g * y_attn
            out = x + y_final

            aux_info = None
            if return_loss_terms:
                aux_info = {
                    "tau": self.tau.item(),
                    "lambda_dual": self.lambda_dual.item(),
                }
                aux_info.update(self._cache_telemetry(kv_cache))

            return out, aux_info, (next_ssm_state, next_conv_state, kv_cache)

        # --- Stage 2: Causal Stationarity Normalization (Strictly Causal EMA) ---
        m_hat, next_mu, next_var = self.stationarity.normalize_sequence(
            B_norm, initial_mu=initial_mu, initial_var=initial_var
        )

        # The current-token innovation is available at arrival, unlike a
        # two-sided peak prominence that requires future observations.
        mu_token, mu_soft = soft_prominence_mask(
            m_hat, tau=self.tau, temp=self.temp, hard_forward=True
        )

        # --- Stage 1 & 6: Eidetic Attention ---
        Q = self.q_proj(x_norm).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x_norm).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x_norm).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            kv_cache.prefill_sequence(K, V, prominence=m_hat, threshold=self.tau)
            kv_cache.stationarity_mu = next_mu.detach()
            kv_cache.stationarity_var = next_var.detach()

        # Expand KV heads to match Q heads (GQA)
        repeats = self.num_heads // self.num_kv_heads
        if repeats > 1:
            K = K.repeat_interleave(repeats, dim=1)
            V = V.repeat_interleave(repeats, dim=1)

        # Attention scores: Q @ K^T / sqrt(d)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)

        # Reproduce the streaming cache's active set independently for every
        # query: pinned sinks, recent nursery, and bounded highest-score history.
        active_by_query = build_prefix_active_mask(
            m_hat, self.w_sink, self.w_nursery, self.k_max, self.tau
        )
        mask_neg_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
        attn_mask = torch.where(
            active_by_query[:, None, :, :],
            torch.zeros((), device=x.device, dtype=scores.dtype),
            torch.full((), mask_neg_val, device=x.device, dtype=scores.dtype),
        )
        attn_weights = F.softmax(scores + attn_mask, dim=-1)
        # Handle nan for completely masked positions
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        y_attn_heads = torch.matmul(attn_weights.to(V.dtype), V) # [B, H, L, d_head]
        y_attn_flat = y_attn_heads.transpose(1, 2).reshape(B, L, self.num_heads * self.head_dim)
        y_attn = self.out_proj(y_attn_flat)

        # --- Stage 6.2: Learned Gated Synthesis ---
        g = torch.sigmoid(self.gate_proj(x_norm))
        y_final = y_ssm + g * y_attn

        # Residual add
        out = x + y_final

        aux_info = None
        if return_loss_terms:
            # Upper-budget penalty on the token-level causal router mask.
            router_activation_rate = mu_token.mean()
            raw_violation = router_activation_rate - target_density
            sparsity_violation = F.relu(raw_violation)
            lagrangian_loss = self.lambda_dual * sparsity_violation

            aux_info = {
                "router_activation_rate": router_activation_rate.item(),
                "router_activation_rate_tensor": router_activation_rate,
                "mask": mu_token,
                "router_score_mean": m_hat.mean().item(),
                "lagrangian_loss": lagrangian_loss,
                "sparsity_violation": sparsity_violation,
                "tau": self.tau.item(),
                "lambda_dual": self.lambda_dual.item(),
            }
            if use_cache:
                aux_info.update(self._cache_telemetry(kv_cache))

        if use_cache:
            return out, aux_info, (next_ssm_state, next_conv_state, kv_cache)
        return out, aux_info
