"""Sparse Three-Zone Memory Hierarchy & Attention for NetBurst + StateRoute Tandem.

Manages the 3-Zone dynamic KV memory layout:
  Zone 1: Static Attention Sinks (W_sink tokens) - permanently pinned initial network state.
  Zone 2: Rolling Local Nursery Window (W_nursery tokens) - FIFO ring buffer for local micro-dynamics.
  Zone 3: Tenured Eidetic Burst Pool (up to K_max tokens) - dynamically allocated exclusively for
          topologically prominent bursts identified by StateRoute 0-D persistent homology.

Ebb Suppression:
  During quiescent telemetry ebbs (valleys between bursts), Zone 3 tenuring is completely bypassed.
  Memory allocation during ebbs is strictly ZERO KV slots.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThreeZoneBurstCache:
    """
    Three-Zone KV Memory Hierarchy with Ebb Zero-Allocation.
    """

    def __init__(
        self,
        w_sink: int = 4,
        w_nursery: int = 32,
        k_max: int = 256,
        num_heads: int = 8,
        head_dim: int = 32,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        self.w_sink = w_sink
        self.w_nursery = w_nursery
        self.k_max = k_max
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        self.reset()

    def reset(self):
        """Clears all memory zones."""
        # Zone 1: Sinks [B, H, w_sink, D]
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.sink_indices: Optional[torch.Tensor] = None

        # Zone 2: Nursery FIFO Window [B, H, w_nursery, D]
        self.nursery_k: Optional[torch.Tensor] = None
        self.nursery_v: Optional[torch.Tensor] = None
        self.nursery_indices: Optional[torch.Tensor] = None

        # Zone 3: Tenured Eidetic Burst Landmarks [B, H, M_zone3, D]
        self.zone3_k: Optional[torch.Tensor] = None
        self.zone3_v: Optional[torch.Tensor] = None
        self.zone3_indices: Optional[torch.Tensor] = None
        self.zone3_mask: Optional[torch.Tensor] = None
        self.current_active_mask: Optional[torch.Tensor] = None

        self.total_tokens_seen: int = 0
        self.zone3_tokens_tenured: int = 0
        self.ebb_tokens_suppressed: int = 0

    def step(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        is_burst: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Step-by-step causal autoregressive insertion with ebb suppression and deduplication.

        Args:
            k_t: [B, H, 1, D] key tensor
            v_t: [B, H, 1, D] value tensor
            is_burst: [B, 1] binary/STE flag (1.0 = burst, 0.0 = ebb)
        Returns:
            active_k: concatenated [B, H, M_active, D]
            active_v: concatenated [B, H, M_active, D]
            active_indices: [B, M_active] chronological sequence indices
            active_mask: [B, M_active] per-sample attention validity mask
        """
        B_sz, H, _, D = k_t.shape
        t = self.total_tokens_seen

        # --- Zone 1: Pin the first w_sink tokens permanently ---
        if t < self.w_sink:
            idx = torch.full((B_sz, 1), t, device=k_t.device, dtype=torch.long)
            if self.sink_k is None:
                self.sink_k = k_t
                self.sink_v = v_t
                self.sink_indices = idx
            else:
                self.sink_k = torch.cat([self.sink_k, k_t], dim=2)
                self.sink_v = torch.cat([self.sink_v, v_t], dim=2)
                self.sink_indices = torch.cat([self.sink_indices, idx], dim=1)

        # --- Zone 2: Rolling Local Nursery Window (FIFO) ---
        idx_t = torch.full((B_sz, 1), t, device=k_t.device, dtype=torch.long)
        if self.nursery_k is None:
            self.nursery_k = k_t
            self.nursery_v = v_t
            self.nursery_indices = idx_t
        else:
            self.nursery_k = torch.cat([self.nursery_k, k_t], dim=2)
            self.nursery_v = torch.cat([self.nursery_v, v_t], dim=2)
            self.nursery_indices = torch.cat([self.nursery_indices, idx_t], dim=1)
            # Evict oldest when exceeding nursery window (FIFO)
            if self.nursery_k.shape[2] > self.w_nursery:
                self.nursery_k = self.nursery_k[:, :, -self.w_nursery:, :]
                self.nursery_v = self.nursery_v[:, :, -self.w_nursery:, :]
                self.nursery_indices = self.nursery_indices[:, -self.w_nursery:]

        # --- Zone 3: Eidetic Burst Tenuring (Ebb Suppression) ---
        burst_active = bool((is_burst > 0.5).any().item())
        if burst_active and t >= self.w_sink:
            # Burst detected: tenure token into Zone 3 with per-sample validity mask
            token_mask = (is_burst > 0.5).to(dtype=k_t.dtype)  # [B, 1]
            if self.zone3_k is None:
                self.zone3_k = k_t
                self.zone3_v = v_t
                self.zone3_indices = idx_t
                self.zone3_mask = token_mask
            else:
                if self.zone3_k.shape[2] < self.k_max:
                    self.zone3_k = torch.cat([self.zone3_k, k_t], dim=2)
                    self.zone3_v = torch.cat([self.zone3_v, v_t], dim=2)
                    self.zone3_indices = torch.cat([self.zone3_indices, idx_t], dim=1)
                    self.zone3_mask = torch.cat([self.zone3_mask, token_mask], dim=1)
                else:
                    # Circular eviction if Zone 3 is completely full
                    self.zone3_k = torch.cat([self.zone3_k[:, :, 1:, :], k_t], dim=2)
                    self.zone3_v = torch.cat([self.zone3_v[:, :, 1:, :], v_t], dim=2)
                    self.zone3_indices = torch.cat([self.zone3_indices[:, 1:], idx_t], dim=1)
                    self.zone3_mask = torch.cat([self.zone3_mask[:, 1:], token_mask], dim=1)
            self.zone3_tokens_tenured += 1
        else:
            # Quiescent Ebb: Zero allocation in Zone 3!
            self.ebb_tokens_suppressed += 1

        self.total_tokens_seen += 1

        # Deduplicate active pools for attention
        # Nursery covers the recent window [t - w_nursery, t]; Sinks cover initial [0, w_sink);
        # Zone 3 covers tenured bursts outside the nursery.
        seen_indices = set(self.nursery_indices[0].tolist()) if self.nursery_indices is not None else set()

        k_parts = [self.nursery_k] if self.nursery_k is not None else []
        v_parts = [self.nursery_v] if self.nursery_v is not None else []
        idx_parts = [self.nursery_indices] if self.nursery_indices is not None else []
        mask_parts = [torch.ones(B_sz, self.nursery_k.shape[2], device=k_t.device, dtype=k_t.dtype)] if self.nursery_k is not None else []

        if self.sink_k is not None:
            sink_list = self.sink_indices[0].tolist()
            sink_mask = [idx not in seen_indices for idx in sink_list]
            if any(sink_mask):
                k_parts.insert(0, self.sink_k[:, :, sink_mask, :])
                v_parts.insert(0, self.sink_v[:, :, sink_mask, :])
                idx_parts.insert(0, self.sink_indices[:, sink_mask])
                mask_parts.insert(0, torch.ones(B_sz, sum(sink_mask), device=k_t.device, dtype=k_t.dtype))
                seen_indices.update([idx for idx, m in zip(sink_list, sink_mask) if m])

        if self.zone3_k is not None:
            z3_list = self.zone3_indices[0].tolist()
            z3_mask = [idx not in seen_indices for idx in z3_list]
            if any(z3_mask):
                k_parts.insert(1, self.zone3_k[:, :, z3_mask, :])
                v_parts.insert(1, self.zone3_v[:, :, z3_mask, :])
                idx_parts.insert(1, self.zone3_indices[:, z3_mask])
                mask_parts.insert(1, self.zone3_mask[:, z3_mask])

        active_k = torch.cat(k_parts, dim=2)
        active_v = torch.cat(v_parts, dim=2)
        active_indices = torch.cat(idx_parts, dim=1)
        active_mask = torch.cat(mask_parts, dim=1)
        self.current_active_mask = active_mask

        return active_k, active_v, active_indices, active_mask

    @property
    def total_allocated_kv_slots(self) -> int:
        """Returns total active physical KV slots stored in cache."""
        sinks = self.sink_k.shape[2] if self.sink_k is not None else 0
        nursery = self.nursery_k.shape[2] if self.nursery_k is not None else 0
        zone3 = self.zone3_k.shape[2] if self.zone3_k is not None else 0
        return sinks + nursery + zone3

    @property
    def eidetic_density(self) -> float:
        """Ratio of tokens stored in Zone 3 relative to total processed."""
        if self.total_tokens_seen == 0:
            return 0.0
        return self.zone3_tokens_tenured / self.total_tokens_seen


class SparseThreeZoneAttention(nn.Module):
    """
    Sparse Multi-Head Attention layer integrating with Three-Zone Cache.
    During training, uses causal mask with selective burst attention.
    During step inference, queries attend across [Sinks || Zone 3 || Nursery].
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        head_dim: Optional[int] = None,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim or (d_model // num_heads)
        self.scale = 1.0 / (self.head_dim ** 0.5)

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        burst_mask: Optional[torch.Tensor] = None,
        w_sink: int = 4,
        w_nursery: int = 16,
    ) -> torch.Tensor:
        """
        Parallel sequence forward pass for training with differentiable Three-Zone reachability.

        Args:
            x: [B, L, d_model]
            burst_mask: [B, L] active burst mask with STE gradients
            w_sink: permanent attention sink window
            w_nursery: local attention diagonal window
        Returns:
            out: [B, L, d_model]
        """
        B_sz, L, _ = x.shape
        q = self.q_proj(x).view(B_sz, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B_sz, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B_sz, L, self.num_heads, self.head_dim).transpose(1, 2)

        # Standard causal attention scores: [B, H, L, L]
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        causal_mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device, dtype=scores.dtype), diagonal=1)
        scores = scores + causal_mask.view(1, 1, L, L)

        if burst_mask is not None:
            # Three-Zone reachability: sinks + rolling nursery window + tenured bursts
            w_sink_actual = min(w_sink, L)
            idx_row = torch.arange(L, device=x.device).unsqueeze(1)
            idx_col = torch.arange(L, device=x.device).unsqueeze(0)
            is_nursery = (idx_row >= idx_col) & (idx_row - idx_col < w_nursery)
            is_sink = (idx_col < w_sink_actual)

            perm = (is_nursery | is_sink).to(dtype=scores.dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]
            burst_reach = burst_mask.to(dtype=scores.dtype).unsqueeze(1).unsqueeze(2)       # [B, 1, 1, L]
            reach_mask = torch.clamp(burst_reach + perm, 0.0, 1.0)                          # [B, 1, L, L]
            scores = scores + (reach_mask - 1.0) * 1e4

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)  # [B, H, L, head_dim]
        context = context.transpose(1, 2).contiguous().view(B_sz, L, -1)
        return self.out_proj(context)

    def step(
        self,
        x_t: torch.Tensor,
        cache: ThreeZoneBurstCache,
        is_burst: torch.Tensor,
    ) -> torch.Tensor:
        """
        Step inference with Three-Zone Cache.

        Args:
            x_t: [B, 1, d_model]
            cache: ThreeZoneBurstCache instance
            is_burst: [B, 1] burst indicator
        Returns:
            out_t: [B, 1, d_model]
        """
        B_sz = x_t.shape[0]
        q = self.q_proj(x_t).view(B_sz, 1, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, 1, D]
        k = self.k_proj(x_t).view(B_sz, 1, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, 1, D]
        v = self.v_proj(x_t).view(B_sz, 1, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, 1, D]

        # Insert into Three-Zone cache
        step_res = cache.step(k, v, is_burst)
        if len(step_res) == 4:
            active_k, active_v, _, active_mask = step_res
        else:
            active_k, active_v, _ = step_res
            active_mask = getattr(cache, "current_active_mask", None)

        # Attend query across active KV pool: [B, H, 1, D] @ [B, H, D, M] -> [B, H, 1, M]
        scores = torch.matmul(q, active_k.transpose(-1, -2)) * self.scale
        if active_mask is not None:
            # Apply per-sample reachability mask
            scores = scores + (active_mask.to(dtype=scores.dtype).unsqueeze(1).unsqueeze(2) - 1.0) * 1e4

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, active_v)  # [B, H, 1, D]
        context = context.transpose(1, 2).contiguous().view(B_sz, 1, -1)
        return self.out_proj(context)
