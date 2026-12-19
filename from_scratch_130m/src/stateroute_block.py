"""Stage 1-7: Complete StateRoute 130M Fused Block with Multi-Scale Pyramid Routing."""

import math
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mamba2_ssd import Mamba2BlockSSD
from from_scratch_130m.src.stationarity import CausalEMANormalizer
from from_scratch_130m.src.prominence import soft_prominence_mask
from from_scratch_130m.src.three_zone_cache import ThreeZoneMemoryHierarchy130M
from stateroute.core.three_zone_cache import build_prefix_active_mask_for_queries


def _apply_rope(x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
    """Apply the interleaved RoPE convention used by the MLX block."""
    width = x.shape[-1]
    if width % 2:
        raise ValueError(f"RoPE requires an even head dimension, got {width}")
    positions = torch.arange(
        position_offset, position_offset + x.shape[-2],
        device=x.device, dtype=torch.float32,
    )
    inv_freq = torch.exp(
        -math.log(10_000.0)
        * torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
        / width
    )
    angles = positions[:, None] * inv_freq[None, :]
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


def _soft_route_gate_ste(
    router_scores: torch.Tensor,
    threshold: torch.Tensor,
    hard_active: torch.Tensor,
    query_start: int,
    config: StateRoute130MConfig,
    temperature: float,
    meta_count: int = 0,
) -> torch.Tensor:
    """Hard-forward admission gate with a smooth score-boundary gradient.

    The surrogate boundary is the per-query top-k score, raised to ``threshold``
    when the threshold is the active constraint. Sink and nursery slots remain
    pinned. This is used only by the optional training diagnostic; deployment
    continues to use the exact boolean cache mask.
    """
    if temperature <= 0:
        raise ValueError("router STE temperature must be positive")
    batch, query_count, total_keys = hard_active.shape
    length = router_scores.shape[1]
    if total_keys != length + meta_count:
        raise ValueError("hard active mask length does not match router scores and meta slots")
    query_positions = torch.arange(
        query_start, query_start + query_count, device=router_scores.device
    ).view(1, query_count, 1)
    key_positions = torch.arange(length, device=router_scores.device).view(1, 1, length)
    candidates = (key_positions >= config.w_sink) & (
        key_positions <= query_positions - config.w_nursery
    )
    anchor_budget = config.k_max // (config.zone3_admission_span + 1)

    if 0 < anchor_budget < length:
        candidate_scores = router_scores[:, None, :].expand(
            batch, query_count, length
        ).masked_fill(~candidates, float("-inf"))
        kth_score = candidate_scores.topk(anchor_budget, dim=-1).values[..., -1].detach()
        thresholds = torch.as_tensor(
            threshold, dtype=router_scores.dtype, device=router_scores.device
        ).reshape(-1)
        if thresholds.numel() == 1:
            thresholds = thresholds.expand(batch)
        elif thresholds.numel() != batch:
            raise ValueError("threshold must be scalar or have one value per batch row")
        cutoff = torch.maximum(kth_score, thresholds[:, None])
        soft_anchors = torch.sigmoid(
            (router_scores[:, None, :] - cutoff[..., None]) / temperature
        ) * candidates.to(router_scores.dtype)
        soft_zone3 = soft_anchors
        for offset in range(1, config.zone3_admission_span + 1):
            shifted = F.pad(soft_anchors[..., :-offset], (offset, 0))
            soft_zone3 = 1.0 - (1.0 - soft_zone3) * (1.0 - shifted)
    else:
        soft_zone3 = torch.zeros(
            (batch, query_count, length),
            dtype=router_scores.dtype,
            device=router_scores.device,
        )

    nursery_start = torch.maximum(
        torch.full_like(query_positions, config.w_sink),
        query_positions - config.w_nursery + 1,
    )
    pinned = ((key_positions < config.w_sink) & (key_positions <= query_positions)) | (
        (key_positions >= nursery_start) & (key_positions <= query_positions)
    )
    soft_tokens = torch.where(pinned, torch.ones_like(soft_zone3), soft_zone3)
    if meta_count:
        soft_tokens = torch.cat(
            (
                torch.ones(
                    (batch, query_count, meta_count),
                    dtype=soft_tokens.dtype,
                    device=soft_tokens.device,
                ),
                soft_tokens,
            ),
            dim=-1,
        )
    hard_gate = hard_active.to(dtype=router_scores.dtype)
    return hard_gate + (soft_tokens - soft_tokens.detach())


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x * x, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def _chunked_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    router_scores: torch.Tensor,
    threshold: torch.Tensor,
    config: StateRoute130MConfig,
    query_chunk_size: int,
    capture_weights: bool,
    meta_key: Optional[torch.Tensor] = None,
    meta_value: Optional[torch.Tensor] = None,
    router_ste_temperature: Optional[float] = None,
):
    """Compute masked attention in query tiles with bounded temporary memory."""
    batch, _heads, length, _head_dim = query.shape
    meta_count = 0
    if meta_key is not None or meta_value is not None:
        if meta_key is None or meta_value is None:
            raise ValueError("meta_key and meta_value must be provided together")
        meta_count = meta_key.shape[-2]
        key = torch.cat((meta_key, key), dim=2)
        value = torch.cat((meta_value, value), dim=2)
    ranked_indices = (
        torch.argsort(router_scores, dim=1, descending=True, stable=True)
        if config.k_max > 0
        else None
    )
    outputs = []
    weight_chunks = []
    final_active_mask = None
    for start in range(0, length, query_chunk_size):
        end = min(length, start + query_chunk_size)
        active = build_prefix_active_mask_for_queries(
            router_scores,
            start,
            end,
            config.w_sink,
            config.w_nursery,
            config.k_max,
            threshold,
            admission_span=config.zone3_admission_span,
            ranked_indices=ranked_indices,
        )
        if meta_count:
            meta_active = torch.ones(
                (batch, end - start, meta_count),
                dtype=torch.bool,
                device=query.device,
            )
            active = torch.cat((meta_active, active), dim=-1)
        scores = torch.matmul(
            query[:, :, start:end, :], key.transpose(-1, -2)
        ) / (config.d_head ** 0.5)
        mask_neg_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
        attention_mask = torch.where(
            active[:, None, :, :],
            torch.zeros((), device=query.device, dtype=scores.dtype),
            torch.full((), mask_neg_val, device=query.device, dtype=scores.dtype),
        )
        weights = torch.nan_to_num(
            F.softmax(scores + attention_mask, dim=-1), nan=0.0
        )
        hard_output = torch.matmul(weights.to(value.dtype), value)
        if router_ste_temperature is not None and config.k_max > 0:
            route_gate = _soft_route_gate_ste(
                router_scores,
                threshold,
                active,
                start,
                config,
                router_ste_temperature,
                meta_count=meta_count,
            )
            query_positions = torch.arange(start, end, device=query.device).view(
                1, end - start, 1
            )
            key_positions = torch.arange(length, device=query.device).view(1, 1, length)
            causal_tokens = key_positions <= query_positions
            if meta_count:
                causal = torch.cat(
                    (
                        torch.ones(
                            (batch, end - start, meta_count),
                            dtype=torch.bool,
                            device=query.device,
                        ),
                        causal_tokens.expand(batch, -1, -1),
                    ),
                    dim=-1,
                )
            else:
                causal = causal_tokens.expand(batch, -1, -1)
            causal_mask = torch.where(
                causal[:, None, :, :],
                torch.zeros((), device=query.device, dtype=scores.dtype),
                torch.full((), mask_neg_val, device=query.device, dtype=scores.dtype),
            )
            dense_causal_weights = F.softmax(
                scores.detach() + causal_mask, dim=-1
            )
            dense_causal_weights = torch.nan_to_num(dense_causal_weights, nan=0.0)
            surrogate_weights = dense_causal_weights * route_gate[:, None, :, :]
            surrogate_weights = surrogate_weights / surrogate_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(torch.finfo(surrogate_weights.dtype).tiny)
            route_output = torch.matmul(
                surrogate_weights.to(value.dtype), value.detach()
            )
            # Preserve the deployed hard forward and ordinary attention
            # gradients. The zero-valued correction contributes gradients only
            # through the smooth score-to-admission surrogate.
            hard_output = hard_output + (route_output - route_output.detach())
        outputs.append(hard_output)
        if capture_weights:
            weight_chunks.append(weights)
        final_active_mask = active[:, -1, :]
    output = torch.cat(outputs, dim=2)
    captured = torch.cat(weight_chunks, dim=2) if capture_weights else None
    return output, captured, final_active_mask


class StateRoute130MBlock(nn.Module):
    """
    Fused StateRoute Layer Block for the 130M From-Scratch Model.
    
    Combines:
      1. Pre-RMSNorm
      2. Continuous Mamba-2 Block-SSD Backbone (d_state=64, d_conv=4, H=12)
      3. Causal Stationarity Normalization
      4. Causal innovation routing with a learned threshold
      5. Three-Zone Eidetic Attention
      8. Learned Gated Synthesis: y_final = y_ssm + g * y_attn
      9. Optional Feed-Forward Layer (FFN) with Post-RMSNorm
    """

    def __init__(
        self,
        config: StateRoute130MConfig,
        *,
        use_rope: bool = False,
        ssm_output_scale: float = 1.0,
        ssm_scale_init: Optional[float] = None,
        attention_gate_mode: str = "learned_sigmoid",
        attention_gate_constant: float = 1.0,
        predictive_router_scores: bool = False,
        capture_attention_weights: bool = False,
        attention_query_chunk_size: int = 64,
        disable_attention: bool = False,
        num_meta_tokens: int = 0,
        use_meta_tokens: bool = False,
    ):
        super().__init__()
        self.config = config
        if attention_gate_mode not in {
            "learned_sigmoid", "frozen_sigmoid", "fixed_scalar", "identity",
            "identity_tanh",
        }:
            raise ValueError(f"unsupported attention gate mode: {attention_gate_mode}")
        self.use_rope = bool(use_rope)
        self.ssm_output_scale = float(ssm_output_scale)
        self.attention_gate_mode = attention_gate_mode
        self.attention_gate_constant = float(attention_gate_constant)
        self.predictive_router_scores = bool(predictive_router_scores)
        self.capture_attention_weights = bool(capture_attention_weights)
        if attention_query_chunk_size < 1:
            raise ValueError("attention_query_chunk_size must be positive")
        self.attention_query_chunk_size = int(attention_query_chunk_size)
        self.disable_attention = bool(disable_attention)
        if num_meta_tokens < 0:
            raise ValueError("num_meta_tokens cannot be negative")
        if use_meta_tokens and num_meta_tokens == 0:
            raise ValueError("use_meta_tokens requires num_meta_tokens > 0")
        self.use_meta_tokens = bool(use_meta_tokens)
        d_model = config.d_model
        d_state = config.d_state
        num_heads = config.num_heads
        num_kv_heads = config.num_kv_heads
        head_dim = config.d_head

        # 1. Pre-Norm
        self.norm = RMSNorm(d_model, eps=config.rms_norm_eps)

        # 2. Continuous Mamba-2 Backbone
        self.ssm = Mamba2BlockSSD(
            d_model=d_model,
            d_state=d_state,
            d_conv=config.d_conv,
            num_heads=num_heads,
            head_dim=head_dim,
            expand=config.expand,
            chunk_size=config.chunk_size,
        )
        # Optional diagnostic LayerScale. Keeping it absent by default
        # preserves the original parameter count and old checkpoint keys.
        self.ssm_scale = None
        scale_init = config.ssm_scale_init if ssm_scale_init is None else ssm_scale_init
        if scale_init is not None:
            self.ssm_scale = nn.Parameter(
                torch.full((d_model,), float(scale_init))
            )

        # 3. Stationarity Normalizer
        self.stationarity = CausalEMANormalizer(use_abs=True)

        # 4. Trainable Router Threshold tau
        self.tau = nn.Parameter(torch.tensor([config.tau_init], dtype=torch.float32))

        # 5. Dual Multiplier lambda_dual (Lagrangian coordinate)
        self.register_buffer("lambda_dual", torch.tensor([config.lambda_dual_init], dtype=torch.float32))

        # 6. Eidetic Attention Projections
        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * head_dim, d_model, bias=False)
        if num_meta_tokens:
            self.meta_key = nn.Parameter(
                torch.empty(num_kv_heads, num_meta_tokens, head_dim)
            )
            self.meta_value = nn.Parameter(
                torch.empty(num_kv_heads, num_meta_tokens, head_dim)
            )
            nn.init.normal_(self.meta_key, mean=0.0, std=0.02)
            nn.init.normal_(self.meta_value, mean=0.0, std=0.02)
        else:
            self.register_parameter("meta_key", None)
            self.register_parameter("meta_value", None)

        # 7. Learned Gated Synthesis Projection: g = sigmoid(W_g * x_norm)
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(
            self.gate_proj.bias,
            0.0 if attention_gate_mode in {"identity", "identity_tanh", "fixed_scalar"} else -1.0,
        )

        # 8. Feed-Forward Network (FFN)
        if config.intermediate_size > 0:
            self.ffn_norm = RMSNorm(d_model, eps=config.rms_norm_eps)
            self.ffn_up = nn.Linear(d_model, config.intermediate_size, bias=False)
            self.ffn_down = nn.Linear(config.intermediate_size, d_model, bias=False)
        else:
            self.ffn_norm = None
            self.ffn_up = None
            self.ffn_down = None

    def _attention_gate(self, x_norm: torch.Tensor, y_attn: torch.Tensor) -> torch.Tensor:
        if self.attention_gate_mode == "identity":
            return torch.ones_like(y_attn)
        if self.attention_gate_mode == "fixed_scalar":
            return torch.full_like(y_attn, self.attention_gate_constant)
        if self.attention_gate_mode == "frozen_sigmoid":
            gate = torch.sigmoid(self.gate_proj.bias).detach()
            return gate.view(1, 1, -1).expand_as(y_attn)
        if self.attention_gate_mode == "identity_tanh":
            return 1.0 + torch.tanh(self.gate_proj(x_norm))
        return torch.sigmoid(self.gate_proj(x_norm))

    def _meta_kv(self, batch: int, dtype: torch.dtype, repeats: int):
        if not self.use_meta_tokens:
            return None, None
        key = self.meta_key.to(dtype=dtype).unsqueeze(0).expand(batch, -1, -1, -1)
        value = self.meta_value.to(dtype=dtype).unsqueeze(0).expand(batch, -1, -1, -1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        return key, value

    def _cache_telemetry(self, kv_cache: ThreeZoneMemoryHierarchy130M) -> dict:
        """Return cache occupancy and history-retention metrics distinctly."""
        counts = kv_cache.get_active_token_counts().to(dtype=torch.float32)
        tokens_seen = max(1, int(kv_cache.total_tokens_seen))
        capacity = max(
            1,
            min(
                tokens_seen,
                self.config.w_sink + self.config.w_nursery + self.config.k_max,
            ),
        )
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
        target_density: Optional[float] = None,
        return_loss_terms: bool = False,
        use_exact_inference: bool = False,
        prev_state: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        kv_cache: Optional[ThreeZoneMemoryHierarchy130M] = None,
        use_cache: bool = False,
        router_ste_temperature: Optional[float] = None,
        router_scorer: Optional[nn.Module] = None,
        router_score_override: Optional[torch.Tensor] = None,
    ) -> Union[
        Tuple[torch.Tensor, Optional[dict]],
        Tuple[torch.Tensor, Optional[dict], Tuple[torch.Tensor, Optional[torch.Tensor], ThreeZoneMemoryHierarchy130M]],
    ]:
        """
        Forward pass through the StateRoute 130M block.

        Args:
            x: [B, L, D]
            target_density: sparsity budget rho (default: from config)
            return_loss_terms: if True, returns routing telemetry and Lagrangian sparsity loss
            use_exact_inference: deprecated compatibility flag; exact persistence is
                available as a standalone analysis function, not used for causal routing
            prev_state: Optional recurrent SSM state [B, num_heads, head_dim, d_state]
            conv_state: Optional rolling Conv1D state [B, d_inner, d_conv - 1]
            kv_cache: Optional ThreeZoneMemoryHierarchy130M cache
            use_cache: if True, enables KV and SSM caching for generation
        Returns:
            out: [B, L, D]
            aux_info: router metadata dict
            (optional if use_cache): (next_ssm_state, next_conv_state, kv_cache)
        """
        B, L, D = x.shape
        if use_cache and (
            router_ste_temperature is not None
            or router_scorer is not None
            or router_score_override is not None
        ):
            raise ValueError("training router overrides/STE are only implemented for non-cached forwards")
        if router_scorer is not None and router_score_override is not None:
            raise ValueError("provide router_scorer or router_score_override, not both")
        rho = target_density if target_density is not None else self.config.target_density
        x_norm = self.norm(x)

        # --- Stage 3: Continuous Mamba-2 Backbone ---
        y_ssm, B_norm, next_ssm_state, next_conv_state = self.ssm(
            x_norm, prev_state=prev_state, conv_state=conv_state
        )
        y_ssm = y_ssm * self.ssm_output_scale
        if self.ssm_scale is not None:
            y_ssm = y_ssm * self.ssm_scale

        if self.disable_attention:
            h = x + y_ssm
            if self.ffn_up is not None:
                h_norm = self.ffn_norm(h)
                ffn_out = self.ffn_down(F.silu(self.ffn_up(h_norm)))
                out = h + ffn_out
            else:
                out = h
            if use_cache:
                return out, None, (next_ssm_state, next_conv_state, None)
            return out, None

        if use_cache and kv_cache is None:
            kv_cache = ThreeZoneMemoryHierarchy130M(
                w_sink=self.config.w_sink,
                w_nursery=self.config.w_nursery,
                k_max=self.config.k_max,
                head_dim=self.config.d_head,
                num_heads=self.config.num_kv_heads,
                device=x.device,
                dtype=x.dtype,
                admission_span=self.config.zone3_admission_span,
            )

        initial_mu = kv_cache.stationarity_mu if use_cache and kv_cache is not None else None
        initial_var = kv_cache.stationarity_var if use_cache and kv_cache is not None else None

        # Step decoding fast path with the same carried stationarity and threshold state.
        if use_cache and L == 1:
            m_hat, next_mu, next_var = self.stationarity.normalize_sequence(
                B_norm, initial_mu=initial_mu, initial_var=initial_var,
                predictive=self.predictive_router_scores,
            )
            kv_cache.stationarity_mu = next_mu.detach()
            kv_cache.stationarity_var = next_var.detach()
            mu_token, _ = soft_prominence_mask(
                m_hat, tau=self.tau, temp=self.config.temp, hard_forward=True
            )

            # Project single token Q, K, V
            Q = self.q_proj(x_norm).view(B, 1, self.config.num_heads, self.config.d_head).transpose(1, 2)
            K = self.k_proj(x_norm).view(B, 1, self.config.num_kv_heads, self.config.d_head).transpose(1, 2)
            V = self.v_proj(x_norm).view(B, 1, self.config.num_kv_heads, self.config.d_head).transpose(1, 2)
            if self.use_rope:
                position = int(kv_cache.total_tokens_seen)
                Q = _apply_rope(Q, position)
                K = _apply_rope(K, position)

            # Insert into Three-Zone cache
            cache_step = getattr(kv_cache, "step_static", kv_cache.step)
            active_k, active_v, active_indices = cache_step(
                K, V, prominence_t=m_hat, threshold=self.tau
            )

            # GQA Head Expansion if num_heads != num_kv_heads
            repeats = self.config.num_heads // self.config.num_kv_heads
            if repeats > 1:
                active_k = active_k.repeat_interleave(repeats, dim=1)
                active_v = active_v.repeat_interleave(repeats, dim=1)
            meta_k, meta_v = self._meta_kv(B, x.dtype, repeats)
            active_valid = active_indices >= 0
            if meta_k is not None:
                active_k = torch.cat((meta_k, active_k), dim=2)
                active_v = torch.cat((meta_v, active_v), dim=2)
                meta_valid = torch.ones(
                    (B, meta_k.shape[2]), dtype=torch.bool, device=x.device
                )
                active_valid = torch.cat((meta_valid, active_valid), dim=1)

            scores = torch.matmul(Q, active_k.transpose(-1, -2)) / (self.config.d_head ** 0.5)
            scores = scores.masked_fill(~active_valid[:, None, None, :], float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

            y_attn_heads = torch.matmul(attn_weights.to(active_v.dtype), active_v)  # [B, H, 1, d_head]
            y_attn_flat = y_attn_heads.transpose(1, 2).reshape(
                B, 1, self.config.num_heads * self.config.d_head
            )
            y_attn = self.out_proj(y_attn_flat)

            # Stage 6.2: Learned Gated Synthesis
            g = self._attention_gate(x_norm, y_attn)
            y_hybrid = y_ssm + g * y_attn

            h = x + y_hybrid
            if self.ffn_up is not None:
                h_norm = self.ffn_norm(h)
                ffn_out = self.ffn_down(F.silu(self.ffn_up(h_norm)))
                out = h + ffn_out
            else:
                out = h

            aux_info = None
            if return_loss_terms:
                aux_info = {
                    "tau": self.tau.item(),
                    "lambda_dual": self.lambda_dual.item(),
                }
                if self.capture_attention_weights:
                    aux_info["attention_weights"] = attn_weights
                    aux_info["final_key_order"] = active_indices
                aux_info.update(self._cache_telemetry(kv_cache))
            return out, aux_info, (next_ssm_state, next_conv_state, kv_cache)

        # Full-budget training with no Zone-3 slots has no router decisions or
        # active density hinge. Router scores cannot affect attention or loss,
        # so skip the per-token EMA/autograd chain. Diagnostics, sparse budgets,
        # and cached inference still compute the exact router scores.
        router_bypass = (
            not use_cache
            and self.config.k_max == 0
            and rho >= 1.0
            and not return_loss_terms
        )
        if router_bypass:
            m_hat = x.new_zeros((B, L))
        else:
            # --- Stage 2: Causal Stationarity Normalization ---
            m_hat, next_mu, next_var = self.stationarity.normalize_sequence(
                B_norm, initial_mu=initial_mu, initial_var=initial_var,
                predictive=self.predictive_router_scores,
            )

            # Causal innovation is available when a token arrives; two-sided
            # peak persistence would change past decisions when tokens append.
            mu_token, mu_soft = soft_prominence_mask(
                m_hat, tau=self.tau, temp=self.config.temp, hard_forward=True
            )

        attention_router_scores = m_hat
        if router_score_override is not None:
            if tuple(router_score_override.shape) != (B, L):
                raise ValueError("router_score_override must have shape [B, L]")
            attention_router_scores = router_score_override
        elif router_scorer is not None:
            attention_router_scores = router_scorer(x_norm).squeeze(-1)
            if tuple(attention_router_scores.shape) != (B, L):
                raise ValueError("router_scorer must return one score per token")

        # --- Stage 1 & 6: Eidetic Sparse Attention ---
        Q = self.q_proj(x_norm).view(B, L, self.config.num_heads, self.config.d_head).transpose(1, 2)
        K = self.k_proj(x_norm).view(B, L, self.config.num_kv_heads, self.config.d_head).transpose(1, 2)
        V = self.v_proj(x_norm).view(B, L, self.config.num_kv_heads, self.config.d_head).transpose(1, 2)
        repeats = self.config.num_heads // self.config.num_kv_heads
        meta_k, meta_v = self._meta_kv(B, x.dtype, repeats)
        if use_cache:
            # Cached prompt chunks must use the same absolute positions and
            # state transitions as one-token decode. In particular, do not
            # reinitialize the cache from each chunk: doing so drops older
            # Zone-1/Zone-3 entries and restarts RoPE positions at zero.
            cache_position = int(kv_cache.total_tokens_seen)
            if self.use_rope:
                Q = _apply_rope(Q, cache_position)
                K = _apply_rope(K, cache_position)
            if cache_position == 0:
                # The first prefill chunk has no earlier cache state, so a
                # dense causal block computes all its query rows efficiently
                # and initializes the bounded cache once at the end.
                cache_k, cache_v = K, V
                if repeats > 1:
                    K = K.repeat_interleave(repeats, dim=1)
                    V = V.repeat_interleave(repeats, dim=1)
                y_attn_heads, attention_weights, final_active_mask = _chunked_causal_attention(
                    Q,
                    K,
                    V,
                    m_hat,
                    self.tau,
                    self.config,
                    self.attention_query_chunk_size,
                    self.capture_attention_weights,
                    meta_key=meta_k,
                    meta_value=meta_v,
                )
                attention_key_indices = None
                kv_cache.prefill_sequence(
                    cache_k, cache_v, prominence=m_hat, threshold=self.tau
                )
                final_indices = kv_cache.get_active_kv()[2]
                streaming_cache = False
            else:
                streamed_outputs = []
                streamed_weights = []
                streamed_indices = []
                for token_offset in range(L):
                    cache_step = getattr(kv_cache, "step_static", kv_cache.step)
                    active_k, active_v, active_indices = cache_step(
                        K[:, :, token_offset : token_offset + 1, :],
                        V[:, :, token_offset : token_offset + 1, :],
                        prominence_t=m_hat[:, token_offset : token_offset + 1],
                        threshold=self.tau,
                    )
                    if repeats > 1:
                        active_k = active_k.repeat_interleave(repeats, dim=1)
                        active_v = active_v.repeat_interleave(repeats, dim=1)
                    active_valid = active_indices >= 0
                    if meta_k is not None:
                        active_k = torch.cat((meta_k, active_k), dim=2)
                        active_v = torch.cat((meta_v, active_v), dim=2)
                        meta_valid = torch.ones(
                            (B, meta_k.shape[2]), dtype=torch.bool, device=x.device
                        )
                        active_valid = torch.cat((meta_valid, active_valid), dim=1)
                    query = Q[:, :, token_offset : token_offset + 1, :]
                    token_scores = torch.matmul(
                        query, active_k.transpose(-1, -2)
                    ) / (self.config.d_head ** 0.5)
                    token_scores = token_scores.masked_fill(
                        ~active_valid[:, None, None, :], float("-inf")
                    )
                    token_weights = F.softmax(token_scores, dim=-1)
                    token_weights = torch.nan_to_num(token_weights, nan=0.0)
                    streamed_outputs.append(
                        torch.matmul(token_weights.to(active_v.dtype), active_v)
                    )
                    if self.capture_attention_weights:
                        streamed_weights.append(token_weights)
                        streamed_indices.append(active_indices)

                y_attn_heads = torch.cat(streamed_outputs, dim=2)
                kv_cache.stationarity_mu = next_mu.detach()
                kv_cache.stationarity_var = next_var.detach()
                context_length = cache_position + L
                positions = torch.arange(context_length, device=x.device)
                final_indices = active_indices
                final_active_mask = (
                    positions.view(1, 1, -1) == final_indices.unsqueeze(-1)
                ).any(dim=1)
                if self.capture_attention_weights:
                    max_active = max(weights.shape[-1] for weights in streamed_weights)
                    attention_weights = torch.cat(
                        [
                            F.pad(weights, (0, max_active - weights.shape[-1]))
                            for weights in streamed_weights
                        ],
                        dim=2,
                    )
                    attention_key_indices = torch.cat(
                        [
                            F.pad(indices, (0, max_active - indices.shape[-1]), value=-1)
                            for indices in streamed_indices
                        ],
                        dim=1,
                    )
                else:
                    attention_weights = None
                    attention_key_indices = None
                streaming_cache = True
            kv_cache.stationarity_mu = next_mu.detach()
            kv_cache.stationarity_var = next_var.detach()
        else:
            streaming_cache = False
            if self.use_rope:
                Q = _apply_rope(Q)
                K = _apply_rope(K)

            # GQA Head Expansion if num_heads != num_kv_heads
            if repeats > 1:
                K = K.repeat_interleave(repeats, dim=1)
                V = V.repeat_interleave(repeats, dim=1)
            y_attn_heads, attention_weights, final_active_mask = _chunked_causal_attention(
                Q,
                K,
                V,
                attention_router_scores,
                self.tau,
                self.config,
                self.attention_query_chunk_size,
                self.capture_attention_weights,
                meta_key=meta_k,
                meta_value=meta_v,
                router_ste_temperature=router_ste_temperature,
            )
            attention_key_indices = None
            final_indices = None

        y_attn_flat = y_attn_heads.transpose(1, 2).reshape(
            B, L, self.config.num_heads * self.config.d_head
        )
        y_attn = self.out_proj(y_attn_flat)

        # --- Stage 6.2: Learned Gated Synthesis ---
        g = self._attention_gate(x_norm, y_attn)
        y_hybrid = y_ssm + g * y_attn

        # First residual connection
        h = x + y_hybrid

        # Optional FFN layer with second residual connection
        if self.ffn_up is not None:
            h_norm = self.ffn_norm(h)
            ffn_out = self.ffn_down(F.silu(self.ffn_up(h_norm)))
            out = h + ffn_out
        else:
            out = h

        aux_info = None
        if return_loss_terms:
            router_activation_rate = mu_token.mean()
            raw_violation = router_activation_rate - rho
            sparsity_violation = F.relu(raw_violation)
            lagrangian_loss = self.lambda_dual * sparsity_violation

            aux_info = {
                "router_activation_rate": router_activation_rate.item(),
                "router_activation_rate_tensor": router_activation_rate,
                "mask": mu_token,
                "router_score_mean": attention_router_scores.mean().item(),
                "lagrangian_loss": lagrangian_loss,
                "sparsity_violation": sparsity_violation,
                "tau": self.tau.item(),
                "lambda_dual": self.lambda_dual.item(),
                "router_scores": attention_router_scores,
                "router_threshold": self.tau,
                "router_magnitude": B_norm,
                "router_activation_rate": router_activation_rate,
                "attention_gate_mean": g.mean(),
                "ssm_scale_mean": y_ssm.new_tensor(self.ssm_output_scale)
                * (self.ssm_scale.mean() if self.ssm_scale is not None else 1.0),
                "final_key_order": (
                    final_indices if streaming_cache else torch.arange(L, device=x.device)
                    .view(1, L).expand(B, -1)
                ),
                "final_active_mask": final_active_mask,
            }
            if self.capture_attention_weights:
                aux_info["attention_weights"] = attention_weights
                if streaming_cache:
                    aux_info["attention_key_indices"] = attention_key_indices
            if use_cache:
                aux_info.update(self._cache_telemetry(kv_cache))

        if use_cache:
            return out, aux_info, (next_ssm_state, next_conv_state, kv_cache)
        return out, aux_info
