"""MLX implementation of the complete 130M StateRoute causal LM.

This mirrors the cache-free training/full-prefill path in ``causal_lm.py``.
It is intended for Apple Silicon MLX training and diagnostics. Incremental
generation cache support remains in the PyTorch implementation.
"""

import math
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from from_scratch_130m.src.config import StateRoute130MConfig
from stateroute.core.stationarity_mlx import CausalEMANormalizerMLX


def _softplus(x):
    return mx.logaddexp(mx.zeros_like(x), x)


def _dt_clip_stats(dt_pre_cap, dt_cap, batch, length, num_heads):
    """Opt-in telemetry from softplus(dt) before the optional cap."""
    flat = dt_pre_cap.reshape(-1)
    sorted_dt = mx.sort(flat)
    last = max(0, int(sorted_dt.size) - 1)
    clipped = (
        mx.sum((flat > float(dt_cap)).astype(mx.float32))
        if dt_cap is not None
        else mx.array(0.0, dtype=mx.float32)
    )
    return {
        "dt_precap_p99": sorted_dt[int(0.99 * last)],
        "dt_precap_max": mx.max(flat),
        "dt_clip_count": clipped,
        "dt_element_count": mx.array(float(batch * length * num_heads), dtype=mx.float32),
    }


def _rms_norm(x, weight, eps: float):
    variance = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(variance + eps) * weight


def _apply_rope(x):
    """Apply standard interleaved RoPE to a [B, H, L, D] tensor."""
    length, width = x.shape[-2], x.shape[-1]
    if width % 2:
        raise ValueError(f"RoPE requires an even head dimension, got {width}")
    inverse_frequencies = mx.exp(
        -math.log(10_000.0)
        * mx.arange(0, width, 2, dtype=mx.float32)
        / width
    )
    angles = mx.arange(length, dtype=mx.float32)[:, None] * inverse_frequencies[None, :]
    cosine = mx.cos(angles)[None, None, :, :]
    sine = mx.sin(angles)[None, None, :, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return mx.stack((even * cosine - odd * sine, even * sine + odd * cosine), axis=-1).reshape(x.shape)


def _linear_init(layer: nn.Linear, std: float = 0.02) -> None:
    layer.weight = mx.random.normal(layer.weight.shape) * std
    bias = getattr(layer, "bias", None)
    if bias is not None:
        layer.bias = mx.zeros_like(bias)


def _build_active_mask(
    sorted_scores,
    sorted_indices,
    query_start: int,
    query_end: int,
    w_sink: int,
    w_nursery: int,
    k_max: int,
    tau,
    admission_span: int = 0,
):
    """Return the cache policy mask in score-sorted key order.

    Sorting the K/V tensors by score lets each query select the first ``k_max``
    eligible graduated keys with a cumulative sum. This is equivalent to
    chronological stable top-k selection; attention is invariant to key order.
    The mask shape is ``[B, query_end-query_start, L]``.
    """
    if admission_span < 0:
        raise ValueError("admission_span must be non-negative")
    batch_size, length = sorted_scores.shape
    query = mx.arange(query_start, query_end).reshape(1, -1, 1)
    key_idx = sorted_indices[:, None, :]
    scores = sorted_scores[:, None, :]

    sink_end = min(w_sink, length)
    sinks = (key_idx < sink_end) & (key_idx <= query)

    nursery_start = mx.maximum(w_sink, query - w_nursery + 1)
    nursery = (key_idx >= nursery_start) & (key_idx <= query)

    graduated = (
        (key_idx >= w_sink)
        & (key_idx <= query - w_nursery)
        & (scores > tau)
    )
    if k_max > 0:
        ranks = mx.cumsum(graduated.astype(mx.int32), axis=-1)
        # A selected anchor reserves room for its complete forward span.
        # This preserves the Zone-3 token bound and prevents retaining only a
        # key while dropping its immediately following value token.
        anchor_budget = k_max // (admission_span + 1)
        selected_anchors = graduated & (ranks <= anchor_budget)
        if admission_span:
            inverse_order = mx.argsort(sorted_indices, axis=1)
            tenured = mx.zeros_like(selected_anchors)
            for offset in range(admission_span + 1):
                anchor_position = key_idx - offset
                safe_anchor_position = mx.maximum(anchor_position, 0)
                anchor_rank = mx.take_along_axis(
                    mx.broadcast_to(inverse_order[:, None, :], (batch_size, query_end - query_start, length)),
                    mx.broadcast_to(
                        safe_anchor_position,
                        (batch_size, query_end - query_start, length),
                    ),
                    axis=-1,
                )
                chosen_anchor = mx.take_along_axis(
                    selected_anchors,
                    anchor_rank,
                    axis=-1,
                )
                tenured = tenured | (
                    (key_idx >= offset)
                    & (key_idx <= query)
                    & chosen_anchor
                )
        else:
            tenured = selected_anchors
    else:
        tenured = mx.zeros_like(graduated)

    return mx.stop_gradient(sinks | nursery | tenured)


def _build_soft_active_mask(
    sorted_scores,
    sorted_indices,
    query_start: int,
    query_end: int,
    w_sink: int,
    w_nursery: int,
    tau,
    temperature: float,
    admission_span: int = 0,
):
    """Smooth admission probabilities used only by the training STE path.

    The forward pass still uses :func:`_build_active_mask` and its exact hard
    top-k/span policy. This helper supplies a differentiable approximation for
    the attention-weight surrogate, including the probability that a token is
    admitted as the successor of an older anchor.
    """
    batch_size, length = sorted_scores.shape
    query_count = query_end - query_start
    query = mx.arange(query_start, query_end).reshape(1, query_count, 1)
    key_idx = sorted_indices[:, None, :]
    inverse_order = mx.argsort(sorted_indices, axis=1)
    inverse_order = mx.broadcast_to(inverse_order[:, None, :], (batch_size, query_count, length))
    sorted_prob = mx.sigmoid((sorted_scores - tau) / max(float(temperature), 1e-4))
    sorted_prob = mx.broadcast_to(sorted_prob[:, None, :], (batch_size, query_count, length))

    not_admitted = mx.ones_like(sorted_prob)
    for offset in range(admission_span + 1):
        anchor_pos = key_idx - offset
        valid_anchor = (
            (anchor_pos >= w_sink)
            & (anchor_pos <= query - w_nursery)
        )
        safe_anchor_pos = mx.maximum(anchor_pos, 0)
        anchor_slot = mx.take_along_axis(
            inverse_order,
            mx.broadcast_to(safe_anchor_pos, (batch_size, query_count, length)),
            axis=-1,
        )
        anchor_prob = mx.take_along_axis(sorted_prob, anchor_slot, axis=-1)
        anchor_prob = mx.where(valid_anchor, anchor_prob, 0.0)
        not_admitted = not_admitted * (1.0 - anchor_prob)

    soft_zone3 = 1.0 - not_admitted
    sink_end = min(w_sink, length)
    sinks = (key_idx < sink_end) & (key_idx <= query)
    nursery_start = mx.maximum(w_sink, query - w_nursery + 1)
    nursery = (key_idx >= nursery_start) & (key_idx <= query)
    soft = mx.where(sinks | nursery, 1.0, soft_zone3)
    return mx.where(key_idx <= query, soft, 0.0)


class Mamba2BlockSSDMLX(nn.Module):
    """Chunked Mamba-2-style SSD recurrence corresponding to the PyTorch path."""

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        num_heads: int,
        head_dim: int,
        expand: int,
        chunk_size: int,
        post_scan_rmsnorm: bool = False,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.d_inner = expand * d_model
        self.chunk_size = chunk_size
        self.rms_norm_eps = float(rms_norm_eps)
        # Optional inference/training diagnostic override. None leaves the
        # trained softplus(dt) path unchanged.
        self.dt_cap: Optional[float] = None
        self.post_scan_norm_weight = (
            mx.ones((self.d_inner,), dtype=mx.float32)
            if post_scan_rmsnorm
            else None
        )

        self.in_proj = nn.Linear(d_model, self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=0
        )
        self.dt_proj = nn.Linear(self.d_inner, num_heads, bias=True)
        self.b_proj = nn.Linear(self.d_inner, num_heads * d_state, bias=False)
        self.c_proj = nn.Linear(self.d_inner, num_heads * d_state, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.A_log = mx.log(mx.arange(1, num_heads + 1, dtype=mx.float32))[:, None]
        self.D = mx.ones((num_heads,), dtype=mx.float32)

        for layer in (self.in_proj, self.dt_proj, self.b_proj, self.c_proj, self.out_proj):
            _linear_init(layer)
        self.conv1d.bias = mx.zeros_like(self.conv1d.bias)

    def __call__(self, x, capture_stats: bool = False, capture_dt_stats: bool = False):
        batch, length, _ = x.shape
        x_conv_in = self.in_proj(x)
        conv_pad = mx.pad(x_conv_in, [(0, 0), (self.d_conv - 1, 0), (0, 0)])
        x_conv = nn.silu(self.conv1d(conv_pad))

        dt = _softplus(self.dt_proj(x_conv))
        dt_pre_cap = dt
        if self.dt_cap is not None:
            dt = mx.minimum(dt, float(self.dt_cap))
        b_mat = self.b_proj(x_conv).reshape(batch, length, self.num_heads, self.d_state)
        c_mat = self.c_proj(x_conv).reshape(batch, length, self.num_heads, self.d_state)
        recurrent_width = self.num_heads * self.head_dim
        x_head = x_conv[:, :, :recurrent_width].reshape(
            batch, length, self.num_heads, self.head_dim
        )
        b_norm = mx.max(mx.sqrt(mx.sum(b_mat * b_mat, axis=-1)), axis=-1)

        chunk = self.chunk_size
        pad = (chunk - length % chunk) % chunk
        if pad:
            x_head = mx.concatenate((x_head, mx.zeros((batch, pad, self.num_heads, self.head_dim))), axis=1)
            dt = mx.concatenate((dt, mx.zeros((batch, pad, self.num_heads))), axis=1)
            b_mat = mx.concatenate((b_mat, mx.zeros((batch, pad, self.num_heads, self.d_state))), axis=1)
            c_mat = mx.concatenate((c_mat, mx.zeros((batch, pad, self.num_heads, self.d_state))), axis=1)

        padded_length = length + pad
        n_chunks = padded_length // chunk
        x_c = x_head.transpose(0, 2, 1, 3).reshape(
            batch, self.num_heads, n_chunks, chunk, self.head_dim
        )
        b_c = b_mat.transpose(0, 2, 1, 3).reshape(
            batch, self.num_heads, n_chunks, chunk, self.d_state
        )
        c_c = c_mat.transpose(0, 2, 1, 3).reshape(
            batch, self.num_heads, n_chunks, chunk, self.d_state
        )
        dt_c = dt.transpose(0, 2, 1).reshape(batch, self.num_heads, n_chunks, chunk)

        log_decay = -mx.exp(self.A_log).reshape(1, self.num_heads, 1, 1) * dt_c
        cumulative = mx.cumsum(log_decay, axis=-1)
        diff = cumulative[..., :, None] - cumulative[..., None, :]
        chunk_positions = mx.arange(chunk)
        causal = chunk_positions[:, None] >= chunk_positions[None, :]
        # Clamp the unused upper triangle before exponentiation. Exponentiating
        # its positive decay differences can overflow; masking the resulting
        # infinities afterward may still produce NaN gradients in MLX.
        safe_diff = mx.where(causal, diff, -100.0)
        decay_matrix = mx.where(causal, mx.exp(safe_diff), 0.0)

        similarity = mx.matmul(c_c, b_c.transpose(0, 1, 2, 4, 3))
        kernel = decay_matrix * similarity * dt_c[..., None, :]
        y_intra = mx.matmul(kernel, x_c)

        decay_to_end = mx.exp(cumulative[..., -1:] - cumulative)
        b_scaled = b_c * (decay_to_end * dt_c)[..., None]
        chunk_states = mx.matmul(x_c.transpose(0, 1, 2, 4, 3), b_scaled)
        chunk_decay = mx.exp(cumulative[..., -1])

        running_state = mx.zeros(
            (batch, self.num_heads, self.head_dim, self.d_state), dtype=x.dtype
        )
        y_inter_chunks = []
        factor_h_chunks = []
        factor_drive_chunks = []
        factor_reconstruction_chunks = []
        for c in range(n_chunks):
            decay_from_start = mx.exp(cumulative[:, :, c, :])
            state_decayed = running_state[:, :, None, :, :] * decay_from_start[:, :, :, None, None]
            y_inter = mx.matmul(state_decayed, c_c[:, :, c, :, :, None]).squeeze(-1)
            y_inter_chunks.append(y_inter)
            if capture_stats:
                local_weights = decay_matrix[:, :, c] * dt_c[:, :, c, None, :]
                local_state = mx.einsum(
                    "bhij,bhjc,bhjd->bhicd",
                    local_weights,
                    x_c[:, :, c],
                    b_c[:, :, c],
                )
                total_state = state_decayed + local_state
                c_for_read = c_c[:, :, c, :, None, :]
                reconstructed_scan = mx.sum(total_state * c_for_read, axis=-1)
                actual_scan = y_intra[:, :, c] + y_inter
                factor_reconstruction_chunks.append(reconstructed_scan - actual_scan)
                factor_h_chunks.append(
                    mx.sqrt(mx.sum(total_state * total_state, axis=(-2, -1)))
                )
                input_drive = (
                    x_c[:, :, c, :, :, None]
                    * (dt_c[:, :, c, :, None, None] * b_c[:, :, c, :, None, :])
                )
                factor_drive_chunks.append(
                    mx.sqrt(mx.sum(input_drive * input_drive, axis=(-2, -1)))
                )
            running_state = (
                running_state * chunk_decay[:, :, c, None, None]
                + chunk_states[:, :, c, :, :]
            )

        y_inter = mx.stack(y_inter_chunks, axis=2)
        raw_scan = y_intra + y_inter
        d_skip = self.D.reshape(1, self.num_heads, 1, 1, 1) * x_c
        y_total = raw_scan + d_skip
        y_flat = y_total.reshape(batch, self.num_heads, padded_length, self.head_dim)
        y_flat = y_flat[:, :, :length, :].transpose(0, 2, 1, 3).reshape(batch, length, recurrent_width)
        bypass_flat = None
        if recurrent_width < self.d_inner:
            bypass_flat = x_conv[:, :, recurrent_width:]
            y_flat = mx.concatenate((y_flat, bypass_flat), axis=-1)
        scan_pre_norm_input = y_flat
        scan_pre_norm_rms = mx.sqrt(mx.mean(scan_pre_norm_input * scan_pre_norm_input))
        if self.post_scan_norm_weight is not None:
            y_flat = _rms_norm(y_flat, self.post_scan_norm_weight, self.rms_norm_eps)
        scan_post_norm_rms = mx.sqrt(mx.mean(y_flat * y_flat))
        raw_output = self.out_proj(y_flat)
        if capture_stats:
            raw_scan_flat = raw_scan.reshape(batch, self.num_heads, padded_length, self.head_dim)
            raw_scan_flat = raw_scan_flat[:, :, :length, :].transpose(0, 2, 1, 3).reshape(batch, length, recurrent_width)
            d_skip_flat = d_skip.reshape(batch, self.num_heads, padded_length, self.head_dim)
            d_skip_flat = d_skip_flat[:, :, :length, :].transpose(0, 2, 1, 3).reshape(batch, length, recurrent_width)
            sorted_dt = mx.sort(dt.reshape(-1))
            last_dt = max(0, int(sorted_dt.size) - 1)
            pre_token_rms_sorted = mx.sort(
                mx.sqrt(mx.mean(scan_pre_norm_input * scan_pre_norm_input, axis=-1)).reshape(-1)
            )
            def component_stats(name, values):
                token_rms = mx.sqrt(mx.mean(values * values, axis=-1)).reshape(-1)
                sorted_token_rms = mx.sort(token_rms)
                last = max(0, int(sorted_token_rms.size) - 1)
                return {
                    f"{name}_rms": mx.sqrt(mx.mean(values * values)),
                    f"{name}_token_rms_p99": sorted_token_rms[int(0.99 * last)],
                    f"{name}_token_rms_max": sorted_token_rms[-1],
                }

            router_magnitude_sorted = mx.sort(b_norm.reshape(-1))
            router_last = max(0, int(router_magnitude_sorted.size) - 1)
            b_head_norm = mx.sqrt(mx.sum(b_mat * b_mat, axis=-1))
            b_head_norm_sorted = mx.sort(b_head_norm.reshape(-1))
            c_head_norm = mx.sqrt(mx.sum(c_mat * c_mat, axis=-1))
            c_router_norm = mx.max(c_head_norm, axis=-1)
            x_token_rms_sorted = mx.sort(
                mx.sqrt(mx.mean(x_conv * x_conv, axis=-1)).reshape(-1)
            )
            c_norm_sorted = mx.sort(c_router_norm.reshape(-1))
            decay_sorted = mx.sort(mx.exp(log_decay.reshape(-1)))
            decay_last = max(0, int(decay_sorted.size) - 1)
            if factor_h_chunks:
                h_head_norms = mx.concatenate(factor_h_chunks, axis=2)
                h_token_norms = mx.max(h_head_norms, axis=1)
                h_token_sorted = mx.sort(h_token_norms.reshape(-1))
                drive_head_norms = mx.concatenate(factor_drive_chunks, axis=2)
                drive_token_norms = mx.max(drive_head_norms, axis=1)
                drive_token_sorted = mx.sort(drive_token_norms.reshape(-1))
                reconstruction_error = mx.concatenate(
                    factor_reconstruction_chunks, axis=2
                )
                reconstruction_rms = mx.sqrt(
                    mx.mean(reconstruction_error * reconstruction_error)
                )
                reconstruction_absmax = mx.max(mx.abs(reconstruction_error))
            else:
                h_token_sorted = mx.zeros((1,), dtype=mx.float32)
                drive_token_sorted = mx.zeros((1,), dtype=mx.float32)
                reconstruction_rms = mx.array(0.0, dtype=mx.float32)
                reconstruction_absmax = mx.array(0.0, dtype=mx.float32)
            post_token_rms_sorted = mx.sort(
                mx.sqrt(mx.mean(y_flat * y_flat, axis=-1)).reshape(-1)
            )
            token_rms_last = max(0, int(pre_token_rms_sorted.size) - 1)
            neg_a = -mx.exp(self.A_log)
            stats = {
                "x_conv_rms": mx.sqrt(mx.mean(x_conv * x_conv)),
                "x_conv_absmax": mx.max(mx.abs(x_conv)),
                "dt_min": mx.min(dt),
                "dt_mean": mx.mean(dt),
                "dt_p50": sorted_dt[int(0.50 * last_dt)],
                "dt_p95": sorted_dt[int(0.95 * last_dt)],
                "dt_p99": sorted_dt[int(0.99 * last_dt)],
                "dt_max": mx.max(dt),
                "B_rms": mx.sqrt(mx.mean(b_mat * b_mat)),
                "B_absmax": mx.max(mx.abs(b_mat)),
                "B_head_l2_mean": mx.mean(b_head_norm),
                "B_head_l2_p99": b_head_norm_sorted[int(0.99 * max(0, int(b_head_norm_sorted.size) - 1))],
                "B_head_l2_max": b_head_norm_sorted[-1],
                "router_magnitude_mean": mx.mean(b_norm),
                "router_magnitude_p99": router_magnitude_sorted[int(0.99 * router_last)],
                "router_magnitude_max": router_magnitude_sorted[-1],
                "C_router_magnitude_mean": mx.mean(c_router_norm),
                "C_router_magnitude_p99": c_norm_sorted[int(0.99 * router_last)],
                "C_router_magnitude_max": c_norm_sorted[-1],
                "A_mean": mx.mean(neg_a),
                "x_conv_token_rms_p99": x_token_rms_sorted[int(0.99 * router_last)],
                "effective_decay_min": decay_sorted[0],
                "effective_decay_p50": decay_sorted[int(0.50 * decay_last)],
                "effective_decay_p99": decay_sorted[int(0.99 * decay_last)],
                "effective_decay_max": decay_sorted[-1],
                "hidden_state_max_head_frobenius_mean": mx.mean(h_token_sorted),
                "hidden_state_max_head_frobenius_p99": h_token_sorted[int(0.99 * router_last)],
                "hidden_state_max_head_frobenius_max": h_token_sorted[-1],
                "input_drive_max_head_frobenius_mean": mx.mean(drive_token_sorted),
                "input_drive_max_head_frobenius_p99": drive_token_sorted[int(0.99 * router_last)],
                "input_drive_max_head_frobenius_max": drive_token_sorted[-1],
                "reconstructed_scan_rms_error": reconstruction_rms,
                "reconstructed_scan_absmax_error": reconstruction_absmax,
                "C_rms": mx.sqrt(mx.mean(c_mat * c_mat)),
                "C_absmax": mx.max(mx.abs(c_mat)),
                "A_min": mx.min(neg_a),
                "A_max": mx.max(neg_a),
                "scan_pre_out_proj_rms": mx.sqrt(mx.mean(y_flat * y_flat)),
                "scan_pre_norm_rms": scan_pre_norm_rms,
                "scan_pre_norm_absmax": mx.max(mx.abs(scan_pre_norm_input)),
                "scan_pre_norm_token_rms_p95": pre_token_rms_sorted[int(0.95 * token_rms_last)],
                "scan_pre_norm_token_rms_p99": pre_token_rms_sorted[int(0.99 * token_rms_last)],
                "scan_pre_norm_token_rms_p999": pre_token_rms_sorted[int(0.999 * token_rms_last)],
                "scan_pre_norm_token_rms_max": pre_token_rms_sorted[-1],
                **component_stats("raw_ssd_scan", raw_scan_flat),
                **component_stats("d_skip", d_skip_flat),
                **(
                    component_stats("bypass", bypass_flat)
                    if bypass_flat is not None
                    else {
                        "bypass_rms": mx.array(0.0, dtype=mx.float32),
                        "bypass_token_rms_p99": mx.array(0.0, dtype=mx.float32),
                        "bypass_token_rms_max": mx.array(0.0, dtype=mx.float32),
                    }
                ),
                **component_stats("recurrent_scan_plus_d", raw_scan_flat + d_skip_flat),
                "scan_post_norm_rms": scan_post_norm_rms,
                "scan_post_norm_absmax": mx.max(mx.abs(y_flat)),
                "scan_post_norm_token_rms_p95": post_token_rms_sorted[int(0.95 * token_rms_last)],
                "scan_post_norm_token_rms_p99": post_token_rms_sorted[int(0.99 * token_rms_last)],
                "scan_post_norm_token_rms_p999": post_token_rms_sorted[int(0.999 * token_rms_last)],
                "scan_post_norm_token_rms_max": post_token_rms_sorted[-1],
                "ssm_raw_output_rms": mx.sqrt(mx.mean(raw_output * raw_output)),
                "ssm_raw_output_absmax": mx.max(mx.abs(raw_output)),
                "ssm_out_proj_weight_rms": mx.sqrt(
                    mx.mean(self.out_proj.weight * self.out_proj.weight)
                ),
                "ssm_out_proj_weight_absmax": mx.max(mx.abs(self.out_proj.weight)),
                "post_scan_norm_weight_rms": (
                    mx.sqrt(mx.mean(self.post_scan_norm_weight * self.post_scan_norm_weight))
                    if self.post_scan_norm_weight is not None
                    else mx.array(1.0, dtype=mx.float32)
                ),
            }
            if capture_dt_stats:
                stats.update(_dt_clip_stats(dt_pre_cap, self.dt_cap, batch, length, self.num_heads))
            return raw_output, b_norm, stats
        if capture_dt_stats:
            return raw_output, b_norm, _dt_clip_stats(
                dt_pre_cap, self.dt_cap, batch, length, self.num_heads
            )
        return raw_output, b_norm


class StateRoute130MBlockMLX(nn.Module):
    """Full prefill/training block with the causal EMA router and bounded cache mask."""

    def __init__(
        self,
        config: StateRoute130MConfig,
        query_chunk_size: int = 64,
        use_rope: bool = False,
        ssm_output_scale: float = 1.0,
        ssm_scale_init: Optional[float] = None,
        attention_gate_mode: str = "learned_sigmoid",
        attention_gate_constant: float = 1.0,
        predictive_router_scores: bool = False,
        router_score_source: str = "ssm_b_norm",
        zone3_routing_policy: str = "learned",
        capture_attention_stats: bool = False,
        capture_attention_weights: bool = False,
        capture_attention_importance: bool = False,
        route_ce_ste: bool = False,
        mask_bos_attention: bool = False,
        capture_branch_stats: bool = False,
        capture_dt_stats: bool = False,
        post_scan_rmsnorm: bool = False,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        self.config = config
        self.query_chunk_size = query_chunk_size
        self.use_rope = use_rope
        self.qk_rms_norm = bool(qk_rms_norm)
        if zone3_routing_policy not in {"learned", "random"}:
            raise ValueError("zone3_routing_policy must be 'learned' or 'random'")
        if router_score_source not in {"ssm_b_norm", "linear_hidden"}:
            raise ValueError("router_score_source must be 'ssm_b_norm' or 'linear_hidden'")
        self.predictive_router_scores = bool(predictive_router_scores)
        self.router_score_source = router_score_source
        self.zone3_routing_policy = zone3_routing_policy
        self.capture_attention_stats = bool(capture_attention_stats)
        self.capture_attention_weights = bool(capture_attention_weights)
        self.capture_attention_importance = bool(capture_attention_importance)
        self.capture_branch_stats = bool(capture_branch_stats)
        self.capture_dt_stats = bool(capture_dt_stats)
        # Extra tensors for one-off activation diagnostics. Disabled in normal
        # training/evaluation so the trace instrumentation adds no default cost.
        self.capture_attention_diagnostics = False
        self.route_ce_ste = bool(route_ce_ste)
        self.mask_bos_attention = bool(mask_bos_attention)
        # Fixed multiplier retained for controlled ablations. The trainable
        # LayerScale lets the SSM branch start at a safe residual magnitude
        # and adapt independently in each output channel.
        self.ssm_output_scale = float(ssm_output_scale)
        scale_init = config.ssm_scale_init if ssm_scale_init is None else ssm_scale_init
        self.ssm_scale = (
            None if scale_init is None
            else mx.full((config.d_model,), float(scale_init), dtype=mx.float32)
        )
        if attention_gate_mode not in {
            "learned_sigmoid", "frozen_sigmoid", "fixed_scalar", "identity",
            "identity_tanh",
        }:
            raise ValueError(
                "attention_gate_mode must be 'learned_sigmoid', 'frozen_sigmoid', "
                "'fixed_scalar', 'identity', or 'identity_tanh'"
            )
        self.attention_gate_mode = attention_gate_mode
        self.attention_gate_constant = float(attention_gate_constant)
        self.norm = nn.Linear(config.d_model, config.d_model, bias=False)
        self.norm.weight = mx.ones((config.d_model,))
        self.ssm = Mamba2BlockSSDMLX(
            config.d_model,
            config.d_state,
            config.d_conv,
            config.num_heads,
            config.d_head,
            config.expand,
            config.chunk_size,
            post_scan_rmsnorm=post_scan_rmsnorm,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.stationarity = CausalEMANormalizerMLX(use_abs=True)
        self.stationarity.freeze()
        self.router_score_proj = (
            nn.Linear(config.d_model, 1, bias=False)
            if router_score_source == "linear_hidden"
            else None
        )
        if self.router_score_proj is not None:
            _linear_init(self.router_score_proj)
        self.tau = mx.array([config.tau_init], dtype=mx.float32)
        self.lambda_dual = float(config.lambda_dual_init)

        self.q_proj = nn.Linear(config.d_model, config.num_heads * config.d_head, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.num_kv_heads * config.d_head, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.num_kv_heads * config.d_head, bias=False)
        self.out_proj = nn.Linear(config.num_heads * config.d_head, config.d_model, bias=False)
        self.gate_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.gate_proj.weight = mx.zeros_like(self.gate_proj.weight)
        self.gate_proj.bias = mx.full((config.d_model,), -1.0)
        if self.attention_gate_mode == "identity_tanh":
            self.gate_proj.bias = mx.zeros_like(self.gate_proj.bias)
        if config.intermediate_size > 0:
            self.ffn_norm = nn.Linear(config.d_model, config.d_model, bias=False)
            self.ffn_norm.weight = mx.ones((config.d_model,))
            self.ffn_up = nn.Linear(config.d_model, config.intermediate_size, bias=False)
            self.ffn_down = nn.Linear(config.intermediate_size, config.d_model, bias=False)
        else:
            self.ffn_norm = None
            self.ffn_up = None
            self.ffn_down = None

        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj, self.ffn_up, self.ffn_down):
            if layer is not None:
                _linear_init(layer)

    def __call__(
        self,
        x,
        target_density: Optional[float] = None,
        return_aux: bool = False,
        attention_allow_mask=None,
        attention_force_mask=None,
        teacher_query_positions=None,
        teacher_importance_w_sink: Optional[int] = None,
        teacher_importance_w_nursery: Optional[int] = None,
    ):
        cfg = self.config
        batch, length, _ = x.shape
        rho = cfg.target_density if target_density is None else target_density
        importance_w_sink = (
            cfg.w_sink
            if teacher_importance_w_sink is None
            else int(teacher_importance_w_sink)
        )
        importance_w_nursery = (
            cfg.w_nursery
            if teacher_importance_w_nursery is None
            else int(teacher_importance_w_nursery)
        )
        x_norm = _rms_norm(x, self.norm.weight, cfg.rms_norm_eps)
        ssm_stats = None
        if (self.capture_branch_stats or self.capture_dt_stats) and return_aux:
            y_ssm, b_norm, ssm_stats = self.ssm(
                x_norm,
                capture_stats=self.capture_branch_stats,
                capture_dt_stats=self.capture_dt_stats,
            )
        else:
            y_ssm, b_norm = self.ssm(x_norm)
        if self.ssm_scale is None:
            y_ssm = self.ssm_output_scale * y_ssm
            effective_ssm_scale = mx.full(
                (self.config.d_model,), self.ssm_output_scale, dtype=mx.float32
            )
        else:
            y_ssm = (self.ssm_output_scale * self.ssm_scale) * y_ssm
            effective_ssm_scale = self.ssm_output_scale * self.ssm_scale
        router_signal = (
            b_norm
            if self.router_score_proj is None
            else self.router_score_proj(x_norm).squeeze(-1)
        )
        scores, _, _ = self.stationarity.normalize_sequence(
            router_signal, predictive=self.predictive_router_scores
        )
        tau = self.tau.reshape(())
        if self.zone3_routing_policy == "random":
            priority_scores = mx.random.uniform(
                low=0.0, high=1.0, shape=scores.shape, dtype=scores.dtype
            )
            active_threshold = mx.array(-1.0, dtype=mx.float32)
        else:
            priority_scores = scores
            active_threshold = tau
        logits = (priority_scores - active_threshold) / max(float(cfg.temp), 1e-4)
        soft_mask = mx.sigmoid(logits)
        hard_mask = (priority_scores > active_threshold).astype(scores.dtype)
        route_mask = hard_mask - mx.stop_gradient(soft_mask) + soft_mask

        q = self.q_proj(x_norm).reshape(batch, length, cfg.num_heads, cfg.d_head).transpose(0, 2, 1, 3)
        k = self.k_proj(x_norm).reshape(batch, length, cfg.num_kv_heads, cfg.d_head)
        v = self.v_proj(x_norm).reshape(batch, length, cfg.num_kv_heads, cfg.d_head)
        if self.use_rope:
            q = _apply_rope(q)
            k = _apply_rope(k.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)

        # Zone 3 has no selected slots when k_max == 0, so score-sorting K/V
        # serves no routing purpose. Keep chronological order in this dense or
        # local-only path. Although attention is permutation-invariant in exact
        # arithmetic, changing the softmax reduction order perturbs gradients
        # enough for AdamW to follow a different long-run trajectory.
        if cfg.k_max == 0:
            key_order = mx.broadcast_to(
                mx.arange(length, dtype=mx.int32)[None, :], (batch, length)
            )
            score_sorted = priority_scores
            k_sorted = k
            v_sorted = v
        else:
            # The indices define a discrete routing decision and are not part
            # of the surrogate gradient. MLX requires gather indices detached.
            key_order = mx.stop_gradient(mx.argsort(-priority_scores, axis=1))
            score_sorted = mx.take_along_axis(priority_scores, key_order, axis=1)
            order_k = mx.broadcast_to(key_order[:, :, None, None], k.shape)
            order_v = mx.broadcast_to(key_order[:, :, None, None], v.shape)
            k_sorted = mx.take_along_axis(k, order_k, axis=1)
            v_sorted = mx.take_along_axis(v, order_v, axis=1)
        repeats = cfg.num_heads // cfg.num_kv_heads
        if repeats > 1:
            k_sorted = mx.repeat(k_sorted, repeats, axis=2)
            v_sorted = mx.repeat(v_sorted, repeats, axis=2)
        k_heads = k_sorted.transpose(0, 2, 1, 3)
        v_heads = v_sorted.transpose(0, 2, 1, 3)
        q_pre_qk_norm = q
        k_pre_qk_norm = k_heads
        if self.qk_rms_norm:
            # Parameter-free per-head RMS normalization. RoPE is orthogonal,
            # so applying this after rotary preserves the same RMS denominator
            # as applying it before rotary, up to floating-point rounding.
            q = q * mx.rsqrt(
                mx.mean(q * q, axis=-1, keepdims=True) + cfg.rms_norm_eps
            )
            k_heads = k_heads * mx.rsqrt(
                mx.mean(k_heads * k_heads, axis=-1, keepdims=True)
                + cfg.rms_norm_eps
            )

        outputs = []
        bos_attention_chunks = []
        attention_weight_chunks = []
        teacher_importance = mx.zeros((batch, length), dtype=mx.float32)
        capture_attention_diagnostics = (
            self.capture_attention_diagnostics and return_aux
        )
        qk_logit_sq_sum = (
            mx.array(0.0, dtype=mx.float32)
            if capture_attention_diagnostics else None
        )
        qk_logit_count = (
            mx.array(0.0, dtype=mx.float32)
            if capture_attention_diagnostics else None
        )
        qk_logit_absmax = (
            mx.array(0.0, dtype=mx.float32)
            if capture_attention_diagnostics else None
        )
        final_attention = None
        chunk_size = max(1, self.query_chunk_size)
        for start in range(0, length, chunk_size):
            end = min(length, start + chunk_size)
            active = _build_active_mask(
                score_sorted, key_order, start, end, cfg.w_sink,
                cfg.w_nursery, cfg.k_max, active_threshold,
                admission_span=cfg.zone3_admission_span,
            )
            if attention_allow_mask is not None:
                # Diagnostic intervention mask is in original token order;
                # attention keys are score-sorted internally.
                allow_chunk = attention_allow_mask[:, start:end, :]
                allow_order = mx.broadcast_to(
                    key_order[:, None, :], allow_chunk.shape
                )
                allow_sorted = mx.take_along_axis(
                    allow_chunk, allow_order, axis=-1
                )
                active = active & allow_sorted
            if attention_force_mask is not None:
                # Oracle diagnostic intervention. Callers can force specific
                # causal key positions through the hard router. Combine with
                # attention_allow_mask to replace an existing slot and keep a
                # matched cache budget during counterfactual evaluation.
                force_chunk = attention_force_mask[:, start:end, :]
                force_order = mx.broadcast_to(
                    key_order[:, None, :], force_chunk.shape
                )
                force_sorted = mx.take_along_axis(
                    force_chunk, force_order, axis=-1
                )
                active = active | force_sorted
            if self.mask_bos_attention:
                # Keep BOS in the input stream (and let it attend to itself),
                # but prevent every later query from using position 0 as a KV.
                # This isolates BOS attention from changes to the SSM input,
                # sequence positions, or cache eligibility.
                bos_is_key = key_order[:, None, :] != 0
                query_is_bos = (mx.arange(start, end) == 0).reshape(1, -1, 1)
                active = active & (bos_is_key | query_is_bos)
            q_chunk = q[:, :, start:end, :]
            raw_attn_logits = mx.matmul(q_chunk, k_heads.transpose(0, 1, 3, 2)) / (cfg.d_head ** 0.5)
            if capture_attention_diagnostics:
                valid_logits = mx.where(active[:, None, :, :], raw_attn_logits, 0.0)
                qk_logit_sq_sum = qk_logit_sq_sum + mx.sum(valid_logits * valid_logits)
                qk_logit_count = qk_logit_count + mx.sum(active.astype(mx.float32)) * cfg.num_heads
                qk_logit_absmax = mx.maximum(qk_logit_absmax, mx.max(mx.abs(valid_logits)))
            attn_logits = mx.where(active[:, None, :, :], raw_attn_logits, -1e9)
            hard_weights = mx.softmax(attn_logits, axis=-1)
            if self.route_ce_ste and self.training and cfg.k_max > 0:
                soft_active = _build_soft_active_mask(
                    score_sorted,
                    key_order,
                    start,
                    end,
                    cfg.w_sink,
                    cfg.w_nursery,
                    active_threshold,
                    cfg.temp,
                    admission_span=cfg.zone3_admission_span,
                )
                soft_logits = raw_attn_logits + mx.log(
                    mx.maximum(soft_active, 1e-8)
                )[:, None, :, :]
                soft_causal = (
                    key_order[:, None, None, :]
                    <= mx.arange(start, end).reshape(1, 1, -1, 1)
                )
                if self.mask_bos_attention:
                    bos_is_key = (key_order[:, None, None, :] != 0)
                    query_is_bos = (mx.arange(start, end) == 0).reshape(1, 1, -1, 1)
                    soft_causal = soft_causal & (bos_is_key | query_is_bos)
                soft_logits = mx.where(soft_causal, soft_logits, -1e9)
                soft_weights = mx.softmax(soft_logits, axis=-1)
                # Exact hard forward weights; the dense soft distribution
                # supplies gradients for currently rejected Zone-3 candidates.
                weights = mx.stop_gradient(hard_weights - soft_weights) + soft_weights
            else:
                weights = hard_weights
            if self.capture_attention_importance:
                # Accumulate target maxima while each query tile is resident.
                # This avoids retaining the full [B,H,L,L] teacher map.
                inverse_order = mx.argsort(key_order, axis=1)
                inverse_indices = mx.broadcast_to(
                    inverse_order[:, None, None, :],
                    (batch, cfg.num_heads, end - start, length),
                )
                original_weights = mx.take_along_axis(
                    weights, inverse_indices, axis=-1
                )
                query_positions = mx.arange(start, end)
                if teacher_query_positions is not None:
                    selected_queries = mx.any(
                        query_positions[:, None]
                        == mx.array(teacher_query_positions).reshape(1, -1),
                        axis=1,
                    )
                else:
                    selected_queries = mx.ones(
                        (end - start,), dtype=mx.bool_
                    )
                query_pos = query_positions.reshape(1, 1, -1, 1)
                key_pos = mx.arange(length).reshape(1, 1, 1, -1)
                graduated = (
                    (key_pos >= importance_w_sink)
                    & (query_pos >= key_pos + importance_w_nursery)
                    & selected_queries.reshape(1, 1, -1, 1)
                )
                eligible_weights = mx.where(
                    graduated, original_weights, 0.0
                )
                chunk_importance = mx.max(
                    mx.max(eligible_weights, axis=1), axis=1
                )
                teacher_importance = mx.maximum(
                    teacher_importance, chunk_importance
                )
            outputs.append(mx.matmul(weights, v_heads))
            if self.capture_attention_stats:
                bos_indicator = (key_order == 0).astype(weights.dtype)
                bos_attention_chunks.append(
                    mx.sum(weights * bos_indicator[:, None, None, :], axis=-1)
                )
            if self.capture_attention_weights:
                attention_weight_chunks.append(weights)
            if end == length:
                final_attention = weights[:, :, -1, :]

        y_attn_heads = mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3)
        y_attn = self.out_proj(y_attn_heads.reshape(batch, length, cfg.num_heads * cfg.d_head))
        attention_gate_pre_activation = None
        if self.attention_gate_mode == "identity":
            attention_gate = mx.ones_like(y_attn)
        elif self.attention_gate_mode == "frozen_sigmoid":
            # Diagnostic control: retain the configured initial scalar gate
            # while removing input dependence and gate-learning dynamics.
            attention_gate_pre_activation = mx.broadcast_to(
                self.gate_proj.bias.reshape(1, 1, cfg.d_model), y_attn.shape
            )
            constant_gate = mx.stop_gradient(mx.sigmoid(self.gate_proj.bias))
            attention_gate = mx.broadcast_to(
                constant_gate.reshape(1, 1, cfg.d_model), y_attn.shape
            )
        elif self.attention_gate_mode == "fixed_scalar":
            attention_gate = mx.full_like(y_attn, self.attention_gate_constant)
        elif self.attention_gate_mode == "identity_tanh":
            attention_gate_pre_activation = self.gate_proj(x_norm)
            attention_gate = 1.0 + mx.tanh(attention_gate_pre_activation)
        else:
            attention_gate_pre_activation = self.gate_proj(x_norm)
            attention_gate = mx.sigmoid(attention_gate_pre_activation)
        attention_contribution = attention_gate * y_attn
        residual_with_ssm = x + y_ssm
        hidden = residual_with_ssm + attention_contribution
        hidden_after_attention = hidden
        if self.ffn_up is not None:
            ffn_input = _rms_norm(hidden, self.ffn_norm.weight, cfg.rms_norm_eps)
            hidden = hidden + self.ffn_down(nn.silu(self.ffn_up(ffn_input)))

        if not return_aux:
            return hidden, None
        router_activation_rate = mx.mean(route_mask)
        penalty = self.lambda_dual * mx.maximum(router_activation_rate - rho, 0.0)
        aux = {
            "router_activation_rate": router_activation_rate,
            "router_score_mean": mx.mean(scores),
            "lagrangian_loss": penalty,
            "final_attention": final_attention,
            "final_key_order": key_order,
            # Expose routing decisions' inputs for query-specific diagnostics.
            # These values are only consumed when callers request aux info.
            "router_magnitude": b_norm,
            "router_scores": scores,
            "sorted_router_scores": score_sorted,
            "router_threshold": tau,
            "active_threshold": active_threshold,
            "zone3_routing_policy": self.zone3_routing_policy,
            "predictive_router_scores": self.predictive_router_scores,
            "router_score_source": self.router_score_source,
            "mask_bos_attention": self.mask_bos_attention,
            "attention_gate_mean": mx.mean(attention_gate),
            "attention_gate_min": mx.min(attention_gate),
            "attention_gate_max": mx.max(attention_gate),
            "attention_gate_fraction_below_0_1": mx.mean(
                (attention_gate < 0.1).astype(mx.float32)
            ),
            "attention_gate_fraction_below_0_5": mx.mean(
                (attention_gate < 0.5).astype(mx.float32)
            ),
            "ssm_scale_mean": mx.mean(effective_ssm_scale),
            "ssm_scale_abs_mean": mx.mean(mx.abs(effective_ssm_scale)),
            "ssm_scale_std": mx.sqrt(
                mx.mean((effective_ssm_scale - mx.mean(effective_ssm_scale)) ** 2)
            ),
            "final_active_mask": _build_active_mask(
                score_sorted, key_order, length - 1, length,
                cfg.w_sink, cfg.w_nursery, cfg.k_max, active_threshold,
                admission_span=cfg.zone3_admission_span,
            )[:, 0, :],
        }
        if self.capture_attention_stats:
            aux["bos_attention_mass"] = mx.concatenate(
                bos_attention_chunks, axis=2
            )
        if self.capture_attention_weights:
            aux["attention_weights"] = mx.concatenate(
                attention_weight_chunks, axis=2
            )
        if self.capture_attention_importance:
            aux["attention_importance"] = mx.stop_gradient(teacher_importance)
        if self.capture_branch_stats:
            ssm_rms = mx.sqrt(mx.mean(y_ssm * y_ssm))
            aux["ssm_input_rms"] = mx.sqrt(mx.mean(x_norm * x_norm))
            aux["ssm_input_absmax"] = mx.max(mx.abs(x_norm))
            attention_rms = mx.sqrt(
                mx.mean(attention_contribution * attention_contribution)
            )
            aux["ssm_branch_rms"] = ssm_rms
            aux["attention_branch_rms"] = attention_rms
            aux["attention_raw_rms"] = mx.sqrt(mx.mean(y_attn * y_attn))
            aux["attention_gate_rms"] = mx.sqrt(
                mx.mean(attention_gate * attention_gate)
            )
            aux["q_projection_rms"] = mx.sqrt(mx.mean(q * q))
            aux["k_projection_rms"] = mx.sqrt(mx.mean(k_heads * k_heads))
            aux["q_projection_pre_qk_norm_rms"] = mx.sqrt(
                mx.mean(q_pre_qk_norm * q_pre_qk_norm)
            )
            aux["k_projection_pre_qk_norm_rms"] = mx.sqrt(
                mx.mean(k_pre_qk_norm * k_pre_qk_norm)
            )
            aux["v_projection_rms"] = mx.sqrt(mx.mean(v_heads * v_heads))
            aux["attended_value_rms"] = mx.sqrt(
                mx.mean(y_attn_heads * y_attn_heads)
            )
            aux["ssm_to_attention_branch_rms"] = ssm_rms / mx.maximum(
                attention_rms, 1e-12
            )
            attention_nonzero = mx.abs(attention_contribution) > 0.0
            addition_unchanged = hidden == residual_with_ssm
            aux["attention_nonzero_fraction"] = mx.mean(
                attention_nonzero.astype(mx.float32)
            )
            aux["attention_addition_rounded_away_fraction"] = mx.mean(
                (attention_nonzero & addition_unchanged).astype(mx.float32)
            )
            if ssm_stats is not None:
                aux.update(ssm_stats)
        if capture_attention_diagnostics:
            aux["residual_input_rms"] = mx.sqrt(mx.mean(x * x))
            aux["residual_after_ssm_rms"] = mx.sqrt(
                mx.mean(residual_with_ssm * residual_with_ssm)
            )
            aux["residual_after_attention_rms"] = mx.sqrt(
                mx.mean(hidden_after_attention * hidden_after_attention)
            )
            aux["residual_after_ffn_rms"] = mx.sqrt(mx.mean(hidden * hidden))
            aux["qk_logit_rms"] = mx.sqrt(
                qk_logit_sq_sum / mx.maximum(qk_logit_count, 1.0)
            )
            aux["qk_logit_absmax"] = qk_logit_absmax
            aux["attention_gate_values"] = attention_gate
            aux["attention_gate_pre_activation_values"] = (
                attention_gate_pre_activation
            )
            aux["attention_raw_values"] = y_attn
        if self.capture_dt_stats and ssm_stats is not None:
            aux.update({
                key: ssm_stats[key]
                for key in ("dt_precap_p99", "dt_precap_max", "dt_clip_count", "dt_element_count")
            })
        return hidden, aux


class StateRoute130MCausalLMMLX(nn.Module):
    """Complete MLX implementation of the configured 130M causal LM."""

    def __init__(
        self,
        config: Optional[StateRoute130MConfig] = None,
        query_chunk_size: int = 64,
        use_rope: bool = False,
        ssm_output_scale: float = 1.0,
        ssm_scale_init: Optional[float] = None,
        attention_gate_mode: str = "learned_sigmoid",
        attention_gate_constant: float = 1.0,
        predictive_router_scores: bool = False,
        router_score_source: str = "ssm_b_norm",
        zone3_routing_policy: str = "learned",
        capture_attention_stats: bool = False,
        capture_attention_weights: bool = False,
        capture_attention_importance: bool = False,
        route_ce_ste: bool = False,
        mask_bos_attention: bool = False,
        capture_branch_stats: bool = False,
        capture_dt_stats: bool = False,
        post_scan_rmsnorm: bool = False,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        self.config = config or StateRoute130MConfig()
        cfg = self.config
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_tokens.weight = mx.random.normal(self.embed_tokens.weight.shape) * 0.02
        self.layers = [
            StateRoute130MBlockMLX(
                cfg,
                query_chunk_size,
                use_rope=use_rope,
                qk_rms_norm=qk_rms_norm,
                ssm_output_scale=ssm_output_scale,
                ssm_scale_init=ssm_scale_init,
                attention_gate_mode=attention_gate_mode,
                attention_gate_constant=attention_gate_constant,
                predictive_router_scores=predictive_router_scores,
                router_score_source=router_score_source,
                zone3_routing_policy=zone3_routing_policy,
                capture_attention_stats=capture_attention_stats,
                capture_attention_weights=capture_attention_weights,
                capture_attention_importance=capture_attention_importance,
                capture_branch_stats=capture_branch_stats,
                capture_dt_stats=capture_dt_stats,
                post_scan_rmsnorm=post_scan_rmsnorm,
                route_ce_ste=route_ce_ste,
                mask_bos_attention=mask_bos_attention,
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        self.norm = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm.weight = mx.ones((cfg.d_model,))
        # Avoid registering a tied array under two module paths. MLX's tree
        # optimizer sees both paths as leaves, which can count/update a shared
        # array twice. The tied projection is computed directly in __call__.
        self.lm_head = None
        if not cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            _linear_init(self.lm_head)

    def num_parameters(self) -> int:
        from mlx.utils import tree_flatten

        return sum(int(value.size) for _, value in tree_flatten(self.trainable_parameters()))

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        labels=None,
        target_density: Optional[float] = None,
        return_aux_info: bool = False,
        attention_allow_mask=None,
        attention_force_mask=None,
        teacher_query_positions=None,
        teacher_importance_w_sink: Optional[int] = None,
        teacher_importance_w_nursery: Optional[int] = None,
        logits_positions=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length = hidden.shape[:2]
        layer_attention_masks = None
        layer_attention_force_masks = None
        if attention_allow_mask is not None:
            mask_shape = tuple(attention_allow_mask.shape)
            shared_shape = (batch, length, length)
            layered_shape = (len(self.layers), batch, length, length)
            if mask_shape == shared_shape:
                layer_attention_masks = [attention_allow_mask] * len(self.layers)
            elif mask_shape == layered_shape:
                layer_attention_masks = [
                    attention_allow_mask[layer_idx]
                    for layer_idx in range(len(self.layers))
                ]
            else:
                raise ValueError(
                    "attention_allow_mask must have shape [batch, length, length] "
                    "or [layers, batch, length, length]"
                )
        if attention_force_mask is not None:
            force_shape = tuple(attention_force_mask.shape)
            shared_shape = (batch, length, length)
            layered_shape = (len(self.layers), batch, length, length)
            if force_shape == shared_shape:
                layer_attention_force_masks = [attention_force_mask] * len(self.layers)
            elif force_shape == layered_shape:
                layer_attention_force_masks = [
                    attention_force_mask[layer_idx]
                    for layer_idx in range(len(self.layers))
                ]
            else:
                raise ValueError(
                    "attention_force_mask must have shape [batch, length, length] "
                    "or [layers, batch, length, length]"
                )
        aux_list = []
        for layer_idx, layer in enumerate(self.layers):
            layer_mask = (
                None if layer_attention_masks is None
                else layer_attention_masks[layer_idx]
            )
            layer_force_mask = (
                None if layer_attention_force_masks is None
                else layer_attention_force_masks[layer_idx]
            )
            hidden, aux = layer(
                hidden,
                target_density=target_density,
                return_aux=return_aux_info or labels is not None,
                attention_allow_mask=layer_mask,
                attention_force_mask=layer_force_mask,
                teacher_query_positions=teacher_query_positions,
                teacher_importance_w_sink=teacher_importance_w_sink,
                teacher_importance_w_nursery=teacher_importance_w_nursery,
            )
            if aux is not None:
                aux_list.append(aux)
        hidden = _rms_norm(hidden, self.norm.weight, self.config.rms_norm_eps)
        if logits_positions is not None:
            positions = mx.array(logits_positions, dtype=mx.int32)
            if len(positions.shape) != 2 or positions.shape[0] != hidden.shape[0]:
                raise ValueError("logits_positions must have shape [batch, selected_rows]")
            if positions.shape[1] < 1:
                raise ValueError("logits_positions must select at least one row")
            gather_indices = mx.broadcast_to(
                positions[:, :, None],
                (hidden.shape[0], positions.shape[1], hidden.shape[2]),
            )
            hidden = mx.take_along_axis(hidden, gather_indices, axis=1)
        logits = (
            mx.matmul(hidden, self.embed_tokens.weight.T)
            if self.config.tie_word_embeddings
            else self.lm_head(hidden)
        )
        if labels is None:
            return (logits, aux_list) if return_aux_info else logits

        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        safe_labels = mx.maximum(shift_labels, 0)
        log_norm = mx.logsumexp(shift_logits, axis=-1)
        target_logits = mx.take_along_axis(
            shift_logits, mx.stop_gradient(safe_labels[..., None]), axis=-1
        ).squeeze(-1)
        token_loss = mx.where(valid, log_norm - target_logits, 0.0)
        ce_loss = mx.sum(token_loss) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)
        routing_loss = sum((a["lagrangian_loss"] for a in aux_list), mx.array(0.0))
        loss = ce_loss + routing_loss
        return (logits, loss, aux_list) if return_aux_info else (logits, loss)

    def load_torch_state_dict(self, torch_model, strict: bool = True):
        """Load compatible PyTorch weights for numerical parity diagnostics."""
        weights = []
        for name, value in torch_model.state_dict().items():
            if name.endswith("lambda_dual"):
                continue
            if self.config.tie_word_embeddings and name == "lm_head.weight":
                continue
            array = value.detach().cpu().numpy()
            if name.endswith("conv1d.weight"):
                array = np.transpose(array, (0, 2, 1))
            weights.append((name, mx.array(np.ascontiguousarray(array))))
        self.load_weights(weights, strict=strict)
        return self


__all__ = [
    "Mamba2BlockSSDMLX",
    "StateRoute130MBlockMLX",
    "StateRoute130MCausalLMMLX",
]
