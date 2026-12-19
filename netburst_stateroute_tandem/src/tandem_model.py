"""End-to-End Unified NetBurst + StateRoute Tandem Model.

Unifies:
  1. StateRoute 0-D Persistent Homology Eventizer (scale-invariant superlevel filtration & Elder Rule)
  2. Continuous Mamba-2 State Space Duality (SSD) backbone (O(1) ebb tracking, zero KV allocation)
  3. Sparse Three-Zone Memory Hierarchy (Sinks, Nursery, Tenured Eidetic Bursts)
  4. Decoupled Twin-Head Projections (Inter-Burst Gap timing vs. Burst Intensity magnitude)
  5. Quantile Tokenization & Distance-Aware Soft Cross-Entropy
"""

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from netburst_stateroute_tandem.src.config import NetBurstStateRouteConfig
from netburst_stateroute_tandem.src.persistent_homology_eventizer import StateRouteEventizer
from netburst_stateroute_tandem.src.mamba2_continuous_ssm import ContinuousMamba2SSM
from netburst_stateroute_tandem.src.twin_head_projection import TwinHeadProjection
from netburst_stateroute_tandem.src.quantile_tokenization import QuantileTokenizer, DistanceAwareSoftCELoss
from netburst_stateroute_tandem.src.three_zone_burst_cache import ThreeZoneBurstCache, SparseThreeZoneAttention


class NetBurstStateRouteTandemModel(nn.Module):
    """
    Unified NetBurst + StateRoute Tandem Model.
    """

    def __init__(self, config: NetBurstStateRouteConfig):
        super().__init__()
        self.config = config

        # --- 1. Telemetry Input Embedder ---
        self.input_proj = nn.Linear(config.feature_dim, config.d_model)
        self.input_norm = nn.LayerNorm(config.d_model)

        # --- 2. StateRoute 0-D Persistent Homology Eventizer ---
        self.eventizer = StateRouteEventizer(
            pyramid_scales=config.pyramid_scales,
            tau_topo=config.tau_topo,
            relative_persistence=config.relative_persistence,
            block_size=config.block_size,
            temp=config.temp,
            baseline_window=config.baseline_window,
        )

        # --- 3. Continuous Mamba-2 SSM Backbone Layers ---
        self.ssm_layers = nn.ModuleList([
            ContinuousMamba2SSM(
                d_model=config.d_model,
                d_state=config.d_state,
                num_heads=config.num_heads,
                head_dim=config.d_head,
                d_conv=config.d_conv,
                expand=config.expand,
                chunk_size=config.chunk_size,
            )
            for _ in range(config.num_layers)
        ])
        self.ssm_norms = nn.ModuleList([
            nn.LayerNorm(config.d_model) for _ in range(config.num_layers)
        ])

        # --- 4. Sparse Three-Zone Attention Layer ---
        self.attn_layer = SparseThreeZoneAttention(
            d_model=config.d_model,
            num_heads=config.num_heads,
            head_dim=config.d_head,
            dropout=config.dropout,
        )
        self.attn_norm = nn.LayerNorm(config.d_model)

        # --- 5. Decoupled Twin-Head Projections ---
        self.twin_head = TwinHeadProjection(
            d_model=config.d_model,
            num_timing_bins=config.num_timing_bins,
            num_magnitude_bins=config.num_magnitude_bins,
            mlp_ratio=config.mlp_ratio,
            dropout=config.dropout,
        )

        # --- 6. Quantile Codebooks & Losses ---
        self.mag_tokenizer = QuantileTokenizer(
            num_bins=config.num_magnitude_bins,
            min_val=config.magnitude_min,
            max_val=config.magnitude_max,
            tail_expansion=True,
        )
        self.time_tokenizer = QuantileTokenizer(
            num_bins=config.num_timing_bins,
            min_val=config.timing_min,
            max_val=config.timing_max,
            tail_expansion=False,
        )

        self.mag_loss_fn = DistanceAwareSoftCELoss(
            num_bins=config.num_magnitude_bins,
            tau=config.soft_ce_tau,
            beta=config.soft_ce_power,
            radius=config.soft_ce_radius,
        )
        self.time_loss_fn = DistanceAwareSoftCELoss(
            num_bins=config.num_timing_bins,
            tau=config.soft_ce_tau,
            beta=config.soft_ce_power,
            radius=config.soft_ce_radius,
        )

    def forward(
        self,
        x: torch.Tensor,
        use_exact_inference: bool = False,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Full sequence forward pass.

        Args:
            x: [B, L] or [B, L, feature_dim] input telemetry rates
            use_exact_inference: if True, runs exact Cartesian Elder Rule
            return_aux: return auxiliary telemetry (prominence, burst mask, density)
        Returns:
            timing_logits: [B, L, num_timing_bins]
            magnitude_logits: [B, L, num_magnitude_bins]
            aux: auxiliary diagnostic dict
        """
        if x.ndim == 2:
            x_feat = x.unsqueeze(-1)
            x_raw = x
        else:
            x_feat = x
            x_raw = x[:, :, 0]

        B_sz, L, _ = x_feat.shape

        # 1. Input embedding
        h = self.input_proj(x_feat)
        h = self.input_norm(h)

        # 2. StateRoute 0-D persistent homology eventizer
        burst_mask, prominence, rel_prom = self.eventizer(x_raw, use_exact_inference=use_exact_inference)

        # 3. Continuous Mamba-2 SSM streaming backbone
        for ssm, norm in zip(self.ssm_layers, self.ssm_norms):
            ssm_out, _, _ = ssm(norm(h))
            h = h + ssm_out

        # 4. Sparse Three-Zone Attention (burst positions interact across sequence)
        attn_out = self.attn_layer(
            self.attn_norm(h),
            burst_mask=burst_mask,
            w_sink=self.config.w_sink,
            w_nursery=self.config.w_nursery,
        )
        h = h + attn_out

        # 5. Decoupled Twin-Head Projections
        timing_logits, magnitude_logits = self.twin_head(h)

        aux = None
        if return_aux:
            aux = {
                "burst_mask": burst_mask,
                "prominence": prominence,
                "rel_prominence": rel_prom,
                "burst_density": burst_mask.mean().item(),
                "ebb_ratio": 1.0 - burst_mask.mean().item(),
            }

        return timing_logits, magnitude_logits, aux

    def compute_loss(
        self,
        timing_logits: torch.Tensor,
        magnitude_logits: torch.Tensor,
        target_values: torch.Tensor,
        target_ibg: torch.Tensor,
        burst_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Computes the decoupled twin-head training loss with distance-aware soft CE.

        Args:
            timing_logits: [B, L, num_timing_bins]
            magnitude_logits: [B, L, num_magnitude_bins]
            target_values: [B, L] continuous burst intensities
            target_ibg: [B, L] continuous inter-burst gaps
            burst_mask: [B, L] optional burst weighting mask
        Returns:
            dict of losses (total_loss, timing_loss, magnitude_loss)
        """
        device = timing_logits.device

        # Quantile tokenize targets into discrete bins
        target_mag_tokens = self.mag_tokenizer.encode(target_values.to(device))
        target_time_tokens = self.time_tokenizer.encode(target_ibg.to(device))

        # Magnitude loss with distance-aware soft CE
        mag_loss = self.mag_loss_fn(magnitude_logits, target_mag_tokens, mask=burst_mask)

        # Timing loss with distance-aware soft CE
        time_loss = self.time_loss_fn(timing_logits, target_time_tokens, mask=burst_mask)

        # Sparsity penalty via Straight-Through Estimator to regulate burst density
        if burst_mask is not None:
            actual_density = burst_mask.mean()
            sparsity_violation = F.relu(actual_density - self.config.target_density)
            sparsity_loss = 2.0 * sparsity_violation
        else:
            sparsity_loss = torch.tensor(0.0, device=device)

        total_loss = (
            self.config.timing_loss_weight * time_loss
            + self.config.magnitude_loss_weight * mag_loss
            + sparsity_loss
        )

        return {
            "total_loss": total_loss,
            "magnitude_loss": mag_loss,
            "timing_loss": time_loss,
            "sparsity_loss": sparsity_loss,
        }

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: torch.device = torch.device("cpu"),
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[list, list, ThreeZoneBurstCache]:
        """
        Initializes streaming inference state.
        """
        if dtype is None:
            try:
                dtype = next(self.parameters()).dtype
            except StopIteration:
                dtype = torch.float32

        ssm_states = [
            torch.zeros(
                batch_size,
                self.config.num_heads,
                self.config.d_head,
                self.config.d_state,
                device=device,
                dtype=dtype,
            )
            for _ in range(self.config.num_layers)
        ]
        conv_states = [
            torch.zeros(
                batch_size,
                self.config.d_inner,
                self.config.d_conv - 1,
                device=device,
                dtype=dtype,
            )
            for _ in range(self.config.num_layers)
        ]
        cache = ThreeZoneBurstCache(
            w_sink=self.config.w_sink,
            w_nursery=self.config.w_nursery,
            k_max=self.config.k_max,
            num_heads=self.config.num_heads,
            head_dim=self.config.d_head,
            device=device,
            dtype=dtype,
        )
        return ssm_states, conv_states, cache

    def step(
        self,
        x_t: torch.Tensor,
        ssm_states: list,
        conv_states: list,
        cache: ThreeZoneBurstCache,
        is_burst_t: Optional[torch.Tensor] = None,
        eventizer_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, list, list]:
        """
        O(1) Step-by-step causal autoregressive streaming step with Ebb Zero-Allocation.

        Args:
            x_t: [B, 1] or [B, 1, feature_dim] current single-step telemetry value
            ssm_states: list of SSM states per layer
            conv_states: list of conv states per layer
            cache: ThreeZoneBurstCache
            is_burst_t: [B, 1] burst indicator (if None, dynamically computed via StateRouteEventizer.step)
            eventizer_buffer: [B, W] rolling history buffer for online scale-invariant eventizer
        Returns:
            timing_logits_t: [B, 1, num_timing_bins]
            magnitude_logits_t: [B, 1, num_magnitude_bins]
            next_ssm_states: updated SSM states
            next_conv_states: updated conv states
        """
        if x_t.ndim == 2:
            x_feat = x_t.unsqueeze(-1)
            x_raw = x_t
        elif x_t.ndim == 1:
            x_feat = x_t.unsqueeze(-1).unsqueeze(-1)
            x_raw = x_t.unsqueeze(-1)
        else:
            x_feat = x_t
            x_raw = x_t[:, :, 0]

        if is_burst_t is None:
            # Scale-invariant online StateRoute eventization over rolling history without static thresholds
            buf = eventizer_buffer or getattr(cache, "eventizer_buffer", None)
            is_burst_t, _, new_buf = self.eventizer.step(x_raw, buf)
            cache.eventizer_buffer = new_buf

        # 1. Project input
        h_t = self.input_proj(x_feat)
        h_t = self.input_norm(h_t)

        # 2. Continuous SSM step (O(1) update, constant memory footprint)
        next_ssm_states = []
        next_conv_states = []
        for ssm, norm, s_state, c_state in zip(
            self.ssm_layers, self.ssm_norms, ssm_states, conv_states
        ):
            y_ssm, n_state, nc_state = ssm.step(norm(h_t), s_state, c_state)
            h_t = h_t + y_ssm
            next_ssm_states.append(n_state)
            next_conv_states.append(nc_state)

        # 3. Sparse Three-Zone Attention step (Ebb tokens bypass Zone 3!)
        h_norm = self.attn_norm(h_t)
        attn_out = self.attn_layer.step(h_norm, cache, is_burst=is_burst_t)
        h_t = h_t + attn_out

        # 4. Decoupled Twin Head Projections
        timing_logits, magnitude_logits = self.twin_head(h_t)

        return timing_logits, magnitude_logits, next_ssm_states, next_conv_states
