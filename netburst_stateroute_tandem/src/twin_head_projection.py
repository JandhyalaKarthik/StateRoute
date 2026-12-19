"""Decoupled Twin-Head Projection Architecture for NetBurst + StateRoute Tandem.

Eliminates negative transfer and gradient interference between orthogonal telemetry dynamics:
  1. Inter-Burst Gap (IBG) Timing Head (Delta t): Models the temporal arrival distribution
     (Weibull / Pareto / Poisson inter-event intervals).
  2. Burst Intensity (BI) Magnitude Head: Models the power-law heavy-tailed volume, peak rate,
     and packet train amplitude.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwinHeadProjection(nn.Module):
    """
    Decoupled Twin-Head Projection:
      - Head 1: IBG Timing Head -> Logits over timing quantiles (or continuous Delta t)
      - Head 2: BI Magnitude Head -> Logits over magnitude quantiles (with distance-aware CE)
    """

    def __init__(
        self,
        d_model: int = 256,
        num_timing_bins: int = 64,
        num_magnitude_bins: int = 128,
        mlp_ratio: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_timing_bins = num_timing_bins
        self.num_magnitude_bins = num_magnitude_bins
        d_intermediate = d_model * mlp_ratio

        # --- 1. Timing Head (IBG / Delta t) ---
        self.timing_norm = nn.LayerNorm(d_model)
        self.timing_mlp = nn.Sequential(
            nn.Linear(d_model, d_intermediate),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_intermediate, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_timing_bins),
        )

        # --- 2. Magnitude Head (Burst Intensity BI) ---
        self.magnitude_norm = nn.LayerNorm(d_model)
        self.magnitude_mlp = nn.Sequential(
            nn.Linear(d_model, d_intermediate),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_intermediate, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_magnitude_bins),
        )

    def forward(
        self,
        h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass over latent representations h [B, L, d_model].

        Returns:
            timing_logits: [B, L, num_timing_bins]
            magnitude_logits: [B, L, num_magnitude_bins]
        """
        # Timing projection
        h_time = self.timing_norm(h)
        timing_logits = self.timing_mlp(h_time)

        # Magnitude projection
        h_mag = self.magnitude_norm(h)
        magnitude_logits = self.magnitude_mlp(h_mag)

        return timing_logits, magnitude_logits

    def predict_expected_values(
        self,
        timing_logits: torch.Tensor,
        magnitude_logits: torch.Tensor,
        timing_grid: torch.Tensor,
        magnitude_grid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes expected continuous values using softmax probabilities:
          E[y] = sum_k p_k * grid_k

        Args:
            timing_logits: [B, L, num_timing_bins]
            magnitude_logits: [B, L, num_magnitude_bins]
            timing_grid: [num_timing_bins] continuous representative values per bin
            magnitude_grid: [num_magnitude_bins] continuous representative values per bin
        Returns:
            expected_timing: [B, L]
            expected_magnitude: [B, L]
        """
        p_time = F.softmax(timing_logits, dim=-1)
        p_mag = F.softmax(magnitude_logits, dim=-1)

        expected_timing = torch.sum(p_time * timing_grid.view(1, 1, -1), dim=-1)
        expected_magnitude = torch.sum(p_mag * magnitude_grid.view(1, 1, -1), dim=-1)

        return expected_timing, expected_magnitude
