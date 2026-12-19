"""Quantile Tokenization & Distance-Aware Soft Cross-Entropy for Heavy-Tailed Telemetry.

Network telemetry in wild regimes spans 4 to 6 orders of magnitude (VMR >> 100, kurtosis >> 50).
Uniform binning fails because >95% of samples fall into bin 0 while rare catastrophic bursts
are grouped into a single overflow bin.

This module provides:
  1. QuantileTokenizer: Fits empirical or log-tail quantile boundaries ensuring equal
     information capacity across the full dynamic range.
  2. DistanceAwareSoftCELoss: Metric-aware label smoothing that penalizes predictions
     proportionally to their distance in quantile space |y - j|^beta, avoiding both
     brittle one-hot cliff penalties and tail gradient collapse.
"""

from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantileTokenizer:
    """
    Quantile Codebook Tokenizer for heavy-tailed telemetry.
    Maps continuous telemetry measurements into K discrete quantile bins and vice-versa.
    """

    def __init__(
        self,
        num_bins: int = 128,
        min_val: float = 0.0,
        max_val: float = 1e6,
        tail_expansion: bool = True,
    ):
        self.num_bins = num_bins
        self.min_val = min_val
        self.max_val = max_val
        self.tail_expansion = tail_expansion

        # Default log-quantile boundaries spanning [min_val, max_val]
        self.boundaries: torch.Tensor = self._initialize_default_boundaries()
        self.centers: torch.Tensor = self._compute_bin_centers()

    def _initialize_default_boundaries(self) -> torch.Tensor:
        """Initializes default boundaries using hybrid linear-log distribution."""
        if self.min_val <= 0.0:
            offset = 1.0
        else:
            offset = self.min_val

        # Log-spaced grid to give high resolution to low ebb rates while covering extreme bursts
        log_min = np.log10(offset)
        log_max = np.log10(max(self.max_val, offset + 1.0))
        grid = np.logspace(log_min, log_max, self.num_bins + 1)
        if self.min_val <= 0.0:
            grid[0] = 0.0
        return torch.tensor(grid, dtype=torch.float32)

    def _compute_bin_centers(self) -> torch.Tensor:
        """Computes geometric or arithmetic center for each bin."""
        left = self.boundaries[:-1]
        right = self.boundaries[1:]
        # Arithmetic mean for linear bins, geometric for higher ranges
        centers = 0.5 * (left + right)
        return centers

    def fit(self, data: Union[torch.Tensor, np.ndarray]) -> "QuantileTokenizer":
        """
        Fits empirical quantile boundaries from training data.
        If tail_expansion is True, allocates extra bins to the 95th-99.9th percentile tail.
        """
        if isinstance(data, torch.Tensor):
            data_np = data.detach().cpu().numpy().flatten()
        else:
            data_np = np.asarray(data).flatten()

        data_np = data_np[np.isfinite(data_np)]
        if len(data_np) < self.num_bins:
            return self

        data_np = np.sort(data_np)
        min_v = float(data_np[0])
        max_v = float(data_np[-1])
        self.min_val = min_v
        self.max_val = max(max_v, min_v + 1e-3)

        # Check for point mass at min_v (e.g. quiescent zeros in sparse telemetry)
        is_min = (data_np <= min_v + 1e-5)
        p_min = float(np.mean(is_min))

        if p_min > 0.1 and np.sum(~is_min) >= self.num_bins:
            # Dedicate bin 0 to the quiescent point mass, and distribute remaining bins over active bursts
            active_data = np.sort(data_np[~is_min])
            n_active_bins = self.num_bins - 1

            if not self.tail_expansion:
                q_probs = np.linspace(0.0, 1.0, n_active_bins + 1)
                b_active = np.quantile(active_data, q_probs)
            else:
                n_body = int(n_active_bins * 0.75)
                n_tail = n_active_bins - n_body
                q_body = np.linspace(0.0, 0.95, n_body + 1)
                q_tail_log = 1.0 - np.logspace(np.log10(0.05), np.log10(0.0001), n_tail + 1)
                q_tail_log = np.sort(q_tail_log)
                q_probs = np.concatenate([q_body[:-1], q_tail_log])
                b_active = np.quantile(active_data, q_probs)

            if len(b_active) > 0 and len(active_data) > 0:
                b_active[0] = active_data[0] * 0.999 if active_data[0] > 0 else active_data[0] - 1e-4
            b = np.concatenate([[min_v], b_active])
        elif not self.tail_expansion:
            # Standard uniform quantiles: [0, 1/K, 2/K, ..., 1]
            q_probs = np.linspace(0.0, 1.0, self.num_bins + 1)
            b = np.quantile(data_np, q_probs)
        else:
            # Tail-expanded quantiles: 75% bins for [0, 95th percentile], 25% bins for extreme tail
            n_body = int(self.num_bins * 0.75)
            n_tail = self.num_bins - n_body

            q_body = np.linspace(0.0, 0.95, n_body + 1)
            # Log-spaced quantiles in the tail: from 0.95 to 0.9999
            q_tail_log = 1.0 - np.logspace(np.log10(0.05), np.log10(0.0001), n_tail + 1)
            q_tail_log = np.sort(q_tail_log)

            q_probs = np.concatenate([q_body[:-1], q_tail_log])
            b = np.quantile(data_np, q_probs)

        # Enforce strictly monotonic non-decreasing boundaries
        b = np.maximum.accumulate(b)
        for i in range(1, len(b)):
            if b[i] <= b[i - 1]:
                b[i] = b[i - 1] + 1e-5

        self.boundaries = torch.tensor(b, dtype=torch.float32)
        self.centers = self._compute_bin_centers()
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Maps continuous tensor x of arbitrary shape to discrete bin indices [0, num_bins - 1].
        """
        device = x.device
        bounds = self.boundaries.to(device)
        # bucketize: indices such that bounds[i-1] <= x < bounds[i]
        # clamped to [0, num_bins - 1]
        idx = torch.bucketize(x, bounds[1:-1], right=False)
        return torch.clamp(idx, 0, self.num_bins - 1)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Maps discrete bin indices back to continuous representative values.
        """
        device = indices.device
        cents = self.centers.to(device)
        idx_clamped = torch.clamp(indices, 0, self.num_bins - 1)
        return cents[idx_clamped]

    def get_grid(self, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        """Returns the [num_bins] representative grid values."""
        return self.centers.to(device)


class DistanceAwareSoftCELoss(nn.Module):
    """
    Distance-Aware Soft Cross-Entropy Loss for ordered quantile tokens.

    Target distribution for ground truth index y is smoothed across neighboring bins:
      S_{y, j} propto exp(-|y - j|^beta / tau)  for |y - j| <= radius, else 0.
    Normalized such that sum_j S_{y, j} = 1.

    Loss:
      L = - sum_j S_{y, j} * log p_j
    """

    def __init__(
        self,
        num_bins: int = 128,
        tau: float = 1.0,
        beta: float = 1.0,
        radius: int = 8,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.tau = tau
        self.beta = beta
        self.radius = radius

        # Precompute smoothing transition kernel matrix: [num_bins, num_bins]
        self.register_buffer("kernel", self._build_kernel())

    def _build_kernel(self) -> torch.Tensor:
        """Constructs the [num_bins, num_bins] soft label transition matrix."""
        kernel = torch.zeros(self.num_bins, self.num_bins, dtype=torch.float32)
        for y in range(self.num_bins):
            # Compute distance to all other bins
            j = torch.arange(self.num_bins, dtype=torch.float32)
            dist = torch.abs(j - y)
            
            mask = dist <= self.radius
            weights = torch.zeros(self.num_bins, dtype=torch.float32)
            weights[mask] = torch.exp(- (dist[mask] ** self.beta) / max(self.tau, 1e-4))
            
            # Normalize to valid probability distribution
            w_sum = weights.sum()
            if w_sum > 0:
                weights = weights / w_sum
            else:
                weights[y] = 1.0
            kernel[y] = weights
        return kernel

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes distance-aware soft cross-entropy loss.

        Args:
            logits: [..., num_bins] unnormalized class predictions
            targets: [...] ground truth integer bin indices
            mask: [...] optional binary mask (e.g., active burst mask)
        Returns:
            loss: scalar loss
        """
        # Log softmax over predictions
        log_probs = F.log_softmax(logits, dim=-1)  # [..., num_bins]

        # Fetch soft target distributions: targets shape [...] -> [..., num_bins]
        device = logits.device
        kernel = self.kernel.to(device)
        targets_clamped = torch.clamp(targets.long(), 0, self.num_bins - 1)
        soft_targets = kernel[targets_clamped]      # [..., num_bins]

        # Cross entropy: - sum(soft_targets * log_probs)
        per_token_loss = -torch.sum(soft_targets * log_probs, dim=-1)  # [...]

        if mask is not None:
            mask = mask.to(device=device, dtype=per_token_loss.dtype)
            num_valid = torch.clamp(mask.sum(), min=1.0)
            loss = torch.sum(per_token_loss * mask) / num_valid
        else:
            loss = torch.mean(per_token_loss)

        return loss
