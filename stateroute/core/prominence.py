"""Offline bounded prominence helpers and the differentiable threshold mask."""

from typing import Optional, Tuple, Union
import torch
import torch.nn.functional as F


def directional_prominence(m_hat: torch.Tensor, half_w: int = 32) -> torch.Tensor:
    """
    Computes a bounded, two-sided directional prominence proxy over radius
    ``half_w``. This routine uses samples on both sides of each position, so it
    is not causal and is not exact global 0-D persistence. It is retained for
    offline analysis and legacy experiments; the causal model router uses EMA
    innovation scores instead.
    
    Elder Rule:
      A peak's prominence is measured relative to the highest saddle point connecting it
      to a strictly higher peak (or the window boundary if no higher peak exists).
      The valley search terminates immediately upon encountering a higher barrier peak.
    
    Args:
        m_hat: [B, L] normalized stationarity trajectory
        half_w: W // 2 (default: 32 for window W = 64)
    Returns:
        P: [B, L] bounded offline prominence proxy
    """
    B, L = m_hat.shape
    if L <= 2:
        return torch.zeros_like(m_hat)

    # 1. Strict local maximum check: slope tokens (monotonic transitions) have 0 prominence
    left_neighbor = F.pad(m_hat[:, :-1], (1, 0), mode="replicate")
    right_neighbor = F.pad(m_hat[:, 1:], (0, 1), mode="replicate")
    is_local_max = (m_hat >= left_neighbor) & (m_hat >= right_neighbor)

    # 2. Window expansion: pad m_hat by half_w on both sides
    padded = F.pad(m_hat, (half_w, half_w), mode="replicate")
    windows = padded.unfold(dimension=-1, size=2 * half_w + 1, step=1)  # [B, L, 2*half_w + 1]
    center = m_hat.unsqueeze(-1)  # [B, L, 1]

    # 3. Left valley search terminated at higher peaks
    left_wins = windows[:, :, :half_w + 1]  # [B, L, half_w + 1]
    left_rev = left_wins.flip(dims=[-1])    # index 0 is center, 1 is center-1, ...
    left_barriers = (left_rev > center).float()
    left_barrier_mask = torch.cumsum(left_barriers, dim=-1) > 0
    left_blocked = F.pad(left_barrier_mask[:, :, :-1], (1, 0), value=False)
    left_valid = torch.where(left_blocked, torch.tensor(float("inf"), device=m_hat.device), left_rev)
    min_left = torch.min(left_valid, dim=-1).values

    # 4. Right valley search terminated at higher peaks
    right_wins = windows[:, :, half_w:]     # [B, L, half_w + 1]
    right_barriers = (right_wins > center).float()
    right_barrier_mask = torch.cumsum(right_barriers, dim=-1) > 0
    right_blocked = F.pad(right_barrier_mask[:, :, :-1], (1, 0), value=False)
    right_valid = torch.where(right_blocked, torch.tensor(float("inf"), device=m_hat.device), right_wins)
    min_right = torch.min(right_valid, dim=-1).values

    # Elder Rule: bounding saddle is the maximum of the two bounding minima
    bounding_saddle = torch.maximum(min_left, min_right)
    raw_P = F.relu(m_hat - bounding_saddle)

    # Only local extrema possess topological prominence
    P = torch.where(is_local_max, raw_P, torch.zeros_like(raw_P))
    return P


def soft_prominence_mask(
    P: torch.Tensor,
    tau: Union[float, torch.Tensor] = 0.5,
    temp: float = 0.5,
    hard_forward: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Straight-through threshold mask (legacy function name).

    ``P`` is a generic nonnegative score; the current model passes causal EMA
    innovation, not topological prominence. The forward mask is
    ``1[P > tau]`` and the backward path uses a temperature-scaled sigmoid.
    
    Args:
        P: [B, L] score values
        tau: activation threshold
        temp: temperature for sigmoid relaxation
        hard_forward: if True, returns mu_hard on forward with mu_soft gradient
    Returns:
        mu: [B, L] routing mask
        mu_soft: [B, L] soft surrogate for Lagrangian loss
    """
    # Temperature-annealed sigmoid surrogate
    logits = (P - tau) / max(temp, 1e-4)
    mu_soft = torch.sigmoid(logits)

    if hard_forward:
        # STE trick: mu_hard - mu_soft.detach() + mu_soft
        # Forward evaluated as mu_hard; backward gradient is d(mu_soft)/dP
        mu_hard = (P > tau).to(P.dtype)
        mu = mu_hard - mu_soft.detach() + mu_soft
    else:
        mu = mu_soft

    return mu, mu_soft


def directional_prominence_mlx(m_hat, half_w: int = 32):
    """Lazily run the MLX offline prominence proxy when Metal is available.

    Keeping MLX imports inside this opt-in function lets the PyTorch package be
    imported in CPU/headless environments where MLX cannot create a device.
    """
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise RuntimeError("directional_prominence_mlx requires the MLX package") from exc

    B, L = m_hat.shape
    left_pad = mx.pad(
        mx.expand_dims(m_hat, axis=-1),
        [(0, 0), (half_w, 0), (0, 0)],
        mode="edge",
    )
    right_pad = mx.pad(
        mx.expand_dims(m_hat, axis=-1),
        [(0, 0), (0, half_w), (0, 0)],
        mode="edge",
    )

    K = half_w + 1
    left_slices = [left_pad[:, i : i + L, 0] for i in range(K)]
    min_left = left_slices[0]
    for s in left_slices[1:]:
        min_left = mx.minimum(min_left, s)

    right_slices = [right_pad[:, i : i + L, 0] for i in range(K)]
    min_right = right_slices[0]
    for s in right_slices[1:]:
        min_right = mx.minimum(min_right, s)

    return mx.maximum(m_hat - mx.maximum(min_left, min_right), 0.0)
