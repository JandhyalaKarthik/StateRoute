"""Offline prominence diagnostics and the differentiable threshold mask.

The exact monotonic-stack routine implements finite 0-D superlevel persistence
under its documented leftmost-elder tie convention. The bounded directional
and multiscale operators are two-sided approximations. None is used by the
causal model router, which thresholds the current EMA-normalized innovation.
"""

from typing import Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F


def directional_prominence(m_hat: torch.Tensor, half_w: int = 32) -> torch.Tensor:
    """
    Computes a bounded, two-sided directional prominence proxy over radius
    ``half_w``. It uses future samples within the window, so it is neither
    causal nor exact global 0-D persistence.

    Elder Rule:
      A local peak's persistence is measured relative to the highest saddle point
      connecting it to a strictly higher peak (or window boundary if no higher peak exists).
      The valley search terminates immediately upon encountering a higher barrier peak.

    Args:
        m_hat: [B, L] normalized stationarity trajectory
        half_w: window radius (half-width)
    Returns:
        P: [B, L] bounded offline prominence proxy
    """
    B, L = m_hat.shape
    if L <= 2:
        return torch.zeros_like(m_hat)

    # 1. Strict local maximum check: monotonic slopes must have 0 prominence
    left_neighbor = F.pad(m_hat[:, :-1], (1, 0), mode="replicate")
    right_neighbor = F.pad(m_hat[:, 1:], (0, 1), mode="replicate")
    is_local_max = (m_hat >= left_neighbor) & (m_hat >= right_neighbor)

    # 2. Window expansion: pad m_hat by half_w on both sides
    padded = F.pad(m_hat, (half_w, half_w), mode="replicate")
    windows = padded.unfold(dimension=-1, size=2 * half_w + 1, step=1)  # [B, L, 2*half_w + 1]
    center = m_hat.unsqueeze(-1)  # [B, L, 1]

    # 3. Left valley search terminated at higher peaks
    left_wins = windows[:, :, : half_w + 1]  # [B, L, half_w + 1]
    left_rev = left_wins.flip(dims=[-1])    # index 0 is center, 1 is center-1, ...
    left_barriers = (left_rev > center).float()
    left_barrier_mask = torch.cumsum(left_barriers, dim=-1) > 0
    left_blocked = F.pad(left_barrier_mask[:, :, :-1], (1, 0), value=False)
    left_valid = torch.where(
        left_blocked, torch.tensor(float("inf"), device=m_hat.device, dtype=m_hat.dtype), left_rev
    )
    min_left = torch.min(left_valid, dim=-1).values

    # 4. Right valley search terminated at higher peaks
    right_wins = windows[:, :, half_w:]     # [B, L, half_w + 1]
    right_barriers = (right_wins > center).float()
    right_barrier_mask = torch.cumsum(right_barriers, dim=-1) > 0
    right_blocked = F.pad(right_barrier_mask[:, :, :-1], (1, 0), value=False)
    right_valid = torch.where(
        right_blocked, torch.tensor(float("inf"), device=m_hat.device, dtype=m_hat.dtype), right_wins
    )
    min_right = torch.min(right_valid, dim=-1).values

    # Elder Rule: bounding saddle is the maximum of the two bounding valleys
    bounding_saddle = torch.maximum(min_left, min_right)
    raw_P = F.relu(m_hat - bounding_saddle)

    # Only local extrema possess topological prominence
    P = torch.where(is_local_max, raw_P, torch.zeros_like(raw_P))
    return P


def multiscale_directional_prominence(
    m_hat: torch.Tensor,
    scales: Sequence[int] = (8, 32, 128),
) -> torch.Tensor:
    """Maximum of several bounded two-sided prominence proxies.

    This offline sensitivity helper does not compute exact global persistence:
    the largest configured window can dominate and tied plateaus may be
    over-allocated. It is retained for comparisons and is not used by the
    causal model router.

    Args:
        m_hat: [B, L] normalized stationarity trajectory
        scales: tuple of half-widths (e.g. 8, 32, 128 for window sizes 16, 64, 256)
    Returns:
        P: [B, L] multi-scale envelope prominence
    """
    B, L = m_hat.shape
    if L <= 2:
        return torch.zeros_like(m_hat)

    # Filter out scales that exceed the sequence length to avoid excessive padding
    valid_scales = [w for w in scales if w > 0]
    if not valid_scales:
        valid_scales = [min(32, max(1, L // 2))]

    p_pyramid = []
    for half_w in valid_scales:
        # Effective half_w clamped to sequence length
        hw = min(half_w, max(1, L - 1))
        p_scale = directional_prominence(m_hat, half_w=hw)
        p_pyramid.append(p_scale)

    if len(p_pyramid) == 1:
        return p_pyramid[0]

    # Pointwise envelope of the configured bounded proxies.
    stacked = torch.stack(p_pyramid, dim=0) # [num_scales, B, L]
    return torch.max(stacked, dim=0).values


def exact_cartesian_elder_rule_persistence(
    m: Union[torch.Tensor, np.ndarray],
) -> Union[torch.Tensor, np.ndarray]:
    """
    Exact O(N) Cartesian Tree / Monotonic Stack Elder-Rule Pairing.
    
    Computes global 0-D persistent homology under descending superlevel set filtration:
      L_c = {t : m_t >= c}
    Every local peak births an H_0 connected component at birth = m_t.
    As threshold c sweeps downward, two components merge at the saddle point separating them.
    By the Elder Rule, the younger component dies at the higher of its two bounding saddles:
      saddle = max(min_left, min_right)
      P_t = max(0, m_t - saddle)
    
    Runs in O(N) time and O(N) space using two monotonic stack sweeps. Equal
    height plateaus use a leftmost-elder convention; the global maximum's
    finite lifetime is measured down to the global minimum. This is an offline
    diagnostic/reference operator. The causal model router uses the current
    EMA-normalized innovation instead, because exact persistence can depend on
    future samples.

    Args:
        m: 1D array or [B, L] tensor of stationarity values
    Returns:
        P: same type and shape as m, containing exact persistence
    """
    is_torch = isinstance(m, torch.Tensor)
    if is_torch:
        device = m.device
        dtype = m.dtype
        # NumPy does not support every Torch dtype (notably bfloat16). Convert
        # values to float64 before crossing the host boundary, then cast the
        # result back to the original Torch dtype below.
        m_np = m.detach().to(torch.float64).cpu().numpy()
    else:
        m_np = np.asarray(m)

    orig_shape = m_np.shape
    if m_np.ndim == 1:
        m_2d = m_np[np.newaxis, :]
    elif m_np.ndim == 2:
        m_2d = m_np
    else:
        m_2d = m_np.reshape(-1, orig_shape[-1])

    B, N = m_2d.shape
    P_2d = np.zeros_like(m_2d)

    for b in range(B):
        row = m_2d[b]
        if N <= 1:
            continue

        # 1. Left saddles: older elements on the left have row[j] >= row[i]
        # By Simulation of Simplicity tie-breaking, an equal element to the left is older,
        # so it acts as a left barrier peak and terminates the valley search.
        s_left = np.full(N, np.inf)
        has_left_higher = np.zeros(N, dtype=bool)
        stack = [] # stores (index, running_min)

        for i in range(N):
            cur_min = row[i]
            while stack and row[stack[-1][0]] < row[i]:
                idx, min_val = stack.pop()
                cur_min = min(cur_min, min_val)
            if stack:
                has_left_higher[i] = True
                s_left[i] = cur_min
            else:
                has_left_higher[i] = False
                s_left[i] = cur_min
            stack.append((i, cur_min))

        # 2. Right saddles: strictly higher elements on the right have row[j] > row[i]
        # Equal elements to the right are younger, so they do NOT act as right barriers.
        s_right = np.full(N, np.inf)
        has_right_higher = np.zeros(N, dtype=bool)
        stack = []

        for i in range(N - 1, -1, -1):
            cur_min = row[i]
            while stack and row[stack[-1][0]] <= row[i]:
                idx, min_val = stack.pop()
                cur_min = min(cur_min, min_val)
            if stack:
                has_right_higher[i] = True
                s_right[i] = cur_min
            else:
                has_right_higher[i] = False
                s_right[i] = cur_min
            stack.append((i, cur_min))

        glob_min = np.min(row)

        # 3. Elder Rule saddle resolution for each local maximum
        for i in range(N):
            is_peak = True
            if i > 0 and row[i] < row[i - 1]:
                is_peak = False
            if i < N - 1 and row[i] < row[i + 1]:
                is_peak = False
            if not is_peak:
                continue

            if not has_left_higher[i] and not has_right_higher[i]:
                # Global maximum: lives from its birth down to global minimum
                saddle = glob_min
            elif not has_left_higher[i]:
                saddle = s_right[i]
            elif not has_right_higher[i]:
                saddle = s_left[i]
            else:
                # Merges at the higher of the two saddles
                saddle = max(s_left[i], s_right[i])

            P_2d[b, i] = max(0.0, float(row[i] - saddle))

    result = P_2d.reshape(orig_shape)
    if is_torch:
        return torch.tensor(result, device=device, dtype=dtype)
    return result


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
    logits = (P - tau) / max(float(temp), 1e-4)
    mu_soft = torch.sigmoid(logits)

    if hard_forward:
        # STE: forward is discrete, backward is d(mu_soft)/dP
        mu_hard = (P > tau).to(P.dtype)
        mu = mu_hard - mu_soft.detach() + mu_soft
    else:
        mu = mu_soft

    return mu, mu_soft
