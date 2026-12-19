"""0-D Persistent Homology Burst Eventizer for NetBurst + StateRoute Tandem.

Replaces NetBurst's heuristic static threshold (T_act) with topological superlevel
set filtration and the Elder Rule.

Key Innovations:
  1. Scale-Invariance: Computes topological lifetime P_t = max(0, x_t - saddle_t),
     rendering burst detection invariant to baseline drift, diurnal cycles, and
     varying link capacities.
  2. Multi-Scale Pyramid: Multi-scale directional pooling (W in {8, 32, 128}) during
     training prevents plateau erasure and maintains differentiable STE gradients.
  3. Exact Cartesian Monotonic Stack: O(N) elder-rule pairing for exact inference.
  4. Morse Watershed Dilation: Causal forward dilation (+K steps) captures the full
     burst envelope (packet cascade and queue drainage), not just an isolated impulse.
"""

from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_robust_differenced_sigma(
    x: torch.Tensor,
    min_sigma: float = 1e-5,
    zero_inflation_quantile: float = 0.20,
) -> torch.Tensor:
    """
    Computes scale-invariant robust noise floor sigma_hat via differenced MAD.

    Differencing cancels arbitrary baseline offsets and diurnal drift:
      diff_t = x_t - x_{t-1}
    In sparse intermittent network telemetry (>90% idle time), diff has a heavy point
    mass at 0.0, causing raw MAD to collapse to 0.0. To prevent false-positive explosion
    on microscopic 1-packet noise, we evaluate the non-zero transition quantile
    (default: 20th percentile, q=0.20) when zero-inflation is detected.

    Args:
        x: [B, L] telemetry intensity tensor
        min_sigma: floor threshold to prevent division by zero
        zero_inflation_quantile: quantile in (0, 1) for noise isolation (default: 0.20)
    Returns:
        robust_sigmas: [B, 1] scale-invariant noise floor estimates
    """
    if zero_inflation_quantile <= 0.0 or zero_inflation_quantile >= 1.0:
        raise ValueError(
            f"zero_inflation_quantile must be in (0, 1), got {zero_inflation_quantile}"
        )

    B, L = x.shape
    if L <= 4:
        return torch.ones(B, 1, device=x.device, dtype=x.dtype)

    diff = x[:, 1:] - x[:, :-1]
    med_diff = torch.median(diff, dim=-1, keepdim=True).values
    abs_diff = torch.abs(diff - med_diff)
    mad = torch.median(abs_diff, dim=-1, keepdim=True).values

    robust_sigmas = []
    for b in range(B):
        m = mad[b, 0].item()
        if m < 1e-4:
            # Zero-inflation detected (>50% identical consecutive values)
            nz = abs_diff[b][abs_diff[b] > 1e-5]
            if len(nz) > 0:
                # In zero-inflated telemetry, non-zero transitions contain both noise and burst jumps.
                # The noise floor sits at the lower quantile (e.g. 20th percentile) of non-zero transitions.
                q_idx = max(0, min(len(nz) - 1, int(len(nz) * zero_inflation_quantile)))
                m = torch.kthvalue(nz, q_idx + 1).values.item()
            else:
                m = 1.0
        sigma = max(min_sigma, (1.4826 * m) / 1.4142)
        robust_sigmas.append(sigma)

    return torch.tensor(robust_sigmas, device=x.device, dtype=x.dtype).unsqueeze(-1)


def exact_cartesian_elder_rule_persistence(
    x: Union[torch.Tensor, np.ndarray]
) -> torch.Tensor:
    """
    Exact O(N) Cartesian / Monotonic Stack Elder-Rule 0-D Persistent Homology.

    In superlevel-set filtration, connected components of {t : x_t >= alpha} are born
    at local maxima as alpha decreases from +inf to -inf. When two components merge at a
    saddle point (local minimum), the younger (lower) component dies (Elder Rule).

    Runs in strictly O(N) time using two monotonic stack sweeps with Simulation of
    Simplicity tie-breaking.

    Args:
        x: [B, L] or [L] telemetry trajectory
    Returns:
        P: exact 0-D persistence prominence values
    """
    is_tensor = isinstance(x, torch.Tensor)
    if is_tensor:
        orig_device = x.device
        orig_dtype = x.dtype
        x_np = x.detach().cpu().numpy()
    else:
        x_np = np.asarray(x)

    orig_shape = x_np.shape
    if x_np.ndim == 1:
        x_2d = x_np[np.newaxis, :]
    elif x_np.ndim == 2:
        x_2d = x_np
    else:
        x_2d = x_np.reshape(-1, orig_shape[-1])

    B, N = x_2d.shape
    P_2d = np.zeros_like(x_2d, dtype=np.float32)

    for b in range(B):
        row = x_2d[b].astype(np.float64)
        if N <= 1:
            continue

        # 1. Left saddles: older elements on the left have row[j] >= row[i]
        # By Simulation of Simplicity tie-breaking, an equal element to the left is older,
        # so it acts as a left barrier peak and terminates the valley search.
        s_left = np.full(N, np.inf)
        has_left_higher = np.zeros(N, dtype=bool)
        stack = []  # stores (index, running_min)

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
                # Merges at the higher of the two bounding saddles
                saddle = max(s_left[i], s_right[i])

            P_2d[b, i] = max(0.0, float(row[i] - saddle))

    result = P_2d.reshape(orig_shape)
    res = torch.from_numpy(result)
    if is_tensor:
        res = res.to(device=orig_device, dtype=orig_dtype)
    return res


def directional_prominence(
    x: torch.Tensor,
    half_w: int = 16,
) -> torch.Tensor:
    """
    Computes 0-D topological persistence prominence over sliding window W = 2 * half_w
    strictly enforcing the Elder Rule and local extremum conditions.

    Args:
        x: [B, L] or [L] normalized telemetry trajectory
        half_w: window radius (half-width)
    Returns:
        P: [B, L] or [L] 0-D persistence prominence values
    """
    was_1d = False
    if x.ndim == 1:
        x = x.unsqueeze(0)
        was_1d = True

    B, L = x.shape
    if L <= 2:
        res = torch.zeros_like(x)
        return res.squeeze(0) if was_1d else res

    # 1. Local maximum check
    left_neighbor = F.pad(x[:, :-1], (1, 0), mode="replicate")
    right_neighbor = F.pad(x[:, 1:], (0, 1), mode="replicate")
    is_local_max = (x >= left_neighbor) & (x >= right_neighbor)

    # 2. Window unfold
    padded = F.pad(x, (half_w, half_w), mode="replicate")
    windows = padded.unfold(dimension=-1, size=2 * half_w + 1, step=1)  # [B, L, 2*half_w + 1]
    center = x.unsqueeze(-1)  # [B, L, 1]

    # 3. Left valley search terminated at higher peaks
    left_wins = windows[:, :, : half_w + 1]
    left_rev = left_wins.flip(dims=[-1])  # 0 is center, 1 is center-1, ...
    left_barriers = (left_rev > center).float()
    left_barrier_mask = torch.cumsum(left_barriers, dim=-1) > 0
    left_blocked = F.pad(left_barrier_mask[:, :, :-1], (1, 0), value=False)
    left_valid = torch.where(
        left_blocked, torch.tensor(float("inf"), device=x.device, dtype=x.dtype), left_rev
    )
    min_left = torch.min(left_valid, dim=-1).values

    # 4. Right valley search terminated at higher peaks
    right_wins = windows[:, :, half_w:]
    right_barriers = (right_wins > center).float()
    right_barrier_mask = torch.cumsum(right_barriers, dim=-1) > 0
    right_blocked = F.pad(right_barrier_mask[:, :, :-1], (1, 0), value=False)
    right_valid = torch.where(
        right_blocked, torch.tensor(float("inf"), device=x.device, dtype=x.dtype), right_wins
    )
    min_right = torch.min(right_valid, dim=-1).values

    # Elder Rule: bounding saddle is the maximum of the two bounding valleys
    bounding_saddle = torch.maximum(min_left, min_right)
    raw_P = F.relu(x - bounding_saddle)

    P = torch.where(is_local_max, raw_P, torch.zeros_like(raw_P))
    return P.squeeze(0) if was_1d else P


def multiscale_directional_prominence(
    x: torch.Tensor,
    scales: Sequence[int] = (4, 16, 64),
) -> torch.Tensor:
    """
    Multi-Scale Pyramid of Directional Pools (W in {8, 32, 128}).

    Addresses single-window plateau erasure: wide sustained bursts appear flat inside
    small windows (half_w=4). By computing the envelope across dyadic window radii,
    both micro-spikes and sustained multi-step burst plateaus produce robust topological signals.

    Args:
        x: [B, L] or [L] normalized telemetry trajectory
        scales: sequence of half-widths
    Returns:
        P_multi: [B, L] or [L] multi-scale envelope prominence
    """
    was_1d = False
    if x.ndim == 1:
        x = x.unsqueeze(0)
        was_1d = True

    B, L = x.shape
    if L <= 2:
        res = torch.zeros_like(x)
        return res.squeeze(0) if was_1d else res

    valid_scales = [s for s in scales if s < L]
    if not valid_scales:
        valid_scales = [max(1, L // 4)]

    prominences = []
    for s in valid_scales:
        p_s = directional_prominence(x, half_w=s)
        prominences.append(p_s)

    P_stack = torch.stack(prominences, dim=-1)  # [B, L, S]
    P_multi = torch.max(P_stack, dim=-1).values # [B, L]
    return P_multi.squeeze(0) if was_1d else P_multi


def causal_forward_dilation(
    mu: torch.Tensor,
    block_size: int = 8,
) -> torch.Tensor:
    """
    Morse Watershed Causal Forward-Dilation.

    Dilates active burst apexes forward by +block_size steps. In network telemetry,
    an initial traffic spike is immediately followed by queue accumulation, packet drains,
    and protocol retransmissions. Causal dilation ensures the entire Morse basin is retained.

    Args:
        mu: [B, L] or [L] burst activation mask
        block_size: forward-dilation window
    Returns:
        mu_dilated: [B, L] or [L] dilated mask
    """
    was_1d = False
    if mu.ndim == 1:
        mu = mu.unsqueeze(0)
        was_1d = True

    B, L = mu.shape
    if block_size <= 1:
        return mu.squeeze(0) if was_1d else mu

    mu_4d = mu.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, L]
    padded = F.pad(mu_4d, (block_size - 1, 0), mode="constant", value=0.0)
    dilated_4d = F.max_pool2d(padded, kernel_size=(1, block_size), stride=(1, 1))
    res = dilated_4d.squeeze(1).squeeze(1)
    return res.squeeze(0) if was_1d else res


class StateRouteEventizer(nn.Module):
    """
    0-D Persistent Homology Burst Eventizer with Scale-Invariant Filtration.

    Replaces NetBurst's brittle static threshold T_act with topological prominence
    and the Elder Rule, operating adaptively across dynamic range variations, diurnal
    shifts, and multi-gigabit link capacities.
    """

    def __init__(
        self,
        pyramid_scales: Sequence[int] = (4, 16, 64),
        tau_topo: float = 6.0,
        relative_persistence: bool = True,
        block_size: int = 8,
        temp: float = 0.5,
        baseline_window: int = 32,
    ):
        super().__init__()
        self.pyramid_scales = list(pyramid_scales)
        self.tau_topo = tau_topo
        self.relative_persistence = relative_persistence
        self.block_size = block_size
        self.temp = temp
        self.baseline_window = baseline_window

        # Learnable adaptive threshold scale
        self.tau_param = nn.Parameter(torch.tensor(tau_topo, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        use_exact_inference: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for burst eventization.

        Args:
            x: [B, L] telemetry intensity (e.g., packet rate, byte volume)
            use_exact_inference: if True, runs exact Cartesian Elder Rule (for eval/inference)
        Returns:
            mu_dilated: [B, L] binary/STE mask of active burst regions (1.0 = burst, 0.0 = ebb)
            prominence: [B, L] raw topological persistence
            rel_prominence: [B, L] scale-invariant relative persistence
        """
        was_1d = False
        if x.ndim == 1:
            x = x.unsqueeze(0)
            was_1d = True

        B, L = x.shape

        # 1. Compute Topological Persistence Prominence
        if use_exact_inference or not self.training:
            prominence = exact_cartesian_elder_rule_persistence(x)
        else:
            prominence = multiscale_directional_prominence(x, scales=self.pyramid_scales)

        # 2. Scale-Invariant Noise Normalization
        if self.relative_persistence and L > 4:
            robust_sigma = compute_robust_differenced_sigma(x)  # [B, 1]
            rel_prominence = prominence / robust_sigma
        else:
            rel_prominence = prominence

        # 3. Straight-Through Estimator (STE) Event Gating
        effective_tau = torch.clamp(self.tau_param, min=0.01)
        soft_gate = torch.sigmoid((rel_prominence - effective_tau) / self.temp)
        hard_gate = (rel_prominence >= effective_tau).float()

        # STE: Forward uses hard gate, backward passes through soft gate
        mu_apex = hard_gate - soft_gate.detach() + soft_gate

        # 4. Morse Watershed Causal Forward Dilation
        mu_dilated = causal_forward_dilation(mu_apex, block_size=self.block_size)

        if was_1d:
            mu_dilated = mu_dilated.squeeze(0)
            prominence = prominence.squeeze(0)
            rel_prominence = rel_prominence.squeeze(0)

        return mu_dilated, prominence, rel_prominence

    def step(
        self,
        x_t: torch.Tensor,
        history_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        O(1) Step-by-step causal online burst eventization without any static threshold.
        Maintains rolling window of recent telemetry values to evaluate scale-invariant
        topological prominence dynamically.

        Args:
            x_t: [B, 1] or [B, 1, 1] telemetry intensity
            history_buffer: [B, W] rolling history buffer
        Returns:
            is_burst: [B, 1] binary/STE burst flag (1.0 = burst, 0.0 = ebb)
            rel_prominence: [B, 1] scale-invariant relative persistence
            new_history_buffer: updated rolling history
        """
        if x_t.ndim == 3:
            x_t = x_t.squeeze(-1)
        elif x_t.ndim == 1:
            x_t = x_t.unsqueeze(-1)
        B = x_t.shape[0]

        W = max(8, self.baseline_window)
        if history_buffer is None:
            new_history = x_t
        elif history_buffer.shape[1] < W:
            new_history = torch.cat([history_buffer, x_t], dim=-1)
        else:
            new_history = torch.cat([history_buffer[:, 1:], x_t], dim=-1)

        L_hist = new_history.shape[1]
        min_calib = min(8, max(4, self.baseline_window // 4))
        if L_hist < min_calib:
            # Warm-up calibration phase: accumulate baseline without premature triggers
            return torch.zeros(B, 1, device=x_t.device, dtype=x_t.dtype), torch.zeros(B, 1, device=x_t.device, dtype=x_t.dtype), new_history

        # Scale-invariant noise floor over rolling window
        robust_sigma = compute_robust_differenced_sigma(new_history)  # [B, 1]

        # Online baseline: running median of background
        baseline = torch.median(new_history, dim=-1, keepdim=True).values  # [B, 1]

        prominence = torch.clamp(x_t - baseline, min=0.0)
        rel_prom = prominence / robust_sigma

        effective_tau = torch.clamp(self.tau_param, min=0.01)
        is_burst = (rel_prom >= effective_tau).float()

        return is_burst, rel_prom, new_history


class StaticThresholdEventizer(nn.Module):
    """
    NetBurst baseline static threshold eventizer (T_act).
    Events are flagged if x_t >= T_act.
    Included for rigorous benchmark comparison.
    """

    def __init__(self, t_act: float = 100.0, block_size: int = 8):
        super().__init__()
        self.t_act = t_act
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hard_gate = (x >= self.t_act).float()
        mu_dilated = causal_forward_dilation(hard_gate, block_size=self.block_size)
        return mu_dilated, hard_gate


def sweep_zero_inflation_sensitivity(
    q_values: Optional[Sequence[float]] = None,
    distribution: str = "pareto",
    num_seeds: int = 5,
    seq_len: int = 1000,
    tau_topo: float = 6.0,
    block_size: int = 8,
) -> Dict[str, Any]:
    """
    Empirical sensitivity analysis sweep over non-zero quantile threshold q in [0.05, 0.50].

    Evaluates noise floor sigma_hat, 1-packet ping false positive rate (FPR),
    and burst detection recall/precision/F1 across heavy-tailed network telemetry.

    Args:
        q_values: sequence of quantile values in (0, 1). Defaults to [0.05, ..., 0.50].
        distribution: 'pareto' or 'lognormal' burst amplitude distribution.
        num_seeds: number of random seeds to evaluate for empirical stability.
        seq_len: sequence length per trace.
        tau_topo: relative persistence detection threshold.
        block_size: causal forward-dilation window.
    Returns:
        sweep_results: dictionary containing:
            - 'distribution': evaluated distribution name
            - 'num_seeds': number of evaluated seeds
            - 'q_values': evaluated quantile values
            - 'results_by_q': dictionary mapping each q to averaged metrics:
                {'sigma_mean', 'sigma_std', 'ping_fpr', 'recall', 'precision', 'f1', 'cache_density'}
            - 'plateau_mean_sigma': average sigma across plateau q in [0.05, 0.20]
            - 'contaminated_mean_sigma': average sigma across contaminated regime q >= 0.35
    """
    if q_values is None:
        q_values = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    from netburst_stateroute_tandem.src.telemetry_generator import (
        generate_sparse_packet_telemetry,
        TelemetryTrace,
        compute_vmr,
        compute_kurtosis,
    )

    q_records = {q: [] for q in q_values}

    for seed in range(num_seeds):
        if distribution.lower() == "pareto":
            trace = generate_sparse_packet_telemetry(
                seq_len=seq_len,
                burst_probability=0.015,
                ping_noise_probability=0.02,
                pareto_alpha=1.25,
                pareto_scale=3000.0,
                seed=seed,
            )
        elif distribution.lower() == "lognormal":
            np.random.seed(seed)
            values = np.zeros(seq_len, dtype=np.float64)
            is_burst = np.zeros(seq_len, dtype=bool)
            amps = np.zeros(seq_len, dtype=np.float64)
            ibgs = np.zeros(seq_len, dtype=np.float64)

            pings = np.random.rand(seq_len) < 0.02
            values[pings] = 1.0

            last_t = 0
            t = 0
            while t < seq_len:
                if t - last_t >= 8 and np.random.rand() < 0.015:
                    burst_mag = np.random.lognormal(mean=7.0, sigma=1.0)
                    burst_len = np.random.randint(3, 7)
                    ibg = float(t - last_t)
                    last_t = t
                    for k in range(burst_len):
                        if t + k < seq_len:
                            decay = 0.6 ** k
                            val = burst_mag * decay
                            values[t + k] += val
                            is_burst[t + k] = True
                            amps[t + k] = val
                            ibgs[t + k] = ibg
                    t += burst_len
                else:
                    t += 1
            cur_ibg = 0.0
            for i in range(seq_len):
                if is_burst[i]:
                    cur_ibg = ibgs[i]
                else:
                    ibgs[i] = cur_ibg
            trace = TelemetryTrace(
                timestamps=np.arange(seq_len),
                values=values,
                is_burst=is_burst,
                burst_amplitudes=amps,
                inter_burst_gaps=ibgs,
                vmr=compute_vmr(values),
                kurtosis=compute_kurtosis(values),
                ebb_ratio=float(np.mean(~is_burst)),
            )
        else:
            raise ValueError(f"Unsupported distribution: {distribution}. Expected 'pareto' or 'lognormal'.")

        x, burst_gt, _ = trace.to_torch()
        prom = exact_cartesian_elder_rule_persistence(x)
        pings_mask = (x == 1.0) & (~burst_gt.bool())

        for q in q_values:
            sigma = compute_robust_differenced_sigma(x, zero_inflation_quantile=q)
            rel_prom = prom / sigma
            hard_gate = (rel_prom >= tau_topo).float()
            mu_dilated = causal_forward_dilation(hard_gate, block_size=block_size)

            # 1-packet ping false positive rate
            if pings_mask.any():
                ping_fpr = (hard_gate[pings_mask] > 0.5).float().mean().item()
            else:
                ping_fpr = 0.0

            # Classification metrics
            gt_bool = burst_gt.bool()
            pred_bool = (mu_dilated > 0.5)
            tp = (pred_bool & gt_bool).float().sum().item()
            fp = (pred_bool & (~gt_bool)).float().sum().item()
            fn = ((~pred_bool) & gt_bool).float().sum().item()

            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            density = pred_bool.float().mean().item()

            q_records[q].append({
                "sigma": sigma.item(),
                "ping_fpr": ping_fpr,
                "recall": recall,
                "precision": precision,
                "f1": f1,
                "cache_density": density,
            })

    results_by_q = {}
    for q in q_values:
        recs = q_records[q]
        results_by_q[q] = {
            "sigma_mean": float(np.mean([r["sigma"] for r in recs])),
            "sigma_std": float(np.std([r["sigma"] for r in recs])),
            "ping_fpr": float(np.mean([r["ping_fpr"] for r in recs])),
            "recall": float(np.mean([r["recall"] for r in recs])),
            "precision": float(np.mean([r["precision"] for r in recs])),
            "f1": float(np.mean([r["f1"] for r in recs])),
            "cache_density": float(np.mean([r["cache_density"] for r in recs])),
        }

    plateau_sigmas = [results_by_q[q]["sigma_mean"] for q in q_values if 0.05 <= q <= 0.20]
    contaminated_sigmas = [results_by_q[q]["sigma_mean"] for q in q_values if q >= 0.35]

    return {
        "distribution": distribution,
        "num_seeds": num_seeds,
        "q_values": list(q_values),
        "results_by_q": results_by_q,
        "plateau_mean_sigma": float(np.mean(plateau_sigmas)),
        "contaminated_mean_sigma": float(np.mean(contaminated_sigmas)),
    }
