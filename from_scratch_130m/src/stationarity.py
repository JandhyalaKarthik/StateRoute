"""Stage 2: GQA Consensus Norm Extraction & Causal Stationarity Normalization."""

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn


def _affine_prefix_scan(
    beta: float, increments: torch.Tensor, initial_state: torch.Tensor
) -> torch.Tensor:
    """Evaluate ``state[t] = beta * state[t-1] + increments[t]`` in O(log L) steps.

    Each recurrence step is an affine map ``(a, b): x -> a*x + b``. Affine
    composition is associative, so a Hillis-Steele prefix scan evaluates all
    prefixes using logarithmically many tensor operations. The scan keeps the
    usual PyTorch autograd graph and works on CPU and MPS.
    """
    seq_len = increments.shape[1]
    if seq_len == 0:
        return increments

    a = torch.full_like(increments, beta)
    b = increments
    offset = 1
    while offset < seq_len:
        # The shifted prefix is the earlier transform; (a, b) is the later
        # transform. Compose later-after-earlier: (a2*a1, a2*b1 + b2).
        a_prefix = torch.cat((torch.ones_like(a[:, :offset]), a[:, :-offset]), dim=1)
        b_prefix = torch.cat((torch.zeros_like(b[:, :offset]), b[:, :-offset]), dim=1)
        b = b + a * b_prefix
        a = a * a_prefix
        offset <<= 1

    return a * initial_state + b


class CausalEMANormalizer(nn.Module):
    """
    PyTorch implementation of causal EMA normalization with a variance floor.
    
    1. Extracts L2 consensus norm over state dimension d_state and max-pools over heads.
    2. Updates causal EMA mean and variance along sequence dimension L with an
       associative affine scan for multi-token prefill and a direct decode path.
    3. Clamps denominator with relative variance floor max(std, 0.10 * |mu| + 1e-4).
    4. Evaluates absolute deviation |(m_t - mu_t) / denom_t| (positive surprises on both peaks and troughs).
    """

    def __init__(
        self,
        beta: float = 0.95,
        eps: float = 1e-5,
        use_abs: bool = True,
        polarity_init: float = 1.0,
    ):
        super().__init__()
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must satisfy 0 <= beta < 1")
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.beta = beta
        self.eps = eps
        self.use_abs = use_abs
        self.register_buffer("polarity", torch.tensor([polarity_init], dtype=torch.float32))

    def compute_norm_consensus(self, B: torch.Tensor) -> torch.Tensor:
        """
        Extract L2 norm across d_state, then max-pool across heads/groups.
        
        Args:
            B: [batch, seq_len, num_groups, d_state] or [batch, seq_len, d_state]
        Returns:
            m: [batch, seq_len] consensus norm
        """
        if B.ndim == 4:
            m_g = torch.sqrt(torch.sum(B * B, dim=-1) + self.eps)
            m = torch.max(m_g, dim=-1).values
        elif B.ndim == 3:
            m = torch.sqrt(torch.sum(B * B, dim=-1) + self.eps)
        elif B.ndim == 2:
            m = B
        else:
            raise ValueError(f"Expected B to have 2, 3 or 4 dimensions, got {B.ndim}")
        return m

    def normalize_sequence(
        self,
        m: torch.Tensor,
        initial_mu: Optional[torch.Tensor] = None,
        initial_var: Optional[torch.Tensor] = None,
        predictive: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Causal EMA normalization across sequence length L without future leakage.
        """
        batch_size, seq_len = m.shape
        beta = self.beta

        if (initial_mu is None) != (initial_var is None):
            raise ValueError("initial_mu and initial_var must be provided together")
        if initial_mu is not None:
            expected_state_shape = (batch_size, 1)
            if tuple(initial_mu.shape) != expected_state_shape:
                raise ValueError(
                    f"initial_mu must have shape {expected_state_shape}, got {tuple(initial_mu.shape)}"
                )
            if tuple(initial_var.shape) != expected_state_shape:
                raise ValueError(
                    f"initial_var must have shape {expected_state_shape}, got {tuple(initial_var.shape)}"
                )

        if seq_len == 0:
            if initial_mu is None:
                raise ValueError("empty sequences require both initial_mu and initial_var")
            return m, initial_mu, initial_var

        curr_mu = initial_mu if initial_mu is not None else m[:, :1]
        init_std = 0.10 * curr_mu.abs() + 1e-4
        curr_var = initial_var if initial_var is not None else (init_std * init_std)

        # Decode calls contain one token. Avoid building three one-element
        # lists and concatenating them; this is the same predictive score and
        # EMA update as the general sequence loop below.
        if seq_len == 1:
            m_t = m
            delta_pre = m_t - curr_mu
            if predictive:
                denom_pre = torch.maximum(
                    torch.sqrt(curr_var + self.eps),
                    0.10 * curr_mu.abs() + 1e-4,
                )
                raw_z = delta_pre / denom_pre

            next_mu = beta * curr_mu + (1.0 - beta) * m_t
            delta_post = m_t - next_mu
            next_var = beta * curr_var + (1.0 - beta) * (delta_pre * delta_post)

            if not predictive:
                std = torch.sqrt(next_var + self.eps)
                denom = torch.maximum(std, 0.10 * next_mu.abs() + 1e-4)
                raw_z = (m_t - next_mu) / denom

            m_hat = torch.abs(raw_z) if self.use_abs else self.polarity * raw_z
            return m_hat, next_mu, next_var

        # Inclusive affine scan for mu_t = beta*mu_{t-1} + (1-beta)*m_t.
        # curr_mu is mu_{-1}; by default it is initialized from m_0, matching
        # the historical recurrence and preserving chunk handoff semantics.
        # Center around the first observation before scanning. This is
        # algebraically equivalent to scanning m directly, but avoids losing
        # small EMA changes when m has a large common offset (and keeps an
        # exactly flat default-initialized sequence exactly flat in fp32).
        mean_base = m[:, :1]
        centered_mean = _affine_prefix_scan(
            beta, (1.0 - beta) * (m - mean_base), curr_mu - mean_base
        )
        mu_seq = mean_base + centered_mean

        # Preserve the implemented variance recurrence exactly. In particular,
        # delta_post is computed from the scanned mean (rather than replacing
        # (m-mu_prev)*(m-mu_t) with beta*(m-mu_prev)^2), so fp32 rounding and
        # gradients follow the serial PyTorch definition.
        mu_prev_seq = torch.cat((curr_mu, mu_seq[:, :-1]), dim=1)
        delta_pre = m - mu_prev_seq
        delta_post = m - mu_seq
        variance_increments = (1.0 - beta) * (delta_pre * delta_post)
        var_seq = _affine_prefix_scan(beta, variance_increments, curr_var)

        if predictive:
            var_prev_seq = torch.cat((curr_var, var_seq[:, :-1]), dim=1)
            denom_pre = torch.maximum(
                torch.sqrt(var_prev_seq + self.eps),
                0.10 * mu_prev_seq.abs() + 1e-4,
            )
            raw_z = delta_pre / denom_pre
        else:
            std_seq = torch.sqrt(var_seq + self.eps)
            denom = torch.maximum(std_seq, 0.10 * mu_seq.abs() + 1e-4)
            raw_z = (m - mu_seq) / denom

        if self.use_abs:
            m_hat = torch.abs(raw_z)
        else:
            m_hat = self.polarity * raw_z

        final_mu = mu_seq[:, -1:]
        final_var = var_seq[:, -1:]

        return m_hat, final_mu, final_var

    def forward(
        self,
        B: torch.Tensor,
        initial_mu: Optional[torch.Tensor] = None,
        initial_var: Optional[torch.Tensor] = None,
        return_states: bool = False,
        predictive: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        m = self.compute_norm_consensus(B)
        m_hat, final_mu, final_var = self.normalize_sequence(
            m, initial_mu, initial_var, predictive=predictive
        )
        if return_states or (initial_mu is not None and not self.training):
            return m_hat, final_mu, final_var
        return m_hat
