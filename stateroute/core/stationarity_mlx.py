"""Optional MLX implementation of causal EMA normalization.

Import this module only in a process with an available MLX device. Keeping it
separate prevents ordinary PyTorch imports from initializing Metal.
"""

from typing import Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn


class CausalEMANormalizerMLX(nn.Module):
    """MLX version of the PyTorch causal EMA normalizer."""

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
        self.polarity = mx.array([polarity_init], dtype=mx.float32)

    def compute_norm_consensus(self, values):
        if values.ndim == 4:
            group_norms = mx.sqrt(mx.sum(values * values, axis=-1) + self.eps)
            return mx.max(group_norms, axis=-1)
        if values.ndim == 3:
            return mx.sqrt(mx.sum(values * values, axis=-1) + self.eps)
        if values.ndim == 2:
            return values
        raise ValueError(f"Expected 2, 3 or 4 dimensions, got {values.ndim}")

    def normalize_sequence(
        self,
        values,
        initial_mu: Optional[object] = None,
        initial_var: Optional[object] = None,
        predictive: bool = False,
    ) -> Tuple[object, object, object]:
        """Normalize a sequence, carrying mean and variance as one state pair.

        ``predictive=True`` scores each value against the pre-update state
        ``(mu[t-1], var[t-1])`` before incorporating that value. The default
        retains the historical post-update score for checkpoint parity.
        """
        _, seq_len = values.shape
        batch_size = values.shape[0]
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
            return values, initial_mu, initial_var

        curr_mu = initial_mu if initial_mu is not None else mx.expand_dims(values[:, 0], axis=1)
        init_std = 0.10 * mx.abs(curr_mu) + 1e-4
        curr_var = initial_var if initial_var is not None else init_std * init_std
        means, variances, predictive_scores = [], [], []

        for t in range(seq_len):
            value_t = mx.expand_dims(values[:, t], axis=1)
            delta_pre = value_t - curr_mu
            if predictive:
                denom_pre = mx.maximum(
                    mx.sqrt(curr_var + self.eps),
                    0.10 * mx.abs(curr_mu) + 1e-4,
                )
                predictive_scores.append(delta_pre / denom_pre)
            curr_mu = self.beta * curr_mu + (1.0 - self.beta) * value_t
            delta_post = value_t - curr_mu
            curr_var = self.beta * curr_var + (1.0 - self.beta) * delta_pre * delta_post
            means.append(curr_mu)
            variances.append(curr_var)

        mean_seq = mx.concatenate(means, axis=1)
        var_seq = mx.concatenate(variances, axis=1)
        if predictive:
            z = mx.concatenate(predictive_scores, axis=1)
        else:
            denom = mx.maximum(mx.sqrt(var_seq + self.eps), 0.10 * mx.abs(mean_seq) + 1e-4)
            z = (values - mean_seq) / denom
        score = mx.abs(z) if self.use_abs else self.polarity * z
        return score, mx.expand_dims(mean_seq[:, -1], axis=1), mx.expand_dims(var_seq[:, -1], axis=1)

    def __call__(
        self,
        values,
        initial_mu: Optional[object] = None,
        initial_var: Optional[object] = None,
        return_states: bool = False,
        predictive: bool = False,
    ) -> Union[object, Tuple[object, object, object]]:
        m = self.compute_norm_consensus(values)
        score, final_mu, final_var = self.normalize_sequence(
            m, initial_mu, initial_var, predictive=predictive
        )
        if return_states or initial_mu is not None:
            return score, final_mu, final_var
        return score
