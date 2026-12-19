"""Finite source-level checks against the EMA and SSM recurrences in the spec."""

import pytest
import torch
import torch.nn.functional as F

from stateroute.core.stationarity import CausalEMANormalizer
from from_scratch_130m.src.mamba2_ssd import Mamba2BlockSSD
from from_scratch_130m.src.stationarity import CausalEMANormalizer as CausalEMANormalizer130M


@pytest.mark.parametrize(
    "normalizer_type",
    (CausalEMANormalizer, CausalEMANormalizer130M),
    ids=("shared_torch", "130m_torch"),
)
def test_normalizer_requires_a_complete_warm_state(normalizer_type):
    samples = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    normalizer = normalizer_type().eval()
    with pytest.raises(ValueError, match="provided together"):
        normalizer.normalize_sequence(samples, initial_mu=torch.ones(2, 1))
    with pytest.raises(ValueError, match="provided together"):
        normalizer.normalize_sequence(samples, initial_var=torch.ones(2, 1))
    with pytest.raises(ValueError, match="initial_mu must have shape"):
        normalizer.normalize_sequence(samples, torch.ones(2), torch.ones(2, 1))
    with pytest.raises(ValueError, match="initial_var must have shape"):
        normalizer.normalize_sequence(samples, torch.ones(2, 1), torch.ones(2))


def test_chunked_ssd_matches_independent_token_recurrence_oracle():
    """Compare the chunk kernel to the defining H_t recurrence, including handoff state."""
    torch.manual_seed(2026)
    block = Mamba2BlockSSD(
        d_model=8,
        d_state=3,
        d_conv=3,
        num_heads=2,
        head_dim=4,
        expand=2,
        chunk_size=4,
    ).eval()
    batch, length = 2, 7  # exercises a partial final chunk
    x = torch.randn(batch, length, block.d_model)
    initial_state = torch.randn(batch, block.num_heads, block.head_dim, block.d_state)
    initial_conv = torch.randn(batch, block.d_inner, block.d_conv - 1)

    actual, actual_b_norm, final_state, final_conv = block(
        x, prev_state=initial_state, conv_state=initial_conv
    )

    # Recompute the projections, then unroll the mathematical recurrence one
    # token at a time without calling the block's chunked scan or L=1 path.
    projected = block.in_proj(x).transpose(1, 2)
    conv_input = torch.cat((initial_conv, projected), dim=-1)
    conv_output = F.conv1d(
        conv_input,
        block.conv1d.weight,
        block.conv1d.bias,
        groups=block.d_inner,
    )
    x_conv = F.silu(conv_output).transpose(1, 2)
    dt = F.softplus(block.dt_proj(x_conv))
    b_mat = block.b_proj(x_conv).view(batch, length, block.num_heads, block.d_state)
    c_mat = block.c_proj(x_conv).view(batch, length, block.num_heads, block.d_state)
    x_head = x_conv[:, :, : block.num_heads * block.head_dim].view(
        batch, length, block.num_heads, block.head_dim
    )

    state = initial_state
    scan_outputs = []
    decay_rates = -torch.exp(block.A_log).view(1, block.num_heads)
    for t in range(length):
        dt_t = dt[:, t]
        alpha = torch.exp(decay_rates * dt_t)
        state = (
            alpha[:, :, None, None] * state
            + dt_t[:, :, None, None]
            * x_head[:, t, :, :, None]
            * b_mat[:, t, :, None, :]
        )
        y_t = torch.matmul(state, c_mat[:, t, :, :, None]).squeeze(-1)
        y_t = y_t + block.D.view(1, block.num_heads, 1) * x_head[:, t]
        scan_outputs.append(y_t)

    recurrent_output = torch.stack(scan_outputs, dim=1).reshape(
        batch, length, block.num_heads * block.head_dim
    )
    if recurrent_output.shape[-1] < block.d_inner:
        recurrent_output = torch.cat(
            (recurrent_output, x_conv[:, :, recurrent_output.shape[-1] :]), dim=-1
        )
    expected = block.out_proj(recurrent_output)
    expected_b_norm = torch.linalg.vector_norm(b_mat, dim=-1).amax(dim=-1)
    expected_conv = conv_input[:, :, -(block.d_conv - 1) :]

    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(final_state, state, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual_b_norm, expected_b_norm, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(final_conv, expected_conv, rtol=0, atol=0)
