import pytest
import torch

from from_scratch_130m.src.stationarity import CausalEMANormalizer
from stateroute.core.stationarity import CausalEMANormalizer as SharedCausalEMANormalizer

_SCAN_FORWARD_ATOL = 3e-6
_SCAN_GRAD_ATOL = 1e-6


def _forward_tolerance(device):
    # MPS and CPU use different fp32 reduction/order details in the scan.
    return 5e-6 if device == "mps" else _SCAN_FORWARD_ATOL


def _serial_reference(normalizer, m, initial_mu=None, initial_var=None, predictive=False):
    """Original token-by-token recurrence, kept as a differential oracle."""
    beta = normalizer.beta
    if initial_mu is None:
        curr_mu = m[:, :1]
        init_std = 0.10 * curr_mu.abs() + 1e-4
        curr_var = init_std * init_std
    else:
        curr_mu, curr_var = initial_mu, initial_var

    scores = []
    means = []
    variances = []
    for t in range(m.shape[1]):
        m_t = m[:, t : t + 1]
        delta_pre = m_t - curr_mu
        denom_pre = torch.maximum(
            torch.sqrt(curr_var + normalizer.eps),
            0.10 * curr_mu.abs() + 1e-4,
        )
        curr_mu = beta * curr_mu + (1.0 - beta) * m_t
        delta_post = m_t - curr_mu
        curr_var = beta * curr_var + (1.0 - beta) * (delta_pre * delta_post)
        means.append(curr_mu)
        variances.append(curr_var)

        if predictive:
            raw_score = delta_pre / denom_pre
        else:
            denom = torch.maximum(
                torch.sqrt(curr_var + normalizer.eps),
                0.10 * curr_mu.abs() + 1e-4,
            )
            raw_score = (m_t - curr_mu) / denom
        scores.append(torch.abs(raw_score) if normalizer.use_abs else normalizer.polarity * raw_score)

    return torch.cat(scores, 1), curr_mu, curr_var


def _devices():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("predictive", [False, True])
def test_affine_scan_matches_serial_forward_and_backward(device, predictive):
    torch.manual_seed(1847)
    normalizer = CausalEMANormalizer(beta=0.73, eps=2e-5, use_abs=False).to(device)
    values = (torch.rand(2, 257, device=device) * 4.0 + 0.5).requires_grad_()
    initial_mu = torch.rand(2, 1, device=device, requires_grad=True) + 0.5
    initial_mu.retain_grad()
    initial_var = (torch.rand(2, 1, device=device) + 0.1).requires_grad_()

    actual = normalizer.normalize_sequence(
        values, initial_mu, initial_var, predictive=predictive
    )
    expected = _serial_reference(
        normalizer, values, initial_mu, initial_var, predictive=predictive
    )
    for got, want in zip(actual, expected):
        # Parallel reassociation changes the last few fp32 rounding bits.
        assert (got - want).abs().max().item() < _forward_tolerance(device)

    actual_loss = actual[0].square().mean() + 0.13 * actual[1].mean() + 0.07 * actual[2].mean()
    expected_loss = expected[0].square().mean() + 0.13 * expected[1].mean() + 0.07 * expected[2].mean()
    actual_grads = torch.autograd.grad(actual_loss, (values, initial_mu, initial_var))
    expected_grads = torch.autograd.grad(expected_loss, (values, initial_mu, initial_var))
    for got, want in zip(actual_grads, expected_grads):
        assert (got - want).abs().max().item() < _SCAN_GRAD_ATOL


@pytest.mark.parametrize("device", _devices())
def test_4096_token_predictive_scan_matches_serial_forward_and_backward(device):
    torch.manual_seed(90210)
    normalizer = CausalEMANormalizer(beta=0.95, eps=1e-5, use_abs=True).to(device)
    values = (torch.rand(1, 4096, device=device) * 2.0 + 0.5).requires_grad_()
    initial_mu = torch.tensor([[1.25]], device=device, requires_grad=True)
    initial_var = torch.tensor([[0.3]], device=device, requires_grad=True)

    actual = normalizer.normalize_sequence(values, initial_mu, initial_var, predictive=True)
    expected = _serial_reference(normalizer, values, initial_mu, initial_var, predictive=True)
    for got, want in zip(actual, expected):
        # At length 4K, reassociation adds at most a few fp32 ulps to scores;
        # carried mean/variance states stay much closer than this bound.
        assert (got - want).abs().max().item() < _forward_tolerance(device)

    actual_loss = actual[0].mean() + 0.13 * actual[1].mean() + 0.07 * actual[2].mean()
    expected_loss = expected[0].mean() + 0.13 * expected[1].mean() + 0.07 * expected[2].mean()
    actual_grads = torch.autograd.grad(actual_loss, (values, initial_mu, initial_var))
    expected_grads = torch.autograd.grad(expected_loss, (values, initial_mu, initial_var))
    for got, want in zip(actual_grads, expected_grads):
        assert (got - want).abs().max().item() < _SCAN_GRAD_ATOL


@pytest.mark.parametrize("device", _devices())
def test_shared_torch_normalizer_4096_scan_matches_serial_forward_and_backward(device):
    torch.manual_seed(90210)
    normalizer = SharedCausalEMANormalizer(beta=0.95, eps=1e-5, use_abs=True).to(device)
    values = (torch.rand(1, 4096, device=device) * 2.0 + 0.5).requires_grad_()
    initial_mu = torch.tensor([[1.25]], device=device, requires_grad=True)
    initial_var = torch.tensor([[0.3]], device=device, requires_grad=True)

    actual = normalizer.normalize_sequence(values, initial_mu, initial_var)
    expected = _serial_reference(normalizer, values, initial_mu, initial_var)
    for got, want in zip(actual, expected):
        assert (got - want).abs().max().item() < _forward_tolerance(device)

    actual_loss = actual[0].mean() + 0.13 * actual[1].mean() + 0.07 * actual[2].mean()
    expected_loss = expected[0].mean() + 0.13 * expected[1].mean() + 0.07 * expected[2].mean()
    actual_grads = torch.autograd.grad(actual_loss, (values, initial_mu, initial_var))
    expected_grads = torch.autograd.grad(expected_loss, (values, initial_mu, initial_var))
    for got, want in zip(actual_grads, expected_grads):
        assert (got - want).abs().max().item() < _SCAN_GRAD_ATOL
