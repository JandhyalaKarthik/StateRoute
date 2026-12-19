"""Offline regression checks for stated StateRoute mathematical invariants.

These finite tests support, but do not replace, the recurrence and cache proofs
in ``diagnostics/formal_verification.md``. They do not claim real-data
performance, a hardware memory bound, or a general theorem about retrieval.
"""

import torch

from from_scratch_130m.src.prominence import exact_cartesian_elder_rule_persistence
from from_scratch_130m.src.stationarity import CausalEMANormalizer
from from_scratch_130m.src.three_zone_cache import ThreeZoneMemoryHierarchy130M
from stateroute.core.three_zone_cache import build_prefix_active_mask


def test_ema_recurrence_is_prefix_causal_and_chunkable():
    torch.manual_seed(42)
    normalizer = CausalEMANormalizer(beta=0.83, eps=1e-5).eval()
    values = torch.rand(2, 19) * 5

    whole, whole_mu, whole_var = normalizer.normalize_sequence(values)
    prefix, mu, var = normalizer.normalize_sequence(values[:, :7])
    suffix, final_mu, final_var = normalizer.normalize_sequence(values[:, 7:], mu, var)
    extended, _, _ = normalizer.normalize_sequence(torch.cat((values, torch.full((2, 4), 100.0)), dim=1))

    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), whole, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(final_mu, whole_mu, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(final_var, whole_var, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(extended[:, : values.shape[1]], whole, rtol=1e-6, atol=1e-6)
    assert torch.all(final_var >= 0)


def test_stationarity_floor_keeps_flatline_scores_finite():
    normalizer = CausalEMANormalizer(beta=0.95, eps=1e-5, use_abs=True).eval()
    values = torch.full((2, 64), 5.0)
    scores, _, variance = normalizer.normalize_sequence(values)

    assert torch.isfinite(scores).all()
    assert torch.isfinite(variance).all()
    assert torch.all(scores == 0)
    assert torch.all(variance >= 0)


def test_posterior_ema_score_obeys_positive_beta_ceiling():
    beta = 0.95
    normalizer = CausalEMANormalizer(beta=beta, eps=1e-5, use_abs=True).eval()
    values = torch.tensor([[1.0, 1_000_000.0, 1.0, 1_000_000.0]])
    scores, _, variance = normalizer.normalize_sequence(values)

    ceiling = (beta / (1.0 - beta)) ** 0.5
    assert torch.isfinite(scores).all()
    assert torch.all(variance >= 0)
    # FP32 rounding can exceed the real-valued ceiling by a few ulps.
    assert float(scores.max()) <= ceiling + 1e-6
    assert float(scores.max()) > ceiling - 0.02


def test_exact_persistence_uses_documented_finite_global_minimum_cap():
    global_peak = exact_cartesian_elder_rule_persistence(torch.tensor([[2.0, 0.0]]))
    tied_peaks = exact_cartesian_elder_rule_persistence(torch.tensor([[1.0, 1.0, 0.0]]))

    torch.testing.assert_close(global_peak, torch.tensor([[2.0, 0.0]]))
    torch.testing.assert_close(tied_peaks, torch.tensor([[1.0, 0.0, 0.0]]))


def test_130m_streaming_cache_matches_dense_prefix_masks_and_capacity():
    scores = torch.tensor(
        [[0.0, 0.9, 0.7, 0.7, 0.8, 0.2, 0.95],
         [0.0, 0.6, 0.95, 0.6, 0.4, 0.85, 0.85]]
    )
    thresholds = torch.tensor([0.65, 0.7])
    w_sink, w_nursery, k_max = 1, 2, 2
    active = build_prefix_active_mask(scores, w_sink, w_nursery, k_max, thresholds)
    k = torch.arange(2 * scores.shape[1], dtype=torch.float32).view(2, 1, scores.shape[1], 1)
    v = k + 100
    cache = ThreeZoneMemoryHierarchy130M(
        w_sink=w_sink, w_nursery=w_nursery, k_max=k_max, head_dim=1, num_heads=1
    )

    for t in range(scores.shape[1]):
        _, _, indices = cache.step(
            k[:, :, t : t + 1], v[:, :, t : t + 1], scores[:, t : t + 1], threshold=thresholds
        )
        for batch_idx in range(scores.shape[0]):
            expected = active[batch_idx, t].nonzero().flatten().tolist()
            actual = indices[batch_idx][indices[batch_idx] >= 0].tolist()
            assert actual == expected
            assert len(actual) <= w_sink + w_nursery + k_max
