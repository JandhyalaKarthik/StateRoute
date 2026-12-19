"""Offline regression checks for router and cache behavior in the adapter tree.

These finite examples do not establish transfer quality, retrieval accuracy,
real-data statistics, or hardware-memory guarantees.
"""

import torch

from stateroute.core.stationarity import CausalEMANormalizer
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy, build_prefix_active_mask
from stateroute.models.stateroute_block import StateRouteSSMBlock


def test_ema_normalization_is_prefix_causal():
    torch.manual_seed(12)
    norm = CausalEMANormalizer(beta=0.91, eps=1e-5).eval()
    values = torch.rand(2, 17)
    whole, _, _ = norm.normalize_sequence(values)
    extended, _, _ = norm.normalize_sequence(torch.cat((values, torch.full((2, 5), 50.0)), dim=1))
    torch.testing.assert_close(whole, extended[:, : values.shape[1]], rtol=1e-6, atol=1e-6)


def test_dense_active_mask_matches_cache_for_batch_rows():
    scores = torch.tensor([[0.0, 0.8, 0.8, 0.2, 0.9, 0.1], [0.0, 0.95, 0.4, 0.75, 0.75, 0.3]])
    thresholds = torch.tensor([0.7, 0.7])
    active = build_prefix_active_mask(scores, w_sink=1, w_nursery=2, k_max=1, threshold=thresholds)
    k = torch.arange(12, dtype=torch.float32).view(2, 1, 6, 1)
    cache = ThreeZoneMemoryHierarchy(w_sink=1, w_nursery=2, k_max=1, head_dim=1, num_heads=1)

    for t in range(scores.shape[1]):
        _, _, indices = cache.step(k[:, :, t : t + 1], k[:, :, t : t + 1], scores[:, t : t + 1], thresholds)
        for b in range(scores.shape[0]):
            assert indices[b][indices[b] >= 0].tolist() == active[b, t].nonzero().flatten().tolist()


def test_full_forward_matches_incremental_cached_decode():
    torch.manual_seed(21)
    block = StateRouteSSMBlock(
        d_model=8,
        d_state=4,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        w_sink=1,
        w_nursery=2,
        k_max=1,
    ).eval()
    x = torch.randn(1, 8, 8)
    with torch.no_grad():
        expected, _ = block(x)
        parts = []
        state = conv_state = cache = None
        for t in range(x.shape[1]):
            output, _, (state, conv_state, cache) = block(
                x[:, t : t + 1],
                prev_state=state,
                conv_state=conv_state,
                kv_cache=cache,
                use_cache=True,
            )
            parts.append(output)
    torch.testing.assert_close(expected, torch.cat(parts, dim=1), rtol=1e-5, atol=1e-5)
