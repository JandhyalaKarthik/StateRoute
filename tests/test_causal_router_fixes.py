"""Regression checks for causal routing, cache accounting, and decode state."""

import torch

from stateroute.core.stationarity import CausalEMANormalizer
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy, build_prefix_active_mask
from stateroute.models.stateroute_block import StateRouteSSMBlock
from from_scratch_130m.src.three_zone_cache import ThreeZoneMemoryHierarchy130M


def make_kv(batch: int, length: int):
    values = torch.arange(batch * length, dtype=torch.float32).reshape(batch, 1, length, 1)
    return values, values + 1000


def test_cache_empty_read_has_well_formed_shapes():
    cache = ThreeZoneMemoryHierarchy(w_sink=2, w_nursery=3, k_max=1, head_dim=5, num_heads=2)
    k, v, indices = cache.get_active_kv()
    assert k.shape == v.shape == (1, 2, 0, 5)
    assert indices.shape == (1, 0)


def test_general_and_130m_prefill_keep_zones_disjoint_for_short_prompts():
    k, v = make_kv(1, 3)
    scores = torch.zeros(1, 3)

    for cache_type in (ThreeZoneMemoryHierarchy, ThreeZoneMemoryHierarchy130M):
        cache = cache_type(w_sink=2, w_nursery=4, k_max=2, head_dim=1, num_heads=1)
        cache.prefill_sequence(k, v, scores)
        active_k, _, indices = cache.get_active_kv()
        assert cache.sink_indices.tolist() == [[0, 1]]
        assert cache.nursery_indices.tolist() == [[2]]
        assert indices.tolist() == [[0, 1, 2]]
        assert active_k.flatten().tolist() == [0, 1, 2]
        assert cache.get_active_token_count() == 3


def test_zone3_decisions_are_per_batch_and_padding_is_marked():
    k, v = make_kv(2, 6)
    scores = torch.zeros(2, 6)
    scores[0, 1] = 1.0
    cache = ThreeZoneMemoryHierarchy(w_sink=1, w_nursery=2, k_max=2, head_dim=1, num_heads=1)
    cache.prefill_sequence(k, v, scores, threshold=0.5)

    active_k, _, indices = cache.get_active_kv()
    assert indices.tolist() == [[0, 1, 4, 5], [0, 4, 5, -1]]
    assert active_k[0, 0, 1, 0].item() == 1
    assert active_k[1, 0, 1, 0].item() == 10
    assert active_k[1, 0, 3, 0].item() == 0
    assert cache.get_active_token_counts().tolist() == [4, 3]


def test_decode_uses_model_threshold_per_row():
    cache = ThreeZoneMemoryHierarchy(w_sink=1, w_nursery=1, k_max=2, head_dim=1, num_heads=1)
    for t, score in enumerate((torch.tensor([[0.0], [0.0]]), torch.tensor([[0.75], [0.95]]), torch.zeros(2, 1))):
        k = torch.full((2, 1, 1, 1), float(t))
        v = k + 100
        cache.step(k, v, score, threshold=torch.tensor([0.9, 0.9]))

    _, _, indices = cache.get_active_kv()
    assert indices.tolist() == [[0, 2, -1], [0, 1, 2]]
    assert cache.zone3_batch_ids == [1]


def test_prefix_attention_mask_matches_incremental_cache_for_each_query():
    scores = torch.tensor(
        [[0.0, 0.9, 0.7, 0.7, 0.8, 0.2, 0.95],
         [0.0, 0.6, 0.95, 0.6, 0.4, 0.85, 0.85]]
    )
    thresholds = torch.tensor([0.65, 0.7])
    w_sink, w_nursery, k_max = 1, 2, 2
    active = build_prefix_active_mask(scores, w_sink, w_nursery, k_max, thresholds)
    k, v = make_kv(2, scores.shape[1])
    cache = ThreeZoneMemoryHierarchy(
        w_sink=w_sink, w_nursery=w_nursery, k_max=k_max, head_dim=1, num_heads=1
    )

    for t in range(scores.shape[1]):
        _, _, indices = cache.step(k[:, :, t : t + 1], v[:, :, t : t + 1], scores[:, t : t + 1], thresholds)
        for b in range(scores.shape[0]):
            expected = active[b, t].nonzero().flatten().tolist()
            actual = indices[b][indices[b] >= 0].tolist()
            assert actual == expected


def test_full_forward_matches_token_by_token_cached_decode():
    torch.manual_seed(15)
    block = StateRouteSSMBlock(
        d_model=8,
        d_state=4,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        w_sink=1,
        w_nursery=2,
        k_max=2,
    ).eval()
    x = torch.randn(1, 9, 8)
    with torch.no_grad():
        full, _ = block(x)
        step_outputs = []
        ssm_state = conv_state = cache = None
        for t in range(x.shape[1]):
            out, _, (ssm_state, conv_state, cache) = block(
                x[:, t : t + 1],
                prev_state=ssm_state,
                conv_state=conv_state,
                kv_cache=cache,
                use_cache=True,
            )
            step_outputs.append(out)
    torch.testing.assert_close(full, torch.cat(step_outputs, dim=1), rtol=1e-5, atol=1e-5)


def test_stationarity_chunk_handoff_matches_one_pass_and_is_prefix_causal():
    torch.manual_seed(4)
    normalizer = CausalEMANormalizer(beta=0.83, eps=1e-5).eval()
    values = torch.rand(3, 23) * 4
    whole, whole_mu, whole_var = normalizer.normalize_sequence(values)
    prefix, mu, var = normalizer.normalize_sequence(values[:, :9])
    suffix, final_mu, final_var = normalizer.normalize_sequence(values[:, 9:], mu, var)

    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), whole, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(final_mu, whole_mu, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(final_var, whole_var, rtol=1e-6, atol=1e-6)

    extended, _, _ = normalizer.normalize_sequence(torch.cat((values, torch.ones(3, 5) * 100), dim=1))
    torch.testing.assert_close(extended[:, : values.shape[1]], whole, rtol=1e-6, atol=1e-6)


def test_stationarity_matches_scalar_recurrence():
    import math

    beta, eps = 0.83, 1e-5
    values = torch.tensor([[2.0, 2.5, 0.8, 4.0, 1.2]])
    actual, _, _ = CausalEMANormalizer(beta=beta, eps=eps).normalize_sequence(values)
    mu = values[0, 0].item()
    var = (0.1 * abs(mu) + 1e-4) ** 2
    expected = []
    for value in values[0].tolist():
        mu_next = beta * mu + (1 - beta) * value
        var_next = beta * var + (1 - beta) * (value - mu) * (value - mu_next)
        denom = max(math.sqrt(var_next + eps), 0.1 * abs(mu_next) + 1e-4)
        expected.append(abs((value - mu_next) / denom))
        mu, var = mu_next, var_next
    torch.testing.assert_close(actual[0], torch.tensor(expected), rtol=1e-6, atol=1e-6)


def test_model_cache_carries_stationarity_state_across_decode():
    torch.manual_seed(2)
    block = StateRouteSSMBlock(
        d_model=8,
        d_state=4,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        w_sink=1,
        w_nursery=2,
        k_max=2,
    ).eval()
    with torch.no_grad():
        _, _, (ssm_state, conv_state, cache) = block(torch.randn(1, 3, 8), use_cache=True)
        prefill_mu = cache.stationarity_mu.clone()
        _, _, (_, _, cache) = block(
            torch.randn(1, 1, 8),
            prev_state=ssm_state,
            conv_state=conv_state,
            kv_cache=cache,
            use_cache=True,
        )
    assert cache.total_tokens_seen == 4
    assert not torch.equal(cache.stationarity_mu, prefill_mu)
