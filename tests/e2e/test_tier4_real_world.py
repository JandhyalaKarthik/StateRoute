"""End-to-end checks for implemented StateRoute behavior.

These tests exercise local deterministic code paths. They do not claim official
RULER performance, real-world retrieval accuracy, publication readiness, or
full-model distillation.
"""

import torch

from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy, build_prefix_active_mask
from stateroute.eval.ruler_benchmark import RULERBenchmarkSuite
from stateroute.models.stateroute_block import StateRouteSSMBlock


def _small_block() -> StateRouteSSMBlock:
    return StateRouteSSMBlock(
        d_model=8,
        d_state=4,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        w_sink=1,
        w_nursery=2,
        k_max=2,
    ).eval()


def test_full_forward_matches_incremental_cache_outputs():
    torch.manual_seed(31)
    block = _small_block()
    x = torch.randn(1, 10, 8)
    with torch.no_grad():
        expected, _ = block(x)
        outputs = []
        state = conv_state = cache = None
        for t in range(x.shape[1]):
            y, _, (state, conv_state, cache) = block(
                x[:, t : t + 1],
                prev_state=state,
                conv_state=conv_state,
                kv_cache=cache,
                use_cache=True,
            )
            outputs.append(y)
    torch.testing.assert_close(expected, torch.cat(outputs, dim=1), rtol=1e-5, atol=1e-5)


def test_per_query_mask_matches_streaming_zone_membership():
    scores = torch.tensor([[0.0, 0.9, 0.7, 0.8, 0.2, 0.95, 0.6]])
    threshold = 0.7
    mask = build_prefix_active_mask(scores, w_sink=1, w_nursery=2, k_max=1, threshold=threshold)
    values = torch.arange(scores.shape[1], dtype=torch.float32).view(1, 1, -1, 1)
    cache = ThreeZoneMemoryHierarchy(w_sink=1, w_nursery=2, k_max=1, head_dim=1, num_heads=1)

    for t in range(scores.shape[1]):
        _, _, active = cache.step(values[:, :, t : t + 1], values[:, :, t : t + 1], scores[:, t : t + 1], threshold)
        assert active[0][active[0] >= 0].tolist() == mask[0, t].nonzero().flatten().tolist()


def test_synthetic_ruler_diagnostic_does_not_force_needle_indices():
    torch.manual_seed(10)
    suite = RULERBenchmarkSuite(d_model=8)
    block = _small_block()
    block.w_sink = 1
    block.w_nursery = 2
    block.k_max = 0
    with torch.no_grad():
        block.tau.fill_(1e6)
        x, _, positions = suite.generate_ruler_sequence(
            task_type="niah", seq_len=64, num_needles=1, target_needle_idx=0
        )
        _, aux = suite.run_memory_efficient_forward(block, x)

    assert positions[0] not in aux["active_idx"]
    assert aux["active_idx"] == [0, 62, 63]
