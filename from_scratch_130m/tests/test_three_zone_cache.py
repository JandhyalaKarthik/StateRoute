"""Unit tests for Three-Zone Cache with Exact Monotonic Stack Elder-Rule Graduation."""

import sys
from pathlib import Path
import unittest
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.three_zone_cache import (
    ThreeZoneMemoryHierarchy130M,
    LayerWiseThreeZoneCacheManager130M,
)
from stateroute.core.three_zone_cache import build_prefix_active_mask


class TestThreeZoneCache130M(unittest.TestCase):

    def test_sink_retention(self):
        """Permanent retention of first w_sink tokens in Zone 1."""
        cache = ThreeZoneMemoryHierarchy130M(
            w_sink=4,
            w_nursery=8,
            k_max=16,
            head_dim=16,
            num_heads=2,
        )

        for t in range(20):
            k = torch.randn(1, 2, 1, 16)
            v = torch.randn(1, 2, 1, 16)
            prom = torch.tensor([[0.9 if t == 10 else 0.1]])
            cache.step(k, v, prom)

        self.assertEqual(cache.sink_indices.tolist()[0], [0, 1, 2, 3])

    def test_deferred_graduation_with_elder_rule(self):
        """Tokens graduate into Zone 3 when topological persistence exceeds threshold."""
        cache = ThreeZoneMemoryHierarchy130M(
            w_sink=2,
            w_nursery=4,
            k_max=16,
            head_dim=16,
            num_heads=2,
        )

        # Feed 10 tokens where token 3 is a prominent peak
        for t in range(10):
            k = torch.full((1, 2, 1, 16), float(t))
            v = torch.full((1, 2, 1, 16), float(t))
            # Norm has a peak at t=3 surrounded by valleys
            norm = torch.tensor([[5.0 if t == 3 else 0.5]])
            prom = torch.tensor([[0.9 if t == 3 else 0.1]])
            cache.step(k, v, prom, norm_t=norm)

        zone3_indices = [idx.item() for idx in cache.zone3_indices]
        self.assertIn(3, zone3_indices)
        print(f"\n[TestThreeZone130M] Zone 3 tenured indices: {zone3_indices}")

    def test_chronological_ordering(self):
        """Active KV tensors must be strictly sorted by chronological index."""
        cache = ThreeZoneMemoryHierarchy130M(
            w_sink=2,
            w_nursery=4,
            k_max=8,
            head_dim=16,
            num_heads=2,
        )

        for t in range(12):
            k = torch.randn(1, 2, 1, 16)
            v = torch.randn(1, 2, 1, 16)
            norm = torch.tensor([[6.0 if t in (3, 7) else 1.0]])
            prom = torch.tensor([[0.9 if t in (3, 7) else 0.1]])
            act_k, act_v, act_idx = cache.step(k, v, prom, norm_t=norm)

        indices = act_idx[0].tolist()
        # Verify strictly monotonically increasing
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(len(indices), len(set(indices)))

    def test_static_slab_overlapping_successors_survive_tie_eviction(self):
        """Shared successor stays live until its last owning anchor is evicted."""
        scores = torch.tensor(
            [[0.90, 0.85, 0.10, 0.10, 0.95, 0.10, 0.90, 0.10, 1.00, 0.10, 0.80, 0.10]]
        )
        threshold = 0.5
        w_sink, w_nursery, k_max = 0, 2, 4
        expected_masks = build_prefix_active_mask(
            scores,
            w_sink=w_sink,
            w_nursery=w_nursery,
            k_max=k_max,
            threshold=threshold,
            admission_span=1,
        )
        token_values = torch.arange(scores.shape[1], dtype=torch.float32)
        keys = token_values.view(1, 1, -1, 1).expand(1, 1, -1, 2).clone()
        values = keys + 100.0
        cache = ThreeZoneMemoryHierarchy130M(
            w_sink=w_sink,
            w_nursery=w_nursery,
            k_max=k_max,
            head_dim=2,
            num_heads=1,
            admission_span=1,
        )

        for query in range(scores.shape[1]):
            active_k, active_v, active_indices = cache.step_static(
                keys[:, :, query : query + 1],
                values[:, :, query : query + 1],
                scores[:, query : query + 1],
                threshold=threshold,
            )
            expected = set(expected_masks[0, query].nonzero().flatten().tolist())
            actual_positions = active_indices[0][active_indices[0] >= 0].tolist()
            self.assertEqual(set(actual_positions), expected)
            self.assertEqual(len(actual_positions), len(set(actual_positions)))
            self.assertLessEqual(len(actual_positions), w_sink + w_nursery + k_max)
            for position in expected:
                slot = (active_indices[0] == position).nonzero().flatten()
                self.assertEqual(slot.numel(), 1)
                torch.testing.assert_close(
                    active_k[0, 0, slot[0]], keys[0, 0, position]
                )
                torch.testing.assert_close(
                    active_v[0, 0, slot[0]], values[0, 0, position]
                )

            if query == 6:
                # Anchor 1 is evicted by the higher-scoring anchor 4. Token 1
                # remains owned by anchor 0; token 2 has no remaining owner.
                self.assertEqual(set(cache.zone3_anchor_indices), {0, 4})
                retained = {
                    int(position): int(refcount)
                    for position, refcount in zip(
                        cache.token_pos[0].tolist(), cache.token_refcount[0].tolist()
                    )
                    if position >= 0
                }
                self.assertEqual(retained.get(1), 1)
                self.assertNotIn(2, retained)

    def test_static_slab_matches_prefix_policy_under_tie_stress(self):
        """Batched streaming masks match the full causal reference with ties."""
        generator = torch.Generator().manual_seed(20261123)
        score_options = torch.tensor([0.0, 0.4, 0.8, 1.0, 1.0, 1.5])
        batch_size, length = 2, 24
        w_sink, w_nursery, k_max, span = 1, 4, 8, 1

        for _trial in range(16):
            draw = torch.randint(
                0, len(score_options), (batch_size, length), generator=generator
            )
            scores = score_options[draw]
            expected_masks = build_prefix_active_mask(
                scores,
                w_sink=w_sink,
                w_nursery=w_nursery,
                k_max=k_max,
                threshold=0.5,
                admission_span=span,
            )
            token_positions = torch.arange(length, dtype=torch.float32).view(1, 1, length, 1)
            batch_offsets = (torch.arange(batch_size, dtype=torch.float32) * length).view(
                batch_size, 1, 1, 1
            )
            keys = (token_positions + batch_offsets).expand(batch_size, 1, length, 2).clone()
            values = keys + 100.0
            cache = ThreeZoneMemoryHierarchy130M(
                w_sink=w_sink,
                w_nursery=w_nursery,
                k_max=k_max,
                head_dim=2,
                num_heads=1,
                admission_span=span,
            )

            for query in range(length):
                _active_k, _active_v, active_indices = cache.step_static(
                    keys[:, :, query : query + 1],
                    values[:, :, query : query + 1],
                    scores[:, query : query + 1],
                    threshold=0.5,
                )
                for row in range(batch_size):
                    expected = set(
                        expected_masks[row, query].nonzero().flatten().tolist()
                    )
                    actual = set(
                        active_indices[row][active_indices[row] >= 0].tolist()
                    )
                    self.assertEqual(actual, expected)
                self.assertLessEqual(int(cache.token_refcount.max()), 2)

            prefilling = ThreeZoneMemoryHierarchy130M(
                w_sink=w_sink,
                w_nursery=w_nursery,
                k_max=k_max,
                head_dim=2,
                num_heads=1,
                admission_span=span,
            )
            prefilling.prefill_sequence(keys, values, scores, threshold=0.5)
            _, _, streamed_indices = cache.get_active_kv()
            _, _, prefilled_indices = prefilling.get_active_kv()
            torch.testing.assert_close(streamed_indices, prefilled_indices)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires accessible Apple Metal")
    def test_mps_static_slab_matches_prefix_policy_with_overlapping_spans(self):
        device = torch.device("mps")
        scores = torch.tensor(
            [[0.90, 0.85, 0.10, 0.10, 0.95, 0.10, 0.90, 0.10, 1.00, 0.10]],
            device=device,
        )
        keys = torch.arange(10, dtype=torch.float32, device=device).view(1, 1, 10, 1)
        keys = keys.expand(1, 1, 10, 2).clone()
        values = keys + 50.0
        expected_masks = build_prefix_active_mask(
            scores, 0, 2, 4, 0.5, admission_span=1
        )
        cache = ThreeZoneMemoryHierarchy130M(
            w_sink=0,
            w_nursery=2,
            k_max=4,
            head_dim=2,
            num_heads=1,
            device=device,
            admission_span=1,
        )
        for query in range(scores.shape[1]):
            active_k, active_v, active_indices = cache.step_static(
                keys[:, :, query : query + 1],
                values[:, :, query : query + 1],
                scores[:, query : query + 1],
                threshold=0.5,
            )
            self.assertEqual(active_k.shape[2], 6)
            expected = set(expected_masks[0, query].nonzero().flatten().cpu().tolist())
            actual = set(active_indices[0][active_indices[0] >= 0].cpu().tolist())
            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), int((active_indices[0] >= 0).sum().item()))
            for position in expected:
                slot = (active_indices[0] == position).nonzero().flatten()
                self.assertEqual(slot.numel(), 1)
                torch.testing.assert_close(
                    active_k[0, 0, slot[0]], keys[0, 0, position]
                )
                torch.testing.assert_close(
                    active_v[0, 0, slot[0]], values[0, 0, position]
                )

    def test_layer_wise_cache_manager(self):
        """Verifies multi-layer cache coordination across all 12 layers."""
        manager = LayerWiseThreeZoneCacheManager130M(
            num_layers=12,
            w_sink=2,
            w_nursery=4,
            k_max=8,
            head_dim=16,
            num_heads=2,
        )
        self.assertEqual(len(manager.layer_caches), 12)
        l0 = manager.get_layer_cache(0)
        l11 = manager.get_layer_cache(11)
        self.assertIsNotNone(l0)
        self.assertIsNotNone(l11)
        with self.assertRaises(KeyError):
            manager.get_layer_cache(12)


if __name__ == "__main__":
    unittest.main()
