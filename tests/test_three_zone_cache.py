"""Unit tests for Three-Zone Dynamic Memory Hierarchy & Deferred Graduation."""

import unittest
import torch

from stateroute.core.three_zone_cache import (
    ThreeZoneMemoryHierarchy,
    build_prefix_active_mask,
    build_prefix_active_mask_for_queries,
)


class TestThreeZoneMemoryHierarchy(unittest.TestCase):
    def test_zero_zone3_budget_is_a_sliding_window_cache(self):
        cache = ThreeZoneMemoryHierarchy(
            w_sink=1,
            w_nursery=2,
            k_max=0,
            head_dim=2,
            num_heads=1,
        )
        keys = torch.arange(6, dtype=torch.float32).view(1, 1, 6, 1)
        keys = keys.expand(1, 1, 6, 2).clone()
        values = keys + 100
        cache.prefill_sequence(
            keys, values, torch.ones(1, 6), threshold=0.0
        )
        self.assertEqual(cache.total_tokens_seen, 6)
        self.assertEqual(cache.zone3_indices, [])
        _, _, prefilled = cache.get_active_kv()
        self.assertEqual(prefilled[0].tolist(), [0, 4, 5])

        next_key = torch.full((1, 1, 1, 2), 6.0)
        _, _, active = cache.step(
            next_key, next_key + 100, torch.ones(1, 1), threshold=0.0
        )
        self.assertEqual(cache.zone3_indices, [])
        self.assertEqual(active[0].tolist(), [0, 5, 6])

    def test_query_tiled_mask_matches_full_mask_with_precomputed_ranking(self):
        scores = torch.tensor(
            [[0.5, 0.2, 0.9, 0.9, 0.1, 0.7, 0.3, 0.8]],
            dtype=torch.float32,
        )
        options = dict(
            w_sink=1,
            w_nursery=2,
            k_max=4,
            threshold=0.25,
            admission_span=1,
        )
        full = build_prefix_active_mask(scores, **options)
        ranking = torch.argsort(scores, dim=1, descending=True, stable=True)
        tiled = torch.cat(
            [
                build_prefix_active_mask_for_queries(
                    scores,
                    start,
                    min(8, start + 3),
                    **options,
                    ranked_indices=ranking,
                )
                for start in range(0, 8, 3)
            ],
            dim=1,
        )
        torch.testing.assert_close(tiled, full)

    def test_successor_span_matches_prefill_mask_during_streaming(self):
        scores = torch.arange(8, dtype=torch.float32).view(1, 8)
        keys = scores.view(1, 1, 8, 1).expand(1, 1, 8, 2).clone()
        values = keys + 100
        config = dict(
            w_sink=0,
            w_nursery=1,
            k_max=4,
            head_dim=2,
            num_heads=1,
            admission_span=1,
        )

        prefill_cache = ThreeZoneMemoryHierarchy(**config)
        prefill_cache.prefill_sequence(keys, values, scores, threshold=-1.0)
        _, _, prefill_indices = prefill_cache.get_active_kv()
        expected_final = build_prefix_active_mask(
            scores, 0, 1, 4, -1.0, admission_span=1
        )[0, -1]
        self.assertEqual(
            prefill_indices[0].tolist(),
            torch.nonzero(expected_final, as_tuple=False).flatten().tolist(),
        )
        self.assertLessEqual(int(prefill_cache.get_active_token_counts()[0]), 5)

        stream_cache = ThreeZoneMemoryHierarchy(**config)
        for t in range(8):
            key_t = keys[:, :, t : t + 1]
            value_t = values[:, :, t : t + 1]
            _, _, active_indices = stream_cache.step(
                key_t, value_t, scores[:, t : t + 1], threshold=-1.0
            )
            expected_scores = scores[:, : t + 1]
            expected_mask = build_prefix_active_mask(
                expected_scores, 0, 1, 4, -1.0, admission_span=1
            )[0, -1]
            actual = sorted(index for index in active_indices[0].tolist() if index >= 0)
            expected = torch.nonzero(expected_mask, as_tuple=False).flatten().tolist()
            self.assertEqual(actual, expected, f"streaming disagreement at token {t}")

    def test_span_successor_graduates_and_is_evicted_with_its_anchor(self):
        cache = ThreeZoneMemoryHierarchy(
            w_sink=0,
            w_nursery=2,
            k_max=4,
            head_dim=2,
            num_heads=1,
            admission_span=1,
        )
        scores = [0.9, 0.1, 0.8, 0.1, 0.95, 0.1, 0.1]
        keys = torch.arange(len(scores), dtype=torch.float32).view(1, 1, -1, 1)
        keys = keys.expand(1, 1, -1, 2).clone()
        values = keys + 100

        for position, score in enumerate(scores):
            _, _, active = cache.step(
                keys[:, :, position : position + 1],
                values[:, :, position : position + 1],
                torch.tensor([[score]]),
                threshold=0.5,
            )
            active_set = {int(index) for index in active[0].tolist() if index >= 0}
            zone3_set = {
                int(index[0, 0]) for index in cache.zone3_indices
            }
            if position == 3:
                # Anchor 0 graduated at q=2 and carried token 1 across its
                # next-step graduation without admitting token 1 as an anchor.
                self.assertEqual(zone3_set, {0, 1})
                self.assertIn(1, active_set)
            if position == 6:
                # Anchor 4 replaces weaker anchor 2 atomically. Its successor
                # 3 must be released too; it is no longer in the nursery.
                self.assertEqual(set(cache.zone3_anchor_indices), {0, 4})
                self.assertFalse({2, 3} & zone3_set)
                self.assertLessEqual(
                    int(cache.get_active_token_counts().max()),
                    cache.w_sink + cache.w_nursery + cache.k_max,
                )

    def test_equal_score_ties_match_prefill_and_streaming_selection(self):
        for span, budget in ((0, 2), (1, 4)):
            scores = torch.ones((1, 9), dtype=torch.float32)
            keys = scores.view(1, 1, 9, 1).expand(1, 1, 9, 2).clone()
            values = keys + 10
            options = dict(
                w_sink=0,
                w_nursery=1,
                k_max=budget,
                head_dim=2,
                num_heads=1,
                admission_span=span,
            )
            cache = ThreeZoneMemoryHierarchy(**options)
            for t in range(9):
                _, _, active = cache.step(
                    keys[:, :, t : t + 1],
                    values[:, :, t : t + 1],
                    scores[:, t : t + 1],
                    threshold=0.0,
                )
                expected = build_prefix_active_mask(
                    scores[:, : t + 1],
                    0,
                    1,
                    budget,
                    0.0,
                    admission_span=span,
                )[0, -1]
                active_set = sorted(
                    int(index) for index in active[0].tolist() if index >= 0
                )
                expected_set = torch.nonzero(expected, as_tuple=False).flatten().tolist()
                self.assertEqual(active_set, expected_set)
            self.assertEqual(
                sorted(set(cache.zone3_anchor_indices)), [0, 1]
            )

    def test_sink_retention(self):
        """The first w_sink=4 tokens must remain in Zone 1 permanently."""
        cache = ThreeZoneMemoryHierarchy(
            w_sink=4,
            w_nursery=8,
            k_max=16,
            block_size=4,
            head_dim=16,
            num_heads=2,
        )

        for t in range(20):
            k = torch.randn(1, 2, 1, 16)
            v = torch.randn(1, 2, 1, 16)
            prom = torch.tensor([[0.8 if t == 10 else 0.1]])
            act_k, act_v, act_idx = cache.step(k, v, prom)

        # Sinks must contain indices 0, 1, 2, 3
        self.assertEqual(cache.sink_indices.tolist()[0], [0, 1, 2, 3])

    def test_nursery_deferred_graduation(self):
        """Tokens should graduate from Nursery to Zone 3 when prominence > 0.5."""
        cache = ThreeZoneMemoryHierarchy(
            w_sink=2,
            w_nursery=4,
            k_max=16,
            block_size=2,
            head_dim=16,
            num_heads=2,
        )

        # Feed 10 tokens where token 3 has high prominence
        for t in range(10):
            k = torch.full((1, 2, 1, 16), float(t))
            v = torch.full((1, 2, 1, 16), float(t))
            prom = torch.tensor([[0.9 if t == 3 else 0.1]])
            cache.step(k, v, prom)

        # Token 3 must have graduated to Zone 3!
        zone3_indices = [idx.item() for idx in cache.zone3_indices]
        self.assertIn(3, zone3_indices)
        print(f"\n[TestThreeZone] Zone 3 tenured indices: {zone3_indices}")


if __name__ == "__main__":
    unittest.main()
