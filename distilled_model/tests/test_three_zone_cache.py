"""Unit tests for Three-Zone Dynamic Memory Hierarchy & Deferred Graduation."""

import unittest
import torch

from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy


class TestThreeZoneMemoryHierarchy(unittest.TestCase):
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
