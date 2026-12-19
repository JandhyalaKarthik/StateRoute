"""Unit test for Synthetic Multi-Needle Associative Recall Benchmark."""

import unittest
import torch

from stateroute.eval.associative_recall import SyntheticRecallBenchmark, NeedleTaskConfig
from stateroute.models.stateroute_block import StateRouteSSMBlock


class TestAssociativeRecall(unittest.TestCase):
    def test_needle_generation_and_routing(self):
        cfg = NeedleTaskConfig(seq_len=512, d_model=256, num_needles=3)
        bench = SyntheticRecallBenchmark(cfg)

        x, target_val, positions, target_key = bench.generate_synthetic_needle_sequence(target_needle_idx=0)
        self.assertEqual(x.shape, (1, 512, 256))
        self.assertEqual(len(positions), 3)

        block = StateRouteSSMBlock(
            d_model=256,
            d_state=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            half_w=16,
            block_size=16,
            tau_init=1.8,
        )

        results = bench.evaluate_block(block, target_density=0.15)
        self.assertEqual(results["sequence_length"], 512)
        self.assertLessEqual(results["active_cache_tokens"], results["dense_kv_tokens"])
        self.assertAlmostEqual(
            results["active_history_fraction"],
            results["active_cache_tokens"] / results["dense_kv_tokens"],
        )
        print(
            f"\n[TestRecall] Active cache holds {results['active_cache_tokens']}/"
            f"{results['dense_kv_tokens']} tokens."
        )


if __name__ == "__main__":
    unittest.main()
