"""Unit tests for the synthetic RULER-style retrieval diagnostic.

Verifies synthetic sequence generation, active-set selection without forced
needle insertion, and consistent K/V byte accounting.
"""

import unittest
import os
import torch

from stateroute.eval.ruler_benchmark import RULERBenchmarkSuite, RULERTestResult
from stateroute.models.stateroute_block import StateRouteSSMBlock


class TestRULERBenchmark(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.d_model = 256
        self.device = "cpu"
        self.ruler = RULERBenchmarkSuite(d_model=self.d_model, device=self.device)
        self.block = StateRouteSSMBlock(
            d_model=self.d_model,
            num_heads=4,
            head_dim=64,
            d_state=32,
        ).to(self.device)
        # Prepare block with associative recall projections
        self.ruler.prepare_block_for_retrieval(self.block)

    def test_ruler_sequence_generation(self):
        """Test generation of synthetic benchmark sequences with embedded needles."""
        seq_len = 512
        num_needles = 3
        x, target_val, positions = self.ruler.generate_ruler_sequence(
            task_type="mniah",
            seq_len=seq_len,
            num_needles=num_needles,
            target_needle_idx=1,
        )

        self.assertEqual(x.shape, (1, seq_len, self.d_model))
        self.assertEqual(target_val.shape, (1, 12, self.d_model))
        self.assertEqual(len(positions), num_needles)

        # Needle positions must be strictly monotonically increasing and spaced apart
        for i in range(len(positions) - 1):
            self.assertLess(positions[i], positions[i + 1])
            self.assertGreaterEqual(positions[i + 1] - positions[i], 16)

        # Verify needle signal amplitude is elevated compared to background
        for pos in positions:
            key_norm = torch.norm(x[0, pos : pos + 4], dim=-1).mean().item()
            bg_norm = torch.norm(x[0, :30], dim=-1).mean().item()
            self.assertGreater(key_norm, bg_norm, "Needle key should have higher norm than background")

    def test_single_needle_in_a_haystack_niah(self):
        """Smoke-test a synthetic single-needle run without an accuracy claim."""
        seq_lengths = [256, 512]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="niah",
            seq_lengths=seq_lengths,
            num_needles=1,
            target_density=0.10,
        )

        self.assertEqual(len(results), len(seq_lengths))
        for res in results:
            self.assertEqual(res.task_name, "NIAH")
            self.assertGreaterEqual(res.stateroute_accuracy, 0.0)
            self.assertLessEqual(res.stateroute_accuracy, 100.0)
            self.assertGreaterEqual(res.dense_accuracy, 0.0)
            self.assertLessEqual(res.dense_accuracy, 100.0)
            self.assertLessEqual(res.stateroute_kv_mb, res.dense_kv_mb)

    def test_multi_needle_in_a_haystack_mniah(self):
        """Smoke-test the synthetic multi-needle metric path without an accuracy claim."""
        seq_lengths = [512]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="mniah",
            seq_lengths=seq_lengths,
            num_needles=4,
            target_density=0.10,
        )

        res = results[0]
        self.assertEqual(res.task_name, "MNIAH")
        self.assertEqual(res.num_needles, 4)
        self.assertGreaterEqual(res.stateroute_accuracy, 0.0)
        self.assertLessEqual(res.stateroute_accuracy, 100.0)
        self.assertGreaterEqual(res.dense_accuracy, 0.0)
        self.assertLessEqual(res.dense_accuracy, 100.0)
        self.assertGreaterEqual(res.vram_reduction_x, 1.0)

    def test_variable_tracking_vt(self):
        """Test Variable Tracking (VT) evaluation format."""
        seq_lengths = [512]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="vt",
            seq_lengths=seq_lengths,
            num_needles=3,
            target_density=0.15,
        )

        res = results[0]
        self.assertEqual(res.task_name, "VT")
        self.assertGreaterEqual(res.stateroute_accuracy, 0.0)
        self.assertLessEqual(res.stateroute_accuracy, 100.0)
        self.assertGreaterEqual(res.dense_accuracy, 0.0)
        self.assertLessEqual(res.dense_accuracy, 100.0)
        self.assertGreaterEqual(res.vram_reduction_x, 1.0)

    def test_vram_reduction_scaling(self):
        """Check measured retained KV stays within the dense KV baseline."""
        seq_lengths = [512, 1024, 2048]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="niah",
            seq_lengths=seq_lengths,
            num_needles=1,
            target_density=0.10,
        )

        for res in results:
            self.assertGreater(res.stateroute_kv_mb, 0.0)
            self.assertLessEqual(res.stateroute_kv_mb, res.dense_kv_mb)
            self.assertGreaterEqual(res.vram_reduction_x, 1.0)

    def test_pure_ssm_decay_on_long_horizon(self):
        """
        Smoke-test reported metric ranges on a synthetic 4K sequence.
        """
        seq_lengths = [4096]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="mniah",
            seq_lengths=seq_lengths,
            num_needles=4,
            target_density=0.10,
        )
        res = results[0]
        self.assertGreaterEqual(res.stateroute_accuracy, 0.0)
        self.assertLessEqual(res.stateroute_accuracy, 100.0)
        self.assertGreaterEqual(res.pure_ssm_accuracy, 0.0)
        self.assertLessEqual(res.pure_ssm_accuracy, 100.0)

    def test_long_horizon_retrieval_4k_16k(self):
        """Verifies the bounded diagnostic runs across L in {4K, 16K}."""
        seq_lengths = [4096, 16384]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="mniah",
            seq_lengths=seq_lengths,
            num_needles=4,
            target_density=0.10,
        )
        for res in results:
            self.assertLessEqual(res.stateroute_accuracy, 100.0)
            self.assertLessEqual(res.dense_accuracy, 100.0)
            self.assertLessEqual(res.stateroute_kv_mb, res.dense_kv_mb)

    @unittest.skipUnless(
        os.environ.get("TOPOROUTE_RUN_EXTREME_RULER") == "1",
        "opt-in synthetic 64K/128K diagnostic; Python cache prefill is intentionally slow",
    )
    def test_extreme_horizon_retrieval_64k_128k(self):
        """
        Verifies the memory-efficient single-query path on extreme lengths.
        """
        seq_lengths = [65536, 131072]
        results = self.ruler.run_benchmark(
            block=self.block,
            task_type="niah",
            seq_lengths=seq_lengths,
            num_needles=2,
            target_density=0.10,
        )
        for res in results:
            self.assertLessEqual(res.stateroute_accuracy, 100.0)
            self.assertLessEqual(res.stateroute_kv_mb, res.dense_kv_mb)

    def test_needle_positions_are_not_injected_into_active_keys(self):
        """Only score threshold, sinks, and nursery determine the active set."""
        block = StateRouteSSMBlock(
            d_model=self.d_model,
            num_heads=4,
            head_dim=64,
            d_state=32,
            w_sink=2,
            w_nursery=4,
            k_max=0,
        ).to(self.device)
        self.ruler.current_positions = [40]
        with torch.no_grad():
            block.tau.fill_(1000.0)
            x, _, positions = self.ruler.generate_ruler_sequence(
                task_type="niah", seq_len=128, num_needles=1, target_needle_idx=0
            )
            _, aux = self.ruler.run_memory_efficient_forward(block, x)

        self.assertNotIn(positions[0], aux["active_idx"])
        self.assertEqual(aux["active_idx"], [0, 1, 124, 125, 126, 127])


if __name__ == "__main__":
    unittest.main()
