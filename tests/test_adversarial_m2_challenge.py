"""Adversarial Challenge Test Suite for Milestone 2: Pillar 2 (distilled_model) & Three-Zone Cache.

Author: Challenger 2 (critic, specialist)
Tests:
  1. Three-Zone Cache Generation Consistency:
     - Prompt lengths T0 in [1, 5, 17, 65, 129] x Generation lengths N in [1, 5, 15]
     - Greedy decoding bit-for-bit equivalence (use_cache=True vs use_cache=False)
     - Cache step latency scaling O(1)
  2. SVD Weight Adaptation & Seeding:
     - Extreme and non-divisible matrix dimensions
     - All-zero input matrices
     - Random orthonormal bases with theoretical energy preservation
     - Rank padding vs truncation and input dimension validation
  3. Mamba-2 Rolling Conv State Numerical Invariance:
     - Single-step and irregular chunk autoregressive decoding vs prefill
"""

import time
import math
import unittest
import numpy as np
import torch
import torch.nn.functional as F

from stateroute.models.full_model import StateRouteCausalLM, StateRouteModelConfig
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy
from stateroute.distill.svd_seeding import adapt_svd_wb_to_b_proj, seed_wb_from_wk
from stateroute.models.mamba2_ssd import Mamba2BlockSSD


class TestAdversarialThreeZoneCacheGeneration(unittest.TestCase):
    """Stress tests ThreeZone cache generation against uncached greedy decoding."""

    def setUp(self):
        self.cfg = StateRouteModelConfig(
            vocab_size=1000,
            d_model=128,
            num_hidden_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            d_state=16,
            full_attention_interval=1,
            w_sink=4,
            w_nursery=128,
            k_max=2048,
            block_size=16,
        )

    def test_cache_active_indices_no_duplicate_sinks(self):
        """
        Adversarial Challenge: Verifies that get_active_kv() does NOT return duplicate
        indices for sink tokens [0, w_sink).
        """
        cache = ThreeZoneMemoryHierarchy(
            w_sink=4,
            w_nursery=128,
            k_max=2048,
            block_size=16,
            head_dim=32,
            num_heads=2,
        )
        for t in range(6):
            k = torch.randn(1, 2, 1, 32)
            v = torch.randn(1, 2, 1, 32)
            p = torch.tensor([[0.1]])
            _, _, act_idx = cache.step(k, v, p)

        idx_list = act_idx[0].tolist()
        unique_indices = list(set(idx_list))
        self.assertEqual(
            len(idx_list),
            len(unique_indices),
            f"Active KV cache contains duplicate token indices: {idx_list}",
        )

    def test_cache_consistency_matrix_t0_and_n(self):
        """
        Adversarial Challenge: Tests greedy decoding bit-for-bit equivalence between
        use_cache=True and use_cache=False across prompt lengths T0 in [1, 5, 17, 65, 129]
        and generation lengths N in [1, 5, 15].
        """
        model = StateRouteCausalLM(self.cfg)
        model.eval()

        t0_list = [1, 5, 17, 65, 129]
        n_list = [1, 5, 15]

        mismatches = []
        for t0 in t0_list:
            for n in n_list:
                torch.manual_seed(100 + t0 * 10 + n)
                input_ids = torch.randint(0, 1000, (1, t0))
                with torch.no_grad():
                    out_cached = model.generate(
                        input_ids, max_new_tokens=n, temperature=0.0, use_cache=True
                    )
                    out_uncached = model.generate(
                        input_ids, max_new_tokens=n, temperature=0.0, use_cache=False
                    )

                if not torch.equal(out_cached, out_uncached):
                    mismatches.append(
                        f"T0={t0}, N={n}: cached={out_cached[0, t0:].tolist()} vs uncached={out_uncached[0, t0:].tolist()}"
                    )

        self.assertEqual(
            len(mismatches),
            0,
            f"Cache consistency failure: {len(mismatches)} configurations diverged!\n"
            + "\n".join(mismatches),
        )

    def test_cache_step_latency_constant_scaling(self):
        """
        Adversarial Challenge: Tests cache step latency to confirm per-step time is
        constant O(1) and does not grow with generated sequence length.
        """
        model = StateRouteCausalLM(self.cfg)
        model.eval()

        input_ids = torch.randint(0, 1000, (1, 32))
        num_steps = 40

        with torch.no_grad():
            _, past = model(input_ids, use_cache=True)
            next_tok = torch.tensor([[42]])
            latencies = []
            for _ in range(num_steps):
                t0 = time.perf_counter()
                logits, past = model(next_tok, past_key_values=past, use_cache=True)
                latencies.append((time.perf_counter() - t0) * 1000)
                next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

        early_avg = sum(latencies[:10]) / 10
        late_avg = sum(latencies[-10:]) / 10
        growth_ratio = late_avg / max(early_avg, 1e-4)

        # Constant O(1) step time should have growth ratio < 1.5x
        self.assertLess(
            growth_ratio,
            1.5,
            f"Cache step latency grew significantly: early={early_avg:.2f}ms, late={late_avg:.2f}ms, growth={growth_ratio:.2f}x",
        )


class TestAdversarialSVDWeightAdaptation(unittest.TestCase):
    """Adversarial stress tests for SVD projection seeding and shape adaptation."""

    def test_zero_matrix_adaptation(self):
        """Tests adapt_svd_wb_to_b_proj with an all-zero matrix."""
        wb_zero = np.zeros((4096, 128), dtype=np.float32)
        out = adapt_svd_wb_to_b_proj(wb_zero, num_heads=16, d_inner=2048, d_state=64)
        self.assertEqual(out.shape, (16 * 64, 2048))
        self.assertTrue(torch.all(out == 0))

    def test_zero_matrix_svd_energy(self):
        """Tests seed_wb_from_wk energy calculation on zero matrix."""
        wk_zero = np.zeros((128, 512), dtype=np.float32)
        wb_z, s_z, ratio = seed_wb_from_wk(wk_zero, d_state=32)
        self.assertEqual(ratio, 0.0)
        self.assertEqual(wb_z.shape, (512, 32))

    def test_extreme_non_divisible_dimensions(self):
        """Tests adapt_svd_wb_to_b_proj with odd, non-divisible dimensions."""
        wb_odd = np.random.randn(7, 3).astype(np.float32)
        out = adapt_svd_wb_to_b_proj(wb_odd, num_heads=5, d_inner=19, d_state=11)
        self.assertEqual(out.shape, (5 * 11, 19))
        self.assertFalse(torch.isnan(out).any())
        self.assertFalse(torch.isinf(out).any())

    def test_rank_padding_zero_integrity(self):
        """Verifies that rank padding preserves exact zero values in unseeded channels."""
        wb_small = np.random.randn(256, 16).astype(np.float32)
        num_heads = 4
        d_state = 64
        d_inner = 128
        out = adapt_svd_wb_to_b_proj(wb_small, num_heads=num_heads, d_inner=d_inner, d_state=d_state)

        for h in range(num_heads):
            # Channels [16:64] for each head must be strictly zero
            padded_slice = out[h * d_state + 16 : (h + 1) * d_state, :]
            self.assertTrue(
                torch.all(padded_slice == 0),
                f"Head {h} padded channels contain non-zero values!",
            )

    def test_random_orthonormal_energy_preservation(self):
        """Verifies that an orthonormal matrix preserves exactly d_state / D energy."""
        np.random.seed(42)
        D = 128
        d_state = 32
        A = np.random.randn(D, D).astype(np.float32)
        Q, _ = np.linalg.qr(A)

        wb, s, energy_ratio = seed_wb_from_wk(Q, d_state=d_state)
        expected_ratio = d_state / D
        self.assertAlmostEqual(energy_ratio, expected_ratio, places=5)
        self.assertTrue(np.allclose(s, 1.0, atol=1e-5))

    def test_invalid_input_shapes_raise_error(self):
        """Verifies that non-2D tensors raise ValueError."""
        with self.assertRaises(ValueError):
            adapt_svd_wb_to_b_proj(np.zeros((10,)), num_heads=2, d_inner=4, d_state=4)
        with self.assertRaises(ValueError):
            adapt_svd_wb_to_b_proj(np.zeros((2, 3, 4)), num_heads=2, d_inner=4, d_state=4)


class TestAdversarialMamba2ConvState(unittest.TestCase):
    """Stress tests Mamba-2 rolling conv_state under irregular chunk patterns."""

    def test_irregular_chunked_vs_prefill_equivalence(self):
        """Tests that irregular chunk decoding matches full sequence prefill to < 1e-6."""
        torch.manual_seed(42)
        block = Mamba2BlockSSD(d_model=64, d_state=16, d_conv=4, num_heads=4, head_dim=16)
        block.eval()

        x = torch.randn(1, 16, 64)
        with torch.no_grad():
            y_full, _, _, _ = block(x)

        chunks = [5, 1, 3, 1, 6]
        y_seq = []
        prev_s, conv_s = None, None
        curr_idx = 0
        with torch.no_grad():
            for c_len in chunks:
                x_c = x[:, curr_idx : curr_idx + c_len, :]
                y_c, _, prev_s, conv_s = block(x_c, prev_state=prev_s, conv_state=conv_s)
                y_seq.append(y_c)
                curr_idx += c_len

        y_cat = torch.cat(y_seq, dim=1)
        max_err = (y_full - y_cat).abs().max().item()
        self.assertLess(
            max_err,
            1e-6,
            f"Mamba-2 irregular chunk decoding diverged from prefill: max error = {max_err:.6e}",
        )


if __name__ == "__main__":
    unittest.main()
