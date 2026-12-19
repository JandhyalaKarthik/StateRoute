"""Adversarial stress tests for Milestone 2 (distilled_model / RULER / Mamba-2).

Challenger 1 Adversarial Suite:
1. Mamba-2 Rolling Conv State arbitrary sequence chunking equivalence (< 1e-6).
2. Extreme long-horizon (64K, 128K) streaming memory and runtime scalability.
3. RULER verification integrity: zero tolerance for shortcuts, false positives,
   or unverified retrievals (corrupted keys, distractors, threshold bypass).
"""

import time
import unittest
import torch
import torch.nn.functional as F

from stateroute.eval.ruler_benchmark import RULERBenchmarkSuite
from stateroute.models.stateroute_block import StateRouteSSMBlock
from stateroute.models.mamba2_ssd import Mamba2BlockSSD


class TestMamba2RollingConvAdversarial(unittest.TestCase):
    """Adversarial tests for Mamba-2 rolling convolutional state."""

    def setUp(self):
        torch.manual_seed(42)
        self.block = Mamba2BlockSSD(
            d_model=128,
            d_state=32,
            d_conv=4,
            num_heads=4,
            head_dim=32,
            chunk_size=64,
        )
        self.block.eval()

    def test_arbitrary_sequence_chunking_equivalence(self):
        """
        Verify that arbitrary sequence chunking (e.g. [1, 3, 7, 2, 5...])
        yields exact numerical equivalence (< 10^-6) against full sequence chunked prefill.
        """
        test_patterns = [
            [1, 3, 7, 2, 5, 8, 4, 2],                             # sum = 32
            [1, 3, 7, 2, 5, 8, 4, 2, 15, 17, 33, 64, 3, 1, 2],   # sum = 167 (crosses chunk boundaries)
            [63, 1, 64, 1, 65, 2],                                # sum = 196 (boundary transitions)
            [1] * 40,                                             # sum = 40 (pure single-step decoding)
            [7, 13, 19, 23, 29, 31, 37],                          # sum = 159 (prime lengths)
            [128, 64, 32, 16, 8, 4, 2, 1],                        # sum = 255 (dyadic decreasing)
        ]

        B = 2
        D = 128

        for pat in test_patterns:
            total_L = sum(pat)
            x = torch.randn(B, total_L, D)

            with torch.no_grad():
                y_full, _, state_full, conv_full = self.block(x)

                y_chunks = []
                state, conv = None, None
                idx = 0
                for cs in pat:
                    x_chunk = x[:, idx : idx + cs, :]
                    y_c, _, state, conv = self.block(x_chunk, prev_state=state, conv_state=conv)
                    y_chunks.append(y_c)
                    idx += cs

                y_concat = torch.cat(y_chunks, dim=1)
                diff_y = torch.max(torch.abs(y_full - y_concat)).item()
                diff_state = torch.max(torch.abs(state_full - state)).item()
                diff_conv = torch.max(torch.abs(conv_full - conv)).item()

            self.assertLess(
                diff_y, 1e-6,
                f"Pattern {pat[:4]}... len={total_L}: Output mismatch {diff_y:.2e} >= 1e-6",
            )
            self.assertLess(
                diff_state, 1e-6,
                f"Pattern {pat[:4]}... len={total_L}: Recurrent state mismatch {diff_state:.2e} >= 1e-6",
            )
            self.assertLess(
                diff_conv, 1e-6,
                f"Pattern {pat[:4]}... len={total_L}: Conv state mismatch {diff_conv:.2e} >= 1e-6",
            )


class TestRULERLongHorizonAdversarial(unittest.TestCase):
    """Stress tests for RULER benchmark at extreme horizons (64K and 128K)."""

    def setUp(self):
        torch.manual_seed(42)
        self.d_model = 256
        self.suite = RULERBenchmarkSuite(d_model=self.d_model, device="cpu")
        self.block = StateRouteSSMBlock(
            d_model=self.d_model,
            num_heads=4,
            head_dim=64,
            d_state=32,
        )
        self.suite.prepare_block_for_retrieval(self.block)
        self.block.eval()

    def test_64k_memory_and_runtime(self):
        """Test streaming memory-efficient forward and retrieval at L=65,536."""
        L = 65536
        t0 = time.perf_counter()
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=L, num_needles=4, target_needle_idx=0
        )
        gen_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        with torch.no_grad():
            out, aux = self.suite.run_memory_efficient_forward(self.block, x)
        fwd_time = time.perf_counter() - t1

        self.assertLess(fwd_time, 10.0, f"L=64K forward took too long: {fwd_time:.2f}s")
        self.assertEqual(out.shape, (1, 1, self.d_model))
        self.assertIn("query_attn", aux)
        self.assertFalse(torch.isnan(out).any(), "NaN in L=64K output")

    def test_128k_memory_and_runtime(self):
        """Test streaming memory-efficient forward and retrieval at L=131,072."""
        L = 131072
        t0 = time.perf_counter()
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=L, num_needles=4, target_needle_idx=0
        )
        gen_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        with torch.no_grad():
            out, aux = self.suite.run_memory_efficient_forward(self.block, x)
        fwd_time = time.perf_counter() - t1

        self.assertLess(fwd_time, 20.0, f"L=128K forward took too long: {fwd_time:.2f}s")
        self.assertEqual(out.shape, (1, 1, self.d_model))
        self.assertIn("query_attn", aux)
        self.assertFalse(torch.isnan(out).any(), "NaN in L=128K output")


class TestRULERIntegrityAndShortcutsAdversarial(unittest.TestCase):
    """
    Adversarial challenge for RULER benchmark retrieval verification.
    Zero tolerance for shortcuts, unverified retrievals, or false positives.
    """

    def setUp(self):
        torch.manual_seed(42)
        self.d_model = 256
        self.suite = RULERBenchmarkSuite(d_model=self.d_model, device="cpu")
        self.block = StateRouteSSMBlock(
            d_model=self.d_model,
            num_heads=4,
            head_dim=64,
            d_state=32,
        )
        self.suite.prepare_block_for_retrieval(self.block)
        self.block.eval()

    def test_single_needle_corrupted_key_must_return_false(self):
        """
        Adversarial Challenge: Single Needle NIAH with garbage query.
        When the query is corrupted to pure noise, verify_retrieval MUST return False.
        A return value of True indicates a false-positive shortcut where argmax of
        a 1-element list ([val]) trivially equals target_idx 0.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=1, target_needle_idx=0
        )
        # Corrupt the query token at x[0, -1] with pure noise
        x_corrupt = x.clone()
        x_corrupt[0, -1] = 10.0 * torch.randn_like(x[0, -1])

        with torch.no_grad():
            out, aux = self.suite.run_memory_efficient_forward(self.block, x_corrupt)

        succ, top1 = self.suite.verify_retrieval(
            attn_weights=aux["query_attn"],
            active_idx=aux["active_idx"],
            positions=positions,
            target_idx=0,
            target_val=target_val,
            out_vec=out[0, -1],
            x_seq=x_corrupt,
        )

        self.assertFalse(
            succ,
            "VULNERABILITY: verify_retrieval returned True on single needle with corrupted query! "
            "Zero tolerance for shortcuts: when query does not match needle, retrieval must fail."
        )

    def test_cosine_similarity_threshold_must_be_enforced(self):
        """
        Adversarial Challenge: Strategy 3 (Output vector similarity).
        When candidate_str and attn_weights are None, verify_retrieval relies on out_vec.
        If out_vec is random noise yielding low similarity (< threshold=0.85),
        verify_retrieval MUST return False even if target_idx happens to be the argmax.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        # Seed 1 yields noise_out with argmax at index 0, but max similarity is ~0.037 (< 0.85)
        torch.manual_seed(1)
        noise_out = torch.randn(self.d_model)

        succ, top1 = self.suite.verify_retrieval(
            attn_weights=None,
            active_idx=None,
            positions=positions,
            target_idx=0,
            target_val=target_val,
            out_vec=noise_out,
            x_seq=x,
            threshold=0.85,
        )

        self.assertFalse(
            succ,
            f"VULNERABILITY: verify_retrieval returned True on noise output vector (top1={top1}) "
            f"despite threshold=0.85! Parameter threshold is declared but ignored."
        )

    def test_corrupted_candidate_string_must_not_pass_via_fallback(self):
        """
        Adversarial Challenge: Fallthrough when candidate_str is wrong.
        When candidate_str is provided but incorrect (or contains distractors),
        it should not be salvaged by falling through to attention argmax.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=1, target_needle_idx=0
        )
        with torch.no_grad():
            out, aux = self.suite.run_memory_efficient_forward(self.block, x)

        wrong_candidate = "corrupted_payload_wrong_prediction"
        succ, top1 = self.suite.verify_retrieval(
            attn_weights=aux["query_attn"],
            active_idx=aux["active_idx"],
            positions=positions,
            target_idx=0,
            target_val=target_val,
            out_vec=out[0, -1],
            x_seq=x,
            candidate_str=wrong_candidate,
        )

        self.assertFalse(
            succ,
            "VULNERABILITY: verify_retrieval returned True when candidate_str was completely incorrect! "
            "Falling through to attention allows wrong generated text to pass evaluation."
        )

    def test_2d_out_vec_shape_robustness(self):
        """
        Adversarial Challenge: Tensor shape compatibility in Strategy 3.
        Passing out_vec of shape [1, D] (standard slice output) must not crash with
        RuntimeError: a Tensor with elements cannot be converted to Scalar.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        out_vec_2d = torch.randn(1, self.d_model)

        try:
            succ, top1 = self.suite.verify_retrieval(
                attn_weights=None,
                active_idx=None,
                positions=positions,
                target_idx=0,
                target_val=target_val,
                out_vec=out_vec_2d,
                x_seq=x,
                threshold=0.85,
            )
        except RuntimeError as e:
            self.fail(f"VULNERABILITY: verify_retrieval crashed on 2D out_vec shape: {e}")


if __name__ == "__main__":
    unittest.main()
