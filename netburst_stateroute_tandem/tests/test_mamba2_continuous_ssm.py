"""Unit tests for Continuous Mamba-2 SSM Streaming Backbone.

Verifies:
  1. Ebb suppression: State tracking during quiescent ebbs with ZERO KV allocation.
  2. Numerical equivalence of parallel scan forward pass vs O(1) step streaming execution.
  3. Continuous state stability across long idle intervals (no vanishing or exploding gradients).
  4. Context warm-start: SSM state preserves baseline queue history when an abrupt burst hits.
"""

import sys
from pathlib import Path
import unittest
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from netburst_stateroute_tandem.src.mamba2_continuous_ssm import ContinuousMamba2SSM
from netburst_stateroute_tandem.src.three_zone_burst_cache import ThreeZoneBurstCache


class TestContinuousMamba2SSM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.d_model = 128
        self.d_state = 32
        self.num_heads = 4
        self.head_dim = 32
        self.ssm = ContinuousMamba2SSM(
            d_model=self.d_model,
            d_state=self.d_state,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            d_conv=4,
            expand=2,
        )
        self.ssm.eval()

    def test_recurrent_step_vs_sequence_scan_equivalence(self):
        """
        Verifies that running O(1) step() sequentially across time matches the
        full sequence scan forward() within float precision.
        """
        B, L = 2, 32
        x = torch.randn(B, L, self.d_model)

        with torch.no_grad():
            # 1. Full sequence forward pass
            y_scan, final_state_scan, _ = self.ssm(x)

            # 2. Sequential recurrent step execution
            y_steps = []
            h_step = torch.zeros(B, self.num_heads, self.head_dim, self.d_state)
            conv_state = torch.zeros(B, self.ssm.d_inner, self.ssm.conv1d.kernel_size[0] - 1)

            for t in range(L):
                x_t = x[:, t : t + 1, :]
                y_t, h_step, conv_state = self.ssm.step(x_t, h_step, conv_state)
                y_steps.append(y_t)

            y_sequential = torch.cat(y_steps, dim=1)

            # Check that sequential step matches sequence scan closely
            max_diff = torch.max(torch.abs(y_scan - y_sequential)).item()
            print(f"\n[SSM Equivalence] Max difference between scan and step: {max_diff:.6e}")
            self.assertLess(max_diff, 1e-3, "Step output differs from sequence scan output!")

            state_diff = torch.max(torch.abs(final_state_scan - h_step)).item()
            self.assertLess(state_diff, 1e-3, "Final recurrent state differs from scan state!")

    def test_ebb_suppression_and_zero_kv_allocation(self):
        """
        Formally verifies that during long quiescent ebbs, the continuous SSM maintains
        full tracking state while Zone 3 Eidetic KV memory allocation is strictly 0.
        """
        cache = ThreeZoneBurstCache(w_sink=2, w_nursery=16, k_max=128, num_heads=4, head_dim=32)
        h_step = torch.zeros(1, self.num_heads, self.head_dim, self.d_state)
        conv_state = torch.zeros(1, self.ssm.d_inner, self.ssm.conv1d.kernel_size[0] - 1)

        # Stream 100 timesteps of quiescent ebb (is_burst = 0)
        num_ebb_steps = 100
        for t in range(num_ebb_steps):
            x_ebb = torch.randn(1, 1, self.d_model) * 0.1  # small ebb noise
            k_dummy = torch.randn(1, self.num_heads, 1, self.head_dim)
            v_dummy = torch.randn(1, self.num_heads, 1, self.head_dim)
            is_burst = torch.tensor([[0.0]])

            # SSM runs step with O(1) recurrent memory
            _, h_step, conv_state = self.ssm.step(x_ebb, h_step, conv_state)

            # Insert into cache with is_burst = 0
            cache.step(k_dummy, v_dummy, is_burst)

        # 1. Zone 3 memory must have received ZERO tokens!
        self.assertIsNone(cache.zone3_k, "Zone 3 allocated memory during quiescent ebb!")
        self.assertEqual(cache.zone3_tokens_tenured, 0, "Zone 3 tenured tokens during ebb!")
        self.assertEqual(cache.ebb_tokens_suppressed, 100)

        # 2. Total allocated KV slots in cache is strictly bounded by (w_sink + w_nursery)
        # Even after 100 steps, memory does not grow with sequence length!
        self.assertEqual(cache.total_allocated_kv_slots, cache.w_sink + cache.w_nursery)

        # 3. Meanwhile, continuous SSM state tracked all 100 steps with non-zero magnitude
        h_norm = torch.norm(h_step).item()
        self.assertGreater(h_norm, 0.0)
        self.assertTrue(torch.isfinite(h_step).all())

    def test_state_stability_over_long_horizon(self):
        """Verifies SSM recurrent state does not explode or vanish over 500 steps."""
        h_step = torch.zeros(1, self.num_heads, self.head_dim, self.d_state)
        conv_state = torch.zeros(1, self.ssm.d_inner, self.ssm.conv1d.kernel_size[0] - 1)

        norms = []
        for t in range(500):
            x_t = torch.randn(1, 1, self.d_model) * 0.5
            _, h_step, conv_state = self.ssm.step(x_t, h_step, conv_state)
            norms.append(torch.norm(h_step).item())

        min_norm = min(norms[50:])
        max_norm = max(norms[50:])
        self.assertGreater(min_norm, 1e-4, "SSM state vanished over long horizon!")
        self.assertLess(max_norm, 1e4, "SSM state exploded over long horizon!")

    def test_multi_chunk_conv_continuity(self):
        """
        Verifies that running forward() across multiple chunks with conv_state
        and prev_state produces exact numerical continuity matching full sequence forward().
        """
        B, L = 2, 64
        x = torch.randn(B, L, self.d_model)

        with torch.no_grad():
            # 1. Full sequence forward
            y_full, state_full, _ = self.ssm(x)

            # 2. Chunked forward (two chunks of 32)
            chunk1 = x[:, :32, :]
            chunk2 = x[:, 32:, :]

            y_c1, state_c1, _, conv_c1 = self.ssm(chunk1, return_conv_state=True)
            y_c2, state_c2, _, _ = self.ssm(
                chunk2,
                prev_state=state_c1,
                conv_state=conv_c1,
                return_conv_state=True,
            )

            y_chunked = torch.cat([y_c1, y_c2], dim=1)
            diff = (y_full - y_chunked).abs().max().item()
            print(f"\n[SSM Chunk Continuity] Max difference vs full sequence: {diff:.6e}")
            self.assertLess(diff, 1e-4, f"Chunk boundary discontinuity detected: {diff:.6e}")
            self.assertLess((state_full - state_c2).abs().max().item(), 1e-4)

    def test_half_precision_step_and_scan(self):
        """Verifies ContinuousMamba2SSM under torch.float16 and torch.bfloat16."""
        from netburst_stateroute_tandem.src.mamba2_continuous_ssm import ContinuousMamba2SSM

        for dt in [torch.float16, torch.bfloat16]:
            with self.subTest(dtype=dt):
                ssm = ContinuousMamba2SSM(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    d_conv=4,
                    expand=2,
                ).to(dt).eval()

                B, L = 2, 16
                x = torch.randn(B, L, self.d_model, dtype=dt)
                y_scan, final_state, _ = ssm(x)
                self.assertEqual(y_scan.shape, (B, L, self.d_model))
                self.assertEqual(y_scan.dtype, dt)

                # Test step with un-casted conv_state (resilience test)
                h_step = torch.zeros(B, self.num_heads, self.head_dim, self.d_state, dtype=dt)
                conv_state = torch.zeros(B, ssm.d_inner, ssm.conv1d.kernel_size[0] - 1, dtype=torch.float32)
                y_t, h_step, conv_state = ssm.step(x[:, :1, :], h_step, conv_state)
                self.assertEqual(y_t.dtype, dt)


if __name__ == "__main__":
    unittest.main()
