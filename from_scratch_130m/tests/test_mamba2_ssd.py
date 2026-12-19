"""Unit tests for Mamba2BlockSSD Stateful Convolution Buffer & Numerical Equivalence."""

import sys
from pathlib import Path
import unittest
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.mamba2_ssd import Mamba2BlockSSD


class TestMamba2SSDConvState(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.B = 2
        self.L = 32
        self.D = 768
        self.d_state = 64
        self.d_conv = 4
        self.num_heads = 12
        self.head_dim = 64
        self.expand = 2
        self.chunk_size = 16

        self.ssm = Mamba2BlockSSD(
            d_model=self.D,
            d_state=self.d_state,
            d_conv=self.d_conv,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            expand=self.expand,
            chunk_size=self.chunk_size,
        )
        self.ssm.eval()

    def test_conv_state_discrepancy_elimination(self):
        """
        Verifies that rolling conv_state collapses single-step decoding discrepancy:
        1. Without conv_state: divergence is >= 0.10 (empirically ~0.35 - 0.84).
        2. With conv_state: divergence collapses to < 1e-6.
        """
        x = torch.randn(self.B, self.L, self.D)

        # 1. Chunked sequence forward pass
        with torch.no_grad():
            y_chunked, B_norm_chunked, state_chunked, final_conv_state = self.ssm(x)
            self.assertEqual(y_chunked.shape, (self.B, self.L, self.D))
            self.assertEqual(final_conv_state.shape, (self.B, self.ssm.d_inner, self.d_conv - 1))

            # 2. Step-by-step unrolling WITHOUT conv_state (Buggy baseline)
            y_no_conv = []
            s = None
            for t in range(self.L):
                xt = x[:, t : t + 1, :]
                yt, _, s, _ = self.ssm(xt, prev_state=s, conv_state=None)
                y_no_conv.append(yt)
            y_no_conv = torch.cat(y_no_conv, dim=1)
            err_no_conv = torch.max(torch.abs(y_chunked - y_no_conv)).item()

            # 3. Step-by-step unrolling WITH conv_state (Fixed implementation)
            y_with_conv = []
            s, c = None, None
            for t in range(self.L):
                xt = x[:, t : t + 1, :]
                yt, _, s, c = self.ssm(xt, prev_state=s, conv_state=c)
                y_with_conv.append(yt)
            y_with_conv = torch.cat(y_with_conv, dim=1)
            err_with_conv = torch.max(torch.abs(y_chunked - y_with_conv)).item()

        print(f"\n[TestMamba2SSD] Discrepancy WITHOUT conv_state: {err_no_conv:.6f}")
        print(f"[TestMamba2SSD] Discrepancy WITH conv_state:    {err_with_conv:.10e}")

        # Assertions
        self.assertGreater(
            err_no_conv, 0.10,
            f"Stateless Conv1D must exhibit significant discrepancy (got {err_no_conv:.4f})"
        )
        self.assertLess(
            err_with_conv, 1e-6,
            f"Rolling conv_state must collapse discrepancy to < 1e-6 (got {err_with_conv:.2e})"
        )
        # Verify terminal recurrent state matches
        state_err = torch.max(torch.abs(state_chunked - s)).item()
        self.assertLess(state_err, 1e-6, f"Terminal SSM state mismatch: {state_err:.2e}")
        # Verify terminal conv state matches
        conv_err = torch.max(torch.abs(final_conv_state - c)).item()
        self.assertLess(conv_err, 1e-6, f"Terminal conv state mismatch: {conv_err:.2e}")

    def test_chunk_continuation_with_conv_and_ssm_states(self):
        """Verifies that running Chunk 1 then Chunk 2 with passed states equals full sequence."""
        x = torch.randn(self.B, 32, self.D)
        x_c1 = x[:, :16, :]
        x_c2 = x[:, 16:, :]

        with torch.no_grad():
            y_full, _, s_full, c_full = self.ssm(x)

            y_c1, _, s_c1, c_c1 = self.ssm(x_c1)
            y_c2, _, s_c2, c_c2 = self.ssm(x_c2, prev_state=s_c1, conv_state=c_c1)

            y_split = torch.cat([y_c1, y_c2], dim=1)
            diff = torch.max(torch.abs(y_full - y_split)).item()
            self.assertLess(diff, 1e-6, f"Chunk continuation discrepancy: {diff:.2e}")
            self.assertLess(torch.max(torch.abs(s_full - s_c2)).item(), 1e-6)
            self.assertLess(torch.max(torch.abs(c_full - c_c2)).item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
