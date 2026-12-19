"""Unit tests for Vectorized 1-Semiseparable Mamba-2 Block-SSD Scan."""

import unittest
import torch
import torch.nn.functional as F

from stateroute.models.mamba2_ssd import Mamba2BlockSSD


class TestMamba2BlockSSD(unittest.TestCase):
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

    def test_forward_shapes_and_gradient_flow(self):
        """Test forward output shapes and backward autograd gradient flow without NaNs."""
        for L in [1, 15, 32, 64, 73, 128, 256]:
            x = torch.randn(2, L, 128, requires_grad=True)
            y, b_norm, state, conv_state = self.block(x)

            self.assertEqual(y.shape, (2, L, 128))
            self.assertEqual(b_norm.shape, (2, L))
            self.assertEqual(state.shape, (2, 4, 32, 32))
            self.assertEqual(conv_state.shape, (2, self.block.d_inner, self.block.d_conv - 1))

            loss = y.sum() + state.sum() + conv_state.sum()
            loss.backward()

            self.assertIsNotNone(x.grad)
            self.assertFalse(torch.isnan(x.grad).any(), f"NaN in gradient for L={L}")
            self.assertFalse(torch.isnan(y).any(), f"NaN in output for L={L}")
            self.assertFalse(torch.isnan(state).any(), f"NaN in state for L={L}")
            self.assertFalse(torch.isnan(conv_state).any(), f"NaN in conv_state for L={L}")

    def test_single_token_autoregressive_state_continuation(self):
        """Test that single-step autoregressive generation preserves recurrent state."""
        x_seq = torch.randn(1, 10, 128)
        y_full, _, state_full, conv_full = self.block(x_seq)

        # Step-by-step unroll with rolling conv_state
        state = None
        conv = None
        y_steps = []
        for t in range(10):
            x_t = x_seq[:, t:t+1]
            y_t, _, state, conv = self.block(x_t, prev_state=state, conv_state=conv)
            y_steps.append(y_t)

        self.assertEqual(state.shape, state_full.shape)
        self.assertEqual(conv.shape, conv_full.shape)
        self.assertFalse(torch.isnan(state).any())
        self.assertFalse(torch.isnan(conv).any())

    def test_conv_state_discrepancy_elimination(self):
        """
        Verifies that rolling conv_state collapses single-step decoding discrepancy:
        1. Without conv_state: divergence is >= 0.10 (empirically ~0.35 - 0.84).
        2. With conv_state: divergence collapses to < 1e-6.
        """
        B = 2
        L = 32
        D = 128
        x = torch.randn(B, L, D)

        self.block.eval()
        with torch.no_grad():
            # 1. Chunked sequence forward pass
            y_chunked, B_norm_chunked, state_chunked, final_conv_state = self.block(x)
            self.assertEqual(y_chunked.shape, (B, L, D))
            self.assertEqual(final_conv_state.shape, (B, self.block.d_inner, self.block.d_conv - 1))

            # 2. Step-by-step unrolling WITHOUT conv_state (Buggy baseline)
            y_no_conv = []
            s = None
            for t in range(L):
                xt = x[:, t : t + 1, :]
                yt, _, s, _ = self.block(xt, prev_state=s, conv_state=None)
                y_no_conv.append(yt)
            y_no_conv = torch.cat(y_no_conv, dim=1)
            err_no_conv = torch.max(torch.abs(y_chunked - y_no_conv)).item()

            # 3. Step-by-step unrolling WITH conv_state (Fixed implementation)
            y_with_conv = []
            s, c = None, None
            for t in range(L):
                xt = x[:, t : t + 1, :]
                yt, _, s, c = self.block(xt, prev_state=s, conv_state=c)
                y_with_conv.append(yt)
            y_with_conv = torch.cat(y_with_conv, dim=1)
            err_with_conv = torch.max(torch.abs(y_chunked - y_with_conv)).item()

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


if __name__ == "__main__":
    unittest.main()
