"""Unit tests for Causal Forward-Dilation & BSR Block Packing."""

import unittest
import torch

from stateroute.core.dilation import causal_forward_dilation, bsr_block_packing


class TestCausalDilation(unittest.TestCase):
    def test_forward_dilation_span(self):
        """A single peak at t=10 with B_block=16 must extend strictly forward to [10, 25]."""
        L = 64
        mu_peak = torch.zeros(1, L)
        mu_peak[0, 10] = 1.0

        mu_dilated = causal_forward_dilation(mu_peak, block_size=16)

        # Before t=10 must be 0
        self.assertTrue(torch.all(mu_dilated[0, :10] == 0.0))
        # From t=10 to t=25 (16 tokens) must be 1.0
        self.assertTrue(torch.all(mu_dilated[0, 10:26] == 1.0))
        # After t=25 must be 0
        self.assertTrue(torch.all(mu_dilated[0, 26:] == 0.0))

    def test_bsr_block_packing(self):
        """Active tokens in block 1 (indices 16..31) must activate block 1 entirely."""
        L = 64
        mu_dilated = torch.zeros(1, L)
        mu_dilated[0, 20] = 1.0  # token 20 belongs to block 1 (16..31)

        block_mask, token_mask_aligned = bsr_block_packing(mu_dilated, block_size=16)

        # 64 tokens // 16 = 4 blocks
        self.assertEqual(block_mask.shape, (1, 4))
        self.assertEqual(block_mask[0, 0].item(), 0.0) # Block 0
        self.assertEqual(block_mask[0, 1].item(), 1.0) # Block 1 is active!
        self.assertEqual(block_mask[0, 2].item(), 0.0) # Block 2
        self.assertEqual(block_mask[0, 3].item(), 0.0) # Block 3

        # Aligned token mask must cover exactly indices 16..31
        self.assertTrue(torch.all(token_mask_aligned[0, 16:32] == 1.0))
        self.assertTrue(torch.all(token_mask_aligned[0, :16] == 0.0))
        self.assertTrue(torch.all(token_mask_aligned[0, 32:] == 0.0))


if __name__ == "__main__":
    unittest.main()
