"""Unit tests for Cartesian 0-D Prominence with Directional Asymmetric Padding."""

import unittest
import torch

from stateroute.core.prominence import directional_prominence, soft_prominence_mask


class TestDirectionalProminence(unittest.TestCase):
    def test_single_peak_prominence(self):
        """A peak at index 30 surrounded by valleys should have high prominence."""
        L = 64
        m_hat = torch.zeros(1, L)
        # Create a peak at index 30 with height 5.0
        m_hat[0, 30] = 5.0

        P = directional_prominence(m_hat, half_w=16)

        # Prominence at peak should be approximately 5.0
        self.assertAlmostEqual(P[0, 30].item(), 5.0, places=3)
        # Flat valley tokens should have 0.0 prominence
        self.assertEqual(P[0, 10].item(), 0.0)
        self.assertEqual(P[0, 50].item(), 0.0)

    def test_flat_signal_has_zero_prominence(self):
        """A flat trajectory has zero prominence everywhere."""
        m_hat = torch.full((2, 64), 3.0)
        P = directional_prominence(m_hat, half_w=16)
        self.assertTrue(torch.all(P == 0.0))

    def test_asymmetric_valleys(self):
        """Verifies Elder Rule with asymmetric valleys on left vs right."""
        # Left valley = 1.0, Peak = 5.0, Right valley = 2.0
        # Prominence = 5.0 - max(1.0, 2.0) = 3.0
        m_hat = torch.ones(1, 64)
        m_hat[0, :30] = 1.0
        m_hat[0, 30] = 5.0
        m_hat[0, 31:] = 2.0

        P = directional_prominence(m_hat, half_w=16)
        expected_prom = 5.0 - max(1.0, 2.0)
        self.assertAlmostEqual(P[0, 30].item(), expected_prom, places=3)

    def test_ste_gradient_flow(self):
        """Verifies that Straight-Through Estimator routes gradients through P."""
        P = torch.tensor([[0.2, 0.8, 1.5]], requires_grad=True)
        mu, mu_soft = soft_prominence_mask(P, tau=0.5, temp=0.5, hard_forward=True)

        # Forward must be binary
        self.assertTrue(torch.all((mu == 0.0) | (mu == 1.0)))
        self.assertEqual(mu[0, 0].item(), 0.0) # 0.2 < 0.5
        self.assertEqual(mu[0, 1].item(), 1.0) # 0.8 > 0.5
        self.assertEqual(mu[0, 2].item(), 1.0) # 1.5 > 0.5

        # Backward must produce non-zero gradient for all tokens
        loss = mu.sum()
        loss.backward()
        self.assertIsNotNone(P.grad)
        self.assertTrue(torch.all(P.grad > 0.0))
        print(f"\n[TestProminence] STE Gradients through P: {P.grad.tolist()}")


if __name__ == "__main__":
    unittest.main()
