"""Unit tests for Multi-Scale Pyramid Directional Pooling & Plateau Preservation."""

import sys
from pathlib import Path
import unittest
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.prominence import (
    directional_prominence,
    multiscale_directional_prominence,
    soft_prominence_mask,
)


class TestMultiScaleProminence(unittest.TestCase):

    def test_plateau_erasure_fix(self):
        """
        Critical Topological Verification:
        Proves that a 40-token plateau is erased by a bounded single-scale pool (half_w=16),
        but preserved with full persistence by the multi-scale pyramid (scales=(8, 32, 128)).
        """
        L = 256
        m_hat = torch.zeros(1, L)
        # 40-token elevated plateau from index 100 to 140
        m_hat[0, 100:141] = 5.0

        # 1. Single-scale bounded pool: looks inside the 40-token plateau and sees a flat valley
        p_single = directional_prominence(m_hat, half_w=16)
        # Center of plateau (idx 120) is erased to 0.0
        self.assertEqual(p_single[0, 120].item(), 0.0)

        # 2. Multi-scale pyramid: scale W=256 (half_w=128) reaches the true baseline valley (0.0)
        p_multi = multiscale_directional_prominence(m_hat, scales=(8, 32, 128))
        self.assertAlmostEqual(p_multi[0, 120].item(), 5.0, places=3)
        print(
            f"\n[TestMultiScale] Plateau center persistence: "
            f"Single-Scale={p_single[0, 120].item():.1f} | Multi-Scale={p_multi[0, 120].item():.1f}"
        )

    def test_isolated_sharp_peak(self):
        """Fine-grained single-token peak is captured with exact height minus valley."""
        L = 64
        m_hat = torch.zeros(1, L)
        m_hat[0, 30] = 4.5

        p_multi = multiscale_directional_prominence(m_hat, scales=(8, 32, 128))
        self.assertAlmostEqual(p_multi[0, 30].item(), 4.5, places=3)
        self.assertEqual(p_multi[0, 10].item(), 0.0)

    def test_elder_rule_asymmetric_saddles(self):
        """Verifies that bounding saddle is max(min_left, min_right)."""
        # Left valley = 1.0, Peak = 6.0, Right valley = 2.5
        # Expected prominence = 6.0 - max(1.0, 2.5) = 3.5
        m_hat = torch.zeros(1, 128)
        m_hat[0, :50] = 1.0
        m_hat[0, 50] = 6.0
        m_hat[0, 51:] = 2.5

        p_multi = multiscale_directional_prominence(m_hat, scales=(8, 32, 128))
        expected_prom = 6.0 - max(1.0, 2.5)
        self.assertAlmostEqual(p_multi[0, 50].item(), expected_prom, places=3)

    def test_ste_gradient_propagation(self):
        """Verifies Straight-Through Estimator routes surrogate gradients back to P."""
        P = torch.tensor([[0.1, 0.4, 0.9, 1.5]], requires_grad=True)
        mu, mu_soft = soft_prominence_mask(P, tau=0.5, temp=0.5, hard_forward=True)

        # Forward must be binary
        self.assertTrue(torch.all((mu == 0.0) | (mu == 1.0)))
        self.assertEqual(mu[0, 0].item(), 0.0)
        self.assertEqual(mu[0, 1].item(), 0.0)
        self.assertEqual(mu[0, 2].item(), 1.0)
        self.assertEqual(mu[0, 3].item(), 1.0)

        # Backward must yield non-zero gradients
        loss = (mu * torch.tensor([1.0, 2.0, 3.0, 4.0])).sum()
        loss.backward()
        self.assertIsNotNone(P.grad)
        self.assertTrue(torch.all(P.grad > 0.0))


if __name__ == "__main__":
    unittest.main()
