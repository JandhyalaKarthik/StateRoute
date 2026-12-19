"""Unit tests for Phase 0 SVD key projection seeding."""

import unittest
import numpy as np

from stateroute.distill.svd_seeding import seed_wb_from_wk


class TestSVDSeeding(unittest.TestCase):
    def test_svd_energy_preservation(self):
        d_model = 512
        d_state = 64
        # Synthetic low-rank + noise key projection matrix W_K [d_model, d_model]
        np.random.seed(42)
        # Dominant low-rank component
        A = np.random.randn(d_model, 32)
        B = np.random.randn(32, d_model)
        W_K = np.matmul(A, B) + 0.05 * np.random.randn(d_model, d_model)

        W_B, singular_vals, energy_ratio = seed_wb_from_wk(W_K, d_state=d_state)

        # Shape checks
        self.assertEqual(W_B.shape, (d_model, d_state))
        self.assertEqual(len(singular_vals), d_state)

        # Energy ratio must capture majority of energy (> 90%)
        self.assertGreater(energy_ratio, 0.90)
        print(f"\n[TestSVDSeeding] Energy preserved in top {d_state} components: {energy_ratio * 100:.2f}%")


if __name__ == "__main__":
    unittest.main()
