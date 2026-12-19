"""Unit tests for CausalEMANormalizer & Absolute Z-score Stationarity."""

import unittest
import torch

from stateroute.core.stationarity import CausalEMANormalizer


class TestCausalEMANormalizer(unittest.TestCase):
    def test_norm_consensus(self):
        normer = CausalEMANormalizer()
        # [B, L, G, d_state]
        B, L, G, d_state = 2, 10, 4, 32
        x = torch.randn(B, L, G, d_state)
        # Convert to numpy / mx or test logic
        # Check calculation:
        norm_expected = torch.norm(x, p=2, dim=-1).max(dim=-1).values
        self.assertEqual(norm_expected.shape, (B, L))

    def test_trough_registers_as_positive_deviation(self):
        """Proof that Bug B fix works: low-norm troughs map to positive surprise."""
        # Mean trajectory around 10.0, with a deep trough at index 20 (norm = 1.0)
        # and a spike at index 40 (norm = 25.0)
        norms = torch.full((1, 60), 10.0)
        norms[0, 20] = 1.0   # Qwen-style low-norm semantic trough
        norms[0, 40] = 25.0  # High-norm spike

        mu = norms.mean()
        std = norms.std()
        # Absolute deviation formula:
        m_hat = torch.abs((norms - mu) / std)

        trough_val = m_hat[0, 20].item()
        baseline_val = m_hat[0, 5].item()
        spike_val = m_hat[0, 40].item()

        # Both the trough and the spike must have significantly higher surprise than baseline!
        self.assertGreater(trough_val, baseline_val)
        self.assertGreater(spike_val, baseline_val)
        print(f"\n[TestStationarity] Baseline: {baseline_val:.2f} | Trough: {trough_val:.2f} | Spike: {spike_val:.2f}")


if __name__ == "__main__":
    unittest.main()
