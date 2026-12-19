"""Unit tests for Decoupled Twin-Head Timing vs Magnitude Forecasting Fidelity.

Verifies:
  1. Orthogonal gradient separation: magnitude loss does NOT pollute timing projection weights,
     and timing loss does NOT pollute magnitude projection weights.
  2. Simultaneous dual convergence: training on bursty telemetry reduces both timing and
     magnitude losses without negative transfer.
  3. Expected value reconstruction fidelity via probability-weighted grid integration.
"""

import sys
from pathlib import Path
import unittest
import torch
import torch.optim as optim

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from netburst_stateroute_tandem.src.config import NetBurstStateRouteConfig
from netburst_stateroute_tandem.src.twin_head_projection import TwinHeadProjection
from netburst_stateroute_tandem.src.tandem_model import NetBurstStateRouteTandemModel
from netburst_stateroute_tandem.src.telemetry_generator import generate_wild_regime_telemetry


class TestTwinHeadFidelity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.d_model = 128
        self.num_timing_bins = 32
        self.num_magnitude_bins = 64
        self.twin_head = TwinHeadProjection(
            d_model=self.d_model,
            num_timing_bins=self.num_timing_bins,
            num_magnitude_bins=self.num_magnitude_bins,
        )

    def test_orthogonal_gradient_isolation(self):
        """
        Formally verifies that timing loss produces ZERO gradient in magnitude head,
        and magnitude loss produces ZERO gradient in timing head.
        """
        h = torch.randn(2, 16, self.d_model, requires_grad=True)

        # 1. Backprop timing loss only
        time_logits, mag_logits = self.twin_head(h)
        loss_time = time_logits.sum()
        self.twin_head.zero_grad()
        loss_time.backward()

        # Check timing weights have gradients
        for p in self.twin_head.timing_mlp.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(p.grad.abs().sum().item(), 0.0)

        # Check magnitude weights have ZERO gradient
        for p in self.twin_head.magnitude_mlp.parameters():
            if p.grad is not None:
                self.assertEqual(p.grad.abs().sum().item(), 0.0)

        # 2. Backprop magnitude loss only
        self.twin_head.zero_grad()
        time_logits, mag_logits = self.twin_head(h)
        loss_mag = mag_logits.sum()
        loss_mag.backward()

        # Check magnitude weights have gradients
        for p in self.twin_head.magnitude_mlp.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(p.grad.abs().sum().item(), 0.0)

        # Check timing weights have ZERO gradient
        for p in self.twin_head.timing_mlp.parameters():
            if p.grad is not None:
                self.assertEqual(p.grad.abs().sum().item(), 0.0)

    def test_expected_value_reconstruction(self):
        """Verifies probability-weighted expectation over continuous grid values."""
        B, L = 2, 4
        # Peaked logits centered on bin index 5
        timing_logits = torch.zeros(B, L, self.num_timing_bins)
        timing_logits[:, :, 5] = 100.0  # high confidence on bin 5

        timing_grid = torch.linspace(10.0, 320.0, self.num_timing_bins)
        expected_val_bin5 = timing_grid[5].item()

        mag_logits = torch.zeros(B, L, self.num_magnitude_bins)
        mag_logits[:, :, 10] = 100.0  # high confidence on bin 10
        mag_grid = torch.linspace(100.0, 50000.0, self.num_magnitude_bins)
        expected_mag_bin10 = mag_grid[10].item()

        pred_time, pred_mag = self.twin_head.predict_expected_values(
            timing_logits, mag_logits, timing_grid, mag_grid
        )

        # Must closely match the target grid coordinates
        self.assertAlmostEqual(pred_time[0, 0].item(), expected_val_bin5, places=2)
        self.assertAlmostEqual(pred_mag[0, 0].item(), expected_mag_bin10, places=2)

    def test_dual_head_optimization_convergence(self):
        """
        Verifies that end-to-end model training optimizes both timing and magnitude heads
        simultaneously on a synthetic telemetry trace.
        """
        trace = generate_wild_regime_telemetry(seq_len=64, burst_probability=0.08, seed=42)
        x_val, burst_mask, target_ibg = trace.to_torch()

        config = NetBurstStateRouteConfig(
            d_model=64,
            d_state=32,
            num_heads=4,
            d_head=16,
            num_layers=2,
            num_magnitude_bins=32,
            num_timing_bins=16,
        )
        model = NetBurstStateRouteTandemModel(config)
        model.train()
        optimizer = optim.AdamW(model.parameters(), lr=1e-2)

        initial_losses = None
        final_losses = None

        # Train for 15 optimization steps
        for step in range(15):
            optimizer.zero_grad()
            time_logits, mag_logits, _ = model(x_val)
            losses = model.compute_loss(
                timing_logits=time_logits,
                magnitude_logits=mag_logits,
                target_values=x_val,
                target_ibg=target_ibg,
                burst_mask=burst_mask,
            )
            loss = losses["total_loss"]
            loss.backward()
            optimizer.step()

            if step == 0:
                initial_losses = {k: v.item() for k, v in losses.items()}
            if step == 14:
                final_losses = {k: v.item() for k, v in losses.items()}

        print(f"\n[Twin-Head Convergence] Step 0 Total: {initial_losses['total_loss']:.4f} -> Step 14 Total: {final_losses['total_loss']:.4f}")
        print(f"  Timing Loss: {initial_losses['timing_loss']:.4f} -> {final_losses['timing_loss']:.4f}")
        print(f"  Magnitude Loss: {initial_losses['magnitude_loss']:.4f} -> {final_losses['magnitude_loss']:.4f}")

        # Both losses must decrease
        self.assertLess(final_losses["total_loss"], initial_losses["total_loss"])
        self.assertLess(final_losses["magnitude_loss"], initial_losses["magnitude_loss"])
        self.assertLess(final_losses["timing_loss"], initial_losses["timing_loss"])


if __name__ == "__main__":
    unittest.main()
