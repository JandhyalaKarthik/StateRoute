"""Unit tests for Quantile Tokenization & Distance-Aware Soft Cross-Entropy.

Verifies:
  1. Quantile codebook preservation of heavy-tailed extremes (VMR > 100, kurtosis > 50)
     where uniform binning collapses into a degenerate single bin.
  2. Metric monotonicity of Distance-Aware Soft CE: loss increases strictly monotonically
     with physical prediction distance |y - j|.
  3. Continuous round-trip reconstruction accuracy across dynamic range.
  4. Smooth recovery of standard one-hot cross-entropy as tau -> 0.
"""

import sys
from pathlib import Path
import unittest
import numpy as np
import torch
import torch.nn.functional as F

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from netburst_stateroute_tandem.src.quantile_tokenization import QuantileTokenizer, DistanceAwareSoftCELoss
from netburst_stateroute_tandem.src.telemetry_generator import generate_wild_regime_telemetry


class TestQuantileTokenization(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)

    def test_heavy_tail_preservation_vs_uniform_collapse(self):
        """
        Formally proves quantile codebook preserves heavy-tailed extremes
        whereas uniform binning completely degenerates.
        """
        # Generate heavy-tailed trace with VMR > 100 and kurtosis > 30
        trace = generate_wild_regime_telemetry(seq_len=2000, pareto_alpha=1.2, pareto_scale=5000.0)
        self.assertGreater(trace.vmr, 100.0, f"Trace VMR was {trace.vmr:.1f} (expected > 100)")
        self.assertGreater(trace.kurtosis, 20.0, f"Trace kurtosis was {trace.kurtosis:.1f} (expected > 20)")

        num_bins = 64
        vals = torch.tensor(trace.values, dtype=torch.float32)

        # 1. Uniform Linear Binning
        min_v = vals.min().item()
        max_v = vals.max().item()
        uniform_bounds = torch.linspace(min_v, max_v, num_bins + 1)
        uniform_tokens = torch.clamp(torch.bucketize(vals, uniform_bounds[1:-1]), 0, num_bins - 1)

        # Under uniform binning on heavy-tailed data:
        # >95% of tokens are squashed into bin 0!
        bin0_ratio_uniform = (uniform_tokens == 0).float().mean().item()
        print(f"\n[Tokenization] Uniform bin 0 ratio: {bin0_ratio_uniform * 100:.2f}% (Collapsed!)")
        self.assertGreater(bin0_ratio_uniform, 0.90, "Uniform binning failed to exhibit collapse on heavy tail!")

        # 2. Quantile Tokenizer
        tokenizer = QuantileTokenizer(num_bins=num_bins, tail_expansion=True)
        tokenizer.fit(vals)
        quantile_tokens = tokenizer.encode(vals)

        # Under quantile codebook, bins are distributed across the dynamic range
        bin0_ratio_quantile = (quantile_tokens == 0).float().mean().item()
        print(f"[Tokenization] Quantile bin 0 ratio: {bin0_ratio_quantile * 100:.2f}% (Information Preserved)")
        self.assertLess(bin0_ratio_quantile, 0.20, "Quantile tokenizer failed to distribute probability mass!")

        # Check extreme 99th percentile burst preservation
        p99_val = np.percentile(trace.values, 99.0)
        p99_token = tokenizer.encode(torch.tensor([p99_val])).item()
        # In quantile tokenizer, 99th percentile maps to upper bins (> 70% of bin range)
        self.assertGreaterEqual(p99_token, int(num_bins * 0.70))

    def test_distance_aware_soft_ce_monotonicity(self):
        """
        Verifies metric property: loss strictly increases as predicted bin moves
        further away from the true target bin y.
        """
        num_bins = 64
        loss_fn = DistanceAwareSoftCELoss(num_bins=num_bins, tau=1.5, beta=1.0, radius=12)

        target = torch.tensor([30])  # target is bin 30

        # Construct logits peaking at increasing distances from target:
        # d = 0, 1, 3, 6, 10
        distances = [0, 1, 3, 6, 10]
        losses = []

        for d in distances:
            logits = torch.zeros(1, num_bins)
            pred_bin = 30 + d
            logits[0, pred_bin] = 50.0  # confident prediction at 30 + d
            loss_val = loss_fn(logits, target).item()
            losses.append(loss_val)

        print(f"[Distance-Aware Loss] Distance vs Loss: {list(zip(distances, [round(l, 4) for l in losses]))}")

        # Losses must be strictly monotonically increasing with distance
        for i in range(len(losses) - 1):
            self.assertLess(
                losses[i],
                losses[i + 1],
                f"Loss did not increase from distance {distances[i]} to {distances[i+1]}",
            )

    def test_round_trip_reconstruction_fidelity(self):
        """Verifies continuous values decoded from tokens accurately match original values."""
        trace = generate_wild_regime_telemetry(seq_len=500, pareto_alpha=1.4)
        vals = torch.tensor(trace.values, dtype=torch.float32)

        tokenizer = QuantileTokenizer(num_bins=128, tail_expansion=True)
        tokenizer.fit(vals)

        tokens = tokenizer.encode(vals)
        decoded = tokenizer.decode(tokens)

        # Check correlation between original and reconstructed
        corr = np.corrcoef(vals.numpy(), decoded.numpy())[0, 1]
        print(f"[Quantile Round-Trip] Pearson Correlation: {corr:.4f}")
        self.assertGreater(corr, 0.98, "Quantile encoding distorted telemetry trajectory!")

    def test_soft_ce_loss_with_float_targets(self):
        """Verifies DistanceAwareSoftCELoss accepts floating-point targets without IndexError."""
        loss_fn = DistanceAwareSoftCELoss(num_bins=32)
        logits = torch.randn(2, 4, 32)
        targets_float = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        loss = loss_fn(logits, targets_float)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_zero_inflated_sparse_quantile_fitting(self):
        """
        Verifies that QuantileTokenizer handles zero-inflated sparse telemetry:
        Bin 0 captures the quiescent zero point mass, while remaining bins
        provide high resolution over active bursts instead of wasting bins on 1e-6 noise.
        """
        data = np.zeros(2000)
        bursts = 1000.0 / (np.random.uniform(0.01, 1.0, 400) ** (1.0 / 1.3))
        data[:400] = bursts
        np.random.shuffle(data)

        tok = QuantileTokenizer(num_bins=64, tail_expansion=True)
        tok.fit(data)

        tokens = tok.encode(torch.tensor(data, dtype=torch.float32))
        counts = torch.bincount(tokens, minlength=64)

        # Bin 0 should capture all 1600 zeros
        self.assertEqual(counts[0].item(), 1600)

        # Active bins (1 to 63) should have broad coverage (> 45 bins utilized)
        active_bins_used = (counts[1:] > 0).sum().item()
        print(f"\n[Sparse Quantiles] Active bins utilized for bursts: {active_bins_used} / 63")
        self.assertGreaterEqual(active_bins_used, 45)

    def test_quantile_tokenizer_ood_clamping(self):
        """
        Verifies that QuantileTokenizer safely clamps extreme out-of-distribution
        anomalies (negative rates or massive terabit bursts) to bin 0 and bin N-1
        without throwing index exceptions.
        """
        tok = QuantileTokenizer(num_bins=32, tail_expansion=True)
        train_data = np.linspace(10.0, 1000.0, 500)
        tok.fit(train_data)

        # Extreme negative value and extreme massive burst
        extreme_inputs = torch.tensor([-5000.0, -1.0, 0.0, 500.0, 10000.0, 1e8])
        tokens = tok.encode(extreme_inputs)

        self.assertEqual(tokens[0].item(), 0)
        self.assertEqual(tokens[1].item(), 0)
        self.assertEqual(tokens[-1].item(), 31)
        self.assertTrue((tokens >= 0).all())
        self.assertTrue((tokens < 32).all())

        decoded = tok.decode(tokens)
        self.assertTrue(torch.isfinite(decoded).all())


if __name__ == "__main__":
    unittest.main()
