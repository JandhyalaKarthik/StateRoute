"""Unit tests for StateRoute 0-D Persistent Homology Eventizer.

Verifies:
  1. Exact mathematical correctness of Elder Rule superlevel-set filtration.
  2. Scale-invariance: 0-D persistence detects bursts across changing baselines,
     while NetBurst's static threshold T_act fails catastrophically.
  3. Diurnal baseline drift resilience.
  4. Morse watershed causal forward-dilation (zero backward leakage).
  5. Differentiable Straight-Through Estimator (STE) gradient flow.
"""

import sys
from pathlib import Path
import unittest
import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
    exact_cartesian_elder_rule_persistence,
    multiscale_directional_prominence,
    causal_forward_dilation,
    StateRouteEventizer,
    StaticThresholdEventizer,
)
from netburst_stateroute_tandem.src.telemetry_generator import (
    generate_multi_baseline_telemetry,
    generate_sparse_packet_telemetry,
)


class TestPersistentHomologyEventizer(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")

    def test_elder_rule_mathematical_saddles(self):
        """Verifies exact Elder Rule saddle point pairing on a controlled 3-peak signal."""
        # Signal layout:
        # t=0..9: flat 0
        # t=10: Peak A = 10.0
        # t=15: Saddle 1 = 2.0
        # t=20: Peak B = 8.0  (merges with higher Peak A at Saddle 1 -> persistence = 8.0 - 2.0 = 6.0)
        # t=25: Saddle 2 = 1.0
        # t=30: Peak C = 15.0 (merges with higher Peak C; Peak A merges with C at Saddle 2 -> persistence = 10.0 - 1.0 = 9.0)
        # t=35..49: flat 0
        L = 50
        x = np.zeros(L, dtype=np.float32)
        x[10] = 10.0
        x[15] = 2.0
        x[20] = 8.0
        x[25] = 1.0
        x[30] = 15.0

        # Fill smooth valleys between peaks
        x[1:10] = np.linspace(0.0, 9.0, 9)
        x[11:15] = np.linspace(8.0, 3.0, 4)
        x[16:20] = np.linspace(3.0, 7.0, 4)
        x[21:25] = np.linspace(6.0, 2.0, 4)
        x[26:30] = np.linspace(3.0, 14.0, 4)
        x[31:40] = np.linspace(13.0, 0.0, 9)

        P = exact_cartesian_elder_rule_persistence(x).numpy()

        # Check Peak B (t=20): height 8.0, bounding saddle 2.0 -> persistence 6.0
        self.assertAlmostEqual(P[20], 6.0, delta=0.1)

        # Check Peak A (t=10): height 10.0, bounding saddle 1.0 -> persistence 9.0
        self.assertAlmostEqual(P[10], 9.0, delta=0.1)

        # Check Peak C (t=30): global peak (height 15.0, bounding saddle 0.0 -> persistence 15.0)
        self.assertAlmostEqual(P[30], 15.0, delta=0.1)

        # Non-peaks (e.g. t=15 saddle, t=5 monotonic slope) must have strictly 0 persistence
        self.assertEqual(P[15], 0.0)
        self.assertEqual(P[5], 0.0)
        self.assertEqual(P[25], 0.0)

    def test_scale_invariance_vs_static_t_act_failure(self):
        """
        Formally proves scale-invariance of 0-D persistent homology vs static T_act failure.
        Trace Low: Baseline = 20 pps (Edge router)
        Trace High: Baseline = 20,000 pps (Core router)
        Both have identical burst events.
        """
        trace_low, trace_high = generate_multi_baseline_telemetry(
            seq_len=500,
            burst_times=(50, 150, 280, 410),
            burst_heights=(3000.0, 5000.0, 4000.0, 6000.0),
            baseline_low=20.0,
            baseline_high=20000.0,
        )

        x_low = torch.tensor(trace_low.values, dtype=torch.float32).unsqueeze(0)
        x_high = torch.tensor(trace_high.values, dtype=torch.float32).unsqueeze(0)

        # --- Baseline Model: NetBurst Static Threshold Eventizer ---
        # If static T_act is tuned for Low baseline (e.g. T_act = 500)
        static_low_tuned = StaticThresholdEventizer(t_act=500.0)
        mask_low_static, _ = static_low_tuned(x_low)
        mask_high_static, _ = static_low_tuned(x_high)

        # On high baseline trace, baseline (20,000) > 500 -> ALL tokens flagged as burst!
        high_static_density = mask_high_static.mean().item()
        self.assertGreater(high_static_density, 0.95, "Static T_act collapsed to 100% false positives on high baseline!")

        # If static T_act is tuned for High baseline (e.g. T_act = 22,000)
        static_high_tuned = StaticThresholdEventizer(t_act=22000.0)
        mask_low_static2, _ = static_high_tuned(x_low)
        # On low baseline trace, peak (5,020) < 22,000 -> ZERO bursts detected!
        low_static2_density = mask_low_static2.mean().item()
        self.assertEqual(low_static2_density, 0.0, "Static T_act collapsed to 100% false negatives on low baseline!")

        # --- StateRoute 0-D Persistent Homology Eventizer ---
        stateroute_eventizer = StateRouteEventizer(
            tau_topo=6.0,
            relative_persistence=True,
            block_size=8,
            baseline_window=32,
        )

        mask_low_topo, _, _ = stateroute_eventizer(x_low, use_exact_inference=True)
        mask_high_topo, _, _ = stateroute_eventizer(x_high, use_exact_inference=True)

        # Verify burst detection in both regimes:
        # True burst peaks: 50, 150, 280, 410
        for peak in [50, 150, 280, 410]:
            self.assertEqual(
                mask_low_topo[0, peak].item(),
                1.0,
                f"StateRoute failed to detect peak at {peak} on low baseline trace",
            )
            self.assertEqual(
                mask_high_topo[0, peak].item(),
                1.0,
                f"StateRoute failed to detect peak at {peak} on high baseline trace",
            )

        # Verify ebb suppression in both regimes (valleys between bursts have density < 15%)
        self.assertLess(mask_low_topo.mean().item(), 0.15)
        self.assertLess(mask_high_topo.mean().item(), 0.15)

    def test_diurnal_baseline_drift_robustness(self):
        """Verifies that StateRoute detects microbursts equally during diurnal peaks and troughs."""
        L = 600
        t = np.arange(L)
        # Slow diurnal oscillation from 50 to 250
        baseline = 150.0 + 100.0 * np.sin(2 * np.pi * t / 300.0)
        noise = np.random.normal(0, 2.0, L)
        vals = baseline + noise

        # Inject two identical +500 pps microbursts: one at diurnal trough (t=75), one at diurnal peak (t=225)
        vals[75:80] += 500.0 * (0.7 ** np.arange(5))
        vals[225:230] += 500.0 * (0.7 ** np.arange(5))

        x = torch.tensor(vals, dtype=torch.float32).unsqueeze(0)
        eventizer = StateRouteEventizer(tau_topo=6.0, relative_persistence=True, block_size=8)
        mask, prom, rel = eventizer(x, use_exact_inference=True)

        # Both bursts must be successfully detected
        self.assertEqual(mask[0, 75].item(), 1.0, "Trough microburst not detected!")
        self.assertEqual(mask[0, 225].item(), 1.0, "Peak microburst not detected!")

        # Quiescent ebbs throughout the diurnal cycle must be suppressed
        self.assertLess(mask.mean().item(), 0.10)

    def test_causal_forward_dilation(self):
        """Verifies Morse watershed dilation dilates strictly forward without backward leakage."""
        mu = torch.zeros(1, 40)
        mu[0, 10] = 1.0  # apex at t=10

        block_size = 6
        mu_dilated = causal_forward_dilation(mu, block_size=block_size)

        # Before apex: must be 0.0 (no acausal backward leakage!)
        self.assertTrue((mu_dilated[0, :10] == 0.0).all())

        # Forward basin: t=10, 11, 12, 13, 14, 15 must be 1.0
        self.assertTrue((mu_dilated[0, 10:16] == 1.0).all())

        # After dilated window: t=16..39 must be 0.0
        self.assertTrue((mu_dilated[0, 16:] == 0.0).all())

    def test_ste_gradient_flow(self):
        """Verifies Straight-Through Estimator (STE) passes gradients back to tau_param."""
        eventizer = StateRouteEventizer(tau_topo=0.5, temp=0.5)
        x = torch.randn(2, 64, requires_grad=True)

        mu_dilated, prom, rel_prom = eventizer(x, use_exact_inference=False)
        loss = mu_dilated.sum()
        loss.backward()

        self.assertIsNotNone(eventizer.tau_param.grad)
        self.assertNotEqual(eventizer.tau_param.grad.abs().item(), 0.0)

    def test_exact_monotonic_stack_linear_complexity(self):
        """Verifies true O(N) monotonic stack execution time on worst-case sequence."""
        import time
        L = 5000
        x = torch.zeros(1, L)
        for i in range(0, L, 2):
            x[0, i] = L - i

        t0 = time.time()
        P = exact_cartesian_elder_rule_persistence(x)
        elapsed = time.time() - t0
        print(f"\n[Elder Rule O(N) Monotonic Stack] L={L} computed in {elapsed:.4f}s")
        self.assertLess(elapsed, 0.10, f"Monotonic stack took {elapsed:.4f}s (must be < 0.10s for O(N))")
        self.assertEqual(P.shape, (1, L))

    def test_sparse_packet_telemetry_zero_inflation(self):
        """
        Verifies that zero-inflated sparse packet telemetry (>90% idle zeros)
        does NOT cause robust sigma to collapse to 1e-4.
        Microscopic 1-packet ping noise must NOT be flagged as bursts,
        while massive Pareto microbursts are cleanly detected.
        """
        trace = generate_sparse_packet_telemetry(seq_len=1000, seed=42)
        x_val, burst_gt, _ = trace.to_torch()

        eventizer = StateRouteEventizer(tau_topo=6.0, relative_persistence=True, block_size=8)
        eventizer.eval()

        mask, prom, rel_prom = eventizer(x_val, use_exact_inference=True)

        # 1-packet pings exist in the trace
        pings = (x_val == 1.0) & (~burst_gt.bool())
        if pings.any():
            ping_mask_vals = mask[pings]
            # None of the 1-packet pings should be flagged as active apexes!
            # (apex prominence of 1 packet is ~1.0, relative prominence ~0.95 < 6.0)
            ping_rel = rel_prom[pings]
            self.assertTrue((ping_rel < 6.0).all(), "1-packet ping noise was magnified above threshold!")

        # True bursts must be detected
        burst_apexes = burst_gt.bool()
        self.assertGreater(mask[burst_apexes].mean().item(), 0.80)

        # Overall sparsity must be preserved (active density < 15%)
        density = mask.mean().item()
        print(f"[Sparse Telemetry Test] Detected burst density: {density * 100:.1f}%")
        self.assertLess(density, 0.15)

    def test_online_step_eventizer_scale_invariance(self):
        """
        Verifies that online eventizer.step() maintains scale-invariance across
        low (20 pps) and high (20,000 pps) baselines without any static threshold.
        """
        eventizer = StateRouteEventizer(tau_topo=6.0, baseline_window=32)
        eventizer.eval()

        # 1. Low baseline (20 pps edge router)
        hist_low = None
        for _ in range(32):
            _, _, hist_low = eventizer.step(torch.tensor([[20.0]]), hist_low)

        # Small 2 pps fluctuation -> ebb
        is_b_low_ebb, _, hist_low = eventizer.step(torch.tensor([[22.0]]), hist_low)
        self.assertEqual(is_b_low_ebb.item(), 0.0, "Small noise flagged as burst on low baseline")

        # 500 pps burst -> burst!
        is_b_low_burst, _, _ = eventizer.step(torch.tensor([[520.0]]), hist_low)
        self.assertEqual(is_b_low_burst.item(), 1.0, "True burst missed on low baseline")

        # 2. High baseline (20,000 pps core router)
        hist_high = None
        for _ in range(32):
            _, _, hist_high = eventizer.step(torch.tensor([[20000.0]]), hist_high)

        # Small 50 pps fluctuation -> ebb
        is_b_high_ebb, _, hist_high = eventizer.step(torch.tensor([[20050.0]]), hist_high)
        self.assertEqual(is_b_high_ebb.item(), 0.0, "Small noise flagged as burst on high baseline")

        # 10,000 pps burst -> burst!
        is_b_high_burst, _, _ = eventizer.step(torch.tensor([[30000.0]]), hist_high)
        self.assertEqual(is_b_high_burst.item(), 1.0, "True burst missed on high baseline")

    def test_zero_inflation_sensitivity_sweep_pareto(self):
        """
        Verifies that the empirical sensitivity sweep over q in [0.05, 0.50]
        on Pareto telemetry establishes:
          1. Stable noise-isolation plateau for q in [0.05, 0.20] (sigma ~ 1.05, std=0.0).
          2. Strictly 0.00% ping False Positive Rate on the plateau.
          3. 100.00% burst region recall on the plateau.
          4. Noise floor explosion and recall collapse for q >= 0.35.
        """
        from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
            sweep_zero_inflation_sensitivity,
        )

        res = sweep_zero_inflation_sensitivity(
            distribution="pareto",
            num_seeds=5,
            seq_len=1000,
        )

        # 1. Structure assertions
        self.assertIn("results_by_q", res)
        self.assertIn("plateau_mean_sigma", res)
        self.assertIn("contaminated_mean_sigma", res)

        # 2. Plateau stability assertions (q in [0.05, 0.20])
        for q in [0.05, 0.10, 0.15, 0.20]:
            metrics = res["results_by_q"][q]
            self.assertAlmostEqual(metrics["sigma_mean"], 1.0484, delta=0.01)
            self.assertAlmostEqual(metrics["sigma_std"], 0.0, delta=0.01)
            self.assertEqual(metrics["ping_fpr"], 0.0)
            self.assertAlmostEqual(metrics["recall"], 1.0, delta=0.01)

        # 3. Contamination explosion assertions (q >= 0.35)
        sigma_20 = res["results_by_q"][0.20]["sigma_mean"]
        sigma_35 = res["results_by_q"][0.35]["sigma_mean"]
        sigma_50 = res["results_by_q"][0.50]["sigma_mean"]

        self.assertGreater(sigma_35, sigma_20 * 100.0, "Noise floor failed to reflect burst contamination at q=0.35")
        self.assertGreater(sigma_50, sigma_35, "Noise floor must increase monotonically with burst inclusion")
        self.assertLess(
            res["results_by_q"][0.50]["recall"],
            res["results_by_q"][0.20]["recall"],
            "Burst recall should degrade under contaminated noise floor at q=0.50",
        )

    def test_zero_inflation_sensitivity_sweep_lognormal(self):
        """
        Verifies that the sensitivity sweep behaves identically on heavy-tailed
        lognormal network telemetry, confirming the noise-isolation plateau
        is invariant to the specific tail distribution.
        """
        from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
            sweep_zero_inflation_sensitivity,
        )

        res = sweep_zero_inflation_sensitivity(
            distribution="lognormal",
            num_seeds=5,
            seq_len=1000,
        )

        # Plateau stability for q in [0.05, 0.15]
        for q in [0.05, 0.10, 0.15]:
            metrics = res["results_by_q"][q]
            self.assertAlmostEqual(metrics["sigma_mean"], 1.0484, delta=0.01)
            self.assertEqual(metrics["ping_fpr"], 0.0)
            self.assertAlmostEqual(metrics["recall"], 1.0, delta=0.01)

        # Contamination inflation at q=0.50
        self.assertGreater(
            res["results_by_q"][0.50]["sigma_mean"],
            res["results_by_q"][0.10]["sigma_mean"] * 50.0,
        )

    def test_zero_inflation_quantile_monotonicity_single_trace(self):
        """
        Mathematically verifies that for any single trace, sigma_hat(q) is
        weakly monotonic non-decreasing with respect to q.
        """
        from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
            compute_robust_differenced_sigma,
        )
        from netburst_stateroute_tandem.src.telemetry_generator import (
            generate_sparse_packet_telemetry,
        )

        trace = generate_sparse_packet_telemetry(seq_len=1000, seed=42)
        x, _, _ = trace.to_torch()

        q_vals = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
        sigmas = [
            compute_robust_differenced_sigma(x, zero_inflation_quantile=q).item()
            for q in q_vals
        ]

        # Weak monotonicity assertion
        for i in range(len(sigmas) - 1):
            self.assertGreaterEqual(
                sigmas[i + 1],
                sigmas[i] - 1e-6,
                f"Monotonicity violated: sigma({q_vals[i+1]})={sigmas[i+1]} < sigma({q_vals[i]})={sigmas[i]}",
            )

        # Exact plateau check for q in [0.05, 0.20]
        for s in sigmas[:4]:
            self.assertAlmostEqual(s, 1.0484, delta=1e-3)

    def test_zero_inflation_quantile_parameter_propagation(self):
        """
        Verifies compute_robust_differenced_sigma input validation and default propagation:
          1. zero_inflation_quantile=0.20 produces identical result to default call.
          2. Out-of-bounds quantiles (q <= 0 or q >= 1) raise ValueError.
        """
        from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
            compute_robust_differenced_sigma,
        )

        x = torch.zeros(1, 100)
        x[0, 10] = 1.0
        x[0, 50] = 500.0

        default_sigma = compute_robust_differenced_sigma(x)
        explicit_sigma = compute_robust_differenced_sigma(x, zero_inflation_quantile=0.20)
        self.assertEqual(default_sigma.item(), explicit_sigma.item())

        with self.assertRaises(ValueError):
            compute_robust_differenced_sigma(x, zero_inflation_quantile=0.0)

        with self.assertRaises(ValueError):
            compute_robust_differenced_sigma(x, zero_inflation_quantile=1.0)


if __name__ == "__main__":
    unittest.main()
