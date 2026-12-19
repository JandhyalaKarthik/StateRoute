"""Numerical checks and counterexamples for historical paper claims.

The homology examples refute overly broad causal-error claims on constructed
signals; they do not verify a general persistence theorem. The Euler examples
check scalar ZOH arithmetic and a stated first-order error bound only.
"""

import math
import numpy as np
import unittest


class TestSSMEulerDiscretization(unittest.TestCase):
    """Check scalar first-order Euler values against exact ZOH values."""

    def test_table2_exact_numerical_replication(self):
        """Verifies every cell in Table 2 of the research paper."""
        expected_table = {
            (1.0, 0.01): (0.010, 0.009950, 0.010000, 0.000050, 0.50, 0.50, 0.50),
            (1.0, 0.02): (0.020, 0.019801, 0.020000, 0.000199, 0.99, 1.00, 1.00),
            (1.0, 0.05): (0.050, 0.048771, 0.050000, 0.001229, 2.46, 2.50, 2.52),
            (1.0, 0.10): (0.100, 0.095163, 0.100000, 0.004837, 4.84, 5.00, 5.08),
            (2.0, 0.01): (0.020, 0.009901, 0.010000, 0.000099, 0.99, 1.00, 1.00),
            (2.0, 0.02): (0.040, 0.019605, 0.020000, 0.000395, 1.97, 2.00, 2.01),
            (2.0, 0.05): (0.100, 0.047581, 0.050000, 0.002419, 4.84, 5.00, 5.08),
            (2.0, 0.10): (0.200, 0.090635, 0.100000, 0.009365, 9.37, 10.00, 10.33),
            (4.0, 0.01): (0.040, 0.009803, 0.010000, 0.000197, 1.97, 2.00, 2.01),
            (4.0, 0.02): (0.080, 0.019221, 0.020000, 0.000779, 3.90, 4.00, 4.05),
            (4.0, 0.05): (0.200, 0.045317, 0.050000, 0.004683, 9.37, 10.00, 10.33),
            (4.0, 0.10): (0.400, 0.082420, 0.100000, 0.017580, 17.58, 20.00, 21.33),
            (8.0, 0.01): (0.080, 0.009610, 0.010000, 0.000390, 3.90, 4.00, 4.05),
            (8.0, 0.02): (0.160, 0.018482, 0.020000, 0.001518, 7.59, 8.00, 8.21),
            (8.0, 0.05): (0.400, 0.041210, 0.050000, 0.008790, 17.58, 20.00, 21.33),
            (8.0, 0.10): (0.800, 0.068834, 0.100000, 0.031166, 31.17, 40.00, 45.28),
        }

        for (A, dt), expected in expected_table.items():
            u = A * dt
            b_exact = (1.0 - math.exp(-u)) / A
            b_euler = dt
            diff = abs(b_euler - b_exact)
            err_euler = (diff / b_euler) * 100.0
            bound = 0.5 * u * 100.0
            err_exact = (diff / b_exact) * 100.0

            self.assertAlmostEqual(u, expected[0], places=3)
            self.assertAlmostEqual(b_exact, expected[1], places=6)
            self.assertAlmostEqual(b_euler, expected[2], places=6)
            self.assertAlmostEqual(diff, expected[3], places=6)
            self.assertAlmostEqual(err_euler, expected[4], delta=0.015)
            self.assertAlmostEqual(bound, expected[5], delta=0.015)
            self.assertAlmostEqual(err_exact, expected[6], delta=0.015)

    def test_boundary_case_values(self):
        """Verifies boundary case at |A|=8.0, dt=0.10."""
        A = 8.0
        dt = 0.10
        u = A * dt
        b_exact = (1.0 - math.exp(-u)) / A
        b_euler = dt
        diff = abs(b_euler - b_exact)
        err_euler = (diff / b_euler) * 100.0
        bound = 0.5 * u * 100.0
        err_exact = (diff / b_exact) * 100.0

        self.assertAlmostEqual(b_exact, 0.068834, places=6)
        self.assertAlmostEqual(b_euler, 0.100000, places=6)
        self.assertAlmostEqual(err_euler, 31.17, delta=0.01)
        self.assertAlmostEqual(err_exact, 45.28, delta=0.01)
        self.assertAlmostEqual(bound, 40.0, delta=0.01)

        # Theoretical bound <= 40% holds for Euler error
        self.assertLessEqual(err_euler, bound)
        # Exact error exceeds 40% due to positive higher-order terms
        self.assertGreater(err_exact, bound)


class TestHomologyErrorBound(unittest.TestCase):
    """Exercise examples that delimit or contradict historical claims."""

    def compute_elder_rule_persistence(self, t_grid, f_vals, peak_idx):
        """Computes acausal exact 0-D persistence according to Definition 4."""
        f_peak = f_vals[peak_idx]
        N = len(f_vals)

        # Find nearest older peak to left
        left_older_idx = None
        for i in range(peak_idx - 1, -1, -1):
            if f_vals[i] >= f_peak:
                left_older_idx = i
                break

        # Find nearest older peak to right
        right_older_idx = None
        for i in range(peak_idx + 1, N):
            if f_vals[i] > f_peak:
                right_older_idx = i
                break

        # Saddles
        left_search_start = left_older_idx if left_older_idx is not None else 0
        s_left = float(np.min(f_vals[left_search_start : peak_idx + 1]))

        right_search_end = right_older_idx if right_older_idx is not None else N - 1
        s_right = float(np.min(f_vals[peak_idx : right_search_end + 1]))

        if left_older_idx is None and right_older_idx is None:
            saddle_exact = float(np.min(f_vals))
        elif left_older_idx is None:
            saddle_exact = s_right
        elif right_older_idx is None:
            saddle_exact = s_left
        else:
            saddle_exact = max(s_left, s_right)

        P_exact = max(0.0, f_peak - saddle_exact)
        return P_exact, s_left, s_right, saddle_exact

    def test_theorem1_zero_error_drainage(self):
        """
        Verifies Theorem 1: If tau >= delta_s (the lookahead encompasses the entire
        drainage to the saddle), the observed right saddle equals the true right saddle,
        yielding identically zero error for both left-dying and right-dying peaks.
        """
        # Right-dying peak:
        # Peak at t=5 (f=10), right saddle at t=7 (f=4), older peak at t=9 (f=12)
        # Left saddle at t=2 (f=1), older peak at t=0 (f=12)
        # s_right = 4, s_left = 1. Right dying!
        # delta_s = 7 - 5 = 2.
        t_grid = np.linspace(0, 10, 1001)
        f_vals = np.zeros_like(t_grid)
        # Construct piecewise linear
        # [0, 2]: 12 -> 1
        # [2, 5]: 1 -> 10
        # [5, 7]: 10 -> 4
        # [7, 9]: 4 -> 12
        # [9, 10]: 12 -> 0
        for i, t in enumerate(t_grid):
            if t <= 2:
                f_vals[i] = 12 - (11 / 2) * t
            elif t <= 5:
                f_vals[i] = 1 + (9 / 3) * (t - 2)
            elif t <= 7:
                f_vals[i] = 10 - (6 / 2) * (t - 5)
            elif t <= 9:
                f_vals[i] = 4 + (8 / 2) * (t - 7)
            else:
                f_vals[i] = 12 - 12 * (t - 9)

        peak_idx = int(np.argmin(np.abs(t_grid - 5.0)))
        P_exact, s_left, s_right, saddle_exact = self.compute_elder_rule_persistence(
            t_grid, f_vals, peak_idx
        )
        self.assertAlmostEqual(s_left, 1.0, places=2)
        self.assertAlmostEqual(s_right, 4.0, places=2)
        self.assertAlmostEqual(P_exact, 6.0, places=2)

        delta_s = 2.0  # from t=5 to t=7

        # Case 1: tau >= delta_s (e.g. tau = 2.5)
        tau = 2.5
        lookahead_idx = int(np.argmin(np.abs(t_grid - (5.0 + tau))))
        s_right_tau = float(np.min(f_vals[peak_idx : lookahead_idx + 1]))
        saddle_causal_tau = max(s_left, s_right_tau)
        P_causal_tau = max(0.0, f_vals[peak_idx] - saddle_causal_tau)

        # When tau >= delta_s, error MUST BE 0.0
        error = abs(P_exact - P_causal_tau)
        self.assertAlmostEqual(error, 0.0, places=2)

    def test_lemma1_adversarial_asymmetric_valley_counterexample(self):
        """
        ADVERSARIAL STRESS TEST:
        Reveals the mathematical failure of Lemma 1's claimed bound:
        |P_exact - P_causal| <= L_f * max(0, delta_s - tau)
        when an asymmetric valley has a deep left saddle (s_left << s_right)
        and a fast right drainage (small delta_s).
        """
        # Signal parameters:
        # t in [0, 12]
        # t=0: f=12 (older peak)
        # t=5: f=0 (deep left valley, s_left = 0)
        # t=10: f=10 (peak t_p)
        # t=11: f=9 (shallow right valley, s_right = 9, delta_s = 1.0)
        # t=12: f=15 (older peak on right)
        t_grid = np.array([0.0, 5.0, 10.0, 11.0, 12.0])
        f_vals = np.array([12.0, 0.0, 10.0, 9.0, 15.0])

        # Dense interpolation
        dense_t = np.linspace(0.0, 12.0, 1201)
        dense_f = np.interp(dense_t, t_grid, f_vals)

        # Lipschitz constant L_f:
        # Segment 0: (0 - 12)/5 = -2.4 -> |slope| = 2.4
        # Segment 1: (10 - 0)/5 = +2.0 -> |slope| = 2.0
        # Segment 2: (9 - 10)/1 = -1.0 -> |slope| = 1.0
        # Segment 3: (15 - 9)/1 = +6.0 -> |slope| = 6.0
        L_f = 6.0

        peak_idx = int(np.argmin(np.abs(dense_t - 10.0)))
        P_exact, s_left, s_right, saddle_exact = self.compute_elder_rule_persistence(
            dense_t, dense_f, peak_idx
        )

        # P_exact = 10 - max(0, 9) = 1.0
        self.assertAlmostEqual(P_exact, 1.0, places=2)
        self.assertAlmostEqual(s_left, 0.0, places=2)
        self.assertAlmostEqual(s_right, 9.0, places=2)

        # Causal estimator at tau = 0:
        # Uses s_causal = s_left = 0.0
        P_causal_0 = dense_f[peak_idx] - s_left  # 10.0 - 0.0 = 10.0
        actual_error = abs(P_exact - P_causal_0) # |1.0 - 10.0| = 9.0

        delta_s = 1.0  # from t=10 to t=11
        tau = 0.0
        claimed_bound = L_f * max(0.0, delta_s - tau)  # 6.0 * 1.0 = 6.0

        # EMPIRICAL DEMONSTRATION OF VIOLATION:
        # The actual error is 9.0, while the claimed bound is 6.0!
        # 9.0 <= 6.0 FAILS!
        is_violated = actual_error > claimed_bound
        print(f"\n[Adversarial Challenge] Asymmetric Valley Test:")
        print(f"  P_exact: {P_exact:.2f}, P_causal (tau=0): {P_causal_0:.2f}")
        print(f"  Actual Error: {actual_error:.2f}")
        print(f"  Claimed Lemma 1 Bound (L_f * delta_s): {claimed_bound:.2f}")
        print(f"  Is Claimed Bound Violated? {is_violated}")
        self.assertTrue(is_violated, "Lemma 1 bound is violated by asymmetric valley!")

    def test_lemma1_left_dying_transient_lookahead_violation(self):
        """
        ADVERSARIAL STRESS TEST:
        Reveals that Definition 6 s_causal^(tau) = max(s_left, s_right^(tau))
        violates Lemma 1's claim that left-dying peaks have identically zero error.
        """
        # Peak at t=10 (f=10), left saddle at t=5 (f=6), right saddle at t=15 (f=2).
        # s_left = 6, s_right = 2 -> left-dying (s_left >= s_right).
        # Lemma 1 claims: delta_s = 0, so for ALL tau >= 0, error <= L_f * 0 = 0.
        # But if tau = 1 (t in [10, 11]), f drops from 10 to 8.
        # s_right^(tau) = min_{v in [10, 11]} f(v) = 8.
        # Definition 6: s_causal^(tau) = max(6, 8) = 8!
        # P_causal^(tau) = 10 - 8 = 2.
        # But P_exact = 10 - max(6, 2) = 4!
        # Error = |4 - 2| = 2.0 > 0.0!
        f_peak = 10.0
        s_left = 6.0
        s_right = 2.0
        P_exact = f_peak - max(s_left, s_right)  # 4.0

        # Transient right valley value at tau = 1
        s_right_tau = 8.0
        s_causal_tau = max(s_left, s_right_tau)  # 8.0
        P_causal_tau = f_peak - s_causal_tau    # 2.0
        actual_error = abs(P_exact - P_causal_tau)  # 2.0

        claimed_bound = 0.0  # since delta_s = 0 for left-dying peak
        is_violated = actual_error > claimed_bound
        print(f"\n[Adversarial Challenge] Left-Dying Peak with Transient Lookahead:")
        print(f"  P_exact: {P_exact:.2f}, P_causal (tau=1): {P_causal_tau:.2f}")
        print(f"  Actual Error: {actual_error:.2f}")
        print(f"  Claimed Lemma 1 Bound: {claimed_bound:.2f}")
        print(f"  Is Claimed Bound Violated? {is_violated}")
        self.assertTrue(is_violated, "Lemma 1 bound is violated for left-dying peak with transient tau!")

    def test_discrete_sampling_bound(self):
        """Verifies Corollary 1.2: |P_discrete - P_cont| <= L_f * Delta_t."""
        # Consider continuous signal f(t) = 10 - 5 * |t - 5| on [0, 10]
        # Peak at t_cont = 5.0 with f(5) = 10.0
        # Saddles at t=0 (f=0) and t=10 (f=0)
        # P_cont = 10.0 - 0.0 = 10.0
        # Lipschitz constant L_f = 5.0
        L_f = 5.0
        Delta_t = 0.4

        # Continuous grid (fine)
        fine_t = np.linspace(0, 10, 10001)
        fine_f = np.maximum(0.0, 10.0 - 5.0 * np.abs(fine_t - 5.0))

        # Discrete grid (coarse with Delta_t = 0.4)
        # Shift grid so peak t=5 falls between grid points (e.g. 4.8 and 5.2)
        discrete_t = np.arange(0.2, 10.0, Delta_t)
        discrete_f = np.maximum(0.0, 10.0 - 5.0 * np.abs(discrete_t - 5.0))

        # On discrete grid, peak is at 4.8 or 5.2 where f = 10 - 5*(0.2) = 9.0
        discrete_peak_val = np.max(discrete_f)
        discrete_saddle_val = np.min(discrete_f)
        P_discrete = discrete_peak_val - discrete_saddle_val

        P_cont = 10.0
        discrete_error = abs(P_cont - P_discrete)
        bound = L_f * Delta_t  # 5.0 * 0.4 = 2.0

        print(f"\n[Discretization Test] Continuous vs Discrete Sampling:")
        print(f"  P_cont: {P_cont:.2f}, P_discrete: {P_discrete:.2f}")
        print(f"  Discrete Error: {discrete_error:.2f}, Bound (L_f * dt): {bound:.2f}")
        self.assertLessEqual(discrete_error, bound)


if __name__ == "__main__":
    unittest.main()
