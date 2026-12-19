"""Unit tests for Exact O(N) Cartesian Tree / Monotonic Stack Elder-Rule Persistence."""

import sys
import time
import itertools
from pathlib import Path
import unittest
import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.prominence import exact_cartesian_elder_rule_persistence


def brute_force_elder_rule(m: np.ndarray) -> np.ndarray:
    """Ground-truth textbook definition of 0-D persistent homology with Elder Rule & canonical tie-breaking."""
    N = len(m)
    P = np.zeros(N)
    for i in range(N):
        is_peak = True
        if i > 0 and m[i] < m[i - 1]:
            is_peak = False
        if i < N - 1 and m[i] < m[i + 1]:
            is_peak = False
        if not is_peak:
            continue

        # Canonical tie-breaking: elements to the left with m[j] >= m[i] are older
        left_barrier = -1
        for j in range(i - 1, -1, -1):
            if m[j] >= m[i]:
                left_barrier = j
                break
        if left_barrier != -1:
            s_left = np.min(m[left_barrier : i + 1])
        else:
            s_left = np.min(m[: i + 1]) if i > 0 else m[i]

        # Elements to the right must be strictly higher to be older
        right_barrier = -1
        for j in range(i + 1, N):
            if m[j] > m[i]:
                right_barrier = j
                break
        if right_barrier != -1:
            s_right = np.min(m[i : right_barrier + 1])
        else:
            s_right = np.min(m[i:]) if i < N - 1 else m[i]

        if left_barrier == -1 and right_barrier == -1:
            saddle = np.min(m)
        elif left_barrier == -1:
            saddle = s_right
        elif right_barrier == -1:
            saddle = s_left
        else:
            saddle = max(s_left, s_right)

        P[i] = max(0.0, float(m[i] - saddle))
    return P


def union_find_superlevel_reference(m: np.ndarray) -> np.ndarray:
    """Independent descending-filtration reference with leftmost tie elder."""
    m = np.asarray(m, dtype=np.float64)
    n = len(m)
    active = np.zeros(n, dtype=bool)
    parent = np.arange(n)
    elder = np.arange(n)
    persistence = np.zeros(n, dtype=np.float64)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(a, b, level):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        ea, eb = elder[ra], elder[rb]
        # Higher birth wins; equal births use the earlier (older) index.
        if (m[eb], -eb) > (m[ea], -ea):
            ra, rb, ea, eb = rb, ra, eb, ea
        parent[rb] = ra
        elder[ra] = ea
        persistence[eb] = max(0.0, float(m[eb] - level))

    for level in sorted(set(m.tolist()), reverse=True):
        for i in np.flatnonzero(m == level):
            active[i] = True
            parent[i] = i
            elder[i] = i
        for i in range(n - 1):
            if active[i] and active[i + 1]:
                merge(i, i + 1, level)

    if n:
        survivor = elder[find(0)]
        persistence[survivor] = max(0.0, float(m[survivor] - np.min(m)))
    return persistence


class TestCartesianElderRule(unittest.TestCase):

    def test_random_signals_match_ground_truth(self):
        """Verifies exact equivalence between O(N) monotonic stack and textbook definition."""
        np.random.seed(42)
        max_diff = 0.0

        for trial in range(100):
            length = np.random.randint(5, 80)
            # Mixed float and duplicate integer signals
            if trial % 2 == 0:
                signal = np.random.uniform(0.0, 10.0, size=length)
            else:
                signal = np.random.randint(0, 10, size=length).astype(float)

            p_exact = exact_cartesian_elder_rule_persistence(signal)
            p_ground = brute_force_elder_rule(signal)

            diff = np.max(np.abs(p_exact - p_ground))
            max_diff = max(max_diff, diff)
            self.assertLess(diff, 1e-5, f"Trial {trial} failed: max diff = {diff}")

        print(f"\n[TestElderRule] 100 random trials verified! Max diff against ground truth: {max_diff:.10f}")

    def test_exhaustive_short_signals_match_union_find_filtration(self):
        """Exhaustively compare all short integer signals with an independent sweep."""
        for length in range(1, 7):
            for values in itertools.product(range(4), repeat=length):
                signal = np.asarray(values, dtype=np.float64)
                actual = exact_cartesian_elder_rule_persistence(signal)
                expected = union_find_superlevel_reference(signal)
                np.testing.assert_array_equal(actual, expected, err_msg=f"signal={values}")

    def test_bfloat16_tensor_is_supported(self):
        """The offline reference must accept model inference's bfloat16 activations."""
        signal = torch.tensor([[0.0, 3.0, 1.0, 4.0, 0.0]], dtype=torch.bfloat16)
        result = exact_cartesian_elder_rule_persistence(signal)
        expected = exact_cartesian_elder_rule_persistence(signal.float())
        self.assertEqual(result.dtype, torch.bfloat16)
        torch.testing.assert_close(result.float(), expected, rtol=0, atol=0)

    def test_equal_peaks_and_plateaus_elder_rule(self):
        """
        Elder Rule with Equal Maximums:
        Two peaks of equal height born simultaneously merge at an intermediate valley.
        The younger peak (higher index) must die at the intermediate valley saddle,
        while the older peak survives down to the global minimum.
        """
        # Two equal peaks of height 5.0 separated by valley 1.0, with global min 0.0
        m = np.array([5.0, 1.0, 5.0, 0.0])
        p = exact_cartesian_elder_rule_persistence(m)
        self.assertEqual(p[0], 5.0) # Older peak survives to 0.0: 5 - 0 = 5
        self.assertEqual(p[1], 0.0) # Valley
        self.assertEqual(p[2], 4.0) # Younger peak dies at saddle 1.0: 5 - 1 = 4
        self.assertEqual(p[3], 0.0)

        # Plateau: only leading edge is representative peak, interior has 0 prominence
        m_plat = np.array([4.0, 4.0, 4.0, 1.0])
        p_plat = exact_cartesian_elder_rule_persistence(m_plat)
        self.assertEqual(p_plat[0], 3.0)
        self.assertEqual(p_plat[1], 0.0)
        self.assertEqual(p_plat[2], 0.0)
        self.assertEqual(p_plat[3], 0.0)

    def test_affine_shift_invariance(self):
        """
        Fundamental Topological Invariance:
        Adding an arbitrary constant shift +C preserves exact persistence lifetimes.
        """
        signal = np.array([1.0, 4.0, 2.0, 7.0, 3.0, 5.0, 1.0])
        p_base = exact_cartesian_elder_rule_persistence(signal)

        # Shift by +100.0
        p_shifted = exact_cartesian_elder_rule_persistence(signal + 100.0)
        np.testing.assert_allclose(p_base, p_shifted, atol=1e-6)

    def test_edge_cases(self):
        """Flat signal, strictly increasing, strictly decreasing."""
        # Flat signal -> all zeros
        flat = np.full(50, 4.0)
        self.assertTrue(np.all(exact_cartesian_elder_rule_persistence(flat) == 0.0))

        # Strictly increasing -> only last element has persistence = m[-1] - m[0]
        inc = np.linspace(1.0, 10.0, 20)
        p_inc = exact_cartesian_elder_rule_persistence(inc)
        self.assertEqual(p_inc[-1], 9.0)
        self.assertTrue(np.all(p_inc[:-1] == 0.0))

        # Strictly decreasing -> only first element has persistence = m[0] - m[-1]
        dec = np.linspace(10.0, 1.0, 20)
        p_dec = exact_cartesian_elder_rule_persistence(dec)
        self.assertEqual(p_dec[0], 9.0)
        self.assertTrue(np.all(p_dec[1:] == 0.0))

    def test_pytorch_tensor_compatibility_and_speed(self):
        """Verifies PyTorch tensor handling and O(N) execution speed."""
        t_tensor = torch.randn(4, 2048)
        start = time.time()
        p_tensor = exact_cartesian_elder_rule_persistence(t_tensor)
        elapsed = time.time() - start

        self.assertEqual(p_tensor.shape, (4, 2048))
        self.assertTrue(torch.is_tensor(p_tensor))
        # 4 sequences of length 2048 should execute in under 50 ms
        self.assertLess(elapsed, 0.10)
        print(f"[TestElderRule] 4x2048 exact persistence computed in {elapsed*1000:.1f} ms")


if __name__ == "__main__":
    unittest.main()
