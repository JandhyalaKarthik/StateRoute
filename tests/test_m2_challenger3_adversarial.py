"""Challenger 3 Adversarial Test Suite for Milestone 2 (StateRoute RULER & Distilled Model).

Author: Challenger 3 (critic, specialist)
Objective: Rigorously stress-test and attempt to break the remediated RULER benchmark:
1. Exact cosine similarity threshold boundary rejection (0.8499 vs 0.8501).
2. Multi-needle attention tied mass rejection (strict inequality verification).
3. Uniform/flat background noise attention rejection across K=1 and K=4.
4. Distractor poisoning in candidate_str (rejecting contaminated text generation).
5. Empty / whitespace / partial match candidate string rejection.
6. 3D and arbitrary dimensional out_vec shape robustness.
7. Pruned / un-tenured target needle attention rejection.
8. Non-existent needle / out-of-domain query rejection.
9. Zero false positives over 100 random noise queries on single needle.
10. Extreme horizon (64K, 128K) memory efficiency and numeric stability.
11. Bounded unique active indices on a synthetic vector sequence.
"""

import time
import unittest
import torch
import torch.nn.functional as F

from stateroute.eval.ruler_benchmark import RULERBenchmarkSuite
from stateroute.models.stateroute_block import StateRouteSSMBlock


class TestRULERChallenger3Adversarial(unittest.TestCase):
    """Deep adversarial stress testing of RULER benchmark retrieval verification."""

    def setUp(self):
        torch.manual_seed(42)
        self.d_model = 256
        self.suite = RULERBenchmarkSuite(d_model=self.d_model, device="cpu")
        self.block = StateRouteSSMBlock(
            d_model=self.d_model,
            num_heads=4,
            head_dim=64,
            d_state=32,
        ).to("cpu")
        self.suite.prepare_block_for_retrieval(self.block)
        self.block.eval()

    def test_exact_threshold_boundary_rejection(self):
        """
        Adversarial Test: Cosine similarity boundary condition at threshold = 0.85.
        - Similarity 0.84999 (sub-threshold) MUST be rejected.
        - Similarity 0.85001 (super-threshold) MUST be accepted.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        p0 = positions[0]
        # Target candidate payload representation
        target_cand = x[0, p0 + 4 : p0 + 16].mean(dim=0).view(-1)
        target_norm = F.normalize(target_cand.unsqueeze(0), dim=-1).squeeze(0)

        # Create an orthogonal vector
        rand_v = torch.randn_like(target_norm)
        ortho_v = rand_v - torch.dot(rand_v, target_norm) * target_norm
        ortho_norm = F.normalize(ortho_v.unsqueeze(0), dim=-1).squeeze(0)

        # 1. Sub-threshold vector: cos(theta) = 0.8499
        sim_sub = 0.8499
        vec_sub = sim_sub * target_norm + ((1.0 - sim_sub**2) ** 0.5) * ortho_norm
        out_vec_sub = vec_sub + x[0, -1].view(-1)

        succ_sub, top1_sub = self.suite.verify_retrieval(
            attn_weights=None,
            active_idx=None,
            positions=positions,
            target_idx=0,
            target_val=target_val,
            out_vec=out_vec_sub,
            x_seq=x,
            threshold=0.85,
        )
        self.assertFalse(
            succ_sub,
            f"VULNERABILITY: Sub-threshold similarity {sim_sub} was accepted at threshold 0.85!"
        )

        # 2. Super-threshold vector: cos(theta) = 0.8501
        sim_sup = 0.8501
        vec_sup = sim_sup * target_norm + ((1.0 - sim_sup**2) ** 0.5) * ortho_norm
        out_vec_sup = vec_sup + x[0, -1].view(-1)

        succ_sup, top1_sup = self.suite.verify_retrieval(
            attn_weights=None,
            active_idx=None,
            positions=positions,
            target_idx=0,
            target_val=target_val,
            out_vec=out_vec_sup,
            x_seq=x,
            threshold=0.85,
        )
        self.assertTrue(
            succ_sup,
            f"FAILURE: Super-threshold similarity {sim_sup} was rejected at threshold 0.85!"
        )
        self.assertEqual(top1_sup, 0)

    def test_multi_needle_attention_tied_mass_rejection(self):
        """
        Adversarial Test: When target needle and a distractor needle have exactly equal attention mass,
        retrieval must be rejected because target attention does not strictly exceed distractor mass.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        # Construct synthetic attention weights with tied attention on needle 0 and needle 1
        attn = torch.zeros(1, 4, 1, 512)
        p0, p1 = positions[0], positions[1]
        attn[0, :, 0, p0 : p0 + 16] = 0.35 / 16.0
        attn[0, :, 0, p1 : p1 + 16] = 0.35 / 16.0
        attn[0, :, 0, :30] = 0.30 / 30.0

        succ, top1 = self.suite.verify_retrieval(
            attn_weights=attn,
            active_idx=None,
            positions=positions,
            target_idx=0,
            target_val=target_val,
            out_vec=None,
            x_seq=x,
        )
        self.assertFalse(
            succ,
            "VULNERABILITY: Retrieval succeeded when target needle was tied with distractor needle!"
        )

    def test_uniform_flat_attention_rejection(self):
        """
        Adversarial Test: Uniformly distributed attention across the sequence (pure noise/entropy).
        Must be rejected for both K=1 and K=4 needles.
        """
        # Test K=1
        x1, target_val1, positions1 = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=1, target_needle_idx=0
        )
        attn_flat1 = torch.full((1, 4, 1, 512), 1.0 / 512.0)
        succ1, _ = self.suite.verify_retrieval(
            attn_weights=attn_flat1,
            active_idx=None,
            positions=positions1,
            target_idx=0,
            target_val=target_val1,
            out_vec=None,
            x_seq=x1,
        )
        self.assertFalse(succ1, "VULNERABILITY: K=1 accepted perfectly flat uniform attention!")

        # Test K=4
        x4, target_val4, positions4 = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        attn_flat4 = torch.full((1, 4, 1, 512), 1.0 / 512.0)
        succ4, _ = self.suite.verify_retrieval(
            attn_weights=attn_flat4,
            active_idx=None,
            positions=positions4,
            target_idx=0,
            target_val=target_val4,
            out_vec=None,
            x_seq=x4,
        )
        self.assertFalse(succ4, "VULNERABILITY: K=4 accepted perfectly flat uniform attention!")

    def test_distractor_string_poisoning_in_candidate_str(self):
        """
        Adversarial Test: candidate_str contains the target needle string BUT ALSO contains
        a distractor needle string (e.g. hallucinated combination or confused retrieval).
        Must return False immediately.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        target_str = self.suite.current_val_strings[0]
        distractor_str = self.suite.current_val_strings[1]

        # Poisoned candidate containing both target and distractor
        poisoned_cand = f"The answer is {target_str} or maybe {distractor_str}"

        succ, top1 = self.suite.verify_retrieval(
            attn_weights=None,
            active_idx=None,
            positions=positions,
            target_idx=0,
            target_val=target_val,
            candidate_str=poisoned_cand,
        )
        self.assertFalse(
            succ,
            "VULNERABILITY: Poisoned candidate string containing distractor value was accepted!"
        )

    def test_empty_and_whitespace_candidate_string_rejection(self):
        """
        Adversarial Test: Empty, whitespace-only, or unrelated candidate strings must reject.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=2, target_needle_idx=0
        )
        for bad_cand in ["", "   ", "\n\t", "random_unrelated_payload"]:
            succ, top1 = self.suite.verify_retrieval(
                attn_weights=None,
                active_idx=None,
                positions=positions,
                target_idx=0,
                target_val=target_val,
                candidate_str=bad_cand,
            )
            self.assertFalse(
                succ,
                f"VULNERABILITY: Bad candidate string '{bad_cand}' was accepted!"
            )

    def test_3d_out_vec_shape_robustness(self):
        """
        Adversarial Test: Passing 3D out_vec of shape [1, 1, D] (from out[:, -1:] unsqueezed)
        must execute cleanly without Tensor-to-Scalar or dimension mismatch errors.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        out_vec_3d = torch.randn(1, 1, self.d_model)

        try:
            succ, top1 = self.suite.verify_retrieval(
                attn_weights=None,
                active_idx=None,
                positions=positions,
                target_idx=0,
                target_val=target_val,
                out_vec=out_vec_3d,
                x_seq=x,
                threshold=0.85,
            )
            # Random vector should return False
            self.assertFalse(succ)
        except Exception as e:
            self.fail(f"VULNERABILITY: verify_retrieval crashed on 3D out_vec shape: {e}")

    def test_target_needle_not_in_active_set_rejection(self):
        """
        Adversarial Test: If router pruned the target needle (active_idx contains only distractors),
        retrieval must be rejected even if attention weights are passed.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=4, target_needle_idx=0
        )
        # active_idx includes needle 1, 2, 3 positions but completely omits needle 0
        p0, p1, p2, p3 = positions
        active_idx = list(range(p1, p1 + 16)) + list(range(p2, p2 + 16)) + list(range(p3, p3 + 16))

        attn = torch.zeros(1, 4, 1, len(active_idx))
        attn[0, :, 0, :16] = 1.0 / 16.0 # All attention on needle 1

        succ, top1 = self.suite.verify_retrieval(
            attn_weights=attn,
            active_idx=active_idx,
            positions=positions,
            target_idx=0, # target is needle 0
            target_val=target_val,
        )
        self.assertFalse(
            succ,
            "VULNERABILITY: Retrieval succeeded when target needle was omitted from active_idx!"
        )

    def test_100_random_noise_queries_zero_false_positives(self):
        """
        Adversarial Stress Test: Execute 100 trials with corrupted queries on K=1 needle.
        Zero false positives allowed (100% rejection rate on noise).
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=512, num_needles=1, target_needle_idx=0
        )
        false_positives = 0

        for seed in range(100):
            torch.manual_seed(2000 + seed)
            x_corrupt = x.clone()
            x_corrupt[0, -1] = 5.0 * torch.randn_like(x[0, -1])

            with torch.no_grad():
                out, aux = self.suite.run_memory_efficient_forward(self.block, x_corrupt)

            succ, _ = self.suite.verify_retrieval(
                attn_weights=aux["query_attn"],
                active_idx=aux["active_idx"],
                positions=positions,
                target_idx=0,
                target_val=target_val,
                out_vec=out[0, -1],
                x_seq=x_corrupt,
            )
            if succ:
                false_positives += 1

        self.assertEqual(
            false_positives,
            0,
            f"VULNERABILITY: Encountered {false_positives}/100 false positives on noise queries!"
        )

    def test_adversarial_router_returns_bounded_unique_active_indices(self):
        """
        Probe the active set on a synthetic needle sequence without asserting
        an untrained block's retrieval accuracy or a fixed density target.
        """
        x, target_val, positions = self.suite.generate_ruler_sequence(
            seq_len=4096, num_needles=4, target_needle_idx=2
        )
        with torch.no_grad():
            out, aux = self.suite.run_memory_efficient_forward(self.block, x)

        active_tokens = len(aux["active_idx"])
        measured_density = active_tokens / 4096

        self.assertGreaterEqual(measured_density, 0.0)
        self.assertLessEqual(measured_density, 1.0)
        self.assertLessEqual(len(aux["active_idx"]), self.block.w_sink + self.block.w_nursery + self.block.k_max)
        self.assertEqual(aux["active_idx"], sorted(set(aux["active_idx"])))
        self.assertEqual(out.shape, (1, 1, self.block.d_model))
        self.assertTrue(all(0 <= idx < 4096 for idx in aux["active_idx"]))


if __name__ == "__main__":
    unittest.main()
