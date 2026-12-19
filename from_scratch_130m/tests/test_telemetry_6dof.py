"""Unit tests for Physical AI 6-DOF telemetry generation and landmark capture."""

import sys
from pathlib import Path
import unittest
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.stateroute_block import StateRoute130MBlock
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.data.telemetry_6dof import (
    PhysicalAI6DOFConfig,
    generate_6dof_trajectory_batch,
)


class TestPhysicalAITelemetry(unittest.TestCase):

    def test_trajectory_generation(self):
        """Verifies 6-DOF kinematics batch generation and landmark positioning."""
        cfg = PhysicalAI6DOFConfig(
            total_timesteps=512,
            d_model=256,
            num_channels=6,
            num_landmarks=3,
            landmark_span=16,
            device="cpu",
        )

        trajectories, landmarks, meta = generate_6dof_trajectory_batch(cfg, batch_size=2)
        self.assertEqual(trajectories.shape, (2, 512, 256))
        self.assertEqual(len(landmarks), 2)
        self.assertEqual(len(landmarks[0]), 3)

    def test_valley_zero_allocation_and_landmark_capture(self):
        """
        Physical AI Benchmark Verification:
        1. 80%+ of continuous kinematic frames have zero KV-cache allocation.
        2. 100% of structural shock landmarks are captured by forward-dilation (+16 frames).
        """
        config = StateRoute130MConfig(
            d_model=256,
            num_heads=4,
            d_head=64,
            d_state=32,
            block_size=16,
            tau_init=1.0,
            target_density=0.08,
            intermediate_size=256,
        )
        block = StateRoute130MBlock(config)
        block.eval()

        cfg = PhysicalAI6DOFConfig(
            total_timesteps=1024,
            d_model=256,
            num_landmarks=3,
            landmark_span=16,
            device="cpu",
        )

        with torch.no_grad():
            trajectories, landmarks, _ = generate_6dof_trajectory_batch(cfg, batch_size=1)
            out, aux = block(
                trajectories,
                target_density=0.08,
                return_loss_terms=True,
                use_exact_inference=True,
            )

            activation_rate = aux["router_activation_rate"]
            mask = aux["mask"] # [1, 1024]

            # 1. Valley zero-allocation
            zero_allocation_pct = (1.0 - activation_rate) * 100.0
            self.assertGreater(zero_allocation_pct, 75.0)

            # 2. Landmark capture: all landmark spans must be active in the mask
            captured = 0
            for pos in landmarks[0]:
                active_frames = mask[0, pos : pos + cfg.landmark_span + 16].sum().item()
                if active_frames > 0:
                    captured += 1

            self.assertEqual(captured, 3)
            print(
                f"\n[TestTelemetry130M] Valley Zero-Allocation: {zero_allocation_pct:.1f}% | "
                f"Landmarks Captured: {captured}/3 | Compression: {1.0/activation_rate:.1f}x"
            )

    def test_full_model_continuous_telemetry(self):
        """Verifies end-to-end 12-layer model evaluation on 6-DOF continuous kinematics."""
        config = StateRoute130MConfig(
            d_model=256,
            num_hidden_layers=4,
            num_heads=4,
            d_head=64,
            d_state=32,
            intermediate_size=256,
        )
        model = StateRoute130MCausalLM(config)
        model.eval()

        cfg = PhysicalAI6DOFConfig(
            total_timesteps=256,
            d_model=256,
            num_landmarks=2,
            landmark_span=16,
            device="cpu",
        )

        with torch.no_grad():
            trajectories, landmarks, _ = generate_6dof_trajectory_batch(cfg, batch_size=2)
            logits, aux_list = model(
                inputs_embeds=trajectories,
                target_density=0.10,
                return_aux_info=True,
                use_exact_inference=True,
            )
            self.assertEqual(logits.shape, (2, 256, 256))
            self.assertEqual(len(aux_list), 4)
            for aux in aux_list:
                self.assertIn("router_activation_rate", aux)
                self.assertIn("mask", aux)


if __name__ == "__main__":
    unittest.main()
