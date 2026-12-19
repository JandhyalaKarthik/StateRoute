"""Unit test for Physical AI / Robotics Telemetry Benchmark."""

import unittest
import torch

from stateroute.eval.physical_ai_telemetry import PhysicalAITelemetryBenchmark, PhysicalTelemetryConfig
from stateroute.models.stateroute_block import StateRouteSSMBlock


class TestPhysicalAITelemetry(unittest.TestCase):
    def test_synthetic_router_density_and_event_overlap_metrics(self):
        cfg = PhysicalTelemetryConfig(total_timesteps=1024, d_model=128, num_landmarks=3)
        bench = PhysicalAITelemetryBenchmark(cfg)

        traj, positions, landmarks = bench.generate_robot_trajectory()
        self.assertEqual(traj.shape, (1, 1024, 128))
        self.assertEqual(len(positions), 3)

        block = StateRouteSSMBlock(
            d_model=128,
            d_state=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            half_w=16,
            block_size=16,
            tau_init=1.2,
        )

        results = bench.evaluate_physical_routing(block, target_density=0.10)
        self.assertGreaterEqual(results["landmarks_captured"], 0)
        self.assertLessEqual(results["landmarks_captured"], results["landmarks_total"])
        self.assertGreaterEqual(results["inactive_token_pct"], 0.0)
        self.assertLessEqual(results["inactive_token_pct"], 100.0)
        print(
            f"\n[PhysicalAI] Inactive tokens: {results['inactive_token_pct']:.1f}% | "
            f"Landmarks Captured: {results['landmarks_captured']}/{results['landmarks_total']} | "
            f"Inverse router activation rate: {results['inverse_router_activation_rate']:.1f}x"
        )


if __name__ == "__main__":
    unittest.main()
