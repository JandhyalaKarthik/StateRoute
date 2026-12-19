"""Unit tests for ResilientCheckpointManager split atomic serialization."""

import shutil
import tempfile
import unittest
from pathlib import Path
import torch

from stateroute.daemon.checkpoint_manager import ResilientCheckpointManager


class TestCheckpointManager(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_atomic_step_telemetry(self):
        """Verifies step telemetry is saved atomically without corruption."""
        mgr = ResilientCheckpointManager(
            checkpoint_dir=self.test_dir,
            model_scale="test",
            weight_save_interval=5,
        )

        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.Adam(model.parameters())

        # Simulate 10 steps
        for step in range(10):
            telemetry = {
                "loss": 0.5 - step * 0.02,
                "router_activation_rate": 0.10,
                "lambda_dual": 0.05,
            }
            mgr.step(
                step_idx=step,
                telemetry=telemetry,
                model=model,
                optimizer=optimizer,
            )

        # State file must exist and contain step 9
        latest = mgr.load_latest()
        self.assertIsNotNone(latest)
        self.assertEqual(latest["telemetry"]["step"], 9)
        self.assertAlmostEqual(latest["telemetry"]["loss"], 0.32, places=3)
        self.assertAlmostEqual(latest["telemetry"]["router_activation_rate"], 0.10)
        self.assertNotIn("density", latest["telemetry"])
        self.assertIsNotNone(latest["checkpoint"])
        print(f"\n[TestCheckpoint] Successfully restored state from step: {latest['telemetry']['step']}")


if __name__ == "__main__":
    unittest.main()
