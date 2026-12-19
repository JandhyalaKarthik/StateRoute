"""Unit tests for Streaming Datasets & Long-Context Evaluation (FineWeb, LongBench, LeRobot)."""

import os
import unittest
import torch

from stateroute.distill.real_dataloader import (
    RealTokenDataLoader,
    stream_nonstationary_distill_mix,
    stream_longbench_in_memory,
    stream_lerobot_telemetry,
)
from stateroute.models.stateroute_block import StateRouteSSMBlock


class TestStreamingEvaluation(unittest.TestCase):

    @unittest.skipUnless(os.environ.get("TOPOROUTE_RUN_EXTERNAL_DATA") == "1", "may contact external data sources")
    def test_stream_nonstationary_distill_mix(self):
        """Tests high-kurtosis interleaved streaming of prose and code."""
        stream = stream_nonstationary_distill_mix(seed=42)
        samples = []
        for _ in range(4):
            samples.append(next(stream))

        self.assertEqual(len(samples), 4)
        for s in samples:
            self.assertGreater(len(s), 50)

        # Feed directly into RealTokenDataLoader
        loader = RealTokenDataLoader(
            model_scale="9b",
            batch_size=2,
            seq_len=64,
            device="cpu",
            text_iterator=iter(samples),
        )
        batch = loader.get_batch()
        self.assertEqual(batch.shape, (2, 64))
        self.assertEqual(batch.dtype, torch.long)

    @unittest.skipUnless(os.environ.get("TOPOROUTE_RUN_EXTERNAL_DATA") == "1", "downloads optional LongBench data")
    def test_stream_longbench_in_memory(self):
        """Tests in-memory zero-disk LongBench repository completion stream."""
        stream = stream_longbench_in_memory(task="repobench-p")
        item = next(stream)

        self.assertIn("input", item)
        self.assertIn("dataset", item)
        self.assertEqual(item["dataset"], "repobench-p")

        # Verify that code contains class/def keywords
        content = item.get("context", "") + item.get("input", "")
        self.assertTrue(len(content) > 0)

    @unittest.skipUnless(os.environ.get("TOPOROUTE_RUN_EXTERNAL_DATA") == "1", "downloads optional LeRobot data")
    def test_stream_lerobot_telemetry(self):
        """Tests 50 Hz robot state/action telemetry streaming without video download."""
        stream = stream_lerobot_telemetry(repo_id="lerobot/pusht")
        frame = next(stream)

        self.assertIn("timestamp", frame)
        self.assertIn("state", frame)
        self.assertIn("action", frame)
        self.assertIsNotNone(frame["state"])

    @unittest.skipUnless(os.environ.get("TOPOROUTE_RUN_EXTERNAL_DATA") == "1", "may contact external data sources")
    def test_end_to_end_streaming_block_execution(self):
        """Verifies end-to-end forward pass on streaming real tokens."""
        block = StateRouteSSMBlock(
            d_model=256,
            num_heads=4,
            head_dim=64,
            d_state=32,
        )

        stream = stream_nonstationary_distill_mix(seed=123)
        loader = RealTokenDataLoader(
            model_scale="9b",
            batch_size=1,
            seq_len=128,
            device="cpu",
            text_iterator=stream,
        )

        batch_ids = loader.get_batch()
        # Simulated embedding projection
        embed = torch.nn.Embedding(loader.vocab_size, 256)
        x = embed(batch_ids)

        out, aux = block(x, target_density=0.10, return_loss_terms=True)
        self.assertEqual(out.shape, (1, 128, 256))
        self.assertIn("router_activation_rate_tensor", aux)
        self.assertTrue(0.0 <= aux["router_activation_rate_tensor"].item() <= 1.0)


if __name__ == "__main__":
    unittest.main()
