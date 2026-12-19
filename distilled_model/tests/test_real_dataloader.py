"""Unit tests for the Real-Token DataLoader."""

import unittest
import torch

from stateroute.distill.real_dataloader import RealTokenDataLoader
from stateroute.distill.svd_seeding import find_model_path


def _has_cached_9b_tokenizer() -> bool:
    try:
        return (find_model_path("9b") / "tokenizer.json").is_file()
    except (FileNotFoundError, OSError):
        return False


class TestRealTokenDataLoader(unittest.TestCase):

    @unittest.skipUnless(_has_cached_9b_tokenizer(), "requires a locally cached 9B tokenizer")
    def test_real_tokenizer_discovery_and_batch_generation(self):
        loader = RealTokenDataLoader(
            model_scale="9b",
            batch_size=2,
            seq_len=128,
            device="cpu",
        )

        self.assertIsNotNone(loader.tokenizer)
        self.assertGreater(loader.vocab_size, 200000)

        batch = loader.get_batch()
        self.assertEqual(batch.shape, (2, 128))
        self.assertEqual(batch.dtype, torch.long)
        self.assertTrue((batch >= 0).all())
        self.assertTrue((batch < loader.vocab_size).all())

    def test_streaming_iterator(self):
        loader = RealTokenDataLoader(
            model_scale="9b",
            batch_size=1,
            seq_len=64,
            device="cpu",
        )

        batches = list(loader.stream_batches(max_batches=3))
        self.assertEqual(len(batches), 3)
        for b in batches:
            self.assertEqual(b.shape, (1, 64))

    def test_fallback_synthetic_tokenization(self):
        # Force invalid tokenizer path to test fallback
        loader = RealTokenDataLoader(
            tokenizer_path="/nonexistent/tokenizer.json",
            batch_size=2,
            seq_len=64,
            device="cpu",
            text_sources=[],
        )
        self.assertIsNone(loader.tokenizer)
        batch = loader.get_batch()
        self.assertEqual(batch.shape, (2, 64))
        self.assertEqual(batch.dtype, torch.long)


if __name__ == "__main__":
    unittest.main()
