"""Unit tests for StateRouteCausalLM end-to-end model and generation."""

import unittest
import torch

from stateroute.models.full_model import StateRouteCausalLM, StateRouteModelConfig


class TestFullModel(unittest.TestCase):
    def test_forward_and_generate(self):
        # Small miniature config for fast unit testing
        cfg = StateRouteModelConfig(
            vocab_size=1000,
            d_model=128,
            num_hidden_layers=4,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            d_state=16,
            full_attention_interval=2,
            block_size=8,
        )

        model = StateRouteCausalLM(cfg)
        model.eval()

        input_ids = torch.randint(0, 1000, (1, 32))
        logits, aux_list = model(input_ids, return_aux_info=True)

        self.assertEqual(logits.shape, (1, 32, 1000))
        self.assertEqual(len(aux_list), 4)

        # Test generation of 5 tokens
        gen_tokens = model.generate(input_ids, max_new_tokens=5)
        self.assertEqual(gen_tokens.shape, (1, 37))
        print(f"\n[TestFullModel] Successfully generated {gen_tokens.shape[1] - 32} tokens with StateRouteCausalLM!")

    def test_generate_cached_vs_non_cached_equivalence(self):
        """Verifies greedy decoding output is bit-for-bit identical between cached O(1) and uncached generation."""
        torch.manual_seed(42)
        cfg = StateRouteModelConfig(
            vocab_size=1000,
            d_model=128,
            num_hidden_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            d_state=16,
            full_attention_interval=1,
            block_size=8,
        )
        model = StateRouteCausalLM(cfg)
        model.eval()

        input_ids = torch.randint(0, 1000, (1, 16))
        with torch.no_grad():
            out_cached = model.generate(input_ids, max_new_tokens=5, temperature=0.0, use_cache=True)
            out_uncached = model.generate(input_ids, max_new_tokens=5, temperature=0.0, use_cache=False)

        self.assertEqual(out_cached.shape, (1, 21))
        self.assertEqual(out_uncached.shape, (1, 21))
        self.assertTrue(
            torch.equal(out_cached, out_uncached),
            f"Cached vs uncached generation mismatch: {out_cached} vs {out_uncached}",
        )


if __name__ == "__main__":
    unittest.main()
