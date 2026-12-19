"""Unit tests for StateRoute-130M model architecture, parameter count, and gradient flow."""

import sys
from pathlib import Path
import unittest
import torch

# Ensure workspace is on sys.path
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.stateroute_block import StateRoute130MBlock


class TestStateRoute130MArchitecture(unittest.TestCase):
    def setUp(self):
        self.config = StateRoute130MConfig(
            intermediate_size=704,  # Exact 129.91M parameter budget
        )

    def test_canonical_specifications(self):
        """Verifies model hyperparameters match canonical 130M spec."""
        self.assertEqual(self.config.num_hidden_layers, 12)
        self.assertEqual(self.config.d_model, 768)
        self.assertEqual(self.config.d_state, 64)
        self.assertEqual(self.config.num_heads, 12)
        self.assertEqual(self.config.d_head, 64)
        self.assertEqual(self.config.d_conv, 4)
        self.assertEqual(self.config.vocab_size, 32000)

    def test_parameter_count(self):
        """Verifies total parameter count is within canonical ~130M budget (125M - 135M)."""
        model = StateRoute130MCausalLM(self.config)
        total_params = model.num_parameters()
        self.assertGreaterEqual(total_params, 125_000_000)
        self.assertLessEqual(total_params, 135_000_000)
        # Specifically close to 130M
        self.assertAlmostEqual(total_params / 1e6, 129.91, delta=1.5)
        print(f"\n[Test130M] Exact parameter count: {total_params:,} ({total_params/1e6:.2f}M)")

    def test_forward_pass_shapes(self):
        """Verifies forward pass output shapes and auxiliary telemetry."""
        model = StateRoute130MCausalLM(self.config)
        model.eval()

        B, L = 2, 64
        input_ids = torch.randint(0, self.config.vocab_size, (B, L))

        logits, aux_list = model(input_ids, return_aux_info=True)
        self.assertEqual(logits.shape, (B, L, self.config.vocab_size))
        self.assertEqual(len(aux_list), 12)

        for layer_idx, aux in enumerate(aux_list):
            self.assertIn("router_activation_rate", aux)
            self.assertIn("tau", aux)
            self.assertTrue(0.0 <= aux["router_activation_rate"] <= 1.0)

    def test_loss_computation_and_backward_gradients(self):
        """Verifies end-to-end backpropagation through all 12 layers and router parameters."""
        model = StateRoute130MCausalLM(self.config)
        model.train()

        B, L = 2, 32
        input_ids = torch.randint(0, self.config.vocab_size, (B, L))
        labels = torch.randint(0, self.config.vocab_size, (B, L))

        logits, loss, aux_list = model(input_ids, labels=labels, return_aux_info=True)
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

        loss.backward()

        # Check gradients in layer 0 and layer 11
        layer0 = model.layers[0]
        layer11 = model.layers[11]

        self.assertIsNotNone(layer0.ssm.b_proj.weight.grad)
        self.assertIsNotNone(layer0.ssm.c_proj.weight.grad)
        self.assertIsNotNone(layer0.tau.grad)
        self.assertIsNotNone(layer11.ssm.b_proj.weight.grad)
        self.assertIsNotNone(layer11.tau.grad)

    def test_autoregressive_generation(self):
        """Verifies causal autoregressive token generation."""
        model = StateRoute130MCausalLM(self.config)
        prompt = torch.randint(0, 1000, (1, 8))
        out = model.generate(prompt, max_new_tokens=4, temperature=0.0)
        self.assertEqual(out.shape, (1, 12))
        self.assertTrue(torch.equal(out[:, :8], prompt))

    def test_continuous_inputs_embeds_forward_and_loss(self):
        """Verifies end-to-end forward and loss on continuous embeddings (Physical AI)."""
        model = StateRoute130MCausalLM(self.config)
        model.train()

        B, L, D = 2, 32, self.config.d_model
        embeds = torch.randn(B, L, D, requires_grad=True)
        targets = torch.randn(B, L, D)

        logits, loss, aux_list = model(
            inputs_embeds=embeds,
            labels=targets,
            return_aux_info=True,
        )
        self.assertEqual(logits.shape, (B, L, D))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(aux_list), 12)

        loss.backward()
        self.assertIsNotNone(embeds.grad)
        self.assertIsNotNone(model.layers[0].ssm.b_proj.weight.grad)
        self.assertIsNotNone(model.layers[11].ssm.b_proj.weight.grad)

    def test_generate_cached_vs_non_cached_equivalence(self):
        """
        Verifies that StateRoute130MCausalLM.generate(use_cache=True) produces
        numerically identical tokens to use_cache=False under greedy decoding.
        """
        model = StateRoute130MCausalLM(self.config)
        model.eval()
        prompt = torch.randint(0, 1000, (1, 8))

        with torch.no_grad():
            out_cached = model.generate(
                prompt, max_new_tokens=6, temperature=0.0, use_cache=True
            )
            out_non_cached = model.generate(
                prompt, max_new_tokens=6, temperature=0.0, use_cache=False
            )

        self.assertEqual(out_cached.shape, (1, 14))
        self.assertEqual(out_non_cached.shape, (1, 14))
        self.assertTrue(
            torch.equal(out_cached, out_non_cached),
            f"Cached generation diverged from non-cached generation!\n"
            f"Cached:     {out_cached.tolist()}\n"
            f"Non-cached: {out_non_cached.tolist()}"
        )
        print("\n[Test130M] use_cache=True matches use_cache=False 100% bit-for-bit!")

    def test_stage2b_options_keep_cached_generation_equivalent(self):
        """Exercise RoPE, predictive EMA, LayerScale, gate and span-cache parity."""
        config = StateRoute130MConfig(
            vocab_size=32,
            d_model=8,
            num_hidden_layers=1,
            num_heads=2,
            num_kv_heads=2,
            d_head=4,
            d_state=3,
            d_conv=3,
            expand=1,
            intermediate_size=16,
            chunk_size=4,
            w_sink=0,
            w_nursery=2,
            k_max=4,
            zone3_admission_span=1,
            tie_word_embeddings=False,
        )
        model = StateRoute130MCausalLM(
            config,
            use_rope=True,
            ssm_scale_init=0.1,
            attention_gate_mode="identity_tanh",
            predictive_router_scores=True,
        ).eval()
        prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
        with torch.no_grad():
            cached = model.generate(
                prompt, max_new_tokens=4, temperature=0.0, use_cache=True
            )
            uncached = model.generate(
                prompt, max_new_tokens=4, temperature=0.0, use_cache=False
            )
        self.assertTrue(torch.equal(cached, uncached))

    def test_chunked_prefill_then_incremental_decode_matches_full_forward(self):
        """Cross cache zones in chunked prefill, then continue one token at a time."""
        config = StateRoute130MConfig(
            vocab_size=32,
            d_model=8,
            num_hidden_layers=1,
            num_heads=2,
            num_kv_heads=2,
            d_head=4,
            d_state=3,
            d_conv=3,
            expand=1,
            intermediate_size=16,
            chunk_size=4,
            w_sink=1,
            w_nursery=2,
            k_max=4,
            zone3_admission_span=1,
            tau_init=-1.0,
            tie_word_embeddings=False,
        )
        torch.manual_seed(23)
        model = StateRoute130MCausalLM(
            config,
            use_rope=True,
            ssm_scale_init=0.1,
            attention_gate_mode="identity_tanh",
            predictive_router_scores=True,
        ).eval()
        token_ids = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]]
        )

        with torch.no_grad():
            reference = model(token_ids)
            past = None
            chunks = ((0, 4), (4, 9), (9, 12), (12, 13), (13, 14))
            for start, end in chunks:
                actual, past = model(
                    token_ids[:, start:end],
                    past_key_values=past,
                    use_cache=True,
                )
                torch.testing.assert_close(
                    actual,
                    reference[:, start:end],
                    atol=2e-6,
                    rtol=2e-6,
                )

        cache = past[0][2]
        self.assertEqual(cache.total_tokens_seen, token_ids.shape[1])
        self.assertEqual(len(set(cache.zone3_anchor_indices)), 2)
        self.assertLessEqual(len(cache.zone3_indices), config.k_max)

    def test_meta_tokens_persist_through_cached_sliding_window_decode(self):
        """Meta K/V slots stay available while content K/V slides out of cache."""
        config = StateRoute130MConfig(
            vocab_size=32,
            d_model=8,
            num_hidden_layers=1,
            num_heads=2,
            num_kv_heads=2,
            d_head=4,
            d_state=3,
            d_conv=3,
            expand=1,
            intermediate_size=16,
            chunk_size=4,
            w_sink=0,
            w_nursery=2,
            k_max=0,
            zone3_admission_span=0,
            tie_word_embeddings=False,
        )
        torch.manual_seed(29)
        model = StateRoute130MCausalLM(
            config,
            use_rope=True,
            ssm_scale_init=0.1,
            attention_gate_mode="identity_tanh",
            predictive_router_scores=True,
            num_meta_tokens=2,
            use_meta_tokens=True,
        ).eval()
        token_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        with torch.no_grad():
            reference = model(token_ids)
            past = None
            for start, end in ((0, 3), (3, 6), (6, 7), (7, 8)):
                actual, past = model(
                    token_ids[:, start:end],
                    past_key_values=past,
                    use_cache=True,
                )
                torch.testing.assert_close(
                    actual,
                    reference[:, start:end],
                    atol=2e-6,
                    rtol=2e-6,
                )

        cache = past[0][2]
        self.assertEqual(cache.total_tokens_seen, token_ids.shape[1])
        self.assertEqual(int(cache.get_active_token_counts().max()), 2)
        self.assertEqual(model.layers[0].meta_key.shape[1], 2)
        self.assertLessEqual(
            int(cache.get_active_token_counts().max()),
            config.w_sink + config.w_nursery + config.k_max,
        )

    def test_three_zone_cache_memory_bound_invariant(self):
        """
        Verifies that Three-Zone KV cache memory footprint is strictly bounded
        by (w_sink + w_nursery + k_max) during autoregressive generation.
        """
        from from_scratch_130m.src.three_zone_cache import ThreeZoneMemoryHierarchy130M
        w_sink = self.config.w_sink
        w_nursery = self.config.w_nursery
        k_max = self.config.k_max
        max_bound = w_sink + w_nursery + k_max

        cache = ThreeZoneMemoryHierarchy130M(
            w_sink=w_sink,
            w_nursery=w_nursery,
            k_max=k_max,
            head_dim=self.config.d_head,
            num_heads=self.config.num_heads,
        )

        # Simulate 200 steps (exceeding w_nursery)
        for t in range(200):
            k = torch.randn(1, self.config.num_heads, 1, self.config.d_head)
            v = torch.randn(1, self.config.num_heads, 1, self.config.d_head)
            prom = torch.tensor([[0.9 if t % 10 == 0 else 0.1]])
            cache.step(k, v, prom)
            active_tokens = cache.get_active_token_count()
            self.assertLessEqual(
                active_tokens, max_bound,
                f"Active tokens {active_tokens} exceeded bound {max_bound} at step {t}"
            )

        self.assertEqual(cache.sink_indices.shape[1], w_sink)


if __name__ == "__main__":
    unittest.main()
