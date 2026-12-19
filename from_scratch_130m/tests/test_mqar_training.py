"""Unit tests for MQAR synthetic dataset generation and associative recall training."""

import sys
from pathlib import Path
import unittest
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.data.mqar_dataset import (
    MQARTaskConfig,
    generate_mqar_batch,
    MQARDataset,
)


class TestMQARTraining(unittest.TestCase):

    def test_mqar_batch_generation(self):
        """Verifies synthetic MQAR batch construction and query-target alignment."""
        cfg = MQARTaskConfig(
            vocab_size=10000,
            seq_len=256,
            num_kv_pairs=8,
            num_queries=3,
            device="cpu",
        )

        B = 2
        input_ids, labels, meta = generate_mqar_batch(cfg, batch_size=B)

        self.assertEqual(input_ids.shape, (B, 256))
        self.assertEqual(labels.shape, (B, 256))
        self.assertEqual(len(meta["batch_meta"]), B)

        # Check that labels contain targets only at query positions
        for b in range(B):
            queries = meta["batch_meta"][b]["queries"]
            self.assertEqual(len(queries), 3)
            for k, v, query_key_pos in queries:
                # With next-token prediction, label for query_key is at query_key_pos + 1
                self.assertEqual(labels[b, query_key_pos + 1].item(), v)
                self.assertEqual(input_ids[b, query_key_pos - 1].item(), 1) # QUERY_TRIGGER
                self.assertEqual(input_ids[b, query_key_pos].item(), k)     # Query Key
                self.assertEqual(input_ids[b, query_key_pos + 1].item(), v) # Target Value

    def test_mqar_associative_recall_learning(self):
        """Verifies that model learns associative recall on distinct (key -> val) pairs."""
        config = StateRoute130MConfig(
            vocab_size=100,
            num_hidden_layers=2,
            d_model=64,
            num_heads=2,
            d_head=32,
            d_state=16,
            intermediate_size=64,
        )
        model = StateRoute130MCausalLM(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        # Two distinct KV associations: 10->20, 11->21
        # pos 0,1: (10, 20); pos 2,3: (11, 21)
        # pos 4,5,6: QUERY_TRIGGER=1, key=10, val=20
        # pos 7,8,9: QUERY_TRIGGER=1, key=11, val=21
        input_ids = torch.tensor([[10, 20, 11, 21, 1, 10, 20, 1, 11, 21]], dtype=torch.long)
        labels = torch.full((1, 10), -100, dtype=torch.long)
        labels[0, 6] = 20 # target value for key 10
        labels[0, 9] = 21 # target value for key 11

        for _ in range(40):
            logits, loss = model(input_ids, labels=labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        pred_q1 = torch.argmax(logits[0, 5]).item() # output emitted at key 10
        pred_q2 = torch.argmax(logits[0, 8]).item() # output emitted at key 11
        self.assertEqual(pred_q1, 20)
        self.assertEqual(pred_q2, 21)

    def test_mqar_training_step(self):
        """Verifies loss computation and optimization step on MQAR tokens."""
        config = StateRoute130MConfig(
            vocab_size=2000,
            num_hidden_layers=2, # lightweight for fast test
            d_model=256,
            num_heads=4,
            d_head=64,
            d_state=32,
            intermediate_size=256,
        )
        model = StateRoute130MCausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        cfg = MQARTaskConfig(
            vocab_size=2000,
            seq_len=128,
            num_kv_pairs=4,
            num_queries=2,
            device="cpu",
        )

        input_ids, labels, _ = generate_mqar_batch(cfg, batch_size=2)

        # Step 1
        logits, loss1 = model(input_ids, labels=labels)
        loss1.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Step 2
        logits, loss2 = model(input_ids, labels=labels)
        loss2.backward()
        optimizer.step()

        self.assertTrue(torch.isfinite(loss1))
        self.assertTrue(torch.isfinite(loss2))
        print(f"\n[TestMQAR] Optimization Loss Step 1: {loss1.item():.4f} -> Step 2: {loss2.item():.4f}")


if __name__ == "__main__":
    unittest.main()
