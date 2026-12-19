"""Generate synthetic Multi-Query Associative Recall (MQAR) examples.

The generator creates key/value associations, filler tokens, and query targets
for controlled retrieval experiments. It is a task fixture; benchmark outcomes
must be measured empirically and are not implied by the task definition.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import IterableDataset


@dataclass
class MQARTaskConfig:
    vocab_size: int = 32000
    num_kv_pairs: int = 32        # Number of unique Key-Value associations in the sequence
    num_queries: int = 4          # Number of associative recall queries at the end of context
    seq_len: int = 1024           # Total sequence length L
    key_len: int = 1              # Number of tokens per key
    val_len: int = 1              # Number of tokens per value
    device: str = "cpu"


def generate_mqar_batch(
    config: MQARTaskConfig,
    batch_size: int = 4,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Generates a batch of synthetic MQAR sequences.

    Structure:
      [Filler / Valleys] [Key_1, Val_1] [Filler] ... [Key_K, Val_K] [Filler]
      [Query_Token, Key_q1] -> target [Val_q1]
      [Query_Token, Key_q2] -> target [Val_q2]
      ...

    Args:
        config: task hyperparameter configuration
        batch_size: number of sequences in the batch
        device: target PyTorch device
    Returns:
        input_ids: [B, L] token tensor
        labels: [B, L] target next-token labels (-100 for non-target tokens)
        metadata: dictionary with key positions, query indices, targets
    """
    target_device = torch.device(device or config.device)
    L = config.seq_len
    V = config.vocab_size
    num_pairs = config.num_kv_pairs
    num_queries = min(config.num_queries, num_pairs)

    # Disjoint token namespaces within vocab_size:
    # 0..9: special tokens (0=PAD, 1=QUERY_TRIGGER, 2=ASSIGN_TRIGGER)
    # 10..2009: key tokens
    # 2010..4009: value tokens
    # 4010..V-1: filler/noise tokens
    PAD_ID = 0
    QUERY_TRIGGER = 1
    ASSIGN_TRIGGER = 2
    KEY_START = 10
    KEY_END = min(2000, V // 4)
    VAL_START = KEY_END + 10
    VAL_END = min(4000, V // 2)
    FILLER_START = VAL_END + 10
    FILLER_END = V - 1

    input_ids = torch.randint(FILLER_START, FILLER_END, (batch_size, L), dtype=torch.long)
    labels = torch.full((batch_size, L), -100, dtype=torch.long)

    metadata_list = []

    for b in range(batch_size):
        # Sample distinct keys and values
        key_pool = np.random.choice(np.arange(KEY_START, KEY_END), size=num_pairs, replace=False)
        val_pool = np.random.choice(np.arange(VAL_START, VAL_END), size=num_pairs, replace=False)

        # Distribute pairs in the context window (leave room for queries at the end)
        query_section_len = num_queries * 3 + 2
        context_len = L - query_section_len - 16
        spacing = max(4, context_len // (num_pairs + 1))

        pair_positions = []
        for i in range(num_pairs):
            pos = 16 + i * spacing
            if pos + 2 >= context_len:
                break
            input_ids[b, pos] = int(key_pool[i])
            input_ids[b, pos + 1] = int(val_pool[i])
            pair_positions.append(pos)

        actual_pairs = len(pair_positions)
        actual_queries = min(num_queries, actual_pairs)

        # Select queries from inserted pairs
        query_indices = np.random.choice(np.arange(actual_pairs), size=actual_queries, replace=False)
        q_start = L - query_section_len

        query_key_targets = []
        for q_idx, p_idx in enumerate(query_indices):
            pos = q_start + q_idx * 3
            k = int(key_pool[p_idx])
            v = int(val_pool[p_idx])

            input_ids[b, pos] = QUERY_TRIGGER
            input_ids[b, pos + 1] = k
            input_ids[b, pos + 2] = v

            # In causal LM with next-token label shift (shift_labels = labels[:, 1:]),
            # the logits produced from input token at pos+1 (the key k) predict the token at pos+2.
            # Therefore, the target value v must be placed at index pos+2 in labels.
            labels[b, pos + 2] = v
            query_key_targets.append((k, v, pos + 1))

        metadata_list.append({
            "pair_positions": pair_positions,
            "queries": query_key_targets,
        })

    return (
        input_ids.to(target_device),
        labels.to(target_device),
        {"batch_meta": metadata_list},
    )


class MQARDataset(IterableDataset):
    """Infinite streaming iterable dataset for MQAR pre-training and evaluation."""

    def __init__(
        self,
        config: MQARTaskConfig,
        batch_size: int = 4,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.config = config
        self.batch_size = batch_size
        self.max_samples = max_samples

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        count = 0
        while self.max_samples is None or count < self.max_samples:
            inputs, targets, _ = generate_mqar_batch(
                self.config, batch_size=self.batch_size, device="cpu"
            )
            yield inputs, targets
            count += self.batch_size
