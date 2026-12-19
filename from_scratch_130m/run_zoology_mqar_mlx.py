"""Run a Zoology-compatible MQAR positive control in MLX.

The data adapter follows HazyResearch/zoology's ``multiquery_ar`` generator
(vocabulary split, interleaved key/value context, power-law query gaps,
next-token-aligned labels, and optional random non-query tokens). The default
protocol is the upstream basic example: vocab=256, length=64, four pairs,
power_a=0.01, and random non-query tokens. Training draws a fresh batch each
step; evaluation uses a fixed independent set of 1,000 examples.

This intentionally uses the repository's MLX model blocks, not Zoology's
PyTorch training stack. Zoology's labels are already shifted to align with the
logit at the query-key position, so the loss below compares logits and labels
at the same position (it does not shift them a second time).
"""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from from_scratch_130m.run_mqar_rope_controls_mlx import (
    PlainRoPEBlock,
    _linear_init,
    _rms_norm,
    _learning_rate,
)
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX


ZOOLOGY_GENERATOR_URL = "https://github.com/HazyResearch/zoology/blob/main/zoology/data/multiquery_ar.py"
ZOOLOGY_BASIC_CONFIG_URL = "https://github.com/HazyResearch/zoology/blob/main/zoology/experiments/basic_examples/basic.py"
_DATA_SEED_MODULUS = 2**31 - 1
_DATA_SEED_STRIDE = 1_000_003
_VALIDATION_SEED_OFFSET = 900_001


def _derive_data_seed(data_seed, index, *, validation=False):
    """Map a run seed and step to separated deterministic NumPy RNG seeds.

    The old ``data_seed + step`` scheme made adjacent run seeds share all but
    one minibatch over a long run. The stride leaves ample room between streams
    for the training horizons used here, while a separate offset keeps the
    fixed validation batch out of each run's training-seed interval.
    """
    offset = _VALIDATION_SEED_OFFSET if validation else 0
    return int((int(data_seed) * _DATA_SEED_STRIDE + int(index) + offset) % _DATA_SEED_MODULUS)


def _scheduled_learning_rate(step, total_steps, warmup_steps, peak_lr, schedule):
    """Linear warmup followed by cosine decay or WSD (75% hold, 25% decay)."""
    if schedule == "cosine":
        return _learning_rate(step, total_steps, warmup_steps, peak_lr)
    if schedule != "wsd":
        raise ValueError(f"unsupported learning-rate schedule: {schedule}")
    if step <= warmup_steps:
        return peak_lr * step / warmup_steps
    decay_start = max(warmup_steps + 1, int(total_steps * 0.75))
    if step < decay_start:
        return peak_lr
    decay_steps = max(1, total_steps - decay_start)
    progress = min(1.0, (step - decay_start) / decay_steps)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def generate_zoology_batch(
    *,
    vocab_size=256,
    task_vocab_size=None,
    filler_vocab_size=None,
    input_seq_len=64,
    num_kv_pairs=4,
    batch_size=64,
    seed=0,
    power_a=0.01,
    random_non_queries=True,
    placement_mode="prefix",
    kv_position_span=None,
):
    """Generate MQAR data in upstream prefix or randomized-placement layout.

    ``prefix`` is the faithful Zoology ``multiquery_ar`` layout. ``variable``
    is a controlled online-recall extension: query positions are sampled first,
    then each pair is placed before its own query. Other pairs may not yet be
    present at an earlier query. ``prequery_randomized`` uses the same query
    positions as ``variable`` but places every pair at a random adjacent slot
    before the first query. ``fixed_kv_late_queries`` uses the same query
    positions with KV pairs in fixed leading slots. These are controlled
    extensions, not upstream MQAR.
    """
    if not math.isfinite(power_a) or power_a <= 0.0:
        raise ValueError("power_a must be finite and positive")
    if placement_mode not in {
        "prefix", "variable", "prequery_randomized", "fixed_kv_late_queries"
    }:
        raise ValueError(
            "placement_mode must be 'prefix', 'variable', 'prequery_randomized', "
            "or 'fixed_kv_late_queries'"
        )
    if kv_position_span is not None:
        kv_position_span = int(kv_position_span)
        if placement_mode != "prequery_randomized":
            raise ValueError("kv_position_span is only valid for prequery_randomized")
        if kv_position_span < 2 * num_kv_pairs:
            raise ValueError("kv_position_span must fit every key/value pair")
        if kv_position_span > input_seq_len:
            raise ValueError("kv_position_span must not exceed input_seq_len")
    if input_seq_len % 2:
        raise ValueError("input_seq_len must be even")
    task_vocab_size = vocab_size if task_vocab_size is None else int(task_vocab_size)
    filler_vocab_size = vocab_size if filler_vocab_size is None else int(filler_vocab_size)
    if task_vocab_size > vocab_size:
        raise ValueError("task_vocab_size must not exceed model vocab_size")
    if not 0 < filler_vocab_size <= vocab_size:
        raise ValueError("filler_vocab_size must be in [1, vocab_size]")
    if task_vocab_size <= input_seq_len:
        raise ValueError("vocab_size must be greater than input_seq_len")
    context_size = num_kv_pairs * 2
    if context_size + num_kv_pairs * 2 > input_seq_len:
        raise ValueError("key/value context and queries do not fit in input_seq_len")
    space = (input_seq_len - context_size) // 2
    if placement_mode == "prefix" and num_kv_pairs > space:
        raise ValueError("not enough distinct query gaps for all key/value pairs")

    rng = np.random.RandomState(seed)
    key_vocab_size = task_vocab_size // 2
    if task_vocab_size % 2:
        raise ValueError("task_vocab_size must be even")
    key_choices = np.arange(1, key_vocab_size)
    value_choices = np.arange(key_vocab_size, task_vocab_size)
    if placement_mode == "prefix":
        gap_weights = power_a * np.arange(1, space + 1, dtype=np.float64) ** (power_a - 1)
        gap_weights /= gap_weights.sum()

    examples = np.zeros((batch_size, input_seq_len + 1), dtype=np.int64)
    raw_labels = np.full((batch_size, input_seq_len + 1), -100, dtype=np.int64)
    metadata = []
    for row in range(batch_size):
        keys = rng.choice(key_choices, size=num_kv_pairs, replace=False)
        values = rng.choice(value_choices, size=num_kv_pairs, replace=False)
        if placement_mode == "prefix":
            gaps = rng.choice(
                np.arange(space), size=num_kv_pairs, replace=False, p=gap_weights
            )
            kvs = np.empty((context_size,), dtype=np.int64)
            kvs[0::2] = keys
            kvs[1::2] = values
            query_tokens = np.zeros((input_seq_len - context_size + 1,), dtype=np.int64)
            query_tokens[2 * gaps] = keys
            examples[row] = np.concatenate((kvs, query_tokens))
            raw_labels[row, 2 * gaps + context_size + 1] = values
            query_records = [
                (
                    int(context_size + 2 * gap), int(key), int(value),
                    2 * pair_index, 2 * pair_index + 1,
                )
                for pair_index, (gap, key, value) in enumerate(zip(gaps, keys, values))
            ]
        else:
            # Query locations are randomized independently of the KV writes.
            # Keeping them in the final half of the sequence guarantees enough
            # causal context and makes >90% of KV values fall outside a
            # 64-token nursery at the canonical L=1024 setting.
            min_query = max(4 * num_kv_pairs, input_seq_len // 2)
            query_candidates = np.arange(min_query, input_seq_len - 1, dtype=np.int64)
            if len(query_candidates) < num_kv_pairs:
                raise ValueError("sequence is too short for variable-placement queries")
            query_positions = np.sort(
                rng.choice(query_candidates, size=num_kv_pairs, replace=False)
            )
            used = np.zeros(input_seq_len, dtype=np.bool_)
            used[query_positions] = True
            context_positions = []
            if placement_mode == "variable":
                for query_pos in query_positions:
                    starts = np.arange(0, int(query_pos) - 1, dtype=np.int64)
                    valid_starts = starts[
                        (~used[starts]) & (~used[starts + 1])
                    ]
                    if not len(valid_starts):
                        raise RuntimeError("could not place a KV pair before its query")
                    start = int(rng.choice(valid_starts))
                    context_positions.append((start, start + 1))
                    used[start : start + 2] = True
            elif placement_mode == "prequery_randomized":
                # Matched control: all key/value pairs are visible to every
                # query, but their locations are randomized within the prefix
                # ending before the first query. Consume the legacy staggered
                # placement draws on the main RNG (without using those slots),
                # so later examples retain identical keys, values, and query
                # positions to ``variable`` for a given seed. The actual
                # prefix slots use a separate deterministic RNG stream.
                staggered_used = used.copy()
                for query_pos in query_positions:
                    starts = np.arange(0, int(query_pos) - 1, dtype=np.int64)
                    valid_starts = starts[
                        (~staggered_used[starts]) & (~staggered_used[starts + 1])
                    ]
                    if not len(valid_starts):
                        raise RuntimeError("could not place a KV pair before its query")
                    discarded_start = int(rng.choice(valid_starts))
                    staggered_used[discarded_start : discarded_start + 2] = True
                first_query = int(query_positions[0])
                placement_seed = (
                    int(seed) * _DATA_SEED_STRIDE + row + 17_123_457
                ) % _DATA_SEED_MODULUS
                placement_rng = np.random.RandomState(placement_seed)
                prefix_occupied = np.zeros(first_query, dtype=np.bool_)
                prefix_limit = min(first_query, kv_position_span or first_query)
                starts = np.arange(0, prefix_limit - 1, dtype=np.int64)
                # Restart a randomized greedy packing if an unlucky early
                # choice leaves no room for the remaining adjacent pairs.
                for attempt in range(100):
                    prefix_occupied[:] = False
                    context_positions = []
                    for _ in range(num_kv_pairs):
                        valid_starts = starts[
                            (~prefix_occupied[starts])
                            & (~prefix_occupied[starts + 1])
                        ]
                        if not len(valid_starts):
                            break
                        start = int(placement_rng.choice(valid_starts))
                        context_positions.append((start, start + 1))
                        prefix_occupied[start : start + 2] = True
                    if len(context_positions) == num_kv_pairs:
                        break
                else:
                    raise RuntimeError(
                        "could not place every KV pair before the first query"
                    )
            else:
                # Isolate the query-position effect: restore a fixed KV prefix
                # but keep mappings and late query positions identical to the
                # variable-layout draw. Consume the discarded legacy placement
                # choices so the next sequence's data remains aligned too.
                staggered_used = used.copy()
                for query_pos in query_positions:
                    starts = np.arange(0, int(query_pos) - 1, dtype=np.int64)
                    valid_starts = starts[
                        (~staggered_used[starts]) & (~staggered_used[starts + 1])
                    ]
                    if not len(valid_starts):
                        raise RuntimeError("could not place a KV pair before its query")
                    discarded_start = int(rng.choice(valid_starts))
                    staggered_used[discarded_start : discarded_start + 2] = True
                context_positions = [
                    (2 * pair_index, 2 * pair_index + 1)
                    for pair_index in range(num_kv_pairs)
                ]
            query_records = []
            for pair_index, (query_pos, (key_pos, value_pos)) in enumerate(
                zip(query_positions, context_positions)
            ):
                key = int(keys[pair_index])
                value = int(values[pair_index])
                examples[row, key_pos] = key
                examples[row, value_pos] = value
                examples[row, query_pos] = key
                raw_labels[row, int(query_pos) + 1] = value
                query_records.append(
                    (int(query_pos), key, value, int(key_pos), int(value_pos))
                )
        query_records.sort(key=lambda record: record[0])
        queries = [(pos, key, value) for pos, key, value, _, _ in query_records]
        metadata.append(
            {
                "candidate_values": [int(value) for value in values],
                "queries": queries,
                "query_context_positions": [
                    (key_pos, value_pos)
                    for _, _, _, key_pos, value_pos in query_records
                ],
            }
        )

    inputs = examples[:, :-1]
    # This is the upstream generator's labels[1:] next-token alignment.
    labels = raw_labels[:, 1:]
    if random_non_queries:
        zero_positions = inputs == 0
        random_tokens = rng.randint(0, filler_vocab_size, size=inputs.shape)
        inputs[zero_positions] = random_tokens[zero_positions]

    # Invariants guard against accidentally shifting Zoology labels a second time.
    for row, item in enumerate(metadata):
        query_positions = np.flatnonzero(labels[row] != -100)
        expected_positions = [query[0] for query in item["queries"]]
        if query_positions.tolist() != expected_positions:
            raise AssertionError("Zoology query labels are not aligned with query positions")
        for query_idx, (pos, key, value) in enumerate(item["queries"]):
            if inputs[row, pos] != key or labels[row, pos] != value:
                raise AssertionError("generated MQAR query/target mapping is inconsistent")
            key_pos, value_pos = item["query_context_positions"][query_idx]
            if inputs[row, key_pos] != key or inputs[row, value_pos] != value:
                raise AssertionError("query metadata no longer matches its KV write")
            if placement_mode in {
                "variable", "prequery_randomized", "fixed_kv_late_queries"
            } and not value_pos < pos:
                raise AssertionError("randomized-placement query must follow its value")
            if placement_mode in {"prequery_randomized", "fixed_kv_late_queries"}:
                first_query = min(query[0] for query in item["queries"])
                if not (key_pos < first_query and value_pos < first_query):
                    raise AssertionError("all KV pairs must precede every query")

    return mx.array(inputs.astype(np.int32)), mx.array(labels.astype(np.int32)), metadata


def _masked_loss(logits, labels):
    valid = labels != -100
    safe_labels = mx.maximum(labels, 0)
    target_logits = mx.take_along_axis(logits, safe_labels[..., None], axis=-1).squeeze(-1)
    token_loss = mx.logsumexp(logits, axis=-1) - target_logits
    return mx.sum(mx.where(valid, token_loss, 0.0)) / mx.maximum(
        mx.sum(valid.astype(mx.float32)), 1.0
    )


def _query_positions_and_targets(metadata):
    """Return the supervised query rows and values in each generated example."""
    rows = [item["queries"] for item in metadata]
    if not rows or not rows[0]:
        raise ValueError("MQAR batches must contain at least one supervised query")
    query_count = len(rows[0])
    if any(len(row) != query_count for row in rows):
        raise ValueError("all examples in a batch must have the same query count")
    positions = mx.array(
        [[int(query[0]) for query in row] for row in rows], dtype=mx.int32
    )
    targets = mx.array(
        [[int(query[2]) for query in row] for row in rows], dtype=mx.int32
    )
    return positions, targets


def _metrics_from_query_logits(
    query_logits,
    metadata,
    *,
    graduated_w_sink=0,
    graduated_w_nursery=16,
):
    """Compute MQAR metrics from logits projected only at query-key positions."""
    logits_np = np.asarray(query_logits)
    if logits_np.ndim != 3 or logits_np.shape[0] != len(metadata):
        raise ValueError("query_logits must have shape [batch, queries, vocab]")
    if any(logits_np.shape[1] != len(item["queries"]) for item in metadata):
        raise ValueError("query_logits rows must align with metadata queries")

    full_nll = []
    candidate_nll = []
    candidate_correct = []
    query0_nll = []
    query0_correct = []
    position0_pair_nll = []
    position0_pair_correct = []
    graduated_nll = []
    graduated_correct = []
    graduated_hits_by_row = []
    sequence_exact = []
    sequence_candidate_correct_counts = []
    graduated_sequence_exact = []

    for row, item in enumerate(metadata):
        candidates = np.asarray(item["candidate_values"], dtype=np.int64)
        row_hits = []
        row_graduated_hits = []
        row_query_nll = []
        for query_index, (pos, _key, target) in enumerate(item["queries"]):
            scores = logits_np[row, query_index]
            target_nll = float(np.logaddexp.reduce(scores) - scores[int(target)])
            full_nll.append(target_nll)
            candidate_scores = scores[candidates]
            target_slot = int(np.flatnonzero(candidates == target)[0])
            candidate_nll.append(
                float(np.logaddexp.reduce(candidate_scores) - candidate_scores[target_slot])
            )
            hit = int(candidates[int(candidate_scores.argmax())] == target)
            candidate_correct.append(hit)
            row_query_nll.append((int(pos), candidate_nll[-1], hit))
            row_hits.append(hit)

            key_pos, value_pos = item["query_context_positions"][query_index]
            if int(key_pos) == 0:
                position0_pair_nll.append(candidate_nll[-1])
                position0_pair_correct.append(hit)
            nursery_start = int(pos) - graduated_w_nursery + 1
            is_graduated = (
                int(value_pos) >= graduated_w_sink
                and int(value_pos) < nursery_start
            )
            if is_graduated:
                graduated_nll.append(candidate_nll[-1])
                graduated_correct.append(hit)
                row_graduated_hits.append(hit)

        if not row_query_nll:
            raise ValueError("each MQAR example must contain at least one query")
        first = min(row_query_nll, key=lambda entry: entry[0])
        query0_nll.append(first[1])
        query0_correct.append(first[2])
        sequence_exact.append(bool(row_hits) and all(row_hits))
        sequence_candidate_correct_counts.append(int(sum(row_hits)))
        if row_graduated_hits:
            graduated_sequence_exact.append(all(row_graduated_hits))
        graduated_hits_by_row.append(row_graduated_hits)

    target_count = len(candidate_correct)
    graduated_sequence_count = sum(bool(row_hits) for row_hits in graduated_hits_by_row)
    return {
        "full_vocab_ce": float(np.mean(full_nll)),
        "candidate_ce": float(np.mean(candidate_nll)),
        "candidate_accuracy_pct": 100.0 * float(np.mean(candidate_correct)),
        "candidate_correct_count": int(np.sum(candidate_correct)),
        "query0_candidate_ce": float(np.mean(query0_nll)),
        "query0_candidate_accuracy_pct": 100.0 * float(np.mean(query0_correct)),
        "query0_correct_count": int(np.sum(query0_correct)),
        "sequence_candidate_correct_counts": sequence_candidate_correct_counts,
        "sequence_exact_flags": [bool(value) for value in sequence_exact],
        "position0_pair_query_count": len(position0_pair_correct),
        "position0_pair_candidate_ce": (
            float(np.mean(position0_pair_nll)) if position0_pair_nll else None
        ),
        "position0_pair_candidate_accuracy_pct": (
            100.0 * float(np.mean(position0_pair_correct))
            if position0_pair_correct else None
        ),
        "position0_pair_correct_count": int(np.sum(position0_pair_correct)),
        "sequence_exact_match_pct": 100.0 * float(np.mean(sequence_exact)),
        "sequence_exact_count": int(np.sum(sequence_exact)),
        "graduated_query_count": len(graduated_correct),
        "graduated_correct_count": int(np.sum(graduated_correct)),
        "graduated_sequence_exact_match_pct": (
            100.0 * float(np.mean(graduated_sequence_exact))
            if graduated_sequence_exact else None
        ),
        "graduated_sequence_exact_count": int(np.sum(graduated_sequence_exact)),
        "graduated_sequence_count": int(graduated_sequence_count),
        "graduated_candidate_ce": (
            float(np.mean(graduated_nll)) if graduated_nll else None
        ),
        "graduated_candidate_accuracy_pct": (
            100.0 * float(np.mean(graduated_correct)) if graduated_correct else None
        ),
        "candidate_chance_pct": 100.0 / len(metadata[0]["candidate_values"]),
        "target_count": target_count,
    }


def _metrics(
    logits,
    labels,
    metadata,
    *,
    graduated_w_sink=0,
    graduated_w_nursery=16,
):
    logits_np = np.asarray(logits)
    labels_np = np.asarray(labels)
    nll_full = np.logaddexp.reduce(logits_np, axis=-1) - np.take_along_axis(
        logits_np, np.maximum(labels_np, 0)[..., None], axis=-1
    ).squeeze(-1)
    candidates_nll = []
    candidates_correct = []
    query0_nll = []
    query0_correct = []
    position0_pair_nll = []
    position0_pair_correct = []
    sequence_exact = []
    graduated_nll = []
    graduated_correct = []
    graduated_hits_by_row = [[] for _ in metadata]
    for row, item in enumerate(metadata):
        candidates = np.asarray(item["candidate_values"], dtype=np.int64)
        row_hits = []
        row_query_nll = []
        for query_index, (pos, _key, target) in enumerate(item["queries"]):
            scores = logits_np[row, pos, candidates]
            target_slot = int(np.flatnonzero(candidates == target)[0])
            nll = float(np.logaddexp.reduce(scores) - scores[target_slot])
            hit = int(candidates[int(scores.argmax())] == target)
            candidates_nll.append(nll)
            candidates_correct.append(hit)
            row_query_nll.append((pos, nll, hit))
            row_hits.append(hit)
            key_pos, value_pos = item["query_context_positions"][query_index]
            if key_pos == 0:
                position0_pair_nll.append(nll)
                position0_pair_correct.append(hit)
            nursery_start = pos - graduated_w_nursery + 1
            if value_pos >= graduated_w_sink and value_pos < nursery_start:
                graduated_nll.append(nll)
                graduated_correct.append(hit)
                graduated_hits_by_row[row].append(hit)
        first = min(row_query_nll, key=lambda item: item[0])
        query0_nll.append(first[1])
        query0_correct.append(first[2])
        sequence_exact.append(bool(row_hits) and all(row_hits))
    valid = labels_np != -100
    return {
        "full_vocab_ce": float(nll_full[valid].mean()),
        "candidate_ce": float(np.mean(candidates_nll)),
        "candidate_accuracy_pct": 100.0 * float(np.mean(candidates_correct)),
        "candidate_correct_count": int(np.sum(candidates_correct)),
        "query0_candidate_ce": float(np.mean(query0_nll)),
        "query0_candidate_accuracy_pct": 100.0 * float(np.mean(query0_correct)),
        "query0_correct_count": int(np.sum(query0_correct)),
        "position0_pair_query_count": len(position0_pair_correct),
        "position0_pair_candidate_ce": (
            float(np.mean(position0_pair_nll)) if position0_pair_nll else None
        ),
        "position0_pair_candidate_accuracy_pct": (
            100.0 * float(np.mean(position0_pair_correct))
            if position0_pair_correct
            else None
        ),
        "position0_pair_correct_count": int(np.sum(position0_pair_correct)),
        "sequence_exact_match_pct": 100.0 * float(np.mean(sequence_exact)),
        "sequence_exact_count": int(np.sum(sequence_exact)),
        "graduated_query_count": len(graduated_correct),
        "graduated_correct_count": int(np.sum(graduated_correct)),
        "graduated_sequence_exact_match_pct": (
            100.0
            * float(
                np.mean(
                    [all(row_hits) for row_hits in graduated_hits_by_row if row_hits]
                )
            )
            if any(graduated_hits_by_row)
            else None
        ),
        "graduated_sequence_exact_count": int(
            sum(bool(row_hits) and all(row_hits) for row_hits in graduated_hits_by_row)
        ),
        "graduated_sequence_count": int(sum(bool(row_hits) for row_hits in graduated_hits_by_row)),
        "graduated_candidate_ce": (
            float(np.mean(graduated_nll)) if graduated_nll else None
        ),
        "graduated_candidate_accuracy_pct": (
            100.0 * float(np.mean(graduated_correct)) if graduated_correct else None
        ),
        "candidate_chance_pct": 100.0 / len(metadata[0]["candidate_values"]),
        "target_count": int(valid.sum()),
    }


class ZoologyPlainRoPEMQARLM(nn.Module):
    """Conventional two-layer RoPE Transformer with optional embedding tying."""

    def __init__(self, config, tie_embeddings=True):
        super().__init__()
        self.config = config
        self.tie_embeddings = tie_embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_tokens.weight = mx.random.normal(self.embed_tokens.weight.shape) * 0.02
        self.layers = [PlainRoPEBlock(config) for _ in range(config.num_hidden_layers)]
        self.norm_weight = mx.ones((config.d_model,), dtype=mx.float32)
        self.lm_head = None
        if not tie_embeddings:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
            _linear_init(self.lm_head)

    def num_parameters(self):
        from mlx.utils import tree_flatten

        return sum(int(value.size) for _, value in tree_flatten(self.trainable_parameters()))

    def __call__(self, input_ids, logits_positions=None, *, return_attentions=False):
        hidden = self.embed_tokens(input_ids)
        attentions = []
        for layer in self.layers:
            if return_attentions:
                hidden, attention = layer(hidden, return_attention=True)
                attentions.append(attention)
            else:
                hidden = layer(hidden)
        hidden = _rms_norm(hidden, self.norm_weight, self.config.rms_norm_eps)
        if logits_positions is not None:
            positions = mx.array(logits_positions, dtype=mx.int32)
            if len(positions.shape) != 2 or positions.shape[0] != hidden.shape[0]:
                raise ValueError("logits_positions must have shape [batch, selected_rows]")
            if positions.shape[1] < 1:
                raise ValueError("logits_positions must select at least one row")
            gather_indices = mx.broadcast_to(
                positions[:, :, None],
                (hidden.shape[0], positions.shape[1], hidden.shape[2]),
            )
            hidden = mx.take_along_axis(hidden, gather_indices, axis=1)
        if self.tie_embeddings:
            logits = mx.matmul(hidden, self.embed_tokens.weight.T)
        else:
            logits = self.lm_head(hidden)
        return (logits, attentions) if return_attentions else logits


def _make_model(
    architecture,
    config,
    tie_embeddings=True,
    ssm_output_scale=1.0,
    ssm_scale_init=None,
    attention_gate_mode="learned_sigmoid",
    attention_gate_constant=1.0,
    capture_branch_stats=False,
    capture_dt_stats=False,
    post_scan_rmsnorm=False,
    qk_rms_norm=False,
):
    if post_scan_rmsnorm and architecture != "stateroute_dense_rope":
        raise ValueError("post_scan_rmsnorm is only defined for stateroute_dense_rope")
    if architecture == "plain_rope":
        return ZoologyPlainRoPEMQARLM(config, tie_embeddings=tie_embeddings)
    if architecture == "stateroute_dense_rope":
        return StateRoute130MCausalLMMLX(
            config,
            query_chunk_size=32,
            use_rope=True,
            qk_rms_norm=qk_rms_norm,
            ssm_output_scale=ssm_output_scale,
            ssm_scale_init=ssm_scale_init,
            attention_gate_mode=attention_gate_mode,
            attention_gate_constant=attention_gate_constant,
            capture_branch_stats=capture_branch_stats,
            capture_dt_stats=capture_dt_stats,
            post_scan_rmsnorm=post_scan_rmsnorm,
        )
    raise ValueError(f"unsupported architecture {architecture!r}")


def _copy_plain_rope_weights(plain, stateroute):
    """Copy the common Transformer weights for a matched-init control."""
    def copied(value):
        return mx.array(np.asarray(value).copy())

    stateroute.embed_tokens.weight = copied(plain.embed_tokens.weight)
    stateroute.norm.weight = copied(plain.norm_weight)
    if plain.lm_head is not None:
        stateroute.lm_head.weight = copied(plain.lm_head.weight)
    for plain_layer, topo_layer in zip(plain.layers, stateroute.layers):
        topo_layer.norm.weight = copied(plain_layer.norm1_weight)
        topo_layer.q_proj.weight = copied(plain_layer.q_proj.weight)
        topo_layer.k_proj.weight = copied(plain_layer.k_proj.weight)
        topo_layer.v_proj.weight = copied(plain_layer.v_proj.weight)
        topo_layer.out_proj.weight = copied(plain_layer.out_proj.weight)
        topo_layer.ffn_norm.weight = copied(plain_layer.norm2_weight)
        topo_layer.ffn_up.weight = copied(plain_layer.ffn_up.weight)
        topo_layer.ffn_down.weight = copied(plain_layer.ffn_down.weight)


def _shared_transformer_weights(model):
    """Return canonical names and values for the shared Transformer path."""
    tensors = [("embed_tokens.weight", model.embed_tokens.weight)]
    if hasattr(model, "norm_weight"):
        tensors.append(("final_norm.weight", model.norm_weight))
    else:
        tensors.append(("final_norm.weight", model.norm.weight))
    if getattr(model, "lm_head", None) is not None:
        tensors.append(("lm_head.weight", model.lm_head.weight))

    for index, layer in enumerate(model.layers):
        prefix = f"layers.{index}"
        if hasattr(layer, "norm1_weight"):
            tensors.extend(
                (
                    (f"{prefix}.norm.weight", layer.norm1_weight),
                    (f"{prefix}.q_proj.weight", layer.q_proj.weight),
                    (f"{prefix}.k_proj.weight", layer.k_proj.weight),
                    (f"{prefix}.v_proj.weight", layer.v_proj.weight),
                    (f"{prefix}.out_proj.weight", layer.out_proj.weight),
                    (f"{prefix}.ffn_norm.weight", layer.norm2_weight),
                    (f"{prefix}.ffn_up.weight", layer.ffn_up.weight),
                    (f"{prefix}.ffn_down.weight", layer.ffn_down.weight),
                )
            )
        else:
            tensors.extend(
                (
                    (f"{prefix}.norm.weight", layer.norm.weight),
                    (f"{prefix}.q_proj.weight", layer.q_proj.weight),
                    (f"{prefix}.k_proj.weight", layer.k_proj.weight),
                    (f"{prefix}.v_proj.weight", layer.v_proj.weight),
                    (f"{prefix}.out_proj.weight", layer.out_proj.weight),
                    (f"{prefix}.ffn_norm.weight", layer.ffn_norm.weight),
                    (f"{prefix}.ffn_up.weight", layer.ffn_up.weight),
                    (f"{prefix}.ffn_down.weight", layer.ffn_down.weight),
                )
            )
    return tensors


def _shared_initialization_fingerprint(model):
    """Hash common weights in a stable, named float32 representation."""
    tensors = _shared_transformer_weights(model)
    mx.eval(*(value for _, value in tensors))
    combined = hashlib.sha256()
    per_tensor = {}
    for name, value in tensors:
        array = np.ascontiguousarray(np.asarray(value, dtype="<f4"))
        header = json.dumps(
            {"name": name, "shape": list(array.shape), "dtype": "<f4"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        tensor_digest = hashlib.sha256(header + array.tobytes(order="C")).hexdigest()
        per_tensor[name] = tensor_digest
        combined.update(len(header).to_bytes(8, "little"))
        combined.update(header)
        combined.update(array.tobytes(order="C"))
    return {
        "sha256": combined.hexdigest(),
        "tensor_sha256": per_tensor,
        "tensor_count": len(tensors),
    }


def evaluate_checkpoint(
    *,
    checkpoint,
    architecture="plain_rope",
    examples=10_000,
    batch_size=250,
    seed=200_042,
    vocab_size=256,
    task_vocab_size=None,
    filler_vocab_size=None,
    seq_len=64,
    num_kv_pairs=4,
    power_a=0.01,
    random_non_queries=True,
    placement_mode="prefix",
    tie_embeddings=True,
    ssm_output_scale=1.0,
    ssm_scale_init=None,
    attention_gate_mode="learned_sigmoid",
    attention_gate_constant=1.0,
    post_scan_rmsnorm=False,
    ssm_dt_cap=None,
    graduated_w_sink=0,
    graduated_w_nursery=16,
    output_path=None,
    outcomes_output_path=None,
):
    """Evaluate one saved model on an independent, larger fresh-mapping set."""
    config = StateRoute130MConfig(
        vocab_size=vocab_size,
        d_model=128,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=4,
        d_head=32,
        d_state=16,
        d_conv=4,
        expand=2,
        intermediate_size=512,
        chunk_size=32,
        w_sink=4,
        w_nursery=seq_len,
        k_max=0,
        tie_word_embeddings=tie_embeddings,
        ssm_scale_init=ssm_scale_init,
    )
    if graduated_w_sink < 0 or not 1 <= graduated_w_nursery <= seq_len:
        raise ValueError("require graduated_w_sink >= 0 and 1 <= graduated_w_nursery <= seq_len")
    model = _make_model(
        architecture,
        config,
        tie_embeddings=tie_embeddings,
        ssm_output_scale=ssm_output_scale,
        ssm_scale_init=ssm_scale_init,
        attention_gate_mode=attention_gate_mode,
        attention_gate_constant=attention_gate_constant,
        post_scan_rmsnorm=post_scan_rmsnorm,
    )
    if ssm_dt_cap is not None:
        if architecture != "stateroute_dense_rope" or ssm_dt_cap <= 0:
            raise ValueError("ssm_dt_cap requires stateroute_dense_rope and must be > 0")
        for layer in model.layers:
            layer.ssm.dt_cap = float(ssm_dt_cap)
    model.load_weights(str(checkpoint))
    model.eval()
    totals = {
        "target_count": 0,
        "candidate_correct": 0.0,
        "query0_correct": 0.0,
        "sequence_exact": 0.0,
        "candidate_nll": 0.0,
        "query0_nll": 0.0,
        "full_nll": 0.0,
        "graduated_nll": 0.0,
        "graduated_correct": 0,
        "graduated_targets": 0,
        "examples": 0,
    }
    sequence_candidate_correct_counts = []
    sequence_exact_flags = []
    # Keep generated examples invariant to the inference batch size. Before this,
    # each generated batch used seed + start, so changing batch_size changed the
    # concrete holdout despite reusing the same seed. Preserve the historical
    # 250-example seed blocks, then split each block only for model inference.
    data_generation_batch_size = 250
    for data_start in range(0, examples, data_generation_batch_size):
        data_size = min(data_generation_batch_size, examples - data_start)
        inputs, _labels, metadata = generate_zoology_batch(
            vocab_size=vocab_size,
            task_vocab_size=task_vocab_size,
            filler_vocab_size=filler_vocab_size,
            input_seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            batch_size=data_size,
            seed=seed + data_start,
            power_a=power_a,
            random_non_queries=random_non_queries,
            placement_mode=placement_mode,
        )
        for offset in range(0, data_size, batch_size):
            size = min(batch_size, data_size - offset)
            input_batch = inputs[offset : offset + size]
            metadata_batch = metadata[offset : offset + size]
            query_positions, _query_targets = _query_positions_and_targets(metadata_batch)
            logits = model(input_ids=input_batch, logits_positions=query_positions)
            mx.eval(logits)
            result = _metrics_from_query_logits(
                logits,
                metadata_batch,
                graduated_w_sink=graduated_w_sink,
                graduated_w_nursery=graduated_w_nursery,
            )
            targets = result["target_count"]
            totals["target_count"] += targets
            totals["candidate_correct"] += result["candidate_correct_count"]
            totals["query0_correct"] += result["query0_correct_count"]
            totals["sequence_exact"] += result["sequence_exact_count"]
            totals["candidate_nll"] += result["candidate_ce"] * targets
            totals["query0_nll"] += result["query0_candidate_ce"] * size
            totals["full_nll"] += result["full_vocab_ce"] * targets
            if outcomes_output_path:
                sequence_candidate_correct_counts.extend(
                    result["sequence_candidate_correct_counts"]
                )
                sequence_exact_flags.extend(result["sequence_exact_flags"])
            if result["graduated_query_count"]:
                totals["graduated_nll"] += (
                    result["graduated_candidate_ce"] * result["graduated_query_count"]
                )
                totals["graduated_correct"] += result["graduated_correct_count"]
                totals["graduated_targets"] += result["graduated_query_count"]
            totals["examples"] += size
    final = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "checkpoint": str(checkpoint),
        "architecture": architecture,
        "evaluation_examples": totals["examples"],
        "evaluation_targets": totals["target_count"],
        "candidate_chance_pct": 100.0 / num_kv_pairs,
        "power_a": power_a,
        "vocab_size": vocab_size,
        "task_vocab_size": vocab_size if task_vocab_size is None else task_vocab_size,
        "filler_vocab_size": vocab_size if filler_vocab_size is None else filler_vocab_size,
        "full_vocab_ce": totals["full_nll"] / totals["target_count"],
        "candidate_ce": totals["candidate_nll"] / totals["target_count"],
        "candidate_accuracy_pct": 100.0 * totals["candidate_correct"] / totals["target_count"],
        "query0_candidate_ce": totals["query0_nll"] / totals["examples"],
        "query0_candidate_accuracy_pct": 100.0 * totals["query0_correct"] / totals["examples"],
        "sequence_exact_match_pct": 100.0 * totals["sequence_exact"] / totals["examples"],
        "graduated_w_sink": graduated_w_sink,
        "graduated_w_nursery": graduated_w_nursery,
        "graduated_query_count": totals["graduated_targets"],
        "graduated_candidate_ce": (
            totals["graduated_nll"] / totals["graduated_targets"]
            if totals["graduated_targets"] else None
        ),
        "graduated_candidate_accuracy_pct": (
            100.0 * totals["graduated_correct"] / totals["graduated_targets"]
            if totals["graduated_targets"] else None
        ),
        "seed_base": seed,
        "data_generation_batch_size": data_generation_batch_size,
        "random_non_queries": random_non_queries,
        "placement_mode": placement_mode,
        "tie_embeddings": tie_embeddings,
        "ssm_output_scale": (
            ssm_output_scale if architecture == "stateroute_dense_rope" else None
        ),
        "ssm_scale_init": (
            ssm_scale_init if architecture == "stateroute_dense_rope" else None
        ),
        "attention_gate_mode": (
            attention_gate_mode if architecture == "stateroute_dense_rope" else None
        ),
        "ssm_dt_cap": ssm_dt_cap if architecture == "stateroute_dense_rope" else None,
        "attention_gate_constant": (
            attention_gate_constant if architecture == "stateroute_dense_rope" else None
        ),
    }
    serialized = json.dumps(final, indent=2)
    print(serialized, flush=True)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(serialized + "\n")
    if outcomes_output_path:
        outcomes = {
            "benchmark": "Zoology MQAR / multiquery_ar",
            "checkpoint": str(checkpoint),
            "evaluation_examples": totals["examples"],
            "queries_per_sequence": num_kv_pairs,
            "evaluation_targets": totals["target_count"],
            "seed_base": seed,
            "data_generation_batch_size": data_generation_batch_size,
            "sequence_candidate_correct_counts": sequence_candidate_correct_counts,
            "sequence_exact_flags": sequence_exact_flags,
        }
        outcomes_path = Path(outcomes_output_path)
        outcomes_path.parent.mkdir(parents=True, exist_ok=True)
        outcomes_path.write_text(json.dumps(outcomes, indent=2) + "\n")
    del model
    mx.clear_cache()
    return final


def run(
    *,
    architecture="plain_rope",
    steps=4000,
    batch_size=64,
    eval_every=200,
    checkpoint_every=0,
    extra_checkpoint_steps=(),
    val_examples=1000,
    learning_rate=1e-3,
    warmup_steps=100,
    weight_decay=0.0,
    ssm_projection_weight_decay=0.0,
    ssm_projection_weight_decay_start_step=1,
    ssm_dt_cap=None,
    seed=42,
    model_seed=None,
    data_seed=None,
    vocab_size=256,
    task_vocab_size=None,
    filler_vocab_size=None,
    seq_len=64,
    num_kv_pairs=4,
    power_a=0.01,
    random_non_queries=True,
    placement_mode="prefix",
    fixed_training_batch=False,
    tie_embeddings=True,
    grad_clip_norm=1.0,
    gate_bias_init=-1.0,
    ssm_output_scale=1.0,
    ssm_scale_init=None,
    freeze_ssm_scale=False,
    attention_gate_mode="learned_sigmoid",
    attention_gate_constant=1.0,
    capture_branch_stats=False,
    capture_dt_stats=False,
    post_scan_rmsnorm=False,
    init_from_plain_rope=False,
    lr_schedule="cosine",
    graduated_w_sink=0,
    graduated_w_nursery=16,
    output_dir="from_scratch_130m/metrics/zoology_mqar",
):
    if steps <= warmup_steps or warmup_steps < 1:
        raise ValueError("require steps > warmup_steps >= 1")
    if ssm_projection_weight_decay_start_step < 1:
        raise ValueError("ssm_projection_weight_decay_start_step must be >= 1")
    if ssm_dt_cap is not None and (architecture != "stateroute_dense_rope" or ssm_dt_cap <= 0):
        raise ValueError("ssm_dt_cap requires stateroute_dense_rope and must be > 0")
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be non-negative")
    extra_checkpoint_steps = {int(step) for step in extra_checkpoint_steps}
    if any(step < 1 or step > steps for step in extra_checkpoint_steps):
        raise ValueError("extra checkpoint steps must be within [1, steps]")
    if graduated_w_sink < 0 or not 1 <= graduated_w_nursery <= seq_len:
        raise ValueError("require graduated_w_sink >= 0 and 1 <= graduated_w_nursery <= seq_len")
    model_seed = seed if model_seed is None else model_seed
    data_seed = seed if data_seed is None else data_seed
    task_vocab_size = vocab_size if task_vocab_size is None else int(task_vocab_size)
    filler_vocab_size = vocab_size if filler_vocab_size is None else int(filler_vocab_size)
    random.seed(model_seed)
    mx.random.seed(model_seed)
    config = StateRoute130MConfig(
        vocab_size=vocab_size,
        d_model=128,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=4,
        d_head=32,
        d_state=16,
        d_conv=4,
        expand=2,
        intermediate_size=512,
        chunk_size=32,
        w_sink=4,
        w_nursery=seq_len,
        k_max=0,
        tie_word_embeddings=tie_embeddings,
        ssm_scale_init=ssm_scale_init,
    )
    plain_init = None
    if init_from_plain_rope:
        if architecture != "stateroute_dense_rope":
            raise ValueError("init_from_plain_rope is only valid for stateroute_dense_rope")
        plain_init = ZoologyPlainRoPEMQARLM(config, tie_embeddings=tie_embeddings)
        # Rewind so StateRoute receives the same model-seed initialization before
        # its common parameters are overwritten from the plain control.
        mx.random.seed(model_seed)
    model = _make_model(
        architecture,
        config,
        tie_embeddings=tie_embeddings,
        ssm_output_scale=ssm_output_scale,
        ssm_scale_init=ssm_scale_init,
        attention_gate_mode=attention_gate_mode,
        attention_gate_constant=attention_gate_constant,
        capture_branch_stats=capture_branch_stats,
        capture_dt_stats=capture_dt_stats,
        post_scan_rmsnorm=post_scan_rmsnorm,
    )
    if ssm_dt_cap is not None:
        for layer in model.layers:
            layer.ssm.dt_cap = float(ssm_dt_cap)
    if freeze_ssm_scale:
        if architecture != "stateroute_dense_rope" or ssm_scale_init is None:
            raise ValueError(
                "freeze_ssm_scale requires stateroute_dense_rope and an explicit ssm_scale_init"
            )
        for layer in model.layers:
            layer.freeze(recurse=False, keys="ssm_scale", strict=True)
    if plain_init is not None:
        _copy_plain_rope_weights(plain_init, model)
    effective_gate_bias_init = (
        0.0 if attention_gate_mode == "identity_tanh" else gate_bias_init
    )
    if architecture == "stateroute_dense_rope":
        for layer in model.layers:
            layer.gate_proj.bias = mx.full_like(
                layer.gate_proj.bias, effective_gate_bias_init
            )
    model.train()
    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=weight_decay,
        bias_correction=True,
    )
    selective_decay_parameters = []
    if ssm_projection_weight_decay:
        if architecture != "stateroute_dense_rope":
            raise ValueError("SSM projection decay requires stateroute_dense_rope")
        for layer_idx, layer in enumerate(model.layers):
            for projection_name in ("in_proj", "conv1d", "b_proj", "c_proj", "dt_proj"):
                projection = getattr(layer.ssm, projection_name)
                selective_decay_parameters.append(
                    (f"layers.{layer_idx}.ssm.{projection_name}.weight", projection)
                )
    selective_decay_parameter_count = sum(
        int(module.weight.size) for _, module in selective_decay_parameters
    )

    def loss_fn(current_model, input_ids, query_targets, query_positions):
        # Zoology pre-shifts labels; use the logit at the query-key position.
        query_logits = current_model(
            input_ids=input_ids, logits_positions=query_positions
        )
        return _masked_loss(query_logits, query_targets)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    val_inputs, _val_labels, val_metadata = generate_zoology_batch(
        vocab_size=vocab_size,
        task_vocab_size=task_vocab_size,
        filler_vocab_size=filler_vocab_size,
        input_seq_len=seq_len,
        num_kv_pairs=num_kv_pairs,
        batch_size=val_examples,
        seed=_derive_data_seed(data_seed, 1, validation=True),
        power_a=power_a,
        random_non_queries=random_non_queries,
        placement_mode=placement_mode,
    )
    val_query_positions, _val_query_targets = _query_positions_and_targets(
        val_metadata
    )
    fixed_train_batch = None
    if fixed_training_batch:
        fixed_inputs, _fixed_labels, fixed_metadata = generate_zoology_batch(
            vocab_size=vocab_size,
            task_vocab_size=task_vocab_size,
            filler_vocab_size=filler_vocab_size,
            input_seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            batch_size=batch_size,
            seed=_derive_data_seed(data_seed, 0),
            power_a=power_a,
            random_non_queries=random_non_queries,
            placement_mode=placement_mode,
        )
        fixed_positions, fixed_targets = _query_positions_and_targets(
            fixed_metadata
        )
        fixed_train_batch = (
            fixed_inputs,
            fixed_targets,
            fixed_positions,
            fixed_metadata,
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_name = (
        f"{architecture}_v{vocab_size}_l{seq_len}_p{num_kv_pairs}"
        f"_power{power_a:g}_lr{learning_rate:g}_wd{weight_decay:g}_model{model_seed}_data{data_seed}"
    )
    if task_vocab_size != vocab_size or filler_vocab_size != vocab_size:
        run_name += f"_task{task_vocab_size}_fill{filler_vocab_size}"
    run_name += "_tied" if tie_embeddings else "_untied"
    if placement_mode != "prefix":
        run_name += f"_{placement_mode}"
    if fixed_training_batch:
        run_name += "_fixedbatch"
    clip_tag = "off" if grad_clip_norm <= 0 else f"{grad_clip_norm:g}"
    run_name += f"_clip{clip_tag}_{lr_schedule}"
    if architecture == "stateroute_dense_rope":
        gate_tag = f"{effective_gate_bias_init:g}".replace("-", "m").replace(".", "p")
        ssm_tag = f"{ssm_output_scale:g}".replace("-", "m").replace(".", "p")
        run_name += f"_gate{gate_tag}_ssm{ssm_tag}_gatemode{attention_gate_mode}"
        if post_scan_rmsnorm:
            run_name += "_postscanrmsnorm"
        if freeze_ssm_scale:
            run_name += "_ssmscalefrozen"
        if attention_gate_mode == "fixed_scalar":
            constant_tag = f"{attention_gate_constant:g}".replace("-", "m").replace(".", "p")
            run_name += f"_gateconstant{constant_tag}"
        if init_from_plain_rope:
            run_name += "_initplain"
    if ssm_projection_weight_decay:
        run_name += f"_ssmprojwd{ssm_projection_weight_decay:g}"
        if ssm_projection_weight_decay_start_step > 1:
            run_name += f"_from{ssm_projection_weight_decay_start_step}"
    if ssm_dt_cap is not None:
        run_name += f"_dtcap{ssm_dt_cap:g}"
    csv_path = output / f"{run_name}.csv"
    checkpoint_path = output / f"{run_name}.safetensors"
    shared_init_fingerprint = _shared_initialization_fingerprint(model)
    plain_reference_fingerprint = (
        _shared_initialization_fingerprint(plain_init)
        if plain_init is not None
        else None
    )
    if (
        plain_reference_fingerprint is not None
        and shared_init_fingerprint["sha256"] != plain_reference_fingerprint["sha256"]
    ):
        raise RuntimeError(
            "StateRoute shared weights do not match the requested Plain RoPE initialization"
        )
    init_manifest_path = output / f"{run_name}_init.json"
    initialization = {
        "init_from_plain_rope": init_from_plain_rope,
        "model_seed": model_seed,
        "shared_parameter_sha256": shared_init_fingerprint["sha256"],
        "ssm_projection_weight_decay": ssm_projection_weight_decay,
        "ssm_projection_weight_decay_start_step": ssm_projection_weight_decay_start_step,
        "ssm_dt_cap": ssm_dt_cap,
        "capture_dt_stats": capture_dt_stats,
        "selective_decay_parameter_names": [name for name, _ in selective_decay_parameters],
        "selective_decay_parameter_count": selective_decay_parameter_count,
        "shared_parameter_tensor_count": shared_init_fingerprint["tensor_count"],
        "shared_parameter_tensor_sha256": shared_init_fingerprint["tensor_sha256"],
        "plain_reference_sha256": (
            plain_reference_fingerprint["sha256"]
            if plain_reference_fingerprint is not None
            else None
        ),
        "shared_weights_match_plain_reference": (
            shared_init_fingerprint["sha256"] == plain_reference_fingerprint["sha256"]
            if plain_reference_fingerprint is not None
            else None
        ),
        "hash_representation": "named C-contiguous little-endian float32 tensors; SHA-256",
        "device_to_host_sync_required": True,
    }
    init_manifest_path.write_text(json.dumps(initialization, indent=2) + "\n")
    branch_stat_names = (
        "ssm_branch_rms",
        "attention_branch_rms",
        "ssm_to_attention_branch_rms",
        "ssm_input_rms",
        "ssm_input_absmax",
        "x_conv_rms",
        "x_conv_absmax",
        "dt_min",
        "dt_mean",
        "dt_p50",
        "dt_p95",
        "dt_p99",
        "dt_max",
        "B_rms",
        "B_absmax",
        "C_rms",
        "C_absmax",
        "A_min",
        "A_max",
        "router_magnitude_mean",
        "router_magnitude_p99",
        "router_magnitude_max",
        "scan_pre_out_proj_rms",
        "scan_pre_norm_rms",
        "scan_pre_norm_absmax",
        "raw_ssd_scan_rms",
        "raw_ssd_scan_token_rms_p99",
        "raw_ssd_scan_token_rms_max",
        "d_skip_rms",
        "d_skip_token_rms_p99",
        "d_skip_token_rms_max",
        "bypass_rms",
        "bypass_token_rms_p99",
        "bypass_token_rms_max",
        "recurrent_scan_plus_d_rms",
        "recurrent_scan_plus_d_token_rms_p99",
        "recurrent_scan_plus_d_token_rms_max",
        "scan_pre_norm_token_rms_p95",
        "scan_pre_norm_token_rms_p99",
        "scan_pre_norm_token_rms_p999",
        "scan_pre_norm_token_rms_max",
        "scan_post_norm_rms",
        "scan_post_norm_absmax",
        "scan_post_norm_token_rms_p95",
        "scan_post_norm_token_rms_p99",
        "scan_post_norm_token_rms_p999",
        "scan_post_norm_token_rms_max",
        "post_scan_norm_weight_rms",
        "ssm_raw_output_rms",
        "ssm_raw_output_absmax",
        "ssm_out_proj_weight_rms",
        "ssm_out_proj_weight_absmax",
    )
    fields = [
        "step", "learning_rate", "train_loss",
        "train_grad_norm",
        "train_candidate_ce", "train_candidate_accuracy_pct",
        "train_query0_candidate_ce", "train_query0_candidate_accuracy_pct",
        "train_sequence_exact_match_pct", "val_full_vocab_ce", "val_candidate_ce",
        "val_candidate_accuracy_pct", "val_query0_candidate_ce",
        "val_query0_candidate_accuracy_pct", "val_sequence_exact_match_pct",
        "val_graduated_query_count", "val_graduated_candidate_ce",
        "val_graduated_candidate_accuracy_pct",
        "val_attention_gate_mean", "val_attention_gate_min", "val_attention_gate_max",
        "val_ssm_scale_mean", "val_ssm_scale_abs_mean", "val_ssm_scale_std",
        "candidate_chance_pct", "val_target_count", "elapsed_seconds",
    ]
    fields.extend(
        f"val_layer{layer_idx}_{stat_name}"
        for layer_idx in range(config.num_hidden_layers)
        for stat_name in branch_stat_names
    )
    if capture_dt_stats:
        fields.extend(
            f"train_layer{layer_idx}_{stat_name}"
            for layer_idx in range(config.num_hidden_layers)
            for stat_name in (
                "dt_clip_frac_at_log_batch",
                "dt_precap_p99_at_log_batch",
                "dt_precap_max_at_log_batch",
            )
        )
    saved_checkpoint_paths = []
    print(
        f"architecture={architecture} vocab={vocab_size} seq={seq_len} "
        f"pairs=queries={num_kv_pairs} batch={batch_size} steps={steps} "
        f"lr={learning_rate:g} warmup={warmup_steps} wd={weight_decay:g} "
        f"random_non_queries={random_non_queries} parameters={model.num_parameters()} "
        f"placement_mode={placement_mode} "
        f"fixed_training_batch={fixed_training_batch} "
        f"seed={seed} model_seed={model_seed} data_seed={data_seed} "
        f"grad_clip_norm={grad_clip_norm:g} gate_bias_init={effective_gate_bias_init:g} "
        f"ssm_output_scale={ssm_output_scale:g} "
        f"post_scan_rmsnorm={post_scan_rmsnorm} "
        f"ssm_scale_init={'default' if ssm_scale_init is None else f'{ssm_scale_init:g}'} "
        f"freeze_ssm_scale={freeze_ssm_scale} "
        f"attention_gate_constant={attention_gate_constant:g} "
        f"lr_schedule={lr_schedule} "
        f"ssm_projection_weight_decay={ssm_projection_weight_decay:g} "
        f"ssm_projection_weight_decay_start_step={ssm_projection_weight_decay_start_step} "
        f"ssm_dt_cap={'none' if ssm_dt_cap is None else f'{ssm_dt_cap:g}'} "
        f"init_from_plain_rope={init_from_plain_rope} "
        f"graduated_scope=({graduated_w_sink},{graduated_w_nursery})",
        flush=True,
    )
    started = time.perf_counter()
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            lr = _scheduled_learning_rate(
                step, steps, warmup_steps, learning_rate, lr_schedule
            )
            optimizer.learning_rate = lr
            if fixed_train_batch is None:
                train_inputs, _train_labels, train_metadata = generate_zoology_batch(
                    vocab_size=vocab_size,
                    task_vocab_size=task_vocab_size,
                    filler_vocab_size=filler_vocab_size,
                    input_seq_len=seq_len,
                    num_kv_pairs=num_kv_pairs,
                    batch_size=batch_size,
                    seed=_derive_data_seed(data_seed, step),
                    power_a=power_a,
                    random_non_queries=random_non_queries,
                    placement_mode=placement_mode,
                )
                train_query_positions, train_query_targets = (
                    _query_positions_and_targets(train_metadata)
                )
            else:
                (
                    train_inputs,
                    train_query_targets,
                    train_query_positions,
                    train_metadata,
                ) = fixed_train_batch
            loss, gradients = loss_and_grad(
                model,
                train_inputs,
                train_query_targets,
                train_query_positions,
            )
            should_log = step == 1 or step % eval_every == 0 or step == steps
            if grad_clip_norm > 0:
                gradients, grad_norm = optim.clip_grad_norm(
                    gradients, max_norm=grad_clip_norm
                )
            else:
                grad_norm = None
            if selective_decay_parameters and step >= ssm_projection_weight_decay_start_step:
                decay_factor = 1.0 - lr * ssm_projection_weight_decay
                for _name, module in selective_decay_parameters:
                    module.weight = module.weight * decay_factor
            optimizer.update(model, gradients)
            if should_log and grad_norm is not None:
                mx.eval(loss, grad_norm, model.parameters(), optimizer.state)
                grad_norm_value = float(grad_norm.item())
            else:
                mx.eval(loss, model.parameters(), optimizer.state)
                grad_norm_value = None
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"non-finite loss at step {step}")

            if should_log:
                model.eval()
                if capture_dt_stats:
                    train_logits, train_aux = model(
                        input_ids=train_inputs,
                        logits_positions=train_query_positions,
                        return_aux_info=True,
                    )
                else:
                    train_logits = model(
                        input_ids=train_inputs,
                        logits_positions=train_query_positions,
                    )
                if architecture == "stateroute_dense_rope":
                    val_logits, val_aux = model(
                        input_ids=val_inputs,
                        logits_positions=val_query_positions,
                        return_aux_info=True,
                    )
                    gate_values = [
                        value
                        for aux in val_aux
                        for value in (
                            aux["attention_gate_mean"],
                            aux["attention_gate_min"],
                            aux["attention_gate_max"],
                            aux["ssm_scale_mean"],
                            aux["ssm_scale_abs_mean"],
                            aux["ssm_scale_std"],
                        )
                    ]
                    for aux in val_aux:
                        gate_values.extend(
                            aux[name]
                            for name in branch_stat_names
                            if name in aux
                        )
                    mx.eval(train_logits, val_logits, *gate_values)
                    gate_stats = {
                        "val_attention_gate_mean": float(
                            np.mean([float(aux["attention_gate_mean"].item()) for aux in val_aux])
                        ),
                        "val_attention_gate_min": float(
                            min(float(aux["attention_gate_min"].item()) for aux in val_aux)
                        ),
                        "val_attention_gate_max": float(
                            max(float(aux["attention_gate_max"].item()) for aux in val_aux)
                        ),
                        "val_ssm_scale_mean": float(
                            np.mean([float(aux["ssm_scale_mean"].item()) for aux in val_aux])
                        ),
                        "val_ssm_scale_abs_mean": float(
                            np.mean([float(aux["ssm_scale_abs_mean"].item()) for aux in val_aux])
                        ),
                        "val_ssm_scale_std": float(
                            np.mean([float(aux["ssm_scale_std"].item()) for aux in val_aux])
                        ),
                    }
                    for layer_idx, aux in enumerate(val_aux):
                        for stat_name in branch_stat_names:
                            gate_stats[f"val_layer{layer_idx}_{stat_name}"] = (
                                float(aux[stat_name].item())
                                if stat_name in aux
                                else None
                            )
                else:
                    val_logits = model(
                        input_ids=val_inputs,
                        logits_positions=val_query_positions,
                    )
                    mx.eval(train_logits, val_logits)
                    gate_stats = {
                        "val_attention_gate_mean": None,
                        "val_attention_gate_min": None,
                        "val_attention_gate_max": None,
                        "val_ssm_scale_mean": None,
                        "val_ssm_scale_abs_mean": None,
                        "val_ssm_scale_std": None,
                    }
                    gate_stats.update(
                        {
                            f"val_layer{layer_idx}_{stat_name}": None
                            for layer_idx in range(config.num_hidden_layers)
                            for stat_name in branch_stat_names
                        }
                    )
                train_metrics = _metrics_from_query_logits(
                    train_logits,
                    train_metadata,
                )
                val_metrics = _metrics_from_query_logits(
                    val_logits,
                    val_metadata,
                    graduated_w_sink=graduated_w_sink,
                    graduated_w_nursery=graduated_w_nursery,
                )
                elapsed = time.perf_counter() - started
                row = {
                    "step": step,
                    "learning_rate": lr,
                    "train_loss": loss_value,
                    "train_grad_norm": grad_norm_value,
                    "train_candidate_ce": train_metrics["candidate_ce"],
                    "train_candidate_accuracy_pct": train_metrics["candidate_accuracy_pct"],
                    "train_query0_candidate_ce": train_metrics["query0_candidate_ce"],
                    "train_query0_candidate_accuracy_pct": train_metrics["query0_candidate_accuracy_pct"],
                    "train_sequence_exact_match_pct": train_metrics["sequence_exact_match_pct"],
                    "val_full_vocab_ce": val_metrics["full_vocab_ce"],
                    "val_candidate_ce": val_metrics["candidate_ce"],
                    "val_candidate_accuracy_pct": val_metrics["candidate_accuracy_pct"],
                    "val_query0_candidate_ce": val_metrics["query0_candidate_ce"],
                    "val_query0_candidate_accuracy_pct": val_metrics["query0_candidate_accuracy_pct"],
                    "val_sequence_exact_match_pct": val_metrics["sequence_exact_match_pct"],
                    "val_graduated_query_count": val_metrics["graduated_query_count"],
                    "val_graduated_candidate_ce": val_metrics["graduated_candidate_ce"],
                    "val_graduated_candidate_accuracy_pct": val_metrics["graduated_candidate_accuracy_pct"],
                    **gate_stats,
                    "candidate_chance_pct": val_metrics["candidate_chance_pct"],
                    "val_target_count": val_metrics["target_count"],
                    "elapsed_seconds": elapsed,
                }
                if capture_dt_stats:
                    for layer_idx, aux in enumerate(train_aux):
                        row[f"train_layer{layer_idx}_dt_clip_frac_at_log_batch"] = float(
                            (aux["dt_clip_count"] / mx.maximum(aux["dt_element_count"], 1.0)).item()
                        )
                        row[f"train_layer{layer_idx}_dt_precap_p99_at_log_batch"] = float(
                            aux["dt_precap_p99"].item()
                        )
                        row[f"train_layer{layer_idx}_dt_precap_max_at_log_batch"] = float(
                            aux["dt_precap_max"].item()
                        )
                writer.writerow(row)
                handle.flush()
                graduated_accuracy = val_metrics["graduated_candidate_accuracy_pct"]
                graduated_display = (
                    "n/a" if graduated_accuracy is None else f"{graduated_accuracy:.2f}%"
                )
                gate_mean = gate_stats["val_attention_gate_mean"]
                gate_mean_display = "n/a" if gate_mean is None else f"{gate_mean:.3f}"
                ssm_scale_abs_mean = gate_stats["val_ssm_scale_abs_mean"]
                ssm_scale_display = (
                    "n/a" if ssm_scale_abs_mean is None else f"{ssm_scale_abs_mean:.3f}"
                )
                print(
                    f"step={step}/{steps} train_loss={loss_value:.4f} "
                    f"train_cand={train_metrics['candidate_accuracy_pct']:.2f}% "
                    f"val_cand={val_metrics['candidate_accuracy_pct']:.2f}% "
                    f"val_q0={val_metrics['query0_candidate_accuracy_pct']:.2f}% "
                    f"val_em={val_metrics['sequence_exact_match_pct']:.2f}% "
                    f"val_grad_q={graduated_display} gate_mean={gate_mean_display} "
                    f"ssm_scale_abs_mean={ssm_scale_display} "
                    f"val_cand_ce={val_metrics['candidate_ce']:.4f} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                model.train()
            if (
                (checkpoint_every and step % checkpoint_every == 0)
                or step in extra_checkpoint_steps
            ):
                step_checkpoint = checkpoint_path.with_name(
                    f"{run_name}.step{step}.safetensors"
                )
                model.save_weights(str(step_checkpoint))
                saved_checkpoint_paths.append(str(step_checkpoint))

    model.save_weights(str(checkpoint_path))
    saved_checkpoint_paths.append(str(checkpoint_path))
    summary = {
        "benchmark": "Zoology MQAR / multiquery_ar",
        "generator": "faithful NumPy port of upstream HazyResearch zoology.data.multiquery_ar",
        "generator_source": ZOOLOGY_GENERATOR_URL,
        "basic_config_source": ZOOLOGY_BASIC_CONFIG_URL,
        "architecture": architecture,
        "config": {
            "vocab_size": vocab_size,
            "task_vocab_size": task_vocab_size,
            "filler_vocab_size": filler_vocab_size,
            "input_seq_len": seq_len,
            "num_kv_pairs": num_kv_pairs,
            "num_queries": num_kv_pairs,
            "power_a": power_a,
            "random_non_queries": random_non_queries,
            "placement_mode": placement_mode,
            "fixed_training_batch": fixed_training_batch,
            "batch_size": batch_size,
            "steps": steps,
            "checkpoint_every": checkpoint_every,
            "extra_checkpoint_steps": sorted(extra_checkpoint_steps),
            "capture_branch_stats": capture_branch_stats,
            "capture_dt_stats": capture_dt_stats,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "ssm_projection_weight_decay": ssm_projection_weight_decay,
            "ssm_projection_weight_decay_start_step": ssm_projection_weight_decay_start_step,
            "ssm_dt_cap": ssm_dt_cap,
            "selective_decay_parameter_names": [name for name, _ in selective_decay_parameters],
            "selective_decay_parameter_count": selective_decay_parameter_count,
            "seed": seed,
            "model_seed": model_seed,
            "data_seed": data_seed,
            "data_seed_derivation": "(data_seed * 1000003 + step) mod (2^31-1)",
            "validation_seed": _derive_data_seed(data_seed, 1, validation=True),
            "validation_examples": val_examples,
            "parameters": model.num_parameters(),
            "tie_embeddings": tie_embeddings,
            "gradient_clip_norm": grad_clip_norm,
            "gate_bias_init": effective_gate_bias_init,
            "ssm_output_scale": ssm_output_scale,
            "post_scan_rmsnorm": post_scan_rmsnorm,
            "ssm_scale_init": ssm_scale_init,
            "freeze_ssm_scale": freeze_ssm_scale,
            "attention_gate_mode": attention_gate_mode,
            "attention_gate_constant": attention_gate_constant,
            "init_from_plain_rope": init_from_plain_rope,
            "learning_rate_schedule": lr_schedule,
            "graduated_metric_scope": {
                "w_sink": graduated_w_sink,
                "w_nursery": graduated_w_nursery,
                "definition": "target value position is outside sinks and the query's nursery window",
            },
        },
        "label_alignment": "upstream labels are pre-shifted; logits scored at query-key positions",
        "initialization": initialization,
        "initialization_manifest": str(init_manifest_path),
        "metrics_csv": str(csv_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_snapshots": saved_checkpoint_paths,
    }
    summary_path = output / f"{run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"metrics_csv={csv_path}\ncheckpoint={checkpoint_path}\nsummary={summary_path}", flush=True)
    return csv_path, checkpoint_path, summary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("plain_rope", "stateroute_dense_rope"), default="plain_rope")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Write model weights every N steps; 0 saves only at the end.",
    )
    parser.add_argument(
        "--extra-checkpoint-steps",
        type=int,
        nargs="*",
        default=(),
        help="Also save step snapshots at these explicit steps (for example: --extra-checkpoint-steps 500).",
    )
    parser.add_argument("--val-examples", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--ssm-projection-weight-decay",
        type=float,
        default=0.0,
        help="Apply decoupled decay only to SSM in_proj/conv1d/b_proj/c_proj/dt_proj weights; excludes all biases and non-projection SSM parameters.",
    )
    parser.add_argument(
        "--ssm-projection-weight-decay-start-step",
        type=int,
        default=1,
        help="First optimizer step at which selective SSM projection decay is applied (1 applies it from the start).",
    )
    parser.add_argument(
        "--ssm-dt-cap",
        type=float,
        default=None,
        help="Optional positive upper bound on each SSM dt during training and checkpoint evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--data-seed", type=int)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument(
        "--task-vocab-size",
        type=int,
        help="Even task key/value vocabulary size, independent of the model softmax vocabulary.",
    )
    parser.add_argument(
        "--filler-vocab-size",
        type=int,
        help="Random-filler token range; defaults to --vocab-size.",
    )
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument(
        "--placement-mode",
        choices=("prefix", "variable", "prequery_randomized", "fixed_kv_late_queries"),
        default="prefix",
        help="prefix is upstream MQAR; variable, prequery_randomized, and fixed_kv_late_queries are controlled placement ablations.",
    )
    parser.add_argument("--num-kv-pairs", type=int, default=4)
    parser.add_argument(
        "--power-a",
        type=float,
        default=0.01,
        help="Zoology query-gap power-law exponent; use 1.0 for uniform gaps and late retrieval queries.",
    )
    parser.add_argument("--constant-fill", action="store_true", help="Ablation; upstream basic config uses random fillers")
    parser.add_argument("--fixed-training-batch", action="store_true", help="Repeat one generated batch to separate fixed-data fit from fresh-mapping generalization")
    parser.add_argument("--untied-output", action="store_true", help="Use an independent LM head instead of tied input/output embeddings")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0, help="Global gradient norm limit; set <=0 to disable")
    parser.add_argument("--gate-bias-init", type=float, default=-1.0, help="Initial StateRoute attention synthesis gate bias")
    parser.add_argument("--ssm-output-scale", type=float, default=1.0, help="Diagnostic multiplier for the SSM residual output; 0 disables that residual branch")
    parser.add_argument("--post-scan-rmsnorm", action="store_true", help="Apply learned RMSNorm to the complete assembled SSD output before its output projection")
    parser.add_argument("--ssm-scale-init", type=float, default=None, help="Opt in to a trainable per-channel SSM residual LayerScale at this initial value")
    parser.add_argument("--freeze-ssm-scale", action="store_true", help="Keep the initialized per-channel SSM residual LayerScale fixed during training")
    parser.add_argument("--attention-gate-mode", choices=("learned_sigmoid", "frozen_sigmoid", "fixed_scalar", "identity", "identity_tanh"), default="learned_sigmoid", help="Use a learned sigmoid, freeze its initial value, use a fixed scalar, bypass the gate, or learn around identity with 1+tanh")
    parser.add_argument("--attention-gate-constant", type=float, default=1.0, help="Attention gain used when --attention-gate-mode=fixed_scalar")
    parser.add_argument(
        "--capture-branch-stats",
        action="store_true",
        help="Record per-layer SSM input, dt/B/C, scan, and residual branch magnitudes at validation steps",
    )
    parser.add_argument(
        "--capture-dt-stats",
        action="store_true",
        help="Log pre-cap dt p99/max and exact clip fraction from the training batch at each evaluation/logging step",
    )
    parser.add_argument("--init-from-plain-rope", action="store_true", help="Diagnostic: initialize shared StateRoute attention/FFN weights from the plain RoPE control")
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine", help="WSD holds peak LR until 75%% of training, then cosine decays")
    parser.add_argument("--graduated-w-sink", type=int, default=0, help="Sink width used to define the graduated-query diagnostic subset")
    parser.add_argument("--graduated-w-nursery", type=int, default=16, help="Nursery width used to define the graduated-query diagnostic subset")
    parser.add_argument("--output-dir", default="from_scratch_130m/metrics/zoology_mqar")
    parser.add_argument("--checkpoint", help="Evaluate an existing checkpoint instead of training")
    parser.add_argument("--eval-examples", type=int, default=10_000)
    parser.add_argument("--eval-seed", type=int, default=200_042)
    parser.add_argument("--eval-output", help="Optional JSON path for checkpoint evaluation")
    parser.add_argument(
        "--eval-outcomes-output",
        help="Optional JSON path for per-sequence candidate hit counts and exact-match flags",
    )
    args = parser.parse_args()
    if args.checkpoint:
        if args.init_from_plain_rope:
            parser.error("--init-from-plain-rope is a training initialization option, not a checkpoint evaluation option")
        evaluate_checkpoint(
            checkpoint=args.checkpoint,
            architecture=args.architecture,
            examples=args.eval_examples,
            batch_size=args.batch_size,
            seed=args.eval_seed,
            vocab_size=args.vocab_size,
            task_vocab_size=args.task_vocab_size,
            filler_vocab_size=args.filler_vocab_size,
            seq_len=args.seq_len,
            num_kv_pairs=args.num_kv_pairs,
            power_a=args.power_a,
            random_non_queries=not args.constant_fill,
            placement_mode=args.placement_mode,
            tie_embeddings=not args.untied_output,
            ssm_output_scale=args.ssm_output_scale,
            ssm_scale_init=args.ssm_scale_init,
            attention_gate_mode=args.attention_gate_mode,
            attention_gate_constant=args.attention_gate_constant,
            post_scan_rmsnorm=args.post_scan_rmsnorm,
            ssm_dt_cap=args.ssm_dt_cap,
            graduated_w_sink=args.graduated_w_sink,
            graduated_w_nursery=args.graduated_w_nursery,
            output_path=args.eval_output,
            outcomes_output_path=args.eval_outcomes_output,
        )
        return
    run(
        architecture=args.architecture,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every,
        extra_checkpoint_steps=args.extra_checkpoint_steps,
        val_examples=args.val_examples,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        ssm_projection_weight_decay=args.ssm_projection_weight_decay,
        ssm_projection_weight_decay_start_step=args.ssm_projection_weight_decay_start_step,
        ssm_dt_cap=args.ssm_dt_cap,
        seed=args.seed,
        model_seed=args.model_seed,
        data_seed=args.data_seed,
        vocab_size=args.vocab_size,
        task_vocab_size=args.task_vocab_size,
        filler_vocab_size=args.filler_vocab_size,
        seq_len=args.seq_len,
        num_kv_pairs=args.num_kv_pairs,
        power_a=args.power_a,
        random_non_queries=not args.constant_fill,
        placement_mode=args.placement_mode,
        fixed_training_batch=args.fixed_training_batch,
        tie_embeddings=not args.untied_output,
        ssm_output_scale=args.ssm_output_scale,
        ssm_scale_init=args.ssm_scale_init,
        freeze_ssm_scale=args.freeze_ssm_scale,
        attention_gate_mode=args.attention_gate_mode,
        attention_gate_constant=args.attention_gate_constant,
        capture_branch_stats=args.capture_branch_stats,
        capture_dt_stats=args.capture_dt_stats,
        post_scan_rmsnorm=args.post_scan_rmsnorm,
        init_from_plain_rope=args.init_from_plain_rope,
        grad_clip_norm=args.grad_clip_norm,
        gate_bias_init=args.gate_bias_init,
        lr_schedule=args.lr_schedule,
        graduated_w_sink=args.graduated_w_sink,
        graduated_w_nursery=args.graduated_w_nursery,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
