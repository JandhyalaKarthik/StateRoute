"""Write-time bounded-KV routing adapters for MLX-LM's Qwen3 implementation.

This module deliberately leaves the pretrained Qwen weights untouched. A
per-layer scalar scorer chooses which old K/V entries remain in Zone 3; sink
and nursery entries are always kept. The attention call still sees every key
from the current prefill chunk, with absolute-position causal masking, while
the persistent cache is pruned after that chunk is evaluated.
"""

from __future__ import annotations

from types import MethodType
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import RotatingKVCache


def causal_forward_max_scores(scores, positions, span_ahead: int):
    """Max-pool each score over available positions in its causal span.

    For position ``p``, return ``max(scores[q])`` for ``q <= p`` and
    ``p - q <= span_ahead``. Positions must be sorted and unique. The shifted
    scan is O(span * N), matching the dense pairwise definition without its
    O(N^2) distance matrix.
    """
    span_ahead = int(span_ahead)
    if span_ahead <= 0:
        return scores
    count = int(scores.shape[0])
    if count <= 1:
        return scores
    offsets = min(span_ahead, count - 1)
    indices = mx.arange(count, dtype=mx.int32)
    pooled = []
    for offset in range(offsets + 1):
        source_indices = mx.maximum(indices - offset, 0)
        source_positions = mx.take(positions, source_indices, axis=0)
        source_scores = mx.take(scores, source_indices, axis=0)
        distance = positions - source_positions
        valid = (indices >= offset) & (distance >= 0) & (distance <= span_ahead)
        pooled.append(
            mx.where(valid, source_scores, mx.array(float("-inf"), dtype=mx.float32))
        )
    return mx.max(mx.stack(pooled, axis=0), axis=0)


class LinearWriteScorer(nn.Module):
    """Small per-layer linear score over Qwen's normalized attention input."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=True)

    def __call__(self, normalized_hidden: mx.array) -> mx.array:
        return self.proj(normalized_hidden.astype(mx.float32)).squeeze(-1)


class ScorerBank(nn.Module):
    """One write-time scorer per Qwen layer."""

    def __init__(self, num_layers: int, hidden_size: int):
        super().__init__()
        self.scorers = [LinearWriteScorer(hidden_size) for _ in range(num_layers)]

    def __call__(self, layer_index_or_features, normalized_hidden: mx.array | None = None):
        if normalized_hidden is not None:
            return self.scorers[layer_index_or_features](normalized_hidden)
        features = layer_index_or_features
        if len(features) != len(self.scorers):
            raise ValueError("feature count must equal the number of Qwen layers")
        return [scorer(feature) for scorer, feature in zip(self.scorers, features)]


class BoundedRouterKVCache:
    """Causal sink + nursery + score-ranked Zone-3 cache for batch size one."""

    def __init__(
        self, *, w_sink: int, w_nursery: int, k_max: int, span_ahead: int = 0
    ):
        if w_sink < 0 or w_nursery < 1 or k_max < 0:
            raise ValueError("require w_sink >= 0, w_nursery >= 1, k_max >= 0")
        if span_ahead < 0 or span_ahead > w_nursery:
            raise ValueError("require 0 <= span_ahead <= w_nursery")
        self.w_sink = int(w_sink)
        self.w_nursery = int(w_nursery)
        self.k_max = int(k_max)
        self.span_ahead = int(span_ahead)
        self.keys = None
        self.values = None
        self.positions = None
        self.scores = None
        # Absolute tokens consumed; this is distinct from active cache size.
        self.offset = 0
        self.max_active_tokens = 0

    def update_and_fetch(self, keys, values, scores):
        if keys.shape[0] != 1 or scores.shape[0] != 1:
            raise ValueError("Qwen bounded routing currently supports batch size one")
        length = keys.shape[-2]
        start = self.offset
        current_positions = mx.arange(start, start + length, dtype=mx.int32)
        current_scores = scores[0].astype(mx.float32)

        if self.keys is None:
            all_keys, all_values = keys, values
            all_positions, all_scores = current_positions, current_scores
        else:
            all_keys = mx.concatenate((self.keys, keys), axis=-2)
            all_values = mx.concatenate((self.values, values), axis=-2)
            all_positions = mx.concatenate((self.positions, current_positions), axis=0)
            all_scores = mx.concatenate((self.scores, current_scores), axis=0)

        self.offset = start + length
        final_position = self.offset - 1

        sink = all_positions < self.w_sink
        nursery = all_positions > final_position - self.w_nursery
        fixed_mask = sink | nursery
        fixed_count = int(mx.sum(fixed_mask).item())
        fixed_indices = (
            mx.argsort(fixed_mask.astype(mx.int32))[-fixed_count:]
            if fixed_count
            else mx.array([], dtype=mx.int32)
        )

        graduated = (
            (all_positions >= self.w_sink)
            & (all_positions + self.w_nursery <= final_position)
        )
        candidate_count = int(mx.sum(graduated).item())
        candidates = (
            mx.argsort(graduated.astype(mx.int32))[-candidate_count:]
            if candidate_count
            else mx.array([], dtype=mx.int32)
        )
        if self.span_ahead:
            # Causal forward dilation: a high score at j can raise the score
            # of positions j+1 ... j+span_ahead. Keep raw scores in the cache
            # so the dilation does not recursively grow beyond its span.
            selection_scores = causal_forward_max_scores(
                all_scores, all_positions, self.span_ahead
            )
        else:
            selection_scores = all_scores

        if self.k_max and candidates.size:
            candidate_scores = mx.take(selection_scores, candidates, axis=0)
            keep_count = min(self.k_max, int(candidates.size))
            ranked = mx.argsort(candidate_scores)
            routed_indices = mx.take(candidates, ranked[-keep_count:], axis=0)
            selected = mx.concatenate((fixed_indices, routed_indices), axis=0)
        else:
            selected = fixed_indices

        # Sink, nursery, and graduated candidates are disjoint by construction.
        selected = mx.take(
            selected,
            mx.argsort(mx.take(all_positions, selected, axis=0)),
            axis=0,
        )
        active_count = int(selected.size)
        capacity = self.w_sink + self.w_nursery + self.k_max
        if active_count > capacity:
            raise RuntimeError(
                f"router cache exceeded budget: {active_count}>{capacity}"
            )
        self.max_active_tokens = max(self.max_active_tokens, active_count)
        self.keys = mx.take(all_keys, selected, axis=-2)
        self.values = mx.take(all_values, selected, axis=-2)
        self.positions = mx.take(all_positions, selected, axis=0)
        self.scores = mx.take(all_scores, selected, axis=0)

        # Return all currently available candidates for this chunk's attention;
        # the next chunk sees only the bounded selected state above.
        return all_keys, all_values, all_positions

    def make_mask(self, n: int, return_array: bool = False, window_size=None):
        # The routed attention constructs a causal mask using absolute positions
        # after cache.update_and_fetch; this value is only the generic model's
        # pre-attention placeholder.
        return "causal" if n > 1 else None

    @property
    def state(self):
        return (
            self.keys,
            self.values,
            self.positions,
            self.scores,
            self.offset,
            self.max_active_tokens,
        )

    @state.setter
    def state(self, value):
        (
            self.keys,
            self.values,
            self.positions,
            self.scores,
            self.offset,
            self.max_active_tokens,
        ) = value

    def size(self) -> int:
        return 0 if self.positions is None else int(self.positions.size)

    def empty(self) -> bool:
        return self.positions is None

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class RoutedQwen3Attention(nn.Module):
    """Qwen3 attention preserving pretrained projections and RoPE semantics."""

    def __init__(
        self,
        base_attention: nn.Module,
        *,
        layer_index: int,
        policy: Literal["learned", "random"],
        scorers: ScorerBank | None,
    ):
        super().__init__()
        self.base = base_attention
        self.layer_index = int(layer_index)
        self.policy = policy
        self.scorers = scorers

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        if not isinstance(cache, BoundedRouterKVCache):
            # This supports non-routed calls and allows a dense reference path.
            return self.base(x, mask, cache)

        base = self.base
        batch, length, dim = x.shape
        start = cache.offset
        queries = base.q_proj(x).reshape(
            batch, length, base.n_heads, -1
        ).transpose(0, 2, 1, 3)
        keys = base.k_proj(x).reshape(
            batch, length, base.n_kv_heads, -1
        ).transpose(0, 2, 1, 3)
        values = base.v_proj(x).reshape(
            batch, length, base.n_kv_heads, -1
        ).transpose(0, 2, 1, 3)
        queries = base.q_norm(queries)
        keys = base.k_norm(keys)
        queries = base.rope(queries, offset=start)
        keys = base.rope(keys, offset=start)

        if self.policy == "learned":
            if self.scorers is None:
                raise ValueError("learned routing requires a trained scorer bank")
            scores = self.scorers(self.layer_index, x)
        else:
            scores = mx.random.uniform(shape=(batch, length), dtype=mx.float32)

        all_keys, all_values, key_positions = cache.update_and_fetch(
            keys, values, scores
        )
        query_positions = mx.arange(start, start + length, dtype=mx.int32)
        causal_mask = key_positions[None, :] <= query_positions[:, None]
        causal_mask = causal_mask[None, None, :, :]

        attended = mx.fast.scaled_dot_product_attention(
            queries,
            all_keys,
            all_values,
            scale=base.scale,
            mask=causal_mask,
        )
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return base.o_proj(attended)


def install_qwen3_routing(
    model,
    *,
    arm: Literal["local512", "random_zone3", "learned_zone3"],
    w_sink: int = 4,
    w_nursery: int = 256,
    k_max: int = 256,
    span_ahead: int = 0,
    scorers: ScorerBank | None = None,
):
    """Install a matched local or bounded routing cache policy on Qwen3."""
    from mlx_lm.models.cache import RotatingKVCache

    if arm == "learned_zone3" and scorers is None:
        raise ValueError("learned_zone3 needs a trained ScorerBank")

    layers = model.layers
    if arm != "local512":
        policy = "learned" if arm == "learned_zone3" else "random"
        for index, layer in enumerate(layers):
            layer.self_attn = RoutedQwen3Attention(
                layer.self_attn,
                layer_index=index,
                policy=policy,
                scorers=scorers,
            )

    if arm == "local512":
        capacity = w_sink + 512

        def make_cache(_self):
            caches = [RotatingKVCache(max_size=capacity, keep=w_sink) for _ in layers]
            _self._stateroute_last_caches = caches
            return caches

    else:
        def make_cache(_self):
            caches = [
                BoundedRouterKVCache(
                    w_sink=w_sink,
                    w_nursery=w_nursery,
                    k_max=k_max,
                    span_ahead=span_ahead,
                )
                for _ in layers
            ]
            _self._stateroute_last_caches = caches
            return caches

    model.make_cache = MethodType(make_cache, model)
    return model
