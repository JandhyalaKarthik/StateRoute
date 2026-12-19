"""Bounded, batch-aware three-zone KV cache for causal decoding."""

from typing import Dict, List, Optional, Tuple, Union

import torch


Threshold = Union[float, torch.Tensor]


def build_prefix_active_mask(
    scores: torch.Tensor,
    w_sink: int,
    w_nursery: int,
    k_max: int,
    threshold: Threshold,
    admission_span: int = 0,
) -> torch.Tensor:
    """Build the per-query key mask induced by the streaming cache policy.

    The returned boolean tensor has shape ``[B, L, L]``. For query position
    ``t`` it admits pinned sinks, the newest ``w_nursery`` non-sink keys up to
    ``t``, and the ``k_max`` highest-scoring admitted keys that have graduated
    from the nursery. Ties retain earlier keys, matching sequential cache
    insertion. This makes dense prefill and token-by-token decode use the same
    active key set at each query position.
    """
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    if scores.ndim != 2:
        raise ValueError(f"scores must have shape [B, L], got {tuple(scores.shape)}")
    return build_prefix_active_mask_for_queries(
        scores,
        query_start=0,
        query_end=scores.shape[1],
        w_sink=w_sink,
        w_nursery=w_nursery,
        k_max=k_max,
        threshold=threshold,
        admission_span=admission_span,
    )


def build_prefix_active_mask_for_queries(
    scores: torch.Tensor,
    query_start: int,
    query_end: int,
    w_sink: int,
    w_nursery: int,
    k_max: int,
    threshold: Threshold,
    admission_span: int = 0,
    ranked_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build active keys for only a slice of query rows, shape ``[B,Q,L]``.

    Passing precomputed ``ranked_indices`` avoids sorting router scores again
    for each query tile. This is used by tiled PyTorch attention to bound the
    active-mask and score working set to ``O(Q * L)``.
    """
    if w_sink < 0 or w_nursery < 1 or k_max < 0 or admission_span < 0:
        raise ValueError("Require w_sink >= 0, w_nursery >= 1, and k_max >= 0")
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    if scores.ndim != 2:
        raise ValueError(f"scores must have shape [B, L], got {tuple(scores.shape)}")
    batch_size, length = scores.shape
    if admission_span > w_nursery:
        raise ValueError("admission_span must not exceed w_nursery")
    if not 0 <= query_start <= query_end <= length:
        raise ValueError("query range must satisfy 0 <= start <= end <= sequence length")

    thresholds = torch.as_tensor(
        threshold, dtype=torch.float32, device=scores.device
    ).detach().reshape(-1)
    if thresholds.numel() == 1:
        thresholds = thresholds.expand(batch_size)
    elif thresholds.numel() != batch_size:
        raise ValueError(f"threshold must be scalar or have {batch_size} elements")
    if ranked_indices is not None and tuple(ranked_indices.shape) != (batch_size, length):
        raise ValueError("ranked_indices must have shape [B, L]")

    query_count = query_end - query_start
    query_positions = torch.arange(
        query_start, query_end, device=scores.device
    ).view(1, query_count, 1)
    key_positions = torch.arange(length, device=scores.device).view(1, 1, length)
    sink_end = min(w_sink, length)
    sinks = (key_positions < sink_end) & (key_positions <= query_positions)
    nursery_start = torch.maximum(
        torch.full_like(query_positions, w_sink),
        query_positions - w_nursery + 1,
    )
    nursery = (key_positions >= nursery_start) & (key_positions <= query_positions)

    # With no tenured slots, router score ranking cannot change the active set.
    # Avoid sorting scores on dense paths.
    if k_max == 0:
        return sinks | nursery

    if ranked_indices is None:
        ranked_indices = torch.argsort(scores, dim=1, descending=True, stable=True)
    ranked_scores = scores.gather(1, ranked_indices)

    anchor_budget = k_max // (admission_span + 1)
    if anchor_budget > 0:
        base_eligible = (ranked_scores > thresholds[:, None]) & (
            ranked_indices >= w_sink
        )
        graduated = base_eligible[:, None, :] & (
            ranked_indices[:, None, :] <= query_positions - w_nursery
        )
        ranks = torch.cumsum(graduated.to(torch.int32), dim=-1, dtype=torch.int32)
        selected_sorted = graduated & (ranks <= anchor_budget)
        selected_anchors = torch.zeros(
            (batch_size, query_count, length), dtype=torch.bool, device=scores.device
        ).scatter(
            2,
            ranked_indices[:, None, :].expand(batch_size, query_count, length),
            selected_sorted,
        )
        tenured = selected_anchors
        for offset in range(1, admission_span + 1):
            if offset < length:
                tenured = tenured | torch.cat(
                    (
                        torch.zeros(
                            (batch_size, query_count, offset),
                            dtype=torch.bool,
                            device=scores.device,
                        ),
                        selected_anchors[:, :, :-offset],
                    ),
                    dim=-1,
                )
        tenured = tenured & (key_positions <= query_positions)
    else:
        tenured = torch.zeros(
            (batch_size, query_count, length), dtype=torch.bool, device=scores.device
        )
    return sinks | nursery | tenured


class ThreeZoneMemoryHierarchy:
    """Keep pinned sinks, a recent-token nursery, and a bounded tenured pool.

    Each batch row has an independent Zone-3 budget. ``get_active_kv`` pads
    rows to a common length and uses index ``-1`` for padding; callers must
    mask those slots before attention.
    """

    def __init__(
        self,
        w_sink: int = 4,
        w_nursery: int = 128,
        k_max: int = 2048,
        block_size: int = 16,
        head_dim: int = 128,
        num_heads: int = 4,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        admission_span: int = 0,
    ):
        if w_sink < 0 or w_nursery < 1 or k_max < 0 or admission_span < 0:
            raise ValueError("Require w_sink >= 0, w_nursery >= 1, and k_max >= 0")
        if admission_span > w_nursery:
            raise ValueError("admission_span must not exceed w_nursery for streaming admission")
        self.w_sink = w_sink
        self.w_nursery = w_nursery
        self.k_max = k_max
        self.admission_span = admission_span
        self.block_size = block_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.device = torch.device(device)
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        """Clear KV state and recurrent stationarity state."""
        self.batch_size = 1
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.sink_indices: Optional[torch.Tensor] = None
        self.nursery_k: Optional[torch.Tensor] = None
        self.nursery_v: Optional[torch.Tensor] = None
        self.nursery_indices: Optional[torch.Tensor] = None
        self.nursery_prominence: Optional[torch.Tensor] = None
        self.nursery_len = 0
        self.total_tokens_seen = 0

        # Stationarity state is carried alongside the per-layer KV cache.
        self.stationarity_mu: Optional[torch.Tensor] = None
        self.stationarity_var: Optional[torch.Tensor] = None

        # Entries are single-row tensors [1, H, 1, D] and [1, 1].
        self.zone3_k_blocks: List[torch.Tensor] = []
        self.zone3_v_blocks: List[torch.Tensor] = []
        self.zone3_indices: List[torch.Tensor] = []
        self.zone3_priorities: List[float] = []
        self.zone3_batch_ids: List[int] = []
        self.zone3_anchor_indices: List[int] = []

    @staticmethod
    def _scores_2d(scores: torch.Tensor, batch_size: int, length: int) -> torch.Tensor:
        if scores.ndim == 1:
            scores = scores.unsqueeze(0)
        if scores.ndim != 2 or scores.shape[1] != length:
            raise ValueError(f"scores must have shape [B, {length}], got {tuple(scores.shape)}")
        if scores.shape[0] == 1 and batch_size != 1:
            scores = scores.expand(batch_size, -1)
        if scores.shape[0] != batch_size:
            raise ValueError(f"scores batch {scores.shape[0]} does not match KV batch {batch_size}")
        return scores

    @staticmethod
    def _thresholds(threshold: Threshold, batch_size: int, device: torch.device) -> torch.Tensor:
        values = torch.as_tensor(threshold, dtype=torch.float32, device=device).detach().reshape(-1)
        if values.numel() == 1:
            return values.expand(batch_size)
        if values.numel() != batch_size:
            raise ValueError(f"threshold must be scalar or have {batch_size} elements")
        return values

    def prefill_sequence(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        prominence: torch.Tensor,
        threshold: Threshold = 0.5,
    ) -> None:
        """Initialize the hierarchy from K/V [B,H,L,D] and causal scores [B,L].

        Zone 1, Zone 2, and Zone 3 are disjoint. For short prompts the nursery
        starts immediately after the sinks. For long prompts it contains the
        most recent ``w_nursery`` non-sink positions.
        """
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError("k and v must have the same [B, H, L, D] shape")
        batch_size, heads, length, dim = k.shape
        scores = self._scores_2d(prominence, batch_size, length).to(device=k.device)
        thresholds = self._thresholds(threshold, batch_size, k.device)

        self.reset()
        self.batch_size = batch_size
        self.device = k.device
        self.dtype = k.dtype
        self.num_heads = heads
        self.head_dim = dim

        sink_len = min(self.w_sink, length)
        if sink_len:
            self.sink_k = k[:, :, :sink_len, :].clone()
            self.sink_v = v[:, :, :sink_len, :].clone()
            self.sink_indices = torch.arange(sink_len, device=k.device).expand(batch_size, -1)

        nursery_start = max(sink_len, length - self.w_nursery)
        if nursery_start < length:
            self.nursery_k = k[:, :, nursery_start:, :].clone()
            self.nursery_v = v[:, :, nursery_start:, :].clone()
            self.nursery_indices = torch.arange(nursery_start, length, device=k.device).expand(batch_size, -1)
            self.nursery_prominence = scores[:, nursery_start:].clone()
            self.nursery_len = length - nursery_start

        # A zero Zone-3 budget is an ordinary sliding-window cache. Avoid
        # synchronizing every graduated score to the host only to discard it.
        if self.k_max == 0:
            self.total_tokens_seen = length
            return

        for b in range(batch_size):
            if self.admission_span == 0:
                for t in range(sink_len, nursery_start):
                    score = float(scores[b, t].detach().item())
                    if score > float(thresholds[b].item()):
                        self._insert_zone3(
                            k[b : b + 1, :, t : t + 1, :].clone(),
                            v[b : b + 1, :, t : t + 1, :].clone(),
                            torch.tensor([[t]], device=k.device, dtype=torch.long),
                            priority=score,
                            batch_idx=b,
                        )
                continue

            anchor_budget = self.k_max // (self.admission_span + 1)
            if anchor_budget == 0:
                continue
            candidate = torch.arange(sink_len, nursery_start, device=k.device)
            candidate = candidate[scores[b, candidate] > thresholds[b]]
            if candidate.numel() == 0:
                continue
            ranked = candidate[torch.argsort(scores[b, candidate], descending=True, stable=True)]
            for anchor in ranked[:anchor_budget].tolist():
                priority = float(scores[b, anchor].detach().item())
                items = []
                for position in range(anchor, min(length, anchor + self.admission_span + 1)):
                    items.append((
                        k[b : b + 1, :, position : position + 1, :].clone(),
                        v[b : b + 1, :, position : position + 1, :].clone(),
                        torch.tensor([[position]], device=k.device, dtype=torch.long),
                    ))
                self._insert_zone3_group(items, priority=priority, anchor_idx=anchor, batch_idx=b)

        self.total_tokens_seen = length

    def step(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        prominence_t: torch.Tensor,
        threshold: Threshold = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append one token per row and return sorted, padded active K/V and indices."""
        if k_t.ndim != 4 or k_t.shape[2] != 1 or v_t.shape != k_t.shape:
            raise ValueError("k_t and v_t must have the same [B, H, 1, D] shape")
        batch_size, heads, _, dim = k_t.shape
        if self.total_tokens_seen == 0 and self.sink_k is None and self.nursery_k is None:
            self.batch_size = batch_size
            self.device = k_t.device
            self.dtype = k_t.dtype
            self.num_heads = heads
            self.head_dim = dim
        elif batch_size != self.batch_size:
            raise ValueError(f"cache batch {self.batch_size} does not match input batch {batch_size}")

        scores = self._scores_2d(prominence_t, batch_size, 1).to(device=k_t.device)
        thresholds = self._thresholds(threshold, batch_size, k_t.device)
        t = self.total_tokens_seen

        if t < self.w_sink:
            idx = torch.full((batch_size, 1), t, device=k_t.device, dtype=torch.long)
            self.sink_k = k_t if self.sink_k is None else torch.cat((self.sink_k, k_t), dim=2)
            self.sink_v = v_t if self.sink_v is None else torch.cat((self.sink_v, v_t), dim=2)
            self.sink_indices = idx if self.sink_indices is None else torch.cat((self.sink_indices, idx), dim=1)
        else:
            idx = torch.full((batch_size, 1), t, device=k_t.device, dtype=torch.long)
            self.nursery_k = k_t if self.nursery_k is None else torch.cat((self.nursery_k, k_t), dim=2)
            self.nursery_v = v_t if self.nursery_v is None else torch.cat((self.nursery_v, v_t), dim=2)
            self.nursery_indices = idx if self.nursery_indices is None else torch.cat((self.nursery_indices, idx), dim=1)
            self.nursery_prominence = scores if self.nursery_prominence is None else torch.cat((self.nursery_prominence, scores), dim=1)
            self.nursery_len += 1

            if self.nursery_len > self.w_nursery:
                grad_k, grad_v = self.nursery_k[:, :, :1, :], self.nursery_v[:, :, :1, :]
                grad_idx = self.nursery_indices[:, :1]
                grad_score = self.nursery_prominence[:, 0]
                self.nursery_k = self.nursery_k[:, :, 1:, :]
                self.nursery_v = self.nursery_v[:, :, 1:, :]
                self.nursery_indices = self.nursery_indices[:, 1:]
                self.nursery_prominence = self.nursery_prominence[:, 1:]
                self.nursery_len -= 1

                if self.k_max > 0:
                    for b in range(batch_size):
                        score = float(grad_score[b].detach().item())
                        if score > float(thresholds[b].item()):
                            anchor = int(grad_idx[b, 0].item())
                            if self.admission_span == 0:
                                self._insert_zone3(
                                    grad_k[b : b + 1], grad_v[b : b + 1], grad_idx[b : b + 1],
                                    priority=score, batch_idx=b,
                                )
                            else:
                                items = [(grad_k[b : b + 1], grad_v[b : b + 1], grad_idx[b : b + 1])]
                                for offset in range(1, self.admission_span + 1):
                                    successor = anchor + offset
                                    if self.nursery_indices is None or self.nursery_k is None or self.nursery_v is None:
                                        continue
                                    found = torch.nonzero(
                                        self.nursery_indices[b] == successor,
                                        as_tuple=False,
                                    ).flatten()
                                    if found.numel():
                                        slot = int(found[0].item())
                                        items.append((
                                            self.nursery_k[b : b + 1, :, slot : slot + 1, :],
                                            self.nursery_v[b : b + 1, :, slot : slot + 1, :],
                                            self.nursery_indices[b : b + 1, slot : slot + 1],
                                        ))
                                self._insert_zone3_group(
                                    items, priority=score, anchor_idx=anchor, batch_idx=b
                                )

        self.total_tokens_seen += 1
        return self.get_active_kv()

    def _insert_zone3(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        priority: float,
        batch_idx: int,
    ) -> None:
        """Insert into that row's bounded pool, replacing its weakest priority."""
        if self.k_max == 0:
            return
        row_slots = [i for i, row in enumerate(self.zone3_batch_ids) if row == batch_idx]
        if len(row_slots) < self.k_max:
            self.zone3_k_blocks.append(k)
            self.zone3_v_blocks.append(v)
            self.zone3_indices.append(indices)
            self.zone3_priorities.append(priority)
            self.zone3_batch_ids.append(batch_idx)
            self.zone3_anchor_indices.append(int(indices[0, 0].item()))
            return
        weakest = min(row_slots, key=self.zone3_priorities.__getitem__)
        if priority > self.zone3_priorities[weakest]:
            self.zone3_k_blocks[weakest] = k
            self.zone3_v_blocks[weakest] = v
            self.zone3_indices[weakest] = indices
            self.zone3_priorities[weakest] = priority
            self.zone3_anchor_indices[weakest] = int(indices[0, 0].item())

    def _insert_zone3_group(
        self,
        items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        priority: float,
        anchor_idx: int,
        batch_idx: int,
    ) -> None:
        """Admit or replace one anchor and its following-token span atomically."""
        if self.k_max == 0 or not items:
            return
        group_budget = self.k_max // (self.admission_span + 1)
        if group_budget == 0:
            return
        existing = [
            slot for slot, (row, anchor) in enumerate(
                zip(self.zone3_batch_ids, self.zone3_anchor_indices)
            ) if row == batch_idx and anchor == anchor_idx
        ]
        if existing:
            return
        row_groups: Dict[int, List[int]] = {}
        for slot, (row, anchor) in enumerate(
            zip(self.zone3_batch_ids, self.zone3_anchor_indices)
        ):
            if row == batch_idx:
                row_groups.setdefault(anchor, []).append(slot)
        if len(row_groups) >= group_budget:
            weakest_anchor = min(
                row_groups,
                key=lambda anchor: self.zone3_priorities[row_groups[anchor][0]],
            )
            weakest_priority = self.zone3_priorities[row_groups[weakest_anchor][0]]
            if priority <= weakest_priority:
                return
            remove = set(row_groups[weakest_anchor])
            keep = [slot for slot in range(len(self.zone3_batch_ids)) if slot not in remove]
            self.zone3_k_blocks = [self.zone3_k_blocks[i] for i in keep]
            self.zone3_v_blocks = [self.zone3_v_blocks[i] for i in keep]
            self.zone3_indices = [self.zone3_indices[i] for i in keep]
            self.zone3_priorities = [self.zone3_priorities[i] for i in keep]
            self.zone3_batch_ids = [self.zone3_batch_ids[i] for i in keep]
            self.zone3_anchor_indices = [self.zone3_anchor_indices[i] for i in keep]

        for key, value, index in items[: self.admission_span + 1]:
            self.zone3_k_blocks.append(key)
            self.zone3_v_blocks.append(value)
            self.zone3_indices.append(index)
            self.zone3_priorities.append(priority)
            self.zone3_batch_ids.append(batch_idx)
            self.zone3_anchor_indices.append(anchor_idx)

    def get_active_token_counts(self) -> torch.Tensor:
        """Return unique active KV counts separately for each batch row."""
        counts = torch.zeros((self.batch_size,), device=self.device, dtype=torch.long)
        for batch_idx in range(self.batch_size):
            active = set()
            if self.sink_indices is not None:
                active.update(self.sink_indices[batch_idx].tolist())
            if self.nursery_indices is not None:
                active.update(self.nursery_indices[batch_idx].tolist())
            for index, row in zip(self.zone3_indices, self.zone3_batch_ids):
                if row == batch_idx:
                    active.add(int(index[0, 0].item()))
            counts[batch_idx] = len(active)
        return counts

    def get_active_token_count(self) -> int:
        """Return the largest per-row active count for legacy scalar telemetry."""
        return int(self.get_active_token_counts().max().item()) if self.batch_size else 0

    def get_active_kv(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return chronological active KV; padded slots have index ``-1``."""
        rows_k: List[torch.Tensor] = []
        rows_v: List[torch.Tensor] = []
        rows_i: List[torch.Tensor] = []

        for b in range(self.batch_size):
            k_parts: List[torch.Tensor] = []
            v_parts: List[torch.Tensor] = []
            idx_parts: List[torch.Tensor] = []
            if self.sink_k is not None and self.sink_indices is not None:
                k_parts.append(self.sink_k[b : b + 1])
                v_parts.append(self.sink_v[b : b + 1])
                idx_parts.append(self.sink_indices[b : b + 1])
            for slot, row in enumerate(self.zone3_batch_ids):
                if row == b:
                    k_parts.append(self.zone3_k_blocks[slot])
                    v_parts.append(self.zone3_v_blocks[slot])
                    idx_parts.append(self.zone3_indices[slot])
            if self.nursery_k is not None and self.nursery_indices is not None:
                k_parts.append(self.nursery_k[b : b + 1])
                v_parts.append(self.nursery_v[b : b + 1])
                idx_parts.append(self.nursery_indices[b : b + 1])

            if not k_parts:
                rows_k.append(torch.empty((1, self.num_heads, 0, self.head_dim), device=self.device, dtype=self.dtype))
                rows_v.append(torch.empty((1, self.num_heads, 0, self.head_dim), device=self.device, dtype=self.dtype))
                rows_i.append(torch.empty((1, 0), device=self.device, dtype=torch.long))
                continue

            all_k = torch.cat(k_parts, dim=2)
            all_v = torch.cat(v_parts, dim=2)
            all_idx = torch.cat(idx_parts, dim=1)[0]
            order = torch.argsort(all_idx)
            sorted_idx = all_idx[order]
            keep = torch.ones_like(sorted_idx, dtype=torch.bool)
            if sorted_idx.numel() > 1:
                keep[1:] = sorted_idx[1:] != sorted_idx[:-1]
            order = order[keep]
            rows_k.append(all_k[:, :, order, :])
            rows_v.append(all_v[:, :, order, :])
            rows_i.append(sorted_idx[keep].unsqueeze(0))

        max_len = max((row.shape[2] for row in rows_k), default=0)
        if max_len == 0:
            return (
                torch.empty((self.batch_size, self.num_heads, 0, self.head_dim), device=self.device, dtype=self.dtype),
                torch.empty((self.batch_size, self.num_heads, 0, self.head_dim), device=self.device, dtype=self.dtype),
                torch.empty((self.batch_size, 0), device=self.device, dtype=torch.long),
            )

        padded_k, padded_v, padded_i = [], [], []
        for row_k, row_v, row_i in zip(rows_k, rows_v, rows_i):
            pad = max_len - row_k.shape[2]
            if pad:
                row_k = torch.cat((row_k, torch.zeros((1, self.num_heads, pad, self.head_dim), device=self.device, dtype=self.dtype)), dim=2)
                row_v = torch.cat((row_v, torch.zeros((1, self.num_heads, pad, self.head_dim), device=self.device, dtype=self.dtype)), dim=2)
                row_i = torch.cat((row_i, torch.full((1, pad), -1, device=self.device, dtype=torch.long)), dim=1)
            padded_k.append(row_k)
            padded_v.append(row_v)
            padded_i.append(row_i)
        return torch.cat(padded_k), torch.cat(padded_v), torch.cat(padded_i)


class LayerWiseThreeZoneCacheManager:
    """Own one independent cache for each full-attention layer."""

    def __init__(self, full_attn_indices: List[int], **cache_kwargs):
        self.full_attn_indices = full_attn_indices
        self.layer_caches: Dict[int, ThreeZoneMemoryHierarchy] = {
            idx: ThreeZoneMemoryHierarchy(**cache_kwargs) for idx in full_attn_indices
        }

    def get_layer_cache(self, layer_idx: int) -> ThreeZoneMemoryHierarchy:
        if layer_idx not in self.layer_caches:
            raise KeyError(f"Layer {layer_idx} is not an Eidetic full-attention layer.")
        return self.layer_caches[layer_idx]

    def reset_all(self) -> None:
        for cache in self.layer_caches.values():
            cache.reset()

    def get_total_active_tokens(self) -> int:
        return sum(cache.get_active_token_count() for cache in self.layer_caches.values())
