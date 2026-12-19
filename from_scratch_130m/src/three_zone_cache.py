"""Static-slab cache for the 130M PyTorch reference model.

The generic cache in ``stateroute.core`` remains the compact, chronological
reference implementation. This adapter keeps the same policy while returning
fixed-shape K/V slabs to the model's decode attention path. Zone-3 anchor
ownership is separate from unique token storage, so overlapping successor
spans are retained once and released only when their final anchor is evicted.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy


class ThreeZoneMemoryHierarchy130M(ThreeZoneMemoryHierarchy):
    """Fixed-shape KV slabs with exact bounded top-k anchor routing.

    ``step_static`` is the fast path used by the model. ``step`` and
    ``get_active_kv`` retain the compact chronological API for diagnostics and
    existing callers.
    """

    def __init__(
        self,
        w_sink: int = 4,
        w_nursery: int = 128,
        k_max: int = 1024,
        block_size: int = 16,
        head_dim: int = 64,
        num_heads: int = 12,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        admission_span: int = 0,
    ) -> None:
        super().__init__(
            w_sink=w_sink,
            w_nursery=w_nursery,
            k_max=k_max,
            block_size=block_size,
            head_dim=head_dim,
            num_heads=num_heads,
            device=device,
            dtype=dtype,
            admission_span=admission_span,
        )

    def reset(self) -> None:
        """Clear cache and predictive-normalizer state, preserving its config."""
        self.batch_size = 1
        self.device = torch.device(self.device)
        self.total_tokens_seen = 0
        self.stationarity_mu: Optional[torch.Tensor] = None
        self.stationarity_var: Optional[torch.Tensor] = None
        self.nursery_len = 0
        self._allocate(
            batch_size=1,
            heads=self.num_heads,
            head_dim=self.head_dim,
            device=self.device,
            dtype=self.dtype,
        )

    @property
    def anchor_budget(self) -> int:
        return self.k_max // (self.admission_span + 1)

    @property
    def slot_count(self) -> int:
        return self.w_sink + self.w_nursery + self.k_max

    def _allocate(
        self,
        *,
        batch_size: int,
        heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = batch_size
        self.num_heads = heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        self.k_slab = torch.zeros(
            (batch_size, heads, self.slot_count, head_dim), device=device, dtype=dtype
        )
        self.v_slab = torch.zeros_like(self.k_slab)
        self.index_slab = torch.full(
            (batch_size, self.slot_count), -1, device=device, dtype=torch.long
        )
        self.prominence_ring = torch.zeros(
            (batch_size, self.w_nursery), device=device, dtype=torch.float32
        )
        self.anchor_pos = torch.full(
            (batch_size, self.anchor_budget), -1, device=device, dtype=torch.long
        )
        self.anchor_scores = torch.full(
            (batch_size, self.anchor_budget),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        )
        self.token_pos = torch.full(
            (batch_size, self.k_max), -1, device=device, dtype=torch.long
        )
        self.token_refcount = torch.zeros(
            (batch_size, self.k_max), device=device, dtype=torch.long
        )

        self.sink_k = self.k_slab[:, :, : self.w_sink, :]
        self.sink_v = self.v_slab[:, :, : self.w_sink, :]
        self.sink_indices = self.index_slab[:, : self.w_sink]
        nursery_start = self.w_sink
        nursery_end = nursery_start + self.w_nursery
        self.nursery_k = self.k_slab[:, :, nursery_start:nursery_end, :]
        self.nursery_v = self.v_slab[:, :, nursery_start:nursery_end, :]
        self._nursery_ring_indices = self.index_slab[:, nursery_start:nursery_end]
        self.nursery_prominence = self.prominence_ring
        self.zone3_k_slab = self.k_slab[:, :, nursery_end:, :]
        self.zone3_v_slab = self.v_slab[:, :, nursery_end:, :]
        self.zone3_active_indices = self.index_slab[:, nursery_end:]
        self._refresh_zone3_visibility()

    @property
    def zone3_indices(self) -> List[torch.Tensor]:
        """Compatibility view: one ``[1,1]`` tensor per unique retained token."""
        positions = self.token_pos.detach().cpu().tolist()
        refs = self.token_refcount.detach().cpu().tolist()
        return [
            torch.tensor([[position]], device=self.device, dtype=torch.long)
            for row_pos, row_refs in zip(positions, refs)
            for position, refcount in zip(row_pos, row_refs)
            if position >= 0 and refcount > 0
        ]

    @property
    def zone3_anchor_indices(self) -> List[int]:
        positions = self.anchor_pos.detach().cpu().tolist()
        return [position for row in positions for position in row if position >= 0]

    @property
    def zone3_priorities(self) -> List[float]:
        positions = self.anchor_pos.detach().cpu().tolist()
        scores = self.anchor_scores.detach().cpu().tolist()
        return [
            score
            for row_pos, row_scores in zip(positions, scores)
            for position, score in zip(row_pos, row_scores)
            if position >= 0
        ]

    @property
    def zone3_batch_ids(self) -> List[int]:
        positions = self.token_pos.detach().cpu().tolist()
        refs = self.token_refcount.detach().cpu().tolist()
        return [
            row
            for row, (row_pos, row_refs) in enumerate(zip(positions, refs))
            for position, refcount in zip(row_pos, row_refs)
            if position >= 0 and refcount > 0
        ]

    @property
    def nursery_indices(self) -> torch.Tensor:
        """Compact chronological compatibility view of the nursery positions."""
        count = min(self.nursery_len, self.w_nursery)
        if count == 0:
            return torch.empty((self.batch_size, 0), device=self.device, dtype=torch.long)
        rows = [
            torch.sort(row[row >= 0]).values[:count]
            for row in self._nursery_ring_indices
        ]
        return torch.stack(rows, dim=0)

    @property
    def zone3_k_blocks(self) -> List[torch.Tensor]:
        return self._compat_zone3_blocks(self.k_slab)

    @property
    def zone3_v_blocks(self) -> List[torch.Tensor]:
        return self._compat_zone3_blocks(self.v_slab)

    def _compat_zone3_blocks(self, slab: torch.Tensor) -> List[torch.Tensor]:
        positions = self.token_pos.detach().cpu().tolist()
        refs = self.token_refcount.detach().cpu().tolist()
        start = self.w_sink + self.w_nursery
        return [
            slab[row : row + 1, :, start + slot : start + slot + 1, :]
            for row, (row_pos, row_refs) in enumerate(zip(positions, refs))
            for slot, (position, refcount) in enumerate(zip(row_pos, row_refs))
            if position >= 0 and refcount > 0
        ]

    def _refresh_zone3_visibility(self) -> None:
        """Mask Zone-3 copies still present in the nursery ring."""
        if self.k_max == 0:
            return
        overlaps_nursery = (
            (self.token_pos[:, :, None] == self._nursery_ring_indices[:, None, :])
            & (self._nursery_ring_indices[:, None, :] >= 0)
            & (self.token_pos[:, :, None] >= 0)
        ).any(dim=-1)
        visible = (self.token_refcount > 0) & (self.token_pos >= 0) & ~overlaps_nursery
        self.zone3_active_indices.copy_(torch.where(visible, self.token_pos, -1))

    def get_attention_kv(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the fixed-size slab and validity indices for model attention."""
        return self.k_slab, self.v_slab, self.index_slab

    def get_active_token_counts(self) -> torch.Tensor:
        """Count unique live tokens, excluding retained copies shadowed by nursery."""
        return (self.index_slab >= 0).sum(dim=1)

    def get_active_kv(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return active K/V compacted and sorted for the legacy diagnostic API."""
        keys, values, indices = self.get_attention_kv()
        rows_k: List[torch.Tensor] = []
        rows_v: List[torch.Tensor] = []
        rows_i: List[torch.Tensor] = []
        for batch_index in range(self.batch_size):
            live = indices[batch_index] >= 0
            positions = indices[batch_index, live]
            order = torch.argsort(positions, stable=True)
            rows_k.append(keys[batch_index : batch_index + 1, :, live, :][:, :, order, :])
            rows_v.append(values[batch_index : batch_index + 1, :, live, :][:, :, order, :])
            rows_i.append(positions[order].unsqueeze(0))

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
        return torch.cat(padded_k, dim=0), torch.cat(padded_v, dim=0), torch.cat(padded_i, dim=0)

    def _initialize_zone3_from_prefill(
        self, keys: torch.Tensor, values: torch.Tensor, scores: torch.Tensor, thresholds: torch.Tensor,
        nursery_start: int,
    ) -> None:
        budget = self.anchor_budget
        length = scores.shape[1]
        if budget == 0 or nursery_start <= self.w_sink or length == 0:
            return

        positions = torch.arange(length, device=self.device, dtype=torch.long).view(1, -1)
        eligible = (
            (positions >= self.w_sink)
            & (positions < nursery_start)
            & (scores > thresholds[:, None])
        )
        ranked_scores = torch.where(eligible, scores, torch.full_like(scores, float("-inf")))
        ranked = torch.argsort(ranked_scores, dim=1, descending=True, stable=True)
        anchor_count = min(budget, length)
        selected = ranked[:, :anchor_count]
        selected_scores = scores.gather(1, selected)
        selected_valid = (
            (selected >= self.w_sink)
            & (selected < nursery_start)
            & (selected_scores > thresholds[:, None])
        )
        self.anchor_pos[:, :anchor_count].copy_(torch.where(selected_valid, selected, -1))
        self.anchor_scores[:, :anchor_count].copy_(
            torch.where(selected_valid, selected_scores, float("-inf"))
        )

        span_size = self.admission_span + 1
        group_positions = self.anchor_pos[:, :, None] + torch.arange(
            span_size, device=self.device, dtype=torch.long
        ).view(1, 1, -1)
        group_valid = (self.anchor_pos[:, :, None] >= 0).expand_as(group_positions)
        flat_positions = group_positions.reshape(self.batch_size, -1)
        flat_valid = group_valid.reshape(self.batch_size, -1)
        item_count = flat_positions.shape[1]

        item_i = torch.arange(item_count, device=self.device).view(1, item_count, 1)
        item_j = torch.arange(item_count, device=self.device).view(1, 1, item_count)
        earlier = item_j < item_i
        same_prior = (
            (flat_positions[:, :, None] == flat_positions[:, None, :])
            & flat_valid[:, None, :]
            & earlier
        ).any(dim=-1)
        unique = flat_valid & ~same_prior
        ranks = unique.to(torch.long).cumsum(dim=1) - 1
        safe_ranks = ranks.clamp_min(0)
        unique_hot = F.one_hot(safe_ranks, num_classes=self.k_max).to(torch.float32)
        unique_hot = unique_hot * unique.unsqueeze(-1)
        owner_hot = F.one_hot(safe_ranks, num_classes=self.k_max).to(torch.float32)
        owner_hot = owner_hot * flat_valid.unsqueeze(-1)

        slot_live = unique_hot.sum(dim=1) > 0
        position_values = (unique_hot.transpose(1, 2) * flat_positions[:, None, :].to(torch.float32)).sum(dim=-1)
        self.token_pos.copy_(torch.where(slot_live, position_values.to(torch.long), -1))
        self.token_refcount.copy_(owner_hot.sum(dim=1).to(torch.long))

        safe_source = flat_positions.clamp(min=0, max=length - 1)
        gather_index = safe_source[:, None, :, None].expand(
            self.batch_size, self.num_heads, item_count, self.head_dim
        )
        source_k = keys.gather(2, gather_index).permute(0, 2, 1, 3).reshape(
            self.batch_size, item_count, self.num_heads * self.head_dim
        )
        source_v = values.gather(2, gather_index).permute(0, 2, 1, 3).reshape(
            self.batch_size, item_count, self.num_heads * self.head_dim
        )
        projection = unique_hot.transpose(1, 2).to(dtype=keys.dtype)
        zone3_k = torch.bmm(projection, source_k).reshape(
            self.batch_size, self.k_max, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)
        zone3_v = torch.bmm(projection, source_v).reshape(
            self.batch_size, self.k_max, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)
        self.zone3_k_slab.copy_(zone3_k)
        self.zone3_v_slab.copy_(zone3_v)
        self._refresh_zone3_visibility()

    def prefill_sequence(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        prominence: torch.Tensor,
        norm: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
    ) -> None:
        """Initialize fixed slots from a prompt using the exact top-k policy."""
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError("k and v must have the same [B, H, L, D] shape")
        batch_size, heads, length, head_dim = k.shape
        scores = self._scores_2d(prominence, batch_size, length).to(device=k.device, dtype=torch.float32)
        thresholds = self._thresholds(threshold, batch_size, k.device)
        self.reset()
        self._allocate(
            batch_size=batch_size,
            heads=heads,
            head_dim=head_dim,
            device=k.device,
            dtype=k.dtype,
        )

        sink_len = min(self.w_sink, length)
        if sink_len:
            self.k_slab[:, :, :sink_len, :].copy_(k[:, :, :sink_len, :])
            self.v_slab[:, :, :sink_len, :].copy_(v[:, :, :sink_len, :])
            self.sink_indices[:, :sink_len] = torch.arange(
                sink_len, device=k.device, dtype=torch.long
            ).expand(batch_size, -1)

        nursery_start = max(sink_len, length - self.w_nursery)
        if nursery_start < length:
            source_positions = torch.arange(nursery_start, length, device=k.device, dtype=torch.long)
            ring_positions = (source_positions - self.w_sink).remainder(self.w_nursery)
            destination = self.w_sink + ring_positions
            self.k_slab.index_copy_(2, destination, k.index_select(2, source_positions))
            self.v_slab.index_copy_(2, destination, v.index_select(2, source_positions))
            self._nursery_ring_indices[:, ring_positions] = source_positions.expand(batch_size, -1)
            self.prominence_ring.scatter_(
                1,
                ring_positions.expand(batch_size, -1),
                scores.index_select(1, source_positions),
            )
            self.nursery_len = length - nursery_start

        self._initialize_zone3_from_prefill(k, v, scores, thresholds, nursery_start)
        self.total_tokens_seen = length
        self._refresh_zone3_visibility()

    def _route_graduated_anchor(
        self,
        position: int,
        score: torch.Tensor,
        anchor_k: torch.Tensor,
        anchor_v: torch.Tensor,
        thresholds: torch.Tensor,
    ) -> None:
        budget = self.anchor_budget
        if budget == 0:
            return
        anchor_position = torch.full(
            (self.batch_size,), position, device=self.device, dtype=torch.long
        )

        empty = self.anchor_pos < 0
        empty_exists = empty.any(dim=1)
        weakest_score = self.anchor_scores.min(dim=1).values
        weakest_tie = self.anchor_scores == weakest_score[:, None]
        latest_weak_position = torch.where(
            weakest_tie, self.anchor_pos, -1
        ).max(dim=1).values
        tie_slot = (
            weakest_tie & (self.anchor_pos == latest_weak_position[:, None])
        ).to(torch.long).argmax(dim=1)
        empty_slot = empty.to(torch.long).argmax(dim=1)
        anchor_slot = torch.where(empty_exists, empty_slot, tie_slot)
        current_worst_score = self.anchor_scores.gather(1, anchor_slot[:, None]).squeeze(1)
        admit = (score > thresholds) & (empty_exists | (score > current_worst_score))
        evicted_anchor = self.anchor_pos.gather(1, anchor_slot[:, None]).squeeze(1)
        evict = admit & (evicted_anchor >= 0)
        span_size = self.admission_span + 1

        # Release each old ownership claim. A shared token remains allocated
        # until its refcount falls to zero.
        for offset in range(span_size):
            old_position = evicted_anchor + offset
            matching = (self.token_pos == old_position[:, None]) & (self.token_refcount > 0)
            found = matching.any(dim=1)
            token_slot = matching.to(torch.long).argmax(dim=1)
            old_ref = self.token_refcount.gather(1, token_slot[:, None]).squeeze(1)
            decrement = evict & found
            next_ref = torch.where(decrement, old_ref - 1, old_ref)
            self.token_refcount.scatter_(1, token_slot[:, None], next_ref[:, None])
            old_token_position = self.token_pos.gather(1, token_slot[:, None]).squeeze(1)
            clear = decrement & (old_ref == 1)
            self.token_pos.scatter_(
                1,
                token_slot[:, None],
                torch.where(clear, -1, old_token_position)[:, None],
            )

        old_slot_position = self.anchor_pos.gather(1, anchor_slot[:, None]).squeeze(1)
        old_slot_score = self.anchor_scores.gather(1, anchor_slot[:, None]).squeeze(1)
        self.anchor_pos.scatter_(
            1, anchor_slot[:, None], torch.where(admit, anchor_position, old_slot_position)[:, None]
        )
        self.anchor_scores.scatter_(
            1, anchor_slot[:, None], torch.where(admit, score, old_slot_score)[:, None]
        )

        for offset in range(span_size):
            token_position = anchor_position + offset
            matching = (self.token_pos == token_position[:, None]) & (self.token_refcount > 0)
            already_owned = matching.any(dim=1)
            matched_slot = matching.to(torch.long).argmax(dim=1)
            free_slot = (self.token_refcount == 0).to(torch.long).argmax(dim=1)
            token_slot = torch.where(already_owned, matched_slot, free_slot)
            current_ref = self.token_refcount.gather(1, token_slot[:, None]).squeeze(1)
            self.token_refcount.scatter_(
                1,
                token_slot[:, None],
                torch.where(admit, current_ref + 1, current_ref)[:, None],
            )
            old_position = self.token_pos.gather(1, token_slot[:, None]).squeeze(1)
            allocate = admit & ~already_owned
            self.token_pos.scatter_(
                1,
                token_slot[:, None],
                torch.where(allocate, token_position, old_position)[:, None],
            )

            if offset == 0:
                source_k, source_v = anchor_k, anchor_v
            else:
                source_ring_slot = self.w_sink + (
                    (token_position - self.w_sink).remainder(self.w_nursery)
                )
                source_index = source_ring_slot[:, None, None, None].expand(
                    self.batch_size, self.num_heads, 1, self.head_dim
                )
                source_k = self.k_slab.gather(2, source_index)
                source_v = self.v_slab.gather(2, source_index)

            destination_slot = self.w_sink + self.w_nursery + token_slot
            destination_index = destination_slot[:, None, None, None].expand(
                self.batch_size, self.num_heads, 1, self.head_dim
            )
            old_k = self.k_slab.gather(2, destination_index)
            old_v = self.v_slab.gather(2, destination_index)
            self.k_slab.scatter_(
                2, destination_index,
                torch.where(allocate[:, None, None, None], source_k, old_k),
            )
            self.v_slab.scatter_(
                2, destination_index,
                torch.where(allocate[:, None, None, None], source_v, old_v),
            )

        self._refresh_zone3_visibility()

    def _append_one(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        prominence_t: torch.Tensor,
        threshold: float,
    ) -> None:
        if k_t.ndim != 4 or k_t.shape[2] != 1 or v_t.shape != k_t.shape:
            raise ValueError("k_t and v_t must have the same [B, H, 1, D] shape")
        batch_size, heads, _, head_dim = k_t.shape
        if batch_size != self.batch_size or heads != self.num_heads or head_dim != self.head_dim:
            if self.total_tokens_seen != 0:
                raise ValueError("cache dimensions cannot change after tokens have been appended")
            self._allocate(
                batch_size=batch_size,
                heads=heads,
                head_dim=head_dim,
                device=k_t.device,
                dtype=k_t.dtype,
            )

        scores = self._scores_2d(prominence_t, batch_size, 1).to(device=k_t.device, dtype=torch.float32)
        thresholds = self._thresholds(threshold, batch_size, k_t.device)
        position = self.total_tokens_seen
        graduated_score = graduated_k = graduated_v = None
        if position >= self.w_sink + self.w_nursery and self.anchor_budget > 0:
            graduated_position = position - self.w_nursery
            graduated_slot = self.w_sink + (
                (graduated_position - self.w_sink) % self.w_nursery
            )
            graduated_index = torch.full(
                (batch_size, 1, 1, 1), graduated_slot, device=k_t.device, dtype=torch.long
            ).expand(batch_size, heads, 1, head_dim)
            # Snapshot the outgoing nursery token before its ring slot is
            # overwritten by the arriving token at the same modulo position.
            graduated_k = self.k_slab.gather(2, graduated_index).clone()
            graduated_v = self.v_slab.gather(2, graduated_index).clone()
            graduated_score = self.prominence_ring.gather(
                1,
                torch.full(
                    (batch_size, 1), graduated_slot - self.w_sink,
                    device=k_t.device, dtype=torch.long,
                ),
            ).squeeze(1)

        if position < self.w_sink:
            self.k_slab[:, :, position : position + 1, :].copy_(k_t)
            self.v_slab[:, :, position : position + 1, :].copy_(v_t)
            self.sink_indices[:, position] = position
        else:
            ring_slot = self.w_sink + (
                (position - self.w_sink) % self.w_nursery
            )
            ring_index = ring_slot - self.w_sink
            self.k_slab[:, :, ring_slot : ring_slot + 1, :].copy_(k_t)
            self.v_slab[:, :, ring_slot : ring_slot + 1, :].copy_(v_t)
            self._nursery_ring_indices[:, ring_index] = position
            self.prominence_ring[:, ring_index] = scores[:, 0]
            self.nursery_len = min(self.w_nursery, self.nursery_len + 1)

        if graduated_score is not None:
            self._route_graduated_anchor(
                position - self.w_nursery,
                graduated_score,
                graduated_k,
                graduated_v,
                thresholds,
            )
        self.total_tokens_seen += 1
        self._refresh_zone3_visibility()

    def step_static(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        prominence_t: torch.Tensor,
        norm_t: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append one token and return fixed-size K/V slabs for attention."""
        self._append_one(k_t, v_t, prominence_t, threshold)
        return self.get_attention_kv()

    def step(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        prominence_t: torch.Tensor,
        norm_t: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append one token and return compact chronological active K/V."""
        self._append_one(k_t, v_t, prominence_t, threshold)
        return self.get_active_kv()


class LayerWiseThreeZoneCacheManager130M:
    """Own one independent 130M cache for each model layer."""

    def __init__(self, num_layers: int = 12, **cache_kwargs):
        self.num_layers = num_layers
        self.layer_caches: Dict[int, ThreeZoneMemoryHierarchy130M] = {
            idx: ThreeZoneMemoryHierarchy130M(**cache_kwargs) for idx in range(num_layers)
        }

    def get_layer_cache(self, layer_idx: int) -> ThreeZoneMemoryHierarchy130M:
        if layer_idx not in self.layer_caches:
            raise KeyError(f"Layer {layer_idx} does not exist (num_layers={self.num_layers}).")
        return self.layer_caches[layer_idx]

    def reset_all(self) -> None:
        for cache in self.layer_caches.values():
            cache.reset()

    def get_total_active_tokens(self) -> int:
        return sum(cache.get_active_token_count() for cache in self.layer_caches.values())
