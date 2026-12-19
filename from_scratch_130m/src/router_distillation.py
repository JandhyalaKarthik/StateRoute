"""PyTorch helpers for dense-teacher Zone-3 router distillation."""

from typing import Sequence

import torch
import torch.nn.functional as F


def dense_attention_importance(
    attention_weights: torch.Tensor,
    *,
    w_sink: int,
    w_nursery: int,
    query_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Aggregate dense teacher attention into causal key-importance scores.

    ``attention_weights`` is ``[B, H, Q, K]`` in original token order. A
    graduated key receives the maximum attention mass assigned by any head
    and any query at least ``w_nursery`` positions later. The result is
    detached from the teacher graph and has shape ``[B, K]``.
    """
    if attention_weights.ndim != 4:
        raise ValueError("attention_weights must have shape [B, H, Q, K]")
    if w_sink < 0 or w_nursery < 1:
        raise ValueError("require w_sink >= 0 and w_nursery >= 1")
    batch, _heads, query_len, key_len = attention_weights.shape
    if query_positions is None:
        if query_len != key_len:
            raise ValueError("query_positions is required for a subset of query rows")
        query_positions = torch.arange(query_len, device=attention_weights.device)
    else:
        query_positions = torch.as_tensor(
            query_positions, device=attention_weights.device, dtype=torch.long
        )
        if query_positions.ndim != 1 or query_positions.numel() != query_len:
            raise ValueError("query_positions must contain one original position per query row")
    query = query_positions.view(1, 1, query_len, 1)
    key = torch.arange(key_len, device=attention_weights.device).view(1, 1, 1, key_len)
    graduated = (key >= w_sink) & (query >= key + w_nursery)
    eligible_weights = torch.where(graduated, attention_weights, 0.0)
    max_by_head = eligible_weights.amax(dim=1)
    importance = max_by_head.amax(dim=1)
    eligible_key = (torch.arange(key_len, device=attention_weights.device) >= w_sink) & (
        query_positions.view(-1, 1) >= torch.arange(key_len, device=attention_weights.device).view(1, -1) + w_nursery
    ).any(dim=0)
    return torch.where(eligible_key.view(1, key_len), importance, 0.0).detach()


def dense_attention_importance_from_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    w_sink: int,
    w_nursery: int,
    query_positions: torch.Tensor | None = None,
    query_chunk_size: int = 128,
) -> torch.Tensor:
    """Extract dense-teacher key importance without retaining an ``L x L`` map.

    ``query`` and ``key`` use ``[B, H, L, D]`` layout and must already include
    any positional transform (such as RoPE) used by the teacher. When
    ``query_positions`` is omitted, every query row is processed in chunks,
    yielding the same max-over-heads-and-future-queries target as
    :func:`dense_attention_importance`, with peak score storage
    ``O(B * H * query_chunk_size * L)``. Supplying fewer positions reduces
    memory further but approximates the target by taking the maximum over
    only those sampled query rows.
    """
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("query and key must have shape [B, H, L, D]")
    if query.shape[0] != key.shape[0] or query.shape[-2] != key.shape[-2]:
        raise ValueError("query and key must share batch and sequence dimensions")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key head dimensions must match")
    if query.shape[1] % key.shape[1] != 0:
        raise ValueError("query heads must be divisible by key heads")
    if w_sink < 0 or w_nursery < 1:
        raise ValueError("require w_sink >= 0 and w_nursery >= 1")
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")

    batch, query_heads, length, head_dim = query.shape
    if key.shape[1] != query_heads:
        key = key.repeat_interleave(query_heads // key.shape[1], dim=1)
    if query_positions is None:
        positions = torch.arange(length, device=query.device)
    else:
        positions = torch.as_tensor(query_positions, device=query.device, dtype=torch.long)
        if positions.ndim != 1:
            raise ValueError("query_positions must be a one-dimensional index list")
        if positions.numel() and (positions.min() < 0 or positions.max() >= length):
            raise ValueError("query_positions contains an out-of-range index")

    key_positions = torch.arange(length, device=query.device).view(1, 1, 1, length)
    importance = torch.zeros((batch, length), device=query.device, dtype=query.dtype)
    scale = head_dim ** -0.5
    for position_chunk in positions.split(query_chunk_size):
        if position_chunk.numel() == 0:
            continue
        query_chunk = query.index_select(-2, position_chunk)
        scores = torch.matmul(query_chunk, key.transpose(-1, -2)) * scale
        query_pos = position_chunk.view(1, 1, -1, 1)
        causal = key_positions <= query_pos
        scores = scores.masked_fill(~causal, float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        graduated = (
            (key_positions >= w_sink)
            & (query_pos >= key_positions + w_nursery)
        )
        chunk_importance = torch.where(
            graduated, attention, 0.0
        ).amax(dim=2).amax(dim=1)
        importance = torch.maximum(importance, chunk_importance)

    eligible_key = (
        (torch.arange(length, device=query.device) >= w_sink)
        & (torch.arange(length, device=query.device) + w_nursery < length)
    )
    return torch.where(eligible_key.view(1, length), importance, 0.0).detach()


def soft_kl_router_loss(
    student_aux: Sequence[dict],
    teacher_targets: Sequence[torch.Tensor],
    *,
    w_sink: int,
    w_nursery: int,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    """Match student router score distributions to frozen dense-teacher targets."""
    if len(student_aux) != len(teacher_targets):
        raise ValueError("student_aux and teacher_targets must have equal lengths")
    if not student_aux:
        raise ValueError("at least one layer is required")
    if student_temperature <= 0 or teacher_temperature <= 0:
        raise ValueError("temperatures must be positive")
    first = teacher_targets[0]
    if first.ndim != 2:
        raise ValueError("teacher targets must have shape [B, L]")
    batch, length = first.shape
    positions = torch.arange(length, device=first.device)
    eligible = (positions >= w_sink) & (positions + w_nursery < length)
    if not torch.any(eligible):
        return first.new_zeros(())

    losses = []
    for aux, target in zip(student_aux, teacher_targets):
        if tuple(target.shape) != (batch, length):
            raise ValueError("all teacher targets must share shape [B, L]")
        teacher_logits = (target / teacher_temperature).masked_fill(~eligible, -1e9)
        teacher_logp = F.log_softmax(teacher_logits, dim=-1)
        teacher_prob = teacher_logp.exp()
        student_logits = (
            (aux["router_scores"] - aux["router_threshold"])
            / student_temperature
        ).masked_fill(~eligible, -1e9)
        student_logp = F.log_softmax(student_logits, dim=-1)
        losses.append((teacher_prob * (teacher_logp - student_logp)).sum(dim=-1).mean())
    return torch.stack(losses).mean()
