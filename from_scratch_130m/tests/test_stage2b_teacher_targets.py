"""Tests for causal, metadata-free Stage 2B teacher-target extraction."""

import os

import numpy as np
import pytest
import torch

_METAL_AVAILABLE = bool(
    getattr(torch.backends, "mps", None)
    and torch.backends.mps.is_available()
)
_MLX_AVAILABLE = _METAL_AVAILABLE or os.environ.get("TOPOROUTE_FORCE_MLX_TESTS") == "1"
pytestmark = pytest.mark.skipif(
    not _MLX_AVAILABLE,
    reason="MLX teacher-target tests require a process with an available Metal device",
)

if _MLX_AVAILABLE:
    import mlx.core as mx

    from from_scratch_130m.diagnose_zoology_teacher_targets_mlx import (
        dense_attention_importance,
    )


def test_dense_attention_importance_uses_only_graduated_future_queries():
    # [batch, head, query, key]. The 0.99 mass for key 0 is before it
    # graduates and must not enter the max; eligible maxima are .8, .6, .7.
    weights = np.zeros((1, 2, 5, 5), dtype=np.float32)
    weights[0, 0, 1, 0] = 0.99
    weights[0, 0, 2, 0] = 0.10
    weights[0, 0, 3, 0] = 0.50
    weights[0, 1, 4, 0] = 0.80
    weights[0, 0, 3, 1] = 0.30
    weights[0, 0, 4, 1] = 0.40
    weights[0, 1, 4, 1] = 0.60
    weights[0, 0, 4, 2] = 0.20
    weights[0, 1, 4, 2] = 0.70

    key_order = mx.array([[2, 0, 1, 4, 3]], dtype=mx.int32)
    sorted_weights = mx.take_along_axis(
        mx.array(weights),
        mx.broadcast_to(key_order[:, None, None, :], weights.shape),
        axis=-1,
    )
    result = dense_attention_importance(
        sorted_weights, key_order, w_sink=0, w_nursery=2
    )
    mx.eval(result)
    np.testing.assert_allclose(
        np.asarray(result), np.array([[0.8, 0.6, 0.7, 0.0, 0.0]], dtype=np.float32)
    )


def test_sink_positions_are_not_emitted_as_zone3_targets():
    weights = np.ones((1, 2, 5, 5), dtype=np.float32)
    key_order = mx.array([[4, 2, 0, 3, 1]], dtype=mx.int32)
    sorted_weights = mx.take_along_axis(
        mx.array(weights),
        mx.broadcast_to(key_order[:, None, None, :], weights.shape),
        axis=-1,
    )
    result = dense_attention_importance(
        sorted_weights, key_order, w_sink=1, w_nursery=2
    )
    mx.eval(result)
    values = np.asarray(result)
    assert values[0, 0] == 0.0
    assert np.all(values[0, 1:3] > 0.0)
    assert np.all(values[0, 3:] == 0.0)  # no downstream query can graduate these
