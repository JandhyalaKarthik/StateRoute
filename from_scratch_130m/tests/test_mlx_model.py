"""Optional Apple MLX parity and autodiff checks for the 130M model port."""

import numpy as np
import pytest
import torch

import os

_FORCE_MLX_TESTS = os.environ.get("TOPOROUTE_FORCE_MLX_TESTS") == "1"
_METAL_AVAILABLE = bool(
    getattr(torch.backends, "mps", None)
    and torch.backends.mps.is_available()
)
if _FORCE_MLX_TESTS or _METAL_AVAILABLE:
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
    except (ImportError, RuntimeError) as exc:
        mx = nn = tree_flatten = None
        _MLX_UNAVAILABLE = str(exc)
        _MLX_AVAILABLE = False
    else:
        _MLX_UNAVAILABLE = ""
        _MLX_AVAILABLE = True
else:
    # Importing mlx.core can abort the interpreter in headless macOS jobs
    # before Python has a chance to catch its Metal initialization failure.
    mx = nn = tree_flatten = None
    _MLX_UNAVAILABLE = (
        "Metal is unavailable to this process; set TOPOROUTE_FORCE_MLX_TESTS=1 "
        "only in a desktop session where MLX can initialize its device"
    )
    _MLX_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _MLX_AVAILABLE,
    reason=f"MLX requires an accessible Apple Metal device: {_MLX_UNAVAILABLE}",
)

from stateroute.core.stationarity import CausalEMANormalizer

if _MLX_AVAILABLE:
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
    from from_scratch_130m.src.config import StateRoute130MConfig
    from from_scratch_130m.src.mlx_model import (
        StateRoute130MCausalLMMLX,
        _build_active_mask,
    )
    from from_scratch_130m.src.router_distillation import (
        dense_attention_importance as torch_dense_attention_importance,
        soft_kl_router_loss as torch_soft_kl_router_loss,
    )
    from from_scratch_130m.run_mqar_fixed_batch_mlx import (
        _router_supervision_loss,
        _router_supervision_masks,
    )
    from from_scratch_130m.run_zoology_mqar_mlx import generate_zoology_batch
    from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
        _config as _stage2a_config,
        _generate_stage2a_batch,
        _retention_counts as _stage2a_retention_counts,
        _router_supervision_masks as _zoology_router_supervision_masks,
    )
    from from_scratch_130m.run_zoology_zone3_stage2b_mlx import (
        _soft_kl_router_loss as mlx_soft_kl_router_loss,
    )
    from from_scratch_130m.diagnose_zoology_teacher_targets_mlx import (
        dense_attention_importance as mlx_dense_attention_importance,
    )
    from from_scratch_130m.run_mqar_isolation_mlx import _fixed_batch
    from from_scratch_130m.train_mlx import _validate
    from stateroute.core.stationarity_mlx import CausalEMANormalizerMLX
from stateroute.core.three_zone_cache import (
    ThreeZoneMemoryHierarchy,
    build_prefix_active_mask,
)


def _tiny_config():
    return StateRoute130MConfig(
        vocab_size=32,
        d_model=8,
        num_hidden_layers=1,
        num_heads=2,
        d_head=4,
        num_kv_heads=2,
        d_state=3,
        d_conv=3,
        expand=1,
        intermediate_size=16,
        chunk_size=4,
        w_sink=1,
        w_nursery=3,
        k_max=2,
    )


def test_mlx_model_matches_torch_reference_and_has_finite_gradients():
    torch.manual_seed(7)
    mx.random.seed(7)
    config = _tiny_config()
    torch_model = StateRoute130MCausalLM(config).eval()
    mlx_model = StateRoute130MCausalLMMLX(config, query_chunk_size=3)
    mlx_model.load_torch_state_dict(torch_model)

    input_np = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    input_torch = torch.from_numpy(input_np.copy()).long()
    input_mlx = mx.array(input_np, dtype=mx.int32)
    labels_torch = input_torch.clone()
    labels_mlx = mx.array(input_np, dtype=mx.int32)

    with torch.no_grad():
        torch_logits, torch_loss = torch_model(input_ids=input_torch, labels=labels_torch)
    mlx_logits, mlx_loss = mlx_model(input_ids=input_mlx, labels=labels_mlx)
    mx.eval(mlx_logits, mlx_loss)
    np.testing.assert_allclose(np.asarray(mlx_logits), torch_logits.numpy(), atol=1e-6, rtol=1e-6)
    assert abs(float(mlx_loss.item()) - float(torch_loss.item())) < 1e-6
    assert mlx_model.num_parameters() == torch_model.num_parameters()

    def loss_fn(model):
        return model(input_ids=input_mlx, labels=labels_mlx)[1]

    loss, gradients = nn.value_and_grad(mlx_model, loss_fn)(mlx_model)
    gradient_leaves = tree_flatten(gradients)
    mx.eval(loss, *[gradient for _, gradient in gradient_leaves])
    assert np.isfinite(float(loss.item()))
    assert all(np.isfinite(np.asarray(gradient)).all() for _, gradient in gradient_leaves)


def test_mlx_dt_stats_capture_does_not_change_uncapped_forward():
    """Diagnostic capture is observational when dt_cap is unset."""
    config = _tiny_config()
    mx.random.seed(123)
    instrumented = StateRoute130MCausalLMMLX(
        config, query_chunk_size=3, capture_dt_stats=True
    )
    ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    logits = instrumented(input_ids=ids)
    measured_logits, aux = instrumented(input_ids=ids, return_aux_info=True)
    mx.eval(logits, measured_logits, aux[0]["dt_clip_count"])
    np.testing.assert_array_equal(np.asarray(logits), np.asarray(measured_logits))
    assert float(aux[0]["dt_clip_count"].item()) == 0.0
    assert float(aux[0]["dt_element_count"].item()) == 6 * config.num_heads


def test_mlx_stage2b_block_matches_torch_with_rope_predictive_router_and_spans():
    """Compare the winning Stage 2B block options on the same initialized weights."""
    torch.manual_seed(19)
    mx.random.seed(19)
    config = _tiny_config()
    config.w_sink = 0
    config.w_nursery = 1
    config.k_max = 4
    config.zone3_admission_span = 1
    config.tie_word_embeddings = False
    torch_model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        capture_attention_weights=True,
    ).eval()
    mlx_model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=3,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        capture_attention_weights=True,
    ).eval()
    mlx_model.load_torch_state_dict(torch_model)

    ids_np = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32)
    ids_torch = torch.from_numpy(ids_np.copy()).long()
    ids_mlx = mx.array(ids_np, dtype=mx.int32)
    with torch.no_grad():
        torch_logits, torch_aux = torch_model(
            input_ids=ids_torch, return_aux_info=True
        )
    mlx_logits, mlx_aux = mlx_model(input_ids=ids_mlx, return_aux_info=True)
    mx.eval(mlx_logits, *[
        value for layer_aux in mlx_aux
        for value in layer_aux.values()
        if hasattr(value, "shape")
    ])

    np.testing.assert_allclose(
        np.asarray(mlx_logits), torch_logits.numpy(), atol=2e-5, rtol=2e-5
    )
    assert len(torch_aux) == len(mlx_aux) == 1
    torch_layer = torch_aux[0]
    mlx_layer = mlx_aux[0]
    np.testing.assert_allclose(
        np.asarray(mlx_layer["router_scores"]),
        torch_layer["router_scores"].detach().numpy(),
        atol=2e-5,
        rtol=2e-5,
    )
    # MLX stores teacher attention with score-sorted key columns. Undo that
    # permutation before comparing it with the PyTorch original-order tensor.
    order = np.asarray(mlx_layer["final_key_order"])
    inverse = np.argsort(order, axis=-1)
    mlx_weights = np.asarray(mlx_layer["attention_weights"])
    gather = np.broadcast_to(inverse[:, None, None, :], mlx_weights.shape)
    mlx_weights = np.take_along_axis(mlx_weights, gather, axis=-1)
    np.testing.assert_allclose(
        mlx_weights,
        torch_layer["attention_weights"].detach().numpy(),
        atol=2e-5,
        rtol=2e-5,
    )


def test_mps_chunked_prefill_and_decode_seam_matches_uncached_full_context():
    """Check MPS state handoff across all zones, RoPE, SSM conv, and EMA."""
    config = _tiny_config()
    config.w_sink = 1
    config.w_nursery = 2
    config.k_max = 4
    config.zone3_admission_span = 1
    config.tau_init = -1.0
    config.tie_word_embeddings = False
    torch.manual_seed(23)
    model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
    ).to("mps").eval()
    token_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]],
        device="mps",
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
                atol=2e-5,
                rtol=2e-5,
            )

    cache = past[0][2]
    assert cache.total_tokens_seen == token_ids.shape[1]
    assert len(set(cache.zone3_anchor_indices)) == 2
    assert len(cache.zone3_indices) <= config.k_max
    assert int(cache.get_active_token_counts().max()) <= (
        config.w_sink + config.w_nursery + config.k_max
    )


def test_mps_successor_group_eviction_and_equal_score_tie_breaking():
    device = torch.device("mps")
    cache = ThreeZoneMemoryHierarchy(
        w_sink=0,
        w_nursery=2,
        k_max=4,
        head_dim=2,
        num_heads=1,
        device=device,
        admission_span=1,
    )
    scores = [0.9, 0.1, 0.8, 0.1, 0.95, 0.1, 0.1]
    base_keys = torch.arange(len(scores), dtype=torch.float32, device=device)
    keys = base_keys.view(1, 1, -1, 1).expand(1, 1, -1, 2).clone()
    values = keys + 100
    for position, score in enumerate(scores):
        cache.step(
            keys[:, :, position : position + 1],
            values[:, :, position : position + 1],
            torch.tensor([[score]], device=device),
            threshold=0.5,
        )
    assert set(cache.zone3_anchor_indices) == {0, 4}
    assert {int(index[0, 0]) for index in cache.zone3_indices} == {0, 1, 4, 5}
    assert len(cache.zone3_indices) <= 4

    for span, budget in ((0, 2), (1, 4)):
        tied_scores = torch.ones((1, 9), dtype=torch.float32, device=device)
        tied_keys = tied_scores.view(1, 1, 9, 1).expand(1, 1, 9, 2).clone()
        tied_values = tied_keys + 10
        options = dict(
            w_sink=0,
            w_nursery=1,
            k_max=budget,
            head_dim=2,
            num_heads=1,
            device=device,
            admission_span=span,
        )
        prefilling = ThreeZoneMemoryHierarchy(**options)
        prefilling.prefill_sequence(
            tied_keys, tied_values, tied_scores, threshold=0.0
        )
        streaming = ThreeZoneMemoryHierarchy(**options)
        for position in range(tied_scores.shape[1]):
            _, _, active = streaming.step(
                tied_keys[:, :, position : position + 1],
                tied_values[:, :, position : position + 1],
                tied_scores[:, position : position + 1],
                threshold=0.0,
            )
        _, _, prefilling_indices = prefilling.get_active_kv()
        torch.testing.assert_close(prefilling_indices, active)
        assert sorted(set(streaming.zone3_anchor_indices)) == [0, 1]


def test_mlx_torch_soft_kl_loss_and_stage2b_parameter_gradients_match():
    """Compare distillation loss and gradients through the Stage 2B paths."""
    torch.manual_seed(41)
    mx.random.seed(41)
    length = 12
    student_config = _tiny_config()
    student_config.w_sink = 0
    student_config.w_nursery = 1
    student_config.k_max = 4
    student_config.zone3_admission_span = 1
    student_config.tau_init = 0.1
    student_config.tie_word_embeddings = False
    teacher_config = _tiny_config()
    teacher_config.w_sink = 0
    teacher_config.w_nursery = length
    teacher_config.k_max = 0
    teacher_config.zone3_admission_span = 0
    teacher_config.tie_word_embeddings = False
    token_ids_np = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=np.int32)
    token_ids_torch = torch.from_numpy(token_ids_np.astype(np.int64))
    token_ids_mlx = mx.array(token_ids_np, dtype=mx.int32)

    teacher_torch = StateRoute130MCausalLM(
        teacher_config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        capture_attention_weights=True,
    ).eval()
    teacher_mlx = StateRoute130MCausalLMMLX(
        teacher_config,
        query_chunk_size=3,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        capture_attention_weights=True,
    ).eval()
    teacher_mlx.load_torch_state_dict(teacher_torch)
    with torch.no_grad():
        _teacher_logits_torch, teacher_aux_torch = teacher_torch(
            input_ids=token_ids_torch, return_aux_info=True
        )
    _teacher_logits_mlx, teacher_aux_mlx = teacher_mlx(
        input_ids=token_ids_mlx, return_aux_info=True
    )
    torch_targets = [
        torch_dense_attention_importance(
            layer["attention_weights"], w_sink=0, w_nursery=1
        )
        for layer in teacher_aux_torch
    ]
    mlx_targets = [
        mlx_dense_attention_importance(
            layer["attention_weights"],
            layer["final_key_order"],
            w_sink=0,
            w_nursery=1,
        )
        for layer in teacher_aux_mlx
    ]
    mx.eval(*mlx_targets)
    for torch_target, mlx_target in zip(torch_targets, mlx_targets):
        np.testing.assert_allclose(
            np.asarray(mlx_target), torch_target.numpy(), atol=2e-5, rtol=2e-5
        )

    student_torch = StateRoute130MCausalLM(
        student_config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
    ).train()
    student_mlx = StateRoute130MCausalLMMLX(
        student_config,
        query_chunk_size=3,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
    ).train()
    student_mlx.load_torch_state_dict(student_torch)

    torch_logits, torch_base_loss, torch_aux = student_torch(
        input_ids=token_ids_torch,
        labels=token_ids_torch,
        return_aux_info=True,
    )
    del torch_logits
    torch_router_loss = torch_soft_kl_router_loss(
        torch_aux,
        torch_targets,
        w_sink=0,
        w_nursery=1,
        student_temperature=student_config.temp,
        teacher_temperature=0.2,
    )
    torch_loss = torch_base_loss + 0.25 * torch_router_loss
    torch_loss.backward()

    def mlx_loss_fn(current_model):
        _logits, base_loss, aux = current_model(
            input_ids=token_ids_mlx,
            labels=token_ids_mlx,
            return_aux_info=True,
        )
        router_loss = mlx_soft_kl_router_loss(
            aux,
            mlx_targets,
            student_config,
            teacher_temperature=0.2,
        )
        return base_loss + 0.25 * router_loss

    mlx_loss, mlx_grads = nn.value_and_grad(student_mlx, mlx_loss_fn)(student_mlx)
    mlx_grad_map = {name: np.asarray(value) for name, value in tree_flatten(mlx_grads)}
    mx.eval(mlx_loss, *[mx.array(value) for value in mlx_grad_map.values()])
    np.testing.assert_allclose(
        float(mlx_loss.item()), float(torch_loss.detach().item()), atol=3e-4, rtol=3e-4
    )

    torch_gradients = {
        "layers.0.tau": student_torch.layers[0].tau.grad,
        "layers.0.ssm.b_proj.weight": student_torch.layers[0].ssm.b_proj.weight.grad,
        "layers.0.ssm_scale": student_torch.layers[0].ssm_scale.grad,
        "layers.0.gate_proj.weight": student_torch.layers[0].gate_proj.weight.grad,
    }
    for name, torch_gradient in torch_gradients.items():
        candidates = [
            (mlx_name, gradient)
            for mlx_name, gradient in mlx_grad_map.items()
            if mlx_name.endswith(name.removeprefix("layers.0."))
        ]
        assert len(candidates) == 1, (name, list(mlx_grad_map))
        mlx_name, mlx_gradient = candidates[0]
        torch_gradient_np = torch_gradient.detach().numpy()
        assert np.linalg.norm(torch_gradient_np) > 0.0, name
        assert np.linalg.norm(mlx_gradient) > 0.0, mlx_name
        np.testing.assert_allclose(
            mlx_gradient,
            torch_gradient_np,
            atol=5e-4,
            rtol=5e-3,
            err_msg=f"gradient mismatch for {name}",
        )


def test_mlx_teacher_importance_accumulates_chunkwise_exactly_and_can_sample_rows():
    config = _tiny_config()
    config.w_sink = 0
    config.w_nursery = 10
    config.k_max = 0
    config.tie_word_embeddings = False
    model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=3,
        use_rope=True,
        capture_attention_weights=True,
        capture_attention_importance=True,
    ).eval()
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)

    _logits, full_aux = model(
        input_ids=ids,
        return_aux_info=True,
        teacher_importance_w_sink=1,
        teacher_importance_w_nursery=2,
    )
    full_target = mlx_dense_attention_importance(
        full_aux[0]["attention_weights"],
        full_aux[0]["final_key_order"],
        w_sink=1,
        w_nursery=2,
    )
    mx.eval(full_target, full_aux[0]["attention_importance"])
    np.testing.assert_allclose(
        np.asarray(full_aux[0]["attention_importance"]),
        np.asarray(full_target),
        atol=2e-6,
        rtol=2e-6,
    )

    selected = mx.array([3, 6, 9], dtype=mx.int32)
    _sampled_logits, sampled_aux = model(
        input_ids=ids,
        return_aux_info=True,
        teacher_query_positions=selected,
        teacher_importance_w_sink=1,
        teacher_importance_w_nursery=2,
    )
    sampled_weights = mx.take(
        sampled_aux[0]["attention_weights"], selected, axis=2
    )
    sampled_target = mlx_dense_attention_importance(
        sampled_weights,
        sampled_aux[0]["final_key_order"],
        w_sink=1,
        w_nursery=2,
        query_positions=selected,
    )
    mx.eval(sampled_target, sampled_aux[0]["attention_importance"])
    np.testing.assert_allclose(
        np.asarray(sampled_aux[0]["attention_importance"]),
        np.asarray(sampled_target),
        atol=2e-6,
        rtol=2e-6,
    )
    assert np.all(
        np.asarray(sampled_aux[0]["attention_importance"])
        <= np.asarray(full_aux[0]["attention_importance"]) + 2e-6
    )


def test_mlx_ssm_layerscale_is_trainable_and_receives_loss_gradient():
    config = _tiny_config()
    config.ssm_scale_init = 0.1
    model = StateRoute130MCausalLMMLX(config)
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    labels = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)

    def loss_fn(current_model):
        return current_model(input_ids=input_ids, labels=labels)[1]

    loss, gradients = nn.value_and_grad(model, loss_fn)(model)
    leaves = tree_flatten(gradients)
    scale_gradients = [
        np.asarray(gradient)
        for name, gradient in leaves
        if name.endswith("ssm_scale")
    ]
    mx.eval(loss, *[gradient for _, gradient in leaves])

    np.testing.assert_allclose(np.asarray(model.layers[0].ssm_scale), 0.1)
    assert len(scale_gradients) == 1
    assert np.isfinite(scale_gradients[0]).all()
    assert np.linalg.norm(scale_gradients[0]) > 0.0


def test_mlx_ssm_layerscale_is_absent_by_default():
    model = StateRoute130MCausalLMMLX(_tiny_config())
    assert all(layer.ssm_scale is None for layer in model.layers)
    names = [name for name, _ in tree_flatten(model.trainable_parameters())]
    assert not any(name.endswith("ssm_scale") for name in names)


def test_mlx_post_scan_rmsnorm_normalizes_assembled_scan_and_trains():
    config = _tiny_config()
    config.ssm_scale_init = 0.1
    model = StateRoute130MCausalLMMLX(
        config, capture_branch_stats=True, post_scan_rmsnorm=True
    )
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    labels = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    mx.eval(*[
        aux[0][name]
        for name in (
            "scan_pre_norm_rms",
            "scan_pre_norm_absmax",
            "scan_post_norm_rms",
            "scan_post_norm_absmax",
            "ssm_raw_output_rms",
        )
    ])
    assert float(aux[0]["scan_pre_norm_rms"].item()) > 0.0
    post_norm_rms = float(aux[0]["scan_post_norm_rms"].item())
    assert 0.0 < post_norm_rms <= 1.0 + 2e-5
    assert np.isfinite(float(aux[0]["ssm_raw_output_rms"].item()))

    def loss_fn(current_model):
        return current_model(input_ids=input_ids, labels=labels)[1]

    loss, gradients = nn.value_and_grad(model, loss_fn)(model)
    leaves = tree_flatten(gradients)
    norm_grads = [
        np.asarray(gradient)
        for name, gradient in leaves
        if name.endswith("post_scan_norm_weight")
    ]
    mx.eval(loss, *[gradient for _, gradient in leaves])
    assert len(norm_grads) == 1
    assert np.isfinite(norm_grads[0]).all()
    assert np.linalg.norm(norm_grads[0]) > 0.0


def test_mlx_frozen_sigmoid_gate_holds_configured_value():
    model = StateRoute130MCausalLMMLX(
        _tiny_config(), query_chunk_size=3, attention_gate_mode="frozen_sigmoid"
    )
    for layer in model.layers:
        layer.gate_proj.bias = mx.zeros_like(layer.gate_proj.bias)
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    gate_means = [float(layer["attention_gate_mean"].item()) for layer in aux]
    np.testing.assert_allclose(
        gate_means, [0.5] * len(model.layers), rtol=0, atol=1e-7
    )

    labels = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)

    def loss_fn(current_model):
        return current_model(input_ids=input_ids, labels=labels)[1]

    loss, gradients = nn.value_and_grad(model, loss_fn)(model)
    gate_gradients = [
        gradient
        for name, gradient in tree_flatten(gradients)
        if "gate_proj" in name
    ]
    mx.eval(loss, *gate_gradients)
    assert gate_gradients
    assert all(
        np.count_nonzero(np.asarray(gradient)) == 0 for gradient in gate_gradients
    )


def test_mlx_fixed_scalar_gate_supports_gain_above_one():
    model = StateRoute130MCausalLMMLX(
        _tiny_config(),
        query_chunk_size=3,
        attention_gate_mode="fixed_scalar",
        attention_gate_constant=1.05,
    )
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    gate_means = [float(layer["attention_gate_mean"].item()) for layer in aux]
    np.testing.assert_allclose(
        gate_means, [1.05] * len(model.layers), rtol=0, atol=1e-7
    )


def test_mlx_identity_tanh_gate_starts_at_unit_gain_and_is_trainable():
    model = StateRoute130MCausalLMMLX(
        _tiny_config(), query_chunk_size=3, attention_gate_mode="identity_tanh"
    )
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    labels = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    np.testing.assert_allclose(
        [float(layer["attention_gate_mean"].item()) for layer in aux],
        [1.0] * len(model.layers), rtol=0, atol=1e-7,
    )

    def loss_fn(current_model):
        return current_model(input_ids=input_ids, labels=labels)[1]

    loss, gradients = nn.value_and_grad(model, loss_fn)(model)
    gate_weight_grads = [
        gradient
        for name, gradient in tree_flatten(gradients)
        if "gate_proj.weight" in name
    ]
    mx.eval(loss, *gate_weight_grads)
    assert gate_weight_grads
    assert any(np.linalg.norm(np.asarray(gradient)) > 0 for gradient in gate_weight_grads)


def test_mlx_ema_matches_torch_recurrence_with_carried_state():
    values_np = np.array([[1.0, 4.0, 0.5, 3.0], [2.0, 2.5, 5.0, 1.0]], dtype=np.float32)
    mean_np = np.array([[1.3], [2.1]], dtype=np.float32)
    variance_np = np.array([[0.2], [0.7]], dtype=np.float32)
    torch_normalizer = CausalEMANormalizer(beta=0.73, eps=2e-5).eval()
    mlx_normalizer = CausalEMANormalizerMLX(beta=0.73, eps=2e-5)

    torch_score, torch_mean, torch_variance = torch_normalizer.normalize_sequence(
        torch.from_numpy(values_np),
        torch.from_numpy(mean_np),
        torch.from_numpy(variance_np),
    )
    mlx_score, mlx_mean, mlx_variance = mlx_normalizer.normalize_sequence(
        mx.array(values_np), mx.array(mean_np), mx.array(variance_np)
    )
    mx.eval(mlx_score, mlx_mean, mlx_variance)

    np.testing.assert_allclose(np.asarray(mlx_score), torch_score.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(mlx_mean), torch_mean.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(mlx_variance), torch_variance.numpy(), rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="provided together"):
        mlx_normalizer.normalize_sequence(mx.array(values_np), mx.array(mean_np), None)


def test_mlx_posterior_ema_score_obeys_positive_beta_ceiling():
    beta = 0.95
    normalizer = CausalEMANormalizerMLX(beta=beta, eps=1e-5, use_abs=True)
    values = mx.array([[1.0, 1_000_000.0, 1.0, 1_000_000.0]], dtype=mx.float32)
    scores, _mean, variance = normalizer.normalize_sequence(values)
    mx.eval(scores, variance)

    ceiling = (beta / (1.0 - beta)) ** 0.5
    score_values = np.asarray(scores)
    assert np.isfinite(score_values).all()
    assert np.all(np.asarray(variance) >= 0)
    # FP32 rounding can exceed the real-valued ceiling by a few ulps.
    assert float(score_values.max()) <= ceiling + 1e-6
    assert float(score_values.max()) > ceiling - 0.02


def test_mlx_predictive_ema_scores_before_update_and_hands_off_state_exactly():
    beta = 0.95
    normalizer = CausalEMANormalizerMLX(beta=beta, eps=1e-5, use_abs=True)
    values = mx.array([[1.0, 1_000_000.0, 1.0, 1_000_000.0]], dtype=mx.float32)
    whole, _mean, _variance = normalizer.normalize_sequence(values, predictive=True)
    prefix, mean, variance = normalizer.normalize_sequence(
        values[:, :2], predictive=True
    )
    suffix, _final_mean, _final_variance = normalizer.normalize_sequence(
        values[:, 2:], mean, variance, predictive=True
    )
    mx.eval(whole, prefix, suffix)

    scores = np.asarray(whole)
    ceiling = (beta / (1.0 - beta)) ** 0.5
    assert np.isfinite(scores).all()
    assert scores[0, 1] > ceiling * 1000
    np.testing.assert_allclose(
        np.concatenate((np.asarray(prefix), np.asarray(suffix)), axis=1),
        scores,
        rtol=1e-6,
        atol=1e-6,
    )


def test_stage2a_zoology_router_labels_only_graduated_target_key_anchors():
    config = _stage2a_config("learned")
    inputs, _labels, metadata = generate_zoology_batch(
        vocab_size=256,
        input_seq_len=128,
        num_kv_pairs=16,
        batch_size=32,
        seed=42,
    )
    positive, negative, positive_count, negative_count = _zoology_router_supervision_masks(
        inputs, metadata, config
    )
    mx.eval(positive, negative)
    positive_np = np.asarray(positive)
    negative_np = np.asarray(negative)
    inputs_np = np.asarray(inputs)

    assert positive_count > 0
    assert negative_count > positive_count
    assert not np.any((positive_np > 0) & (negative_np > 0))
    for row, item in enumerate(metadata):
        expected = set()
        for (query_pos, _key, _value), (key_pos, value_pos) in zip(
            item["queries"], item["query_context_positions"]
        ):
            if (
                value_pos < query_pos - config.w_nursery + 1
                and key_pos > 0
            ):
                expected.add(key_pos)
        actual = set(np.flatnonzero(positive_np[row]).tolist())
        assert actual == expected
        # Predictive EMA starts with mu[-1] = m[0], so score[0] is exactly 0.
        # Position 0 is not a valid positive router anchor in this task.
        assert positive_np[row, 0] == 0.0
        for key_pos in actual:
            assert inputs_np[row, key_pos] < 128
            assert inputs_np[row, key_pos + 1] >= 128


def test_stage2a_retention_breakdown_isolates_position_zero_pair():
    config = _stage2a_config("learned")
    active = np.zeros((1, 35, 35), dtype=bool)
    active[0, 34, 2:4] = True
    metadata = [
        {
            "queries": [(32, 10, 128), (34, 11, 129)],
            "query_context_positions": [(0, 1), (2, 3)],
        }
    ]

    retention = _stage2a_retention_counts(
        [{}], metadata, config, [active], graduated_w_sink=0, graduated_w_nursery=16
    )

    groups = retention["pair_position_groups"]
    assert groups["position0"]["per_layer"][0]["targets"] == 1
    assert groups["position0"]["per_layer"][0]["pair_retention_pct"] == 0.0
    assert groups["other_positions"]["per_layer"][0]["targets"] == 1
    assert groups["other_positions"]["per_layer"][0]["pair_retention_pct"] == 100.0


def test_stage2a_bos_prefix_preserves_all_queries_and_shifts_pair_positions():
    inputs, labels, metadata = _generate_stage2a_batch(
        batch_size=8, seed=700042, prepend_bos=True
    )
    mx.eval(inputs, labels)
    inputs_np = np.asarray(inputs)
    labels_np = np.asarray(labels)

    assert inputs_np.shape == (8, 128)
    assert labels_np.shape == (8, 128)
    assert np.all(inputs_np[:, 0] == 256)
    assert np.all(labels_np[:, 0] == -100)
    assert np.all(labels_np[:, -1] == -100)
    for row, item in enumerate(metadata):
        assert (1, 2) in item["query_context_positions"]
        assert np.flatnonzero(labels_np[row] != -100).tolist() == [
            query[0] for query in item["queries"]
        ]
        for pos, key, value in item["queries"]:
            assert inputs_np[row, pos] == key
            assert labels_np[row, pos] == value

    config = _stage2a_config("learned", prepend_bos=True)
    assert config.vocab_size == 257
    assert config.w_sink == 1


def test_stage2a_bos_boundary_pair_is_reported_separately_from_zone3_pairs():
    config = _stage2a_config("learned", prepend_bos=True)
    active = np.zeros((1, 40, 40), dtype=bool)
    active[0, 38, 1:3] = True
    metadata = [
        {
            "queries": [(38, 12, 128)],
            "query_context_positions": [(1, 2)],
        }
    ]

    retention = _stage2a_retention_counts(
        [{}, {}],
        metadata,
        config,
        [active, active],
        graduated_w_sink=config.w_sink,
        graduated_w_nursery=16,
    )
    groups = retention["pair_position_groups"]
    assert groups["boundary_pair"]["all_layers"]["targets"] == 1
    assert groups["boundary_pair"]["all_layers"]["pair_retention_pct"] == 100.0
    assert groups["position0"]["all_layers"]["targets"] == 0


def test_mlx_validation_reports_router_activation_rate_by_name():
    model = StateRoute130MCausalLMMLX(_tiny_config(), query_chunk_size=3)
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    labels = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)

    metrics = _validate(model, input_ids, labels, target_density=0.10)

    assert 0.0 <= metrics["val_router_activation_rate"] <= 1.0
    assert "val_density" not in metrics


def test_mlx_identity_attention_gate_is_reported_as_open():
    model = StateRoute130MCausalLMMLX(
        _tiny_config(), query_chunk_size=3, attention_gate_mode="identity"
    )
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    gate_stats = [
        (float(layer["attention_gate_mean"].item()),
         float(layer["attention_gate_min"].item()),
         float(layer["attention_gate_max"].item()),
         float(layer["attention_gate_fraction_below_0_1"].item()),
         float(layer["attention_gate_fraction_below_0_5"].item()))
        for layer in aux
    ]
    assert gate_stats == [(1.0, 1.0, 1.0, 0.0, 0.0)]


def test_mlx_active_mask_uses_earlier_positions_for_equal_priorities():
    scores_np = np.array([[0.0, 0.9, 0.9, 0.9, 0.4, 0.9]], dtype=np.float32)
    tau = mx.array(0.5, dtype=mx.float32)
    scores = mx.array(scores_np)
    key_order = mx.stop_gradient(mx.argsort(-scores, axis=1))
    sorted_scores = mx.take_along_axis(scores, key_order, axis=1)
    active_sorted = _build_active_mask(
        sorted_scores,
        key_order,
        query_start=5,
        query_end=6,
        w_sink=1,
        w_nursery=1,
        k_max=2,
        tau=tau,
    )
    mx.eval(key_order, active_sorted)
    order_np = np.asarray(key_order)[0]
    selected_mlx = sorted(int(index) for index in order_np[np.asarray(active_sorted)[0, 0]])

    expected = build_prefix_active_mask(
        torch.from_numpy(scores_np), w_sink=1, w_nursery=1, k_max=2, threshold=0.5
    )[0, 5].nonzero().flatten().tolist()
    assert expected == [0, 1, 2, 5]
    assert selected_mlx == expected


def test_mlx_pair_admission_retains_successor_without_future_leakage():
    scores = mx.array([[0.0, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1]], dtype=mx.float32)
    tau = mx.array(0.5, dtype=mx.float32)
    order = mx.stop_gradient(mx.argsort(-scores, axis=1))
    sorted_scores = mx.take_along_axis(scores, order, axis=1)

    after_pair = _build_active_mask(
        sorted_scores, order, 5, 6, 1, 2, 2, tau, admission_span=1
    )
    before_value_arrives = _build_active_mask(
        sorted_scores, order, 2, 3, 1, 2, 2, tau, admission_span=1
    )
    mx.eval(after_pair, before_value_arrives)
    after = np.asarray(after_pair)[0, 0]
    before = np.asarray(before_value_arrives)[0, 0]

    assert after[2] and after[3], "trigger anchor and following value must both be retained"
    assert int(after[2:].sum()) == 4  # pair (2,3) plus nursery positions (4,5)
    assert not before[3], "the successor cannot be visible before it arrives"


def test_mlx_mqar_router_supervision_trains_scores_without_attention_ste():
    config = StateRoute130MConfig(
        vocab_size=288,
        d_model=8,
        num_hidden_layers=1,
        num_heads=2,
        d_head=4,
        num_kv_heads=2,
        d_state=3,
        d_conv=3,
        expand=1,
        intermediate_size=16,
        chunk_size=4,
        w_sink=4,
        w_nursery=8,
        k_max=4,
        zone3_admission_span=1,
    )
    tokens, labels, metadata = _fixed_batch(config, 64, 4, 2, 2, 42)
    positive, negative, positive_count, negative_count = _router_supervision_masks(
        tokens, metadata, config
    )
    assert positive_count == 8
    assert negative_count > positive_count

    model = StateRoute130MCausalLMMLX(config, query_chunk_size=16).train()

    def loss_fn(current_model):
        _logits, ce_loss, aux = current_model(
            input_ids=tokens,
            labels=labels,
            return_aux_info=True,
        )
        router_loss = _router_supervision_loss(
            aux,
            positive,
            negative,
            positive_count,
            negative_count,
            config,
        )
        return ce_loss + router_loss

    loss, gradients = nn.value_and_grad(model, loss_fn)(model)
    leaves = dict(tree_flatten(gradients))
    mx.eval(loss, *leaves.values())
    router_grad = np.asarray(leaves["layers.0.ssm.b_proj.weight"])
    assert np.isfinite(float(loss.item()))
    assert np.isfinite(router_grad).all()
    assert float(np.linalg.norm(router_grad)) > 0.0


def test_mlx_bos_attention_ablation_masks_bos_only_for_later_queries():
    config = _tiny_config()
    config.w_sink = 1
    config.w_nursery = 8
    config.k_max = 0
    model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=3,
        capture_attention_stats=True,
        mask_bos_attention=True,
    ).eval()
    input_ids = mx.array([[31, 1, 2, 3, 4]], dtype=mx.int32)

    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    bos_mass = aux[0]["bos_attention_mass"]
    mx.eval(bos_mass)
    bos_mass = np.asarray(bos_mass)

    # BOS can attend to itself at position zero, avoiding an all-masked row;
    # subsequent queries must have exactly zero attention mass on BOS.
    np.testing.assert_allclose(bos_mass[:, :, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(bos_mass[:, :, 1:], 0.0, atol=1e-6)


def test_mlx_optional_attention_weight_capture_preserves_causal_rows():
    config = _tiny_config()
    model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=3,
        capture_attention_weights=True,
    ).eval()
    input_ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)

    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    weights = aux[0]["attention_weights"]
    key_order = aux[0]["final_key_order"]
    mx.eval(weights, key_order)
    weights = np.asarray(weights)
    key_order = np.asarray(key_order)

    assert weights.shape == (1, config.num_heads, 5, 5)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, atol=1e-6)
    for query_pos in range(5):
        future_sorted_slots = key_order[0] > query_pos
        assert np.all(weights[:, :, query_pos, future_sorted_slots] == 0.0)


def test_mlx_disables_score_sorting_when_zone3_capacity_is_zero():
    config = _tiny_config()
    config.w_sink = 1
    config.w_nursery = 2
    config.k_max = 0
    model = StateRoute130MCausalLMMLX(
        config, query_chunk_size=2, capture_attention_weights=True
    ).eval()
    input_ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)

    _logits, aux = model(input_ids=input_ids, return_aux_info=True)
    key_order = aux[0]["final_key_order"]
    active = aux[0]["final_active_mask"]
    weights = aux[0]["attention_weights"]
    mx.eval(key_order, active, weights)

    np.testing.assert_array_equal(np.asarray(key_order), [[0, 1, 2, 3, 4, 5]])
    # At the final query, sink position 0 and the last two local tokens remain
    # active; no score-ranked Zone-3 tokens can enter when k_max is zero.
    np.testing.assert_array_equal(
        np.asarray(active), [[True, False, False, False, True, True]]
    )
    weights_np = np.asarray(weights)
    assert np.all(weights_np[:, :, 0, 1:] == 0.0)


def test_mlx_attention_allow_masks_are_bit_exact_noop_when_all_allowed():
    config = _tiny_config()
    model = StateRoute130MCausalLMMLX(config, query_chunk_size=3).eval()
    input_ids = mx.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=mx.int32)
    batch, length = input_ids.shape

    baseline = model(input_ids=input_ids)
    shared_mask_logits = model(
        input_ids=input_ids,
        attention_allow_mask=mx.ones((batch, length, length), dtype=mx.bool_),
    )
    layered_mask_logits = model(
        input_ids=input_ids,
        attention_allow_mask=mx.ones(
            (config.num_hidden_layers, batch, length, length), dtype=mx.bool_
        ),
    )
    mx.eval(baseline, shared_mask_logits, layered_mask_logits)

    np.testing.assert_array_equal(np.asarray(shared_mask_logits), np.asarray(baseline))
    np.testing.assert_array_equal(np.asarray(layered_mask_logits), np.asarray(baseline))

    with pytest.raises(ValueError, match="attention_allow_mask must have shape"):
        model(
            input_ids=input_ids,
            attention_allow_mask=mx.ones((batch, length, length - 1), dtype=mx.bool_),
        )


def test_mlx_route_ce_ste_preserves_hard_forward_and_connects_task_gradients():
    config = _tiny_config()
    config.w_sink = 0
    config.w_nursery = 1
    config.k_max = 4
    config.zone3_admission_span = 1
    input_ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)

    mx.random.seed(23)
    hard_model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=3,
        use_rope=True,
        predictive_router_scores=True,
    )
    mx.random.seed(23)
    ste_model = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=3,
        use_rope=True,
        predictive_router_scores=True,
        route_ce_ste=True,
    )
    hard_logits = hard_model(input_ids=input_ids)
    ste_logits = ste_model(input_ids=input_ids)
    mx.eval(hard_logits, ste_logits)
    np.testing.assert_allclose(
        np.asarray(ste_logits), np.asarray(hard_logits), atol=1e-6, rtol=1e-6
    )

    def task_ce(model):
        logits = model(input_ids=input_ids)
        target_logits = mx.take_along_axis(
            logits[:, :-1, :], input_ids[:, 1:, None], axis=-1
        ).squeeze(-1)
        return mx.mean(mx.logsumexp(logits[:, :-1, :], axis=-1) - target_logits)

    hard_loss, hard_gradients = nn.value_and_grad(hard_model, task_ce)(hard_model)
    hard_leaves = dict(tree_flatten(hard_gradients))
    mx.eval(hard_loss, *hard_leaves.values())
    assert np.linalg.norm(np.asarray(hard_leaves["layers.0.ssm.b_proj.weight"])) < 1e-7
    assert np.linalg.norm(np.asarray(hard_leaves["layers.0.tau"])) < 1e-7

    loss, gradients = nn.value_and_grad(ste_model, task_ce)(ste_model)
    leaves = dict(tree_flatten(gradients))
    mx.eval(loss, *leaves.values())
    b_proj_grad = np.asarray(leaves["layers.0.ssm.b_proj.weight"])
    tau_grad = np.asarray(leaves["layers.0.tau"])
    assert np.isfinite(float(loss.item()))
    assert np.isfinite(b_proj_grad).all() and np.linalg.norm(b_proj_grad) > 0.0
    assert np.isfinite(tau_grad).all() and np.linalg.norm(tau_grad) > 0.0
