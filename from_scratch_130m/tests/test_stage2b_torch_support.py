import torch

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.router_distillation import (
    dense_attention_importance,
    dense_attention_importance_from_qk,
    soft_kl_router_loss,
)
from from_scratch_130m.src.stationarity import CausalEMANormalizer
from stateroute.core.three_zone_cache import build_prefix_active_mask


def test_predictive_ema_scores_pre_update_state_and_preserves_chunk_handoff():
    normalizer = CausalEMANormalizer(beta=0.8, eps=1e-5)
    values = torch.tensor([[1.0, 1.2, 4.0, 1.1, 0.9]])
    whole, final_mu, final_var = normalizer.normalize_sequence(values, predictive=True)
    left, left_mu, left_var = normalizer.normalize_sequence(
        values[:, :3], predictive=True
    )
    right, right_mu, right_var = normalizer.normalize_sequence(
        values[:, 3:], initial_mu=left_mu, initial_var=left_var, predictive=True
    )
    torch.testing.assert_close(torch.cat((left, right), dim=1), whole)
    torch.testing.assert_close(right_mu, final_mu)
    torch.testing.assert_close(right_var, final_var)
    assert whole[0, 2] > whole[0, 1]


def test_single_token_ema_fast_path_matches_recurrence_without_cat():
    beta, eps = 0.8, 1e-5
    normalizer = CausalEMANormalizer(beta=beta, eps=eps, use_abs=True)
    values = torch.tensor([[1.7], [0.5]])
    initial_mu = torch.tensor([[1.0], [0.2]])
    initial_var = torch.tensor([[0.5], [0.1]])

    for predictive in (False, True):
        value = values.clone().requires_grad_()
        delta_pre = values - initial_mu
        next_mu = beta * initial_mu + (1.0 - beta) * values
        delta_post = values - next_mu
        next_var = beta * initial_var + (1.0 - beta) * (delta_pre * delta_post)
        if predictive:
            denom = torch.maximum(
                torch.sqrt(initial_var + eps), 0.10 * initial_mu.abs() + 1e-4
            )
            expected = (delta_pre / denom).abs()
        else:
            denom = torch.maximum(
                torch.sqrt(next_var + eps), 0.10 * next_mu.abs() + 1e-4
            )
            expected = ((values - next_mu) / denom).abs()

        cat_calls = []
        original_cat = torch.cat

        def counted_cat(*args, **kwargs):
            cat_calls.append(1)
            return original_cat(*args, **kwargs)

        torch.cat = counted_cat
        try:
            actual, actual_mu, actual_var = normalizer.normalize_sequence(
                value,
                initial_mu=initial_mu,
                initial_var=initial_var,
                predictive=predictive,
            )
        finally:
            torch.cat = original_cat

        assert not cat_calls
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_mu, next_mu)
        torch.testing.assert_close(actual_var, next_var)
        actual.sum().backward()
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_zone3_span_retains_successor_and_respects_anchor_budget():
    scores = torch.arange(8, dtype=torch.float32).view(1, -1)
    mask = build_prefix_active_mask(
        scores, w_sink=0, w_nursery=1, k_max=4, threshold=-1.0,
        admission_span=1,
    )
    active = torch.nonzero(mask[0, 7], as_tuple=False).flatten().tolist()
    assert active == [5, 6, 7]
    # The selected Zone-3 anchors consume two reserved slots each; the
    # successor positions do not push the tenured set over its budget.
    graduated = [position for position in active if position <= 6]
    assert len(graduated) <= 4


def test_torch_dense_teacher_importance_and_soft_kl_have_router_gradients():
    # One head, one query points at each graduated key; early queries cannot
    # contribute until the key has left the nursery.
    attention = torch.zeros(1, 1, 5, 5)
    attention[0, 0, 3, 1] = 0.7
    attention[0, 0, 4, 2] = 0.9
    targets = dense_attention_importance(
        attention, w_sink=0, w_nursery=1
    )
    torch.testing.assert_close(targets, torch.tensor([[0.0, 0.7, 0.9, 0.0, 0.0]]))

    scores = torch.tensor([[0.2, 0.1, 0.4, 0.0, -0.1]], requires_grad=True)
    threshold = torch.tensor(0.15, requires_grad=True)
    loss = soft_kl_router_loss(
        [{"router_scores": scores, "router_threshold": threshold}],
        [targets],
        w_sink=0,
        w_nursery=1,
        student_temperature=0.5,
        teacher_temperature=1.0,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert scores.grad is not None and torch.linalg.vector_norm(scores.grad) > 0
    assert threshold.grad is not None and torch.isfinite(threshold.grad)


def test_chunked_qk_teacher_extraction_matches_full_attention_and_samples_rows():
    torch.manual_seed(31)
    query = torch.randn(2, 4, 9, 6)
    key = torch.randn(2, 2, 9, 6)
    expanded_key = key.repeat_interleave(2, dim=1)
    logits = torch.matmul(query, expanded_key.transpose(-1, -2)) / (6 ** 0.5)
    causal = torch.arange(9).view(1, 1, 1, 9) <= torch.arange(9).view(1, 1, 9, 1)
    dense_weights = torch.softmax(logits.masked_fill(~causal, float("-inf")), dim=-1)
    expected = dense_attention_importance(
        dense_weights, w_sink=1, w_nursery=2
    )
    chunked = dense_attention_importance_from_qk(
        query,
        key,
        w_sink=1,
        w_nursery=2,
        query_chunk_size=2,
    )
    torch.testing.assert_close(chunked, expected)

    sampled = dense_attention_importance_from_qk(
        query,
        key,
        w_sink=1,
        w_nursery=2,
        query_positions=torch.tensor([3, 5, 8]),
        query_chunk_size=1,
    )
    assert sampled.shape == expected.shape
    assert torch.all(sampled <= expected + 1e-7)
    selected_positions = torch.tensor([3, 5, 8])
    sampled_from_weights = dense_attention_importance(
        dense_weights.index_select(2, selected_positions),
        w_sink=1,
        w_nursery=2,
        query_positions=selected_positions,
    )
    torch.testing.assert_close(sampled, sampled_from_weights)


def test_torch_stage2b_options_run_with_finite_logits_and_gradients():
    torch.manual_seed(7)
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
        w_nursery=1,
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
        capture_attention_weights=True,
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    logits, loss, aux = model(input_ids=ids, labels=ids, return_aux_info=True)
    loss.backward()
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    assert aux[0]["attention_weights"].shape == (1, 2, 8, 8)
    assert model.layers[0].ssm_scale.grad is not None
    assert torch.isfinite(model.layers[0].ssm_scale.grad).all()
    assert torch.allclose(
        torch.sigmoid(model.layers[0].gate_proj.bias), torch.full((8,), 0.5)
    )
