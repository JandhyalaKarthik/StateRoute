import torch

from stateroute.models.stateroute_block import StateRouteSSMBlock
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.stateroute_block import StateRoute130MBlock


def _small_block():
    return StateRouteSSMBlock(
        d_model=8,
        d_state=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        tau_init=100.0,
        w_sink=2,
        w_nursery=3,
        k_max=4,
    ).eval()


def _assert_no_ambiguous_density_aliases(aux):
    assert "density" not in aux
    assert "actual_density" not in aux
    assert "density_tensor" not in aux


def test_training_telemetry_names_router_activation_rate():
    block = _small_block()
    x = torch.randn(2, 5, 8)

    with torch.no_grad():
        _, aux = block(x, target_density=0.10, return_loss_terms=True)

    _assert_no_ambiguous_density_aliases(aux)
    assert aux["router_activation_rate"] == aux["mask"].float().mean().item()
    assert torch.is_tensor(aux["router_activation_rate_tensor"])
    torch.testing.assert_close(
        aux["router_activation_rate_tensor"], aux["mask"].float().mean()
    )
    assert "cache_capacity_utilization" not in aux


def test_decode_separates_cache_capacity_from_history_fraction():
    block = _small_block()
    x = torch.randn(1, 5, 8)

    with torch.no_grad():
        _, prefill_aux, state = block(
            x, return_loss_terms=True, use_cache=True
        )
        ssm_state, conv_state, cache = state
        assert prefill_aux["cache_capacity_utilization"] == 1.0
        assert prefill_aux["active_history_fraction"] == 1.0

        for _ in range(5):
            _, decode_aux, state = block(
                torch.randn(1, 1, 8),
                return_loss_terms=True,
                prev_state=ssm_state,
                conv_state=conv_state,
                kv_cache=cache,
                use_cache=True,
            )
            ssm_state, conv_state, cache = state

    _assert_no_ambiguous_density_aliases(decode_aux)
    active_mean = cache.get_active_token_counts().float().mean().item()
    capacity = min(
        cache.total_tokens_seen,
        block.w_sink + block.w_nursery + block.k_max,
    )
    expected_capacity_utilization = active_mean / capacity
    expected_history_fraction = active_mean / cache.total_tokens_seen

    assert decode_aux["active_token_count_mean"] == active_mean
    assert decode_aux["cache_capacity_tokens"] == capacity
    assert abs(decode_aux["cache_capacity_utilization"] - expected_capacity_utilization) < 1e-6
    assert abs(decode_aux["active_history_fraction"] - expected_history_fraction) < 1e-6
    assert decode_aux["tokens_seen"] == cache.total_tokens_seen == 10
    assert "router_activation_rate" not in decode_aux
    assert decode_aux["cache_capacity_utilization"] > decode_aux["active_history_fraction"]


def test_130m_block_reports_distinct_cache_metrics_for_prefill_and_decode():
    config = StateRoute130MConfig(
        d_model=8,
        num_hidden_layers=1,
        num_heads=2,
        d_head=4,
        num_kv_heads=1,
        d_state=2,
        d_conv=2,
        expand=1,
        intermediate_size=0,
        chunk_size=2,
        w_sink=2,
        w_nursery=3,
        k_max=4,
        tau_init=100.0,
    )
    block = StateRoute130MBlock(config).eval()

    with torch.no_grad():
        _, prefill_aux, state = block(
            torch.randn(1, 5, 8), return_loss_terms=True, use_cache=True
        )
        ssm_state, conv_state, cache = state
        for _ in range(5):
            _, decode_aux, state = block(
                torch.randn(1, 1, 8),
                return_loss_terms=True,
                prev_state=ssm_state,
                conv_state=conv_state,
                kv_cache=cache,
                use_cache=True,
            )
            ssm_state, conv_state, cache = state

    assert prefill_aux["router_activation_rate"] >= 0.0
    assert prefill_aux["cache_capacity_utilization"] == 1.0
    assert prefill_aux["active_history_fraction"] == 1.0
    assert "router_activation_rate" not in decode_aux
    assert abs(decode_aux["cache_capacity_utilization"] - 5 / 9) < 1e-6
    assert decode_aux["active_history_fraction"] == 0.5
    assert decode_aux["tokens_seen"] == cache.total_tokens_seen == 10
