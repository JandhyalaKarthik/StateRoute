from from_scratch_130m.eval_metrics import (
    RULER_KEY_LEN,
    RULER_VALUE_LEN,
    uniform_span_mass,
)


def test_ruler_value_span_uniform_baseline_uses_value_span_not_full_needle():
    heads = 12
    active = 256

    baseline = uniform_span_mass(heads, RULER_VALUE_LEN, active)

    assert RULER_KEY_LEN + RULER_VALUE_LEN == 16
    assert baseline == heads * 12 / active
    assert baseline < heads * 16 / active


def test_uniform_span_mass_is_finite_for_empty_active_set():
    assert uniform_span_mass(12, RULER_VALUE_LEN, 0) == 12 * RULER_VALUE_LEN
