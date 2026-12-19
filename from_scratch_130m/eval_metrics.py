"""Small, dependency-free helpers for synthetic RULER-style diagnostics."""

RULER_KEY_LEN = 4
RULER_VALUE_LEN = 12


def uniform_span_mass(num_heads: int, span_tokens: int, active_tokens: int) -> float:
    """Total per-head uniform attention mass expected on a candidate span."""
    if num_heads < 0 or span_tokens < 0 or active_tokens < 0:
        raise ValueError("attention dimensions must be non-negative")
    return num_heads * span_tokens / max(1, active_tokens)
