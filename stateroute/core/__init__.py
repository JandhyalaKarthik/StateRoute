"""Core mathematical components for StateRoute."""

from stateroute.core.stationarity import CausalEMANormalizer
from stateroute.core.prominence import directional_prominence, soft_prominence_mask
from stateroute.core.dilation import causal_forward_dilation, bsr_block_packing
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy

__all__ = [
    "CausalEMANormalizer",
    "directional_prominence",
    "soft_prominence_mask",
    "causal_forward_dilation",
    "bsr_block_packing",
    "ThreeZoneMemoryHierarchy",
]
