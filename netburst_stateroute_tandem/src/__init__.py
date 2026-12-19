"""Source modules for NetBurst + StateRoute Tandem Architecture."""

from netburst_stateroute_tandem.src.config import NetBurstStateRouteConfig
from netburst_stateroute_tandem.src.persistent_homology_eventizer import (
    StateRouteEventizer,
    StaticThresholdEventizer,
    exact_cartesian_elder_rule_persistence,
    directional_prominence,
    multiscale_directional_prominence,
    causal_forward_dilation,
)
from netburst_stateroute_tandem.src.mamba2_continuous_ssm import ContinuousMamba2SSM
from netburst_stateroute_tandem.src.twin_head_projection import TwinHeadProjection
from netburst_stateroute_tandem.src.quantile_tokenization import (
    QuantileTokenizer,
    DistanceAwareSoftCELoss,
)
from netburst_stateroute_tandem.src.three_zone_burst_cache import (
    ThreeZoneBurstCache,
    SparseThreeZoneAttention,
)
from netburst_stateroute_tandem.src.telemetry_generator import (
    TelemetryTrace,
    generate_wild_regime_telemetry,
    generate_multi_baseline_telemetry,
    generate_sparse_packet_telemetry,
    compute_vmr,
    compute_kurtosis,
)
from netburst_stateroute_tandem.src.tandem_model import NetBurstStateRouteTandemModel

__all__ = [
    "NetBurstStateRouteConfig",
    "StateRouteEventizer",
    "StaticThresholdEventizer",
    "exact_cartesian_elder_rule_persistence",
    "directional_prominence",
    "multiscale_directional_prominence",
    "causal_forward_dilation",
    "ContinuousMamba2SSM",
    "TwinHeadProjection",
    "QuantileTokenizer",
    "DistanceAwareSoftCELoss",
    "ThreeZoneBurstCache",
    "SparseThreeZoneAttention",
    "TelemetryTrace",
    "generate_wild_regime_telemetry",
    "generate_multi_baseline_telemetry",
    "generate_sparse_packet_telemetry",
    "compute_vmr",
    "compute_kurtosis",
    "NetBurstStateRouteTandemModel",
]
