"""Synthetic associative-recall input generator and routing telemetry."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from stateroute.models.stateroute_block import StateRouteSSMBlock


@dataclass
class NeedleTaskConfig:
    seq_len: int = 1024
    d_model: int = 512
    num_needles: int = 4
    key_len: int = 4
    val_len: int = 12
    device: str = "cpu"


class SyntheticRecallBenchmark:
    """
    Generates synthetic key/value trajectories and reports routing/cache sizes.
    """

    def __init__(self, config: NeedleTaskConfig):
        self.cfg = config
        self.device = torch.device(config.device)

    def generate_synthetic_needle_sequence(
        self,
        target_needle_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], torch.Tensor]:
        """
        Creates a long-context synthetic sequence with embedded key-value needles.
        
        Structure:
          [Background Noise / Valleys] ... [Needle_0] ... [Needle_K] ... [Query]
        
        Returns:
            x: [1, L, D] sequence tensor
            targets: [1, val_len, D] target value tokens to retrieve
            needle_positions: list of start positions of needles
            query: [1, 1, D] query token
        """
        L = self.cfg.seq_len
        D = self.cfg.d_model
        val_len = self.cfg.val_len
        key_len = self.cfg.key_len
        needle_total_len = key_len + val_len

        # Background stream: smooth low-norm noise (valleys)
        x = 0.1 * torch.randn(1, L, D, device=self.device)

        # Distribute needles uniformly across the sequence
        margin = 64
        usable_len = L - margin - needle_total_len - 10
        spacing = usable_len // (self.cfg.num_needles + 1)

        needle_positions = []
        keys = []
        vals = []

        for i in range(self.cfg.num_needles):
            pos = margin + i * spacing
            needle_positions.append(pos)

            # High-norm key trigger (simulates syntactic anchor like "API_KEY_99:")
            # Key norm is significantly higher to create a natural prominence peak
            key_vec = 2.5 * torch.randn(1, key_len, D, device=self.device)
            # Distinct payload values (e.g. UUID)
            val_vec = 1.0 * torch.randn(1, val_len, D, device=self.device)

            x[0, pos : pos + key_len] = key_vec
            x[0, pos + key_len : pos + needle_total_len] = val_vec

            keys.append(key_vec)
            vals.append(val_vec)

        # Query at final token matches key of target needle
        target_key = keys[target_needle_idx]
        target_val = vals[target_needle_idx]

        # Insert query at trailing position
        x[0, -1] = target_key[0, 0]

        return x, target_val, needle_positions, target_key

    def evaluate_block(
        self,
        block: StateRouteSSMBlock,
        target_density: float = 0.10,
    ) -> Dict[str, float]:
        """
        Runs the benchmark through a StateRouteSSMBlock and measures:
          - Actual final active KV count from the three-zone cache
          - Causal router activation rate and active-history fraction
        """
        block.eval()
        with torch.no_grad():
            x, target_val, positions, target_key = self.generate_synthetic_needle_sequence(
                target_needle_idx=0
            )
            L = x.shape[1]

            out, aux_info, (_, _, cache) = block(
                x, target_density=target_density, return_loss_terms=True, use_cache=True
            )

            router_activation_rate = aux_info["router_activation_rate"]
            active_cache_tokens = cache.get_active_token_count()
            active_history_fraction = aux_info["active_history_fraction"]

            needle_start = positions[0]

            # The active router uses causal innovation, not topological prominence.
            router_score_mean = aux_info["router_score_mean"]

            return {
                "sequence_length": L,
                "dense_kv_tokens": L,
                "active_cache_tokens": active_cache_tokens,
                "active_history_fraction": active_history_fraction,
                "router_activation_rate": router_activation_rate,
                "router_score_mean": router_score_mean,
                "tau": aux_info["tau"],
                "target_needle_pos": needle_start,
            }
