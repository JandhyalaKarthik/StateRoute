"""Synthetic physical-telemetry generator and descriptive routing metrics.

This module does not establish real-robot performance, landmark recall, or a
particular sparsity rate.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from stateroute.models.stateroute_block import StateRouteSSMBlock


@dataclass
class PhysicalTelemetryConfig:
    total_timesteps: int = 2048       # Simulation length (e.g. 30 Hz stream)
    d_model: int = 256                # State/embedding dimension
    num_landmarks: int = 3            # Loop-closure spatial landmarks
    landmark_span: int = 16           # Multi-frame landmark event duration
    noise_std: float = 0.05           # Sensor jitter / IMU noise


class PhysicalAITelemetryBenchmark:
    """
    Simulates high-rate embodied robotics streams (IMU + joint + visual patch state).
    """

    def __init__(self, config: PhysicalTelemetryConfig):
        self.cfg = config

    def generate_robot_trajectory(
        self,
    ) -> Tuple[torch.Tensor, List[int], Dict[int, torch.Tensor]]:
        """
        Generates continuous physical kinematics:
          - 98% smooth inertial motion (constant-velocity + small Markov noise).
          - Rare landmark events (sudden high-information structural shocks).
        """
        T = self.cfg.total_timesteps
        D = self.cfg.d_model

        # Continuous smooth kinematics: random walk / Kalman prior
        trajectory = torch.zeros(1, T, D)
        velocity = torch.randn(1, 1, D) * 0.1
        state = torch.zeros(1, 1, D)

        for t in range(T):
            state = state + velocity + torch.randn(1, 1, D) * self.cfg.noise_std
            trajectory[0, t] = state[0, 0]

        # Insert sparse landmarks (e.g. loop-closure doors, target obstacles)
        spacing = T // (self.cfg.num_landmarks + 1)
        landmark_positions = []
        landmark_data = {}

        for i in range(self.cfg.num_landmarks):
            pos = 100 + i * spacing
            landmark_positions.append(pos)

            # High-information structural transition (shock event)
            # Distinctive signature across landmark_span frames
            landmark_signature = 4.0 * torch.randn(1, self.cfg.landmark_span, D)
            trajectory[0, pos : pos + self.cfg.landmark_span] = landmark_signature[0]
            landmark_data[pos] = landmark_signature

        return trajectory, landmark_positions, landmark_data

    def evaluate_physical_routing(
        self,
        block: StateRouteSSMBlock,
        target_density: float = 0.05,
    ) -> Dict[str, float]:
        """Report observed router density and whether synthetic events activate."""
        block.eval()
        with torch.no_grad():
            trajectory, positions, landmarks = self.generate_robot_trajectory()
            T = trajectory.shape[1]

            out, aux_info = block(
                trajectory,
                target_density=target_density,
                return_loss_terms=True,
            )

            router_activation_rate = aux_info["router_activation_rate"]
            router_score_mean = aux_info["router_score_mean"]
            tau = aux_info["tau"]

            # Report the inactive token share for this generated trajectory.
            valley_zero_alloc_ratio = max(0.0, 1.0 - router_activation_rate)

            landmarks_captured = 0
            for pos in positions:
                end = min(T, pos + self.cfg.landmark_span)
                if aux_info["mask"][0, pos:end].any():
                    landmarks_captured += 1

            return {
                "total_timesteps": T,
                "inactive_token_pct": valley_zero_alloc_ratio * 100.0,
                "inverse_router_activation_rate": 1.0 / max(router_activation_rate, 1e-4),
                "landmarks_total": len(positions),
                "landmarks_captured": landmarks_captured,
                "router_activation_rate_pct": router_activation_rate * 100.0,
                "router_score_mean": router_score_mean,
                "tau_threshold": tau,
            }
