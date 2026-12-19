"""Physical AI 6-DOF Embodied Telemetry & Kinematics Generator.

Simulates 50 Hz high-frequency 6-DOF robotics / autonomous marine kinematics:
  - 3 Linear axes (Surge, Sway, Heave)
  - 3 Angular axes (Roll, Pitch, Yaw)

Evaluates the core StateRoute physical AI theorems:
  1. Valley Zero-Allocation: 90%+ smooth inertial drift produces zero KV-cache
     allocations, running entirely inside the continuous Mamba-2 state.
  2. Landmark Capture & Morse Watershed: Rare structural shocks / visual landmarks
     trigger Morse watershed forward-dilation (+16 frames), tenuring exact landmark
     coordinates into Zone 3 for long-horizon loop closure.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import IterableDataset


@dataclass
class PhysicalAI6DOFConfig:
    total_timesteps: int = 2048         # Sequence length (e.g. ~40s at 50 Hz)
    d_model: int = 768                  # Model state embedding dimension
    num_channels: int = 6               # 6-DOF axes: [vx, vy, vz, wx, wy, wz]
    num_landmarks: int = 4              # Sparse loop-closure landmarks
    landmark_span: int = 16             # Multi-frame landmark event duration
    noise_std: float = 0.05             # Sensor jitter / IMU Brownian noise
    drift_rate: float = 0.02            # Kinematic acceleration drift
    device: str = "cpu"


def generate_6dof_trajectory_batch(
    config: PhysicalAI6DOFConfig,
    batch_size: int = 2,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, List[List[int]], Dict[str, Any]]:
    """
    Generates a batch of continuous 6-DOF kinematics trajectories mapped to d_model.

    Args:
        config: configuration parameters
        batch_size: number of independent trajectories
        device: target PyTorch device
    Returns:
        x: [B, T, D] state embedding sequence
        landmark_positions: list of landmark start positions per batch item
        metadata: trajectory metadata and raw kinematics
    """
    target_device = torch.device(device or config.device)
    T = config.total_timesteps
    D = config.d_model
    C = config.num_channels
    num_lm = config.num_landmarks
    span = config.landmark_span

    # Projection matrix from 6 physical channels to d_model embedding space
    # (reproducible orthogonal projection)
    rng = np.random.RandomState(42)
    proj_matrix = torch.tensor(
        rng.randn(C, D) / np.sqrt(C), dtype=torch.float32, device=target_device
    )

    batch_trajectories = torch.zeros(batch_size, T, D, device=target_device)
    batch_landmarks = []
    metadata_list = []

    for b in range(batch_size):
        # 1. Continuous smooth kinematics: constant-velocity + Markov sensor jitter
        raw_kinematics = torch.zeros(T, C, device=target_device)
        velocity = torch.randn(1, C, device=target_device) * 0.1
        state = torch.zeros(1, C, device=target_device)

        for t in range(T):
            state = state + velocity + torch.randn(1, C, device=target_device) * config.noise_std
            raw_kinematics[t] = state[0]

        # 2. Insert sparse structural shocks (landmarks)
        spacing = T // (num_lm + 1)
        positions = []
        landmark_data = {}

        for i in range(num_lm):
            pos = 64 + i * spacing
            if pos + span >= T:
                break
            positions.append(pos)

            # High-information structural shock (e.g. sharp docking maneuver, obstacle avoidance)
            # Distinct kinematic spike signature of amplitude 4.0
            shock_signature = 4.0 * torch.randn(span, C, device=target_device)
            raw_kinematics[pos : pos + span] = shock_signature
            landmark_data[pos] = shock_signature.cpu()

        batch_landmarks.append(positions)

        # 3. Project raw 6-DOF kinematics to model dimension d_model
        x_proj = torch.matmul(raw_kinematics, proj_matrix) # [T, D]
        batch_trajectories[b] = x_proj

        metadata_list.append({
            "landmark_positions": positions,
            "raw_kinematics_std": raw_kinematics.std().item(),
        })

    return (
        batch_trajectories,
        batch_landmarks,
        {"batch_meta": metadata_list, "proj_matrix": proj_matrix},
    )


class PhysicalAI6DOFDataset(IterableDataset):
    """Infinite streaming dataset yielding 6-DOF continuous kinematics batches."""

    def __init__(
        self,
        config: PhysicalAI6DOFConfig,
        batch_size: int = 2,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.config = config
        self.batch_size = batch_size
        self.max_samples = max_samples

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, List[List[int]]]]:
        count = 0
        while self.max_samples is None or count < self.max_samples:
            trajectories, landmarks, _ = generate_6dof_trajectory_batch(
                self.config, batch_size=self.batch_size, device="cpu"
            )
            yield trajectories, landmarks
            count += self.batch_size
