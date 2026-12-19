"""Real-World Embodied Kinematics & Robotics Telemetry Streamer for StateRoute-130M.

Streams genuine 50 Hz high-frequency kinematics from the Hugging Face Hub (e.g. `lerobot/pusht`)
directly over HTTP into Apple Unified Memory with zero disk footprint.

Evaluates StateRoute in high-kurtosis physical environments:
  1. High Kurtosis (Leptokurtic Trajectories):
     Smooth inertial drift forms long, stationary valleys (kurtosis >> 3),
     punctuated by rare, sharp contact / impact collisions (topological peaks).
  2. Valley Zero-Allocation Theorem:
     Smooth cruising produces 0 KV-cache allocations, running 100% inside continuous Mamba-2 SSM state.
  3. Morse Watershed Dilation & Landmark Capture:
     Physical contact collisions / boundary interactions trigger 0-D persistent homology peaks,
     dilating (+16 frames) into Zone 3 Eidetic Attention for long-horizon loop closure.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import IterableDataset


@dataclass
class RealEmbodiedConfig:
    repo_id: str = "lerobot/pusht"       # Hugging Face LeRobot dataset
    total_timesteps: int = 1024         # Sequence length (e.g. ~20.5s at 50 Hz)
    d_model: int = 768                  # StateRoute-130M model dimension
    num_channels: int = 6               # 6-channel kinematic representation: [pos_x, pos_y, vel_x, vel_y, acc_x, acc_y]
    shock_z_threshold: float = 2.5      # Z-score threshold for identifying real physical shock landmarks
    device: str = "cpu"


_CACHED_FRAMES: List[Dict[str, Any]] = []


def stream_lerobot_kinematics_frames(
    repo_id: str = "lerobot/pusht",
    split: str = "train",
) -> Iterator[Dict[str, Any]]:
    """
    Streams raw robot telemetry frames directly from Hugging Face over HTTP without downloading videos.
    Utilizes an in-memory session cache to avoid redundant SSL handshakes across test runs.
    """
    global _CACHED_FRAMES
    # First yield cached frames
    for f in _CACHED_FRAMES:
        yield f

    from datasets import load_dataset
    ds = load_dataset(repo_id, split=split, streaming=True)
    count = 0
    for frame in ds:
        count += 1
        if count <= len(_CACHED_FRAMES):
            continue

        st = frame.get("observation.state")
        act = frame.get("action")
        ts = frame.get("timestamp", 0.0)
        ep = frame.get("episode_index", 0)

        # Convert to float list
        if isinstance(st, torch.Tensor):
            st = st.tolist()
        elif hasattr(st, "tolist"):
            st = st.tolist()

        if isinstance(act, torch.Tensor):
            act = act.tolist()
        elif hasattr(act, "tolist"):
            act = act.tolist()

        item = {
            "episode_index": ep,
            "timestamp": ts,
            "state": st,
            "action": act,
        }
        _CACHED_FRAMES.append(item)
        yield item


def extract_real_6channel_kinematics(
    frames: List[Dict[str, Any]],
) -> Tuple[np.ndarray, List[int], Dict[str, float]]:
    """
    Extracts 6 continuous kinematic channels from genuine LeRobot frames:
      Channel 0: End-effector X position
      Channel 1: End-effector Y position
      Channel 2: Velocity Vx (1st difference of X)
      Channel 3: Velocity Vy (1st difference of Y)
      Channel 4: Acceleration Ax (2nd difference of X / shock signal)
      Channel 5: Acceleration Ay (2nd difference of Y / shock signal)

    Returns:
      kinematics: [T, 6] float32 array
      landmark_indices: list of frame indices where genuine physical contact shock occurs
      metrics: dictionary containing computed kurtosis, skewness, and variance
    """
    T = len(frames)
    pos_list = []
    for f in frames:
        st = f["state"]
        if st is not None and len(st) >= 2:
            pos_list.append([float(st[0]), float(st[1])])
        else:
            pos_list.append([0.0, 0.0])

    pos = np.array(pos_list, dtype=np.float32)  # [T, 2]

    # Compute 1st temporal difference (Velocity) with causal zero-padding
    vel = np.zeros_like(pos)
    vel[1:] = np.diff(pos, axis=0)

    # Compute 2nd temporal difference (Acceleration / Impact Force)
    acc = np.zeros_like(pos)
    acc[2:] = np.diff(vel[1:], axis=0)

    # Construct 6-channel kinematic matrix
    kinematics = np.concatenate([pos, vel, acc], axis=-1)  # [T, 6]

    # Normalize channels to zero-mean, unit-variance with numerical safety floor
    std = kinematics.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    mean = kinematics.mean(axis=0, keepdims=True)
    kinematics_norm = (kinematics - mean) / std

    # Measure sample excess kurtosis on acceleration channels (genuine high-kurtosis environment)
    acc_kurtosis_x = float(stats.kurtosis(acc[:, 0], fisher=True))
    acc_kurtosis_y = float(stats.kurtosis(acc[:, 1], fisher=True))
    vel_kurtosis_x = float(stats.kurtosis(vel[:, 0], fisher=True))
    vel_kurtosis_y = float(stats.kurtosis(vel[:, 1], fisher=True))

    # Identify structural contact shock landmarks (acc norm z-score > threshold)
    acc_norm = np.linalg.norm(acc, axis=-1)  # [T]
    acc_mean = acc_norm.mean()
    acc_std = max(float(acc_norm.std()), 1e-6)
    z_scores = (acc_norm - acc_mean) / acc_std

    landmark_indices = []
    # Find local peaks where z_score > 2.5, spaced at least 32 frames apart
    min_spacing = 32
    last_idx = -min_spacing
    for t in range(2, T - 2):
        if z_scores[t] > 2.5:
            # Check local peak
            if z_scores[t] >= z_scores[t - 1] and z_scores[t] >= z_scores[t + 1]:
                if t - last_idx >= min_spacing:
                    landmark_indices.append(t)
                    last_idx = t

    # If no shocks found in the snippet (e.g. very quiet sequence), pick top 3 peaks
    if len(landmark_indices) == 0:
        top_indices = np.argsort(z_scores)[::-1]
        for idx in top_indices:
            if idx > 16 and idx < T - 16:
                if all(abs(idx - prev) >= min_spacing for prev in landmark_indices):
                    landmark_indices.append(int(idx))
                    if len(landmark_indices) >= 3:
                        break
        landmark_indices.sort()

    metrics = {
        "acc_kurtosis_x": acc_kurtosis_x,
        "acc_kurtosis_y": acc_kurtosis_y,
        "vel_kurtosis_x": vel_kurtosis_x,
        "vel_kurtosis_y": vel_kurtosis_y,
        "max_kurtosis": max(acc_kurtosis_x, acc_kurtosis_y, vel_kurtosis_x, vel_kurtosis_y),
        "acc_z_max": float(np.max(z_scores)),
        "num_shocks_detected": len(landmark_indices),
    }

    return kinematics_norm, landmark_indices, metrics


def generate_real_embodied_batch(
    config: RealEmbodiedConfig,
    batch_size: int = 2,
    device: Optional[Union[str, torch.device]] = None,
    stream_iterator: Optional[Iterator[Dict[str, Any]]] = None,
) -> Tuple[torch.Tensor, List[List[int]], Dict[str, Any]]:
    """
    Generates a batch of continuous state embeddings [B, T, D] from actual streamed LeRobot internet telemetry.

    Args:
        config: RealEmbodiedConfig
        batch_size: number of independent trajectories
        device: target PyTorch device (CPU or MPS)
        stream_iterator: optional pre-existing frame iterator
    Returns:
        x: [B, T, D] state embedding sequence
        landmark_positions: list of landmark start positions per batch item
        metadata: trajectory metadata and computed statistics
    """
    target_device = torch.device(device or config.device)
    T = config.total_timesteps
    D = config.d_model
    C = config.num_channels

    if stream_iterator is None:
        stream_iterator = stream_lerobot_kinematics_frames(repo_id=config.repo_id)

    # Deterministic orthogonal projection matrix from 6 physical channels to d_model (768)
    rng = np.random.RandomState(42)
    proj_matrix = torch.tensor(
        rng.randn(C, D) / np.sqrt(C), dtype=torch.float32, device=target_device
    )

    batch_trajectories = torch.zeros(batch_size, T, D, device=target_device)
    batch_landmarks = []
    batch_metrics = []

    for b in range(batch_size):
        frames = []
        for _ in range(T):
            frames.append(next(stream_iterator))

        kinematics_norm, landmark_indices, metrics = extract_real_6channel_kinematics(frames)

        # Convert to PyTorch tensor
        kin_tensor = torch.tensor(kinematics_norm, dtype=torch.float32, device=target_device)

        # Project 6-channel kinematics to d_model embedding space
        x_proj = torch.matmul(kin_tensor, proj_matrix) # [T, D]
        batch_trajectories[b] = x_proj
        batch_landmarks.append(landmark_indices)
        batch_metrics.append(metrics)

    metadata = {
        "batch_metrics": batch_metrics,
        "repo_id": config.repo_id,
        "total_timesteps": T,
        "d_model": D,
        "proj_matrix": proj_matrix,
    }

    return batch_trajectories, batch_landmarks, metadata


class RealEmbodiedDataset(IterableDataset):
    """
    High-performance streaming dataset yielding continuous 6-DOF kinematics batches
    directly from Hugging Face Hub internet streams.
    """

    def __init__(
        self,
        config: RealEmbodiedConfig,
        batch_size: int = 2,
        max_batches: Optional[int] = None,
    ):
        super().__init__()
        self.config = config
        self.batch_size = batch_size
        self.max_batches = max_batches

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, List[List[int]], Dict[str, Any]]]:
        stream = stream_lerobot_kinematics_frames(repo_id=self.config.repo_id)
        batch_count = 0
        while self.max_batches is None or batch_count < self.max_batches:
            batch_traj, batch_landmarks, meta = generate_real_embodied_batch(
                self.config,
                batch_size=self.batch_size,
                device="cpu",
                stream_iterator=stream,
            )
            yield batch_traj, batch_landmarks, meta
            batch_count += 1
