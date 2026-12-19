"""Phase 0: Zero-Cost Eidetic Weight Inheritance & SVD Projection Seeding."""

import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import torch

from stateroute.models.hybrid_adapter import get_layer_schedule, get_full_attention_indices


def adapt_svd_wb_to_b_proj(
    W_B: Union[np.ndarray, torch.Tensor],
    num_heads: int,
    d_inner: int,
    d_state: int,
) -> torch.Tensor:
    """Adapts SVD-derived W_B matrix [d_model, d_state] to student b_proj.weight [num_heads * d_state, d_inner].

    Args:
        W_B: numpy array or torch Tensor of shape [d_model, d_state] or similar.
        num_heads: number of SSM heads in student.
        d_inner: input dimension to b_proj in student.
        d_state: state dimension per head.

    Returns:
        adapted_weight: PyTorch FP32 tensor of shape [num_heads * d_state, d_inner].
    """
    if isinstance(W_B, torch.Tensor):
        wb_t = W_B.detach().clone().to(dtype=torch.float32, device="cpu")
    else:
        wb_t = torch.from_numpy(np.asarray(W_B, dtype=np.float32))

    if wb_t.ndim != 2:
        raise ValueError(f"W_B must be a 2D matrix, got shape {wb_t.shape}")

    d_model_in, rank_in = wb_t.shape
    if rank_in != d_state:
        if rank_in < d_state:
            pad = torch.zeros(d_model_in, d_state - rank_in, dtype=wb_t.dtype)
            wb_t = torch.cat([wb_t, pad], dim=1)
        else:
            wb_t = wb_t[:, :d_state]

    # Transpose to [d_state, d_model]
    wb_trans = wb_t.transpose(0, 1)

    # Adapt second dimension to d_inner
    if d_model_in != d_inner:
        if d_model_in < d_inner:
            reps = math.ceil(d_inner / d_model_in)
            wb_trans = wb_trans.repeat(1, reps)[:, :d_inner]
        else:
            wb_trans = wb_trans[:, :d_inner]

    # Tile across num_heads: [num_heads * d_state, d_inner]
    out_weight = wb_trans.repeat(num_heads, 1)
    return out_weight


def find_model_path(model_scale: str = "9b") -> Path:
    """Finds cached HuggingFace snapshot directory for 9b or 27b."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if model_scale.lower() in ["9b", "9", "small"]:
        pattern = "models--mlx-community--Qwen3.5-9B-OptiQ-4bit/snapshots/*"
    elif model_scale.lower() in ["27b", "30b", "27", "large"]:
        pattern = "models--mlx-community--Qwen3.5-27B-8bit/snapshots/*"
    else:
        raise ValueError(f"Unknown model scale: {model_scale}")

    matches = list(hub_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No cached snapshot found matching: {pattern}")
    return matches[0]


def seed_wb_from_wk(
    wk_matrix: np.ndarray,
    d_state: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes truncated SVD of teacher's Key projection matrix W_K = U Sigma V^T in FP32.
    
    Returns:
        W_B: [d_model, d_state] initialized as V[:, :d_state] @ diag(Sigma[:d_state])
        singular_values: top-d_state singular values
        energy_ratio: fraction of Frobenius norm energy preserved in top d_state components
    """
    # Ensure FP32 precision to prevent underflow
    wk_fp32 = wk_matrix.astype(np.float32)

    # Compute SVD: wk = U @ diag(S) @ Vt
    # wk shape is [num_heads * head_dim, d_model] or [d_model, num_heads * head_dim]
    U, S, Vt = np.linalg.svd(wk_fp32, full_matrices=False)

    # Total energy (Frobenius norm squared)
    total_energy = np.sum(S ** 2)
    top_energy = np.sum(S[:d_state] ** 2)
    energy_ratio = float(top_energy / (total_energy + 1e-9))

    # W_B^(0) = V[:, :d_state] @ diag(Sigma[:d_state])
    # V is Vt.T -> shape [d_model, d_model]
    V = Vt.T
    V_k = V[:, :d_state]          # [d_model, d_state]
    S_k = np.diag(S[:d_state])     # [d_state, d_state]
    W_B = np.matmul(V_k, S_k)      # [d_model, d_state]

    return W_B, S[:d_state], energy_ratio


def run_svd_seeding_on_model(
    model_scale: str = "9b",
    d_state: int = 128,
    output_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Iterates over full-attention layers of cached model, dequantizes W_K to FP32,
    extracts SVD, and saves seeded W_B weights.
    """
    model_dir = find_model_path(model_scale)
    config_path = model_dir / "config.json"
    with open(config_path, "r") as f:
        cfg = json.load(f)

    layer_schedule = get_layer_schedule(cfg)
    full_attn_indices = get_full_attention_indices(layer_schedule)

    print(f"[{model_scale.upper()}] Total layers: {len(layer_schedule)}")
    print(f"[{model_scale.upper()}] Full attention layer count: {len(full_attn_indices)}")
    print(f"[{model_scale.upper()}] Full attention indices: {full_attn_indices}")

    if dry_run:
        return {
            "model_scale": model_scale,
            "total_layers": len(layer_schedule),
            "full_attn_layers": full_attn_indices,
            "status": "dry_run_complete",
        }

    # Load weights using mlx.core
    import mlx.core as mx

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    print(f"Found {len(safetensors_files)} safetensors shard files.")

    # Build key-to-file index
    index_path = model_dir / "model.safetensors.index.json"
    key_to_file = {}
    if index_path.exists():
        with open(index_path, "r") as f:
            idx_data = json.load(f)
            key_to_file = idx_data.get("weight_map", {})

    seeded_weights = {}
    diagnostics = {}

    for layer_idx in full_attn_indices:
        print(f"Processing Layer {layer_idx} (Full Attention)...")
        w_key = f"language_model.model.layers.{layer_idx}.self_attn.k_proj.weight"
        s_key = f"language_model.model.layers.{layer_idx}.self_attn.k_proj.scales"
        b_key = f"language_model.model.layers.{layer_idx}.self_attn.k_proj.biases"

        # Find which shard holds w_key
        shard_name = key_to_file.get(w_key)
        shard_path = model_dir / shard_name if shard_name else safetensors_files[0]

        shard = mx.load(str(shard_path))
        if w_key not in shard:
            # Fallback search all shards
            for sf in safetensors_files:
                candidate = mx.load(str(sf))
                if w_key in candidate:
                    shard = candidate
                    break

        w = shard[w_key]
        s = shard.get(s_key, None)
        b = shard.get(b_key, None)

        # Dequantize layer-by-layer
        if s is not None and b is not None:
            # Check quantization bits from config
            bits = cfg.get("quantization", {}).get("bits", 8)
            group_size = cfg.get("quantization", {}).get("group_size", 64)
            dq = mx.dequantize(w, s, b, group_size=group_size, bits=bits)
        else:
            dq = w

        # Convert to numpy FP32 on CPU
        wk_np = np.array(dq.astype(mx.float32))

        # Immediate cleanup of MLX tensors
        del w, s, b, dq, shard
        gc.collect()

        # Compute SVD Seeding
        W_B, singular_vals, energy_ratio = seed_wb_from_wk(wk_np, d_state=d_state)

        seeded_weights[f"layer_{layer_idx}_W_B"] = W_B
        diagnostics[f"layer_{layer_idx}"] = {
            "top_singular_val": float(singular_vals[0]),
            "min_singular_val": float(singular_vals[-1]),
            "energy_preserved": energy_ratio,
        }
        print(f"  -> Energy Preserved: {energy_ratio * 100:.2f}% | Top Singular Val: {singular_vals[0]:.4f}")

        del wk_np
        gc.collect()

    # Save seeded weights atomically
    if output_path is None:
        output_path = Path("checkpoints") / f"seeded_wb_{model_scale}.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_path, **seeded_weights)
    print(f"Saved seeded W_B weights to {output_path}")

    diag_path = output_path.with_suffix(".json")
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2)

    return {
        "output_path": str(output_path),
        "layers_seeded": len(full_attn_indices),
        "diagnostics": diagnostics,
    }
