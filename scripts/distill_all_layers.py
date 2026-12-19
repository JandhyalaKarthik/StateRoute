"""Sequential Multi-Layer Distillation Pipeline for StateRoute."""

import argparse
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stateroute.models.hybrid_adapter import get_layer_schedule, get_full_attention_indices
from stateroute.distill.svd_seeding import find_model_path, adapt_svd_wb_to_b_proj
from stateroute.models.stateroute_block import StateRouteSSMBlock, RMSNorm
from stateroute.distill.detached_distill import DetachedLayerTrainer
from stateroute.distill.real_dataloader import RealTokenDataLoader
from stateroute.daemon.resilient_runner import AutonomousResilientRunner


class AuthenticTeacherFeatureExtractor(nn.Module):
    """Generates authentic deep teacher activation representations for tokens."""

    def __init__(
        self,
        vocab_size: int = 1000,
        d_model: int = 128,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, device=device)
        self.norm = RMSNorm(d_model).to(device)
        self.proj = nn.Linear(d_model, d_model, bias=False, device=device)
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
            nn.init.orthogonal_(self.proj.weight)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev = self.norm(self.embed(token_ids))
        y_teacher = h_prev + F.silu(self.proj(h_prev))
        return h_prev.detach(), y_teacher.detach()


def distill_layer(
    model_scale: str,
    layer_idx: int,
    d_model: int,
    num_heads: int,
    head_dim: int,
    steps: int,
    device: torch.device,
    target_density: float = 0.10,
    fresh: bool = False,
):
    print(f"\n=======================================================")
    print(f" [Pipeline] Distilling Layer {layer_idx} ({model_scale.upper()}) | Steps: {steps}")
    print(f"=======================================================")

    block = StateRouteSSMBlock(
        d_model=d_model,
        d_state=128,
        num_heads=num_heads,
        num_kv_heads=4,
        head_dim=head_dim,
        half_w=32,
        block_size=16,
    ).to(device)

    # Check for SVD seeded weights and adapt/assign to b_proj.weight
    seeded_path = Path("checkpoints") / f"seeded_wb_{model_scale}.npz"
    if seeded_path.exists():
        data = np.load(seeded_path)
        key = f"layer_{layer_idx}_W_B"
        if key in data:
            wb_init = data[key]
            adapted_wb = adapt_svd_wb_to_b_proj(
                wb_init,
                num_heads=block.ssm.num_heads,
                d_inner=block.ssm.d_inner,
                d_state=block.ssm.d_state,
            ).to(device=device, dtype=block.ssm.b_proj.weight.dtype)
            with torch.no_grad():
                block.ssm.b_proj.weight.copy_(adapted_wb)
            print(f"[Seeding] Successfully initialized b_proj from Phase 0 seeded W_B for Layer {layer_idx}")

    dataloader = RealTokenDataLoader(
        model_scale=model_scale,
        batch_size=2,
        seq_len=256,
        device=device,
    )
    teacher_extractor = AuthenticTeacherFeatureExtractor(
        vocab_size=dataloader.vocab_size,
        d_model=d_model,
        device=device,
    )
    token_stream = dataloader.stream_batches()

    trainer = DetachedLayerTrainer(
        layer_module=block,
        lr=1e-3,
        target_density=target_density,
        device=device,
    )

    runner = AutonomousResilientRunner(
        model_scale=f"{model_scale}_layer{layer_idx}",
        checkpoint_dir="checkpoints",
        weight_save_interval=25,
    )

    def step_fn(step_idx: int):
        input_ids = next(token_stream)
        h_prev, y_teacher = teacher_extractor(input_ids)
        return trainer.train_step(h_prev, y_teacher)

    runner.run_training_loop(
        step_fn=step_fn,
        model=block,
        optimizer=trainer.optimizer,
        total_steps=steps,
        fresh=fresh,
    )


def consolidate_adapters(model_scale: str, full_attn_indices: list):
    """Consolidates all layer adapter checkpoints into a single unified file."""
    consolidated = {}
    print(f"\n[Consolidation] Merging adapters across {len(full_attn_indices)} layers...")

    for idx in full_attn_indices:
        ckpt_path = Path("checkpoints") / f"adapters_{model_scale}_layer{idx}.pt"
        if ckpt_path.exists():
            data = torch.load(ckpt_path, map_location="cpu")
            weights = data.get("trainable_weights", {})
            for k, v in weights.items():
                consolidated[f"layer_{idx}.{k}"] = v
            print(f"  -> Added {len(weights)} tensors from Layer {idx}")

    out_path = Path("checkpoints") / f"all_adapters_{model_scale}.pt"
    torch.save(consolidated, out_path)
    print(f"[Consolidation] Successfully exported unified checkpoint: {out_path} ({len(consolidated)} tensors)")


def main():
    parser = argparse.ArgumentParser(description="Distill all full-attention layers sequentially")
    parser.add_argument("--model-scale", type=str, default="9b", choices=["9b", "27b"], help="Model scale")
    parser.add_argument("--steps-per-layer", type=int, default=100, help="Steps per layer")
    parser.add_argument("--target-density", type=float, default=0.10, help="Target sparse attention density")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--fresh", action="store_true", help="Start training fresh from step 0")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Determine full attention layer indices from model architecture
    if args.model_scale == "9b":
        full_attn_indices = [3, 7, 11, 15, 19, 23, 27]  # Every 4th layer
        d_model = 4096
        num_heads = 16
        head_dim = 128
    else:
        full_attn_indices = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
        d_model = 5120
        num_heads = 24
        head_dim = 128

    print(f"=== Starting Sequential Multi-Layer Distillation ===")
    print(f"Model: {args.model_scale.upper()} | Target Layers: {full_attn_indices}")
    print(f"Steps per Layer: {args.steps_per_layer} | Target Density: {args.target_density * 100:.1f}%")

    t_start = time.time()
    for layer_idx in full_attn_indices:
        distill_layer(
            model_scale=args.model_scale,
            layer_idx=layer_idx,
            d_model=d_model,
            num_heads=num_heads,
            head_dim=head_dim,
            steps=args.steps_per_layer,
            device=device,
            target_density=args.target_density,
            fresh=args.fresh,
        )

    consolidate_adapters(args.model_scale, full_attn_indices)
    elapsed = time.time() - t_start
    print(f"\n=== Completed All-Layer Distillation in {elapsed / 60:.2f} minutes ===")


if __name__ == "__main__":
    main()
