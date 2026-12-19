"""Trap 2 Solution: Layer-Local Detached Distillation (stop_grad at Layer Boundaries)."""

from typing import Dict, Any, Optional
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from stateroute.models.stateroute_block import StateRouteSSMBlock


class LayerLocalDistillationLoss(nn.Module):
    """
    Computes normalized L2 hidden-state matching loss plus Lagrangian sparsity penalty:
      Loss = || y_teacher - y_student ||_2 / || y_teacher ||_2 + lambda_dual * max(0, density - rho)
    """

    def __init__(self, target_density: float = 0.10):
        super().__init__()
        self.target_density = target_density

    def forward(
        self,
        y_student: torch.Tensor,
        y_teacher: torch.Tensor,
        lambda_dual: torch.Tensor,
        actual_density: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Relative L2 Norm
        l2_diff = torch.norm(y_teacher - y_student, p=2, dim=-1).mean()
        l2_ref = torch.norm(y_teacher, p=2, dim=-1).mean() + 1e-6
        rel_l2_loss = l2_diff / l2_ref

        # Dual Lagrangian Sparsity Constraint
        sparsity_violation = F.relu(actual_density - self.target_density)
        lagrangian_penalty = lambda_dual * sparsity_violation

        total_loss = rel_l2_loss + lagrangian_penalty
        return total_loss, rel_l2_loss, sparsity_violation


class DetachedLayerTrainer:
    """
    Trains a single StateRoute block detached from other layers.
    Inputs are frozen, detached teacher hidden states.
    Backpropagation is strictly confined to the layer's StateRoute adapter.
    """

    def __init__(
        self,
        layer_module: StateRouteSSMBlock,
        lr: float = 1e-4,
        target_density: float = 0.10,
        device: torch.device = torch.device("cpu"),
    ):
        self.layer = layer_module.to(device)
        self.device = device
        self.target_density = target_density

        # Separate 2D weight matrices (weight decay) from 1D biases/scalars like tau (no decay)
        decay_params = []
        no_decay_params = []
        for name, p in self.layer.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 1 or name.endswith(".bias") or name == "tau":
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.01},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
        )
        self.loss_fn = LayerLocalDistillationLoss(target_density=target_density)

    def train_step(
        self,
        h_prev_teacher: torch.Tensor,
        y_target_teacher: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Executes one detached layer distillation step.
        
        Args:
            h_prev_teacher: [B, L, D] detached input hidden state
            y_target_teacher: [B, L, D] target teacher output for this layer
        """
        self.optimizer.zero_grad()

        # Detach inputs explicitly (stop_gradient)
        x_in = h_prev_teacher.detach()
        y_ref = y_target_teacher.detach()

        # Forward pass through student StateRoute block
        y_pred, aux_info = self.layer(x_in, target_density=self.target_density, return_loss_terms=True)

        router_activation_rate = aux_info["router_activation_rate_tensor"]
        lambda_dual = self.layer.lambda_dual

        # Compute loss
        loss, rel_l2, violation = self.loss_fn(
            y_pred, y_ref, lambda_dual, router_activation_rate
        )

        # Backprop strictly inside this layer
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.layer.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Projected gradient ascent on lambda_dual (Lagrangian multiplier)
        with torch.no_grad():
            self.layer.lambda_dual.add_(0.01 * violation)
            self.layer.lambda_dual.clamp_(min=0.0, max=10.0)

        return {
            "loss": loss.item(),
            "rel_l2": rel_l2.item(),
            "router_activation_rate": router_activation_rate.item(),
            "lambda_dual": self.layer.lambda_dual.item(),
            "violation": violation.item(),
            "tau": self.layer.tau.item(),
        }
