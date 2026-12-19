"""Stage 3: Continuous Backbone — Mamba-2 Block-SSD Associative Scan for StateRoute-130M."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class Mamba2BlockSSD(nn.Module):
    """
    Continuous Mamba-2 State Space Duality (SSD) backbone for 130M model.
    Processes 100% of tokens to capture local syntax, smooth kinematics,
    and short-horizon context without KV-cache explosion.

    Implements a chunked scan with A = -exp(A_log):
      H_t = exp(A * Delta_t) * H_{t-1} + Delta_t * x_t^(h) * B_t^T
      y_t^(h) = H_t * C_t + D_h * x_t^(h)

    The canonical 130M config has d_inner=1,536 but scans only
    num_heads*d_head=768 channels; the remaining convolution channels bypass
    the recurrent update before output projection.
    """

    def __init__(
        self,
        d_model: int = 768,
        d_state: int = 64,
        d_conv: int = 4,
        num_heads: int = 12,
        head_dim: Optional[int] = 64,
        expand: int = 2,
        chunk_size: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.num_heads = num_heads
        self.expand = expand
        self.chunk_size = chunk_size

        if head_dim is not None:
            self.head_dim = head_dim
        else:
            self.head_dim = d_model // num_heads

        self.d_inner = self.expand * self.d_model

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner, bias=False)

        # Short causal depthwise 1D conv (hardware noise filter)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,  # causal left padding
        )

        # Projections: Delta, B, C, Gate, Out
        self.dt_proj = nn.Linear(self.d_inner, num_heads, bias=True)
        self.b_proj = nn.Linear(self.d_inner, num_heads * d_state, bias=False)
        self.c_proj = nn.Linear(self.d_inner, num_heads * d_state, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Log decay parameter A
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, num_heads + 1, dtype=torch.float32)).unsqueeze(-1)
        )
        # Direct skip connection D
        self.D = nn.Parameter(torch.ones(num_heads))

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass over sequence x [B, L, D].

        Args:
            x: [B, L, D] input activations
            prev_state: Optional[torch.Tensor] of shape [B, num_heads, head_dim, d_state]
            conv_state: Optional[torch.Tensor] of shape [B, d_inner, d_conv - 1]

        Returns:
            y: [B, L, D] SSM output
            B_norm: [B, L] L2 norm of B projection for topological router
            next_ssm_state: [B, num_heads, head_dim, d_state]
            next_conv_state: [B, d_inner, d_conv - 1]
        """
        B, L, D = x.shape
        x_proj = self.in_proj(x)  # [B, L, d_inner]
        u = x_proj.transpose(1, 2)  # [B, d_inner, L]

        # 1. Causal Depthwise Conv1D with Persistent Rolling State Buffer
        k_size = self.d_conv
        if conv_state is None:
            conv_state = torch.zeros(
                B, self.d_inner, k_size - 1,
                device=x.device, dtype=x.dtype,
            )

        conv_in = torch.cat([conv_state, u], dim=-1)  # [B, d_inner, (d_conv - 1) + L]
        next_conv_state = conv_in[:, :, -(k_size - 1):]

        x_conv = F.conv1d(
            conv_in,
            weight=self.conv1d.weight,
            bias=self.conv1d.bias,
            groups=self.d_inner,
        )  # [B, d_inner, L]
        x_conv = F.silu(x_conv).transpose(1, 2)  # [B, L, d_inner]

        # 2. Projections
        dt = F.softplus(self.dt_proj(x_conv))   # [B, L, H]
        B_mat = self.b_proj(x_conv).view(B, L, self.num_heads, self.d_state) # [B, L, H, d_state]
        C_mat = self.c_proj(x_conv).view(B, L, self.num_heads, self.d_state) # [B, L, H, d_state]

        # Project or split inner dimension across heads for x
        # Each head takes d_head elements (with expand=2, d_inner = 2 * H * d_head, so chunk/slice or project)
        if self.d_inner == self.num_heads * self.head_dim:
            x_head = x_conv.view(B, L, self.num_heads, self.head_dim)
        else:
            x_head = x_conv[:, :, : self.num_heads * self.head_dim].contiguous().view(
                B, L, self.num_heads, self.head_dim
            )

        # Extract B_norm for Stage 2 Topological Router: [B, L]
        # L2 norm over d_state, max over heads
        B_norm = torch.norm(B_mat, p=2, dim=-1).max(dim=-1).values

        # 3. Vectorized Chunked 1-Semiseparable Block-SSD Scan (Dao & Gu, 2024)
        A = -torch.exp(self.A_log)  # [H, 1]

        if L == 1:
            # Fast-path for single-token autoregressive generation
            dt_t = dt.squeeze(1)[:, :, None, None]                    # [B, H, 1, 1]
            dA_t = torch.exp(A.view(1, self.num_heads, 1, 1) * dt_t) # [B, H, 1, 1]
            x_t = x_head.squeeze(1)[:, :, :, None]                   # [B, H, head_dim, 1]
            B_t = B_mat.squeeze(1)[:, :, None, :]                    # [B, H, 1, d_state]
            C_t = C_mat.squeeze(1)[:, :, None, :]                    # [B, H, 1, d_state]

            curr_state = (
                prev_state
                if prev_state is not None
                else torch.zeros(
                    B, self.num_heads, self.head_dim, self.d_state,
                    device=x.device, dtype=x.dtype
                )
            )
            # Continuous-to-discrete ZOH state update scaled by dt_t
            curr_state = dA_t * curr_state + dt_t * torch.matmul(x_t, B_t)
            y_t = torch.matmul(curr_state, C_t.transpose(-1, -2)).squeeze(-1)
            y_t = y_t + self.D.view(1, self.num_heads, 1) * x_head.squeeze(1)

            # Reconstruct inner projection
            if self.d_inner == self.num_heads * self.head_dim:
                y_inner = y_t.reshape(B, 1, self.d_inner)
            else:
                y_inner = x_conv.clone()
                y_inner[:, :, : self.num_heads * self.head_dim] = y_t.reshape(
                    B, 1, self.num_heads * self.head_dim
                )

            y = self.out_proj(y_inner)
            return y, B_norm, curr_state, next_conv_state

        Q = self.chunk_size
        pad = (Q - (L % Q)) % Q
        if pad > 0:
            x_pad = torch.cat([x_head, x_head.new_zeros(B, pad, self.num_heads, self.head_dim)], dim=1)
            dt_pad = torch.cat([dt, dt.new_zeros(B, pad, self.num_heads)], dim=1)
            B_pad = torch.cat([B_mat, B_mat.new_zeros(B, pad, self.num_heads, self.d_state)], dim=1)
            C_pad = torch.cat([C_mat, C_mat.new_zeros(B, pad, self.num_heads, self.d_state)], dim=1)
        else:
            x_pad, dt_pad, B_pad, C_pad = x_head, dt, B_mat, C_mat

        L_pad = L + pad
        C_chunks = L_pad // Q

        # Reshape to [B, H, C_chunks, Q, ...]
        x_c = x_pad.permute(0, 2, 1, 3).view(B, self.num_heads, C_chunks, Q, self.head_dim)
        B_c = B_pad.permute(0, 2, 1, 3).view(B, self.num_heads, C_chunks, Q, self.d_state)
        C_c = C_pad.permute(0, 2, 1, 3).view(B, self.num_heads, C_chunks, Q, self.d_state)
        dt_c = dt_pad.permute(0, 2, 1).view(B, self.num_heads, C_chunks, Q)

        log_dA_c = A.view(1, self.num_heads, 1, 1) * dt_c  # [B, H, C, Q]
        cumsum_log_dA = torch.cumsum(log_dA_c, dim=-1)      # [B, H, C, Q]

        # 1. 1-Semiseparable Intra-Chunk Block GEMM:
        diff = cumsum_log_dA.unsqueeze(-1) - cumsum_log_dA.unsqueeze(-2)
        causal_mask = torch.tril(torch.ones(Q, Q, dtype=torch.bool, device=x.device))
        safe_diff = torch.where(causal_mask, diff, torch.tensor(-100.0, device=x.device, dtype=diff.dtype))
        M = torch.where(causal_mask, torch.exp(safe_diff), torch.zeros_like(diff))

        # Intra-chunk similarity: C_i @ B_j^T
        S = torch.matmul(C_c, B_c.transpose(-1, -2))  # [B, H, C, Q, Q]
        K = M * S * dt_c.unsqueeze(-2)
        y_intra = torch.matmul(K, x_c)  # [B, H, C, Q, head_dim]

        # 2. Chunk Local State Accumulation with dt scaling:
        decay_to_end = torch.exp(cumsum_log_dA[:, :, :, -1:] - cumsum_log_dA)
        B_scaled = B_c * (decay_to_end * dt_c).unsqueeze(-1)
        chunk_states = torch.matmul(x_c.transpose(-1, -2), B_scaled) # [B, H, C, head_dim, d_state]

        # 3. Inter-Chunk Recurrent State Pass:
        chunk_total_decay = torch.exp(cumsum_log_dA[:, :, :, -1]) # [B, H, C]
        running_state = (
            prev_state.clone()
            if prev_state is not None
            else torch.zeros(B, self.num_heads, self.head_dim, self.d_state, device=x.device, dtype=x.dtype)
        )

        y_inter_list = []
        for c in range(C_chunks):
            decay_from_start = torch.exp(cumsum_log_dA[:, :, c, :]) # [B, H, Q]
            state_decayed = running_state.unsqueeze(2) * decay_from_start.unsqueeze(-1).unsqueeze(-1)
            y_chunk_inter = torch.matmul(
                state_decayed, C_c[:, :, c].unsqueeze(-1)
            ).squeeze(-1) # [B, H, Q, head_dim]
            y_inter_list.append(y_chunk_inter)

            # Update running state
            decay_c = chunk_total_decay[:, :, c].unsqueeze(-1).unsqueeze(-1)
            running_state = running_state * decay_c + chunk_states[:, :, c]

        y_inter = torch.stack(y_inter_list, dim=2) # [B, H, C, Q, head_dim]

        # 4. Total Output Synthesis + Direct Skip D
        y_total = y_intra + y_inter
        y_total = y_total + self.D.view(1, self.num_heads, 1, 1, 1) * x_c

        # Reshape back to [B, L, H * head_dim]
        y_flat = y_total.view(B, self.num_heads, L_pad, self.head_dim).permute(0, 2, 1, 3).reshape(
            B, L_pad, self.num_heads * self.head_dim
        )[:, :L]

        # Project back to d_model
        if self.d_inner == self.num_heads * self.head_dim:
            y = self.out_proj(y_flat)
        else:
            y_inner = x_conv.clone()
            y_inner[:, :, : self.num_heads * self.head_dim] = y_flat
            y = self.out_proj(y_inner)

        return y, B_norm, running_state, next_conv_state
