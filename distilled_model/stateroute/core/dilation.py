"""Stage 5.2 & 5.3: Causal Forward-Dilation (+16/32 Tokens) & Differentiable BSR Block Packing."""

from typing import Tuple
import torch
import torch.nn.functional as F


def causal_forward_dilation(
    mu_peak: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """
    Causal forward dilation filter:
      mu_dilated[t] = max_{k in [0, block_size-1]} mu_peak[t - k]
      
    If token t* spikes, all tokens in [t*, t* + block_size - 1] are captured.
    This preserves multi-token syntax payloads (UUIDs, function signatures)
    immediately following a syntactic key trigger.
    
    Args:
        mu_peak: [B, L] binary or soft peak triggers
        block_size: forward-dilation span B_block (default: 16)
    Returns:
        mu_dilated: [B, L] dilated allocation mask
    """
    x = mu_peak.unsqueeze(1)

    # Causal left-pad by (block_size - 1) so that kernel looks strictly into the past
    x_padded = F.pad(x, (block_size - 1, 0), mode="constant", value=0.0)

    # 1D max-pool with stride 1 and kernel_size = block_size
    dilated = F.max_pool1d(x_padded, kernel_size=block_size, stride=1).squeeze(1)
    return dilated


def bsr_block_packing(
    mu_dilated: torch.Tensor,
    block_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Partitions the dilated mask into hardware-aligned BSR blocks of size block_size.
    Maintains Straight-Through Estimator (STE) gradient flow from downstream attention
    back to the router threshold tau.
    
    Args:
        mu_dilated: [B, L] dilated token mask (continuous or discrete)
        block_size: BSR block granularity (default: 16)
    Returns:
        block_mask: [B, num_blocks] mask (1 if block has >= 1 active token)
        token_mask_aligned: [B, L] expanded token-level mask aligned to BSR blocks
    """
    B, L = mu_dilated.shape
    remainder = L % block_size
    pad_len = (block_size - remainder) % block_size

    if pad_len > 0:
        x = F.pad(mu_dilated, (0, pad_len), mode="constant", value=0.0)
    else:
        x = mu_dilated

    num_blocks = x.shape[1] // block_size
    x_blocked = x.view(B, num_blocks, block_size)

    # Differentiable STE Block Masking
    soft_block_max = x_blocked.max(dim=-1).values
    hard_block_max = (soft_block_max > 0.5).to(mu_dilated.dtype)
    block_mask = soft_block_max + (hard_block_max - soft_block_max).detach()

    # Expand back to token level: [B, num_blocks, block_size] -> [B, L_padded]
    token_mask_aligned = (
        block_mask.unsqueeze(-1)
        .expand(B, num_blocks, block_size)
        .reshape(B, num_blocks * block_size)
    )

    # Trim to original length L
    token_mask_aligned = token_mask_aligned[:, :L]

    return block_mask, token_mask_aligned
