"""Morse Watershed Causal Forward-Dilation & BSR Hardware Block Alignment."""

from typing import Tuple
import torch
import torch.nn.functional as F


def causal_forward_dilation(mu: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """
    Dilates active prominence peaks forward by +block_size tokens in 1D Morse theory.

    Autoregressive causal attention stores factual and reasoning payloads in the tokens
    immediately following a syntactic trigger. Dilating forward by +16/32 tokens captures
    the ascending causal Morse watershed basin rather than isolating an individual token.

    Args:
        mu: [B, L] discrete or soft router mask
        block_size: forward-dilation window (default: 16)
    Returns:
        mu_dilated: [B, L] forward-dilated mask
    """
    B, L = mu.shape
    if block_size <= 1:
        return mu

    # Causal forward dilation: a peak at t activates t, t+1, ..., t + block_size - 1
    # Max-pooling with kernel_size=block_size and left-padding of block_size - 1
    mu_4d = mu.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, L]
    padded = F.pad(mu_4d, (block_size - 1, 0), mode="constant", value=0.0)
    dilated_4d = F.max_pool2d(padded, kernel_size=(1, block_size), stride=(1, 1))
    return dilated_4d.squeeze(1).squeeze(1)  # [B, L]


def bsr_block_packing(
    mu_dilated: torch.Tensor,
    block_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Block Sparse Row (BSR) Hardware Block Alignment with Differentiable STE.

    Groups dilated tokens into hardware tile blocks of size block_size. If any token
    in a block is active (block_max > 0.5), the entire physical block is allocated in HBM.
    Straight-Through Estimator (STE) ensures gradients flow back to the router parameters.

    Args:
        mu_dilated: [B, L] forward-dilated token mask
        block_size: hardware BSR tile size (default: 16)
    Returns:
        block_mask: [B, num_blocks] boolean/float mask per block
        token_mask_aligned: [B, L] token-level block-aligned mask with STE gradients
    """
    B, L = mu_dilated.shape
    pad_len = (block_size - (L % block_size)) % block_size

    if pad_len > 0:
        mu_pad = F.pad(mu_dilated, (0, pad_len), mode="constant", value=0.0)
    else:
        mu_pad = mu_dilated

    num_blocks = mu_pad.shape[1] // block_size
    blocks = mu_pad.view(B, num_blocks, block_size)

    # Hard forward block activation: any active token activates the block
    block_max = blocks.max(dim=-1).values # [B, num_blocks]
    block_active_hard = (block_max > 0.5).to(mu_dilated.dtype)

    # Soft surrogate: smooth max over block tokens for gradient backprop
    block_active_soft = torch.sigmoid((block_max - 0.5) / 0.1)

    # Straight-Through Estimator
    block_mask = block_active_hard - block_active_soft.detach() + block_active_soft

    # Expand back to token level: [B, num_blocks * block_size]
    token_mask_aligned = block_mask.unsqueeze(-1).repeat(1, 1, block_size).view(B, -1)

    # Slice back to original sequence length L
    token_mask_aligned = token_mask_aligned[:, :L]
    return block_mask, token_mask_aligned
