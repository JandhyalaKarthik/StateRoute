"""End-to-End StateRoute Causal Language Model Architecture."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from stateroute.models.stateroute_block import StateRouteSSMBlock, RMSNorm
from stateroute.models.hybrid_adapter import get_layer_schedule, get_full_attention_indices
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy


@dataclass
class StateRouteModelConfig:
    vocab_size: int = 248320
    d_model: int = 4096
    num_hidden_layers: int = 32
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    d_state: int = 128
    full_attention_interval: int = 4
    w_sink: int = 4
    w_nursery: int = 128
    k_max: int = 2048
    block_size: int = 16
    target_density: float = 0.10


class StateRouteCausalLM(nn.Module):
    """
    Complete Causal Language Model with hybrid StateRoute layers.
    Replaces full-attention layers with StateRoute blocks featuring
    Three-Zone Eidetic Memory and Mamba-2 continuous backbones.
    """

    def __init__(self, config: StateRouteModelConfig):
        super().__init__()
        self.config = config

        # Token Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        # Build Layer Schedule (e.g., 3:1 linear to full attention)
        self.full_attn_indices = [
            i for i in range(config.num_hidden_layers)
            if (i + 1) % config.full_attention_interval == 0
        ]

        # Stack of Layers
        self.layers = nn.ModuleList()
        for layer_idx in range(config.num_hidden_layers):
            block = StateRouteSSMBlock(
                d_model=config.d_model,
                d_state=config.d_state,
                num_heads=config.num_heads,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                half_w=32,
                block_size=config.block_size,
                w_sink=config.w_sink,
                w_nursery=config.w_nursery,
                k_max=config.k_max,
            )
            self.layers.append(block)

        # Final Normalization and Output LM Head
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_density: Optional[float] = None,
        return_aux_info: bool = False,
        past_key_values: Optional[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[ThreeZoneMemoryHierarchy]]]] = None,
        use_cache: Optional[bool] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, List[dict]],
        Tuple[torch.Tensor, List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], ThreeZoneMemoryHierarchy]]],
        Tuple[torch.Tensor, List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], ThreeZoneMemoryHierarchy]], List[dict]],
    ]:
        """
        Forward pass through the full model.
        
        Args:
            input_ids: [B, L] token IDs
            target_density: target sparsity budget rho
            return_aux_info: if True, returns routing telemetry across layers
            past_key_values: Optional list of per-layer (ssm_state, conv_state, kv_cache)
            use_cache: whether to use and return updated KV cache
        """
        use_cache_bool = True if (use_cache is True or (use_cache is None and past_key_values is not None)) else False
        rho = target_density if target_density is not None else self.config.target_density
        hidden_states = self.embed_tokens(input_ids) # [B, L, D]

        layer_aux_list = []
        presents = [] if use_cache_bool else None

        for idx, layer in enumerate(self.layers):
            if use_cache_bool:
                if past_key_values is not None and idx < len(past_key_values):
                    prev_state, conv_state, kv_cache = past_key_values[idx]
                else:
                    prev_state, conv_state, kv_cache = None, None, None

                hidden_states, aux, next_cache = layer(
                    hidden_states,
                    target_density=rho,
                    return_loss_terms=return_aux_info,
                    prev_state=prev_state,
                    conv_state=conv_state,
                    kv_cache=kv_cache,
                    use_cache=True,
                )
                presents.append(next_cache)
            else:
                hidden_states, aux = layer(
                    hidden_states,
                    target_density=rho,
                    return_loss_terms=return_aux_info,
                )
            if return_aux_info and aux is not None:
                layer_aux_list.append(aux)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        if use_cache_bool:
            if return_aux_info:
                return logits, presents, layer_aux_list
            return logits, presents

        if return_aux_info:
            return logits, layer_aux_list
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_k: int = 50,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive generation loop with causal KV-caching.
        """
        self.eval()
        generated = input_ids.clone()
        if max_new_tokens <= 0:
            return generated

        if not use_cache:
            for _ in range(max_new_tokens):
                logits = self(generated)
                next_token_logits = logits[:, -1, :]
                if temperature > 0.0:
                    next_token_logits = next_token_logits / max(temperature, 1e-4)
                    if top_k > 0:
                        v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                        next_token_logits[next_token_logits < v[:, [-1]]] = float("-inf")
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)
            return generated

        # Phase 1: Prefill prompt sequence with caching
        logits, past_key_values = self.forward(input_ids=input_ids, use_cache=True)
        next_token_logits = logits[:, -1, :]
        if temperature > 0.0:
            next_token_logits = next_token_logits / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                next_token_logits[next_token_logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)

        # Phase 2: O(1) Autoregressive Step Decoding Loop
        for _ in range(max_new_tokens - 1):
            logits, past_key_values = self.forward(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_token_logits = logits[:, -1, :]
            if temperature > 0.0:
                next_token_logits = next_token_logits / max(temperature, 1e-4)
                if top_k > 0:
                    v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    next_token_logits[next_token_logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

        return generated
