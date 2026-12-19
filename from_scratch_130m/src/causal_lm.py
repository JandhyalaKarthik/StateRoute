"""End-to-End StateRoute 130M Causal Language Model Architecture."""

from typing import Dict, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.stateroute_block import StateRoute130MBlock, RMSNorm
from from_scratch_130m.src.three_zone_cache import ThreeZoneMemoryHierarchy130M


class StateRoute130MCausalLM(nn.Module):
    """
    Complete Causal Language Model featuring 12 StateRoute layers.
    Architectural parameters:
      L = 12 layers
      d_model = 768
      d_state = 64
      H = 12 heads (d_head = 64)
      d_conv = 4
      vocab_size = 32000
    Total parameters: ~130 Million.
    """

    def __init__(
        self,
        config: Optional[StateRoute130MConfig] = None,
        *,
        use_rope: bool = False,
        ssm_output_scale: float = 1.0,
        ssm_scale_init: Optional[float] = None,
        attention_gate_mode: str = "learned_sigmoid",
        attention_gate_constant: float = 1.0,
        predictive_router_scores: bool = False,
        capture_attention_weights: bool = False,
        attention_query_chunk_size: int = 64,
        disable_attention: bool = False,
        num_meta_tokens: int = 0,
        use_meta_tokens: bool = False,
    ):
        super().__init__()
        self.config = config or StateRoute130MConfig()

        # Token Embeddings
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.d_model)

        # 12 StateRoute Layers
        self.layers = nn.ModuleList([
            StateRoute130MBlock(
                self.config,
                use_rope=use_rope,
                ssm_output_scale=ssm_output_scale,
                ssm_scale_init=ssm_scale_init,
                attention_gate_mode=attention_gate_mode,
                attention_gate_constant=attention_gate_constant,
                predictive_router_scores=predictive_router_scores,
                capture_attention_weights=capture_attention_weights,
                attention_query_chunk_size=attention_query_chunk_size,
                disable_attention=disable_attention,
                num_meta_tokens=num_meta_tokens,
                use_meta_tokens=use_meta_tokens,
            )
            for _ in range(self.config.num_hidden_layers)
        ])

        # Final Normalization and Output Head
        self.norm = RMSNorm(self.config.d_model, eps=self.config.rms_norm_eps)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        # Weight Tying
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Weight Initialization
        self.apply(self._init_weights)
        # Restore block-specific gate initialization after the generic Linear
        # initializer has visited gate_proj. This matches the MLX Stage 2B
        # conventions and keeps identity_tanh centered at a unit gain.
        for layer in self.layers:
            nn.init.zeros_(layer.gate_proj.weight)
            if layer.attention_gate_mode in {"identity", "identity_tanh", "fixed_scalar"}:
                nn.init.zeros_(layer.gate_proj.bias)
            else:
                nn.init.constant_(layer.gate_proj.bias, -1.0)

    def _init_weights(self, module: nn.Module):
        """Standard Gaussian initialization scaled by depth."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        """Returns total trainable parameter count."""
        if exclude_embeddings:
            embed_params = sum(p.numel() for p in self.embed_tokens.parameters())
            return sum(p.numel() for p in self.parameters()) - embed_params
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        target_density: Optional[float] = None,
        return_aux_info: bool = False,
        use_exact_inference: bool = False,
        past_key_values: Optional[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[ThreeZoneMemoryHierarchy130M]]]] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
        router_ste_temperature: Optional[float] = None,
        router_scorers: Optional[Sequence[nn.Module]] = None,
        router_score_overrides: Optional[Sequence[torch.Tensor]] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, List[dict]],
        Tuple[torch.Tensor, List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], ThreeZoneMemoryHierarchy130M]]],
        Tuple[torch.Tensor, ...],
    ]:
        """
        Forward pass over token sequence or continuous embeddings.

        Args:
            input_ids: [B, L] discrete token indices (mutually exclusive with inputs_embeds)
            inputs_embeds: [B, L, D] continuous embedding states (e.g. 6-DOF kinematics)
            labels: [B, L] target next-token labels or [B, L, D] continuous regression targets
            target_density: sparsity budget rho
            return_aux_info: if True, returns layer routing diagnostics
            use_exact_inference: deprecated compatibility flag; the model uses
                causal EMA innovation routing for both train and inference
            past_key_values: optional list of per-layer (ssm_state, conv_state, kv_cache) tuples
            use_cache: if True, enables KV & SSM caching
            logits_to_keep: when labels are absent, optionally project only the
                last N normalized positions through the vocabulary head. This
                reduces generation prefill work without changing hidden states.
        Returns:
            logits, (loss if labels provided), (aux_info if requested), (past_key_values if use_cache)
        """
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must specify either input_ids or inputs_embeds")

        use_cache_bool = True if (use_cache is True or (use_cache is None and past_key_values is not None)) else False
        if router_ste_temperature is not None and use_cache_bool:
            raise ValueError("router STE is only implemented for non-cached training forwards")
        if use_cache_bool and (router_scorers is not None or router_score_overrides is not None):
            raise ValueError("router scorers/overrides are only implemented for non-cached forwards")
        if router_scorers is not None and router_score_overrides is not None:
            raise ValueError("provide router_scorers or router_score_overrides, not both")
        if router_scorers is not None and len(router_scorers) != len(self.layers):
            raise ValueError("router_scorers must contain one scorer per model layer")
        if router_score_overrides is not None and len(router_score_overrides) != len(self.layers):
            raise ValueError("router_score_overrides must contain one score tensor per layer")
        rho = target_density if target_density is not None else self.config.target_density

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
            B, L, _ = hidden_states.shape
        else:
            B, L = input_ids.shape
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
                    return_loss_terms=(return_aux_info or labels is not None),
                    use_exact_inference=use_exact_inference,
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
                    return_loss_terms=(
                        return_aux_info or (labels is not None and rho < 1.0)
                    ),
                    use_exact_inference=use_exact_inference,
                    router_ste_temperature=router_ste_temperature,
                    router_scorer=(router_scorers[idx] if router_scorers is not None else None),
                    router_score_override=(
                        router_score_overrides[idx]
                        if router_score_overrides is not None
                        else None
                    ),
                )
            if aux is not None:
                layer_aux_list.append(aux)

        hidden_states = self.norm(hidden_states)

        loss = None
        if inputs_embeds is not None and (labels is None or labels.dtype.is_floating_point):
            # Continuous regression head / state representation
            logits = hidden_states
            if labels is not None:
                # Next-step continuous trajectory prediction
                pred_shift = hidden_states[:, :-1].contiguous()
                target_shift = labels[:, 1:].contiguous()
                task_loss = F.mse_loss(pred_shift, target_shift)

                # Aggregate Lagrangian dual penalties across all 12 layers
                lagrangian_penalties = [
                    aux["lagrangian_loss"] for aux in layer_aux_list if "lagrangian_loss" in aux
                ]
                total_lagrangian = sum(lagrangian_penalties) if lagrangian_penalties else 0.0
                loss = task_loss + total_lagrangian
        else:
            if labels is None and logits_to_keep > 0:
                hidden_states = hidden_states[:, -logits_to_keep:, :]
            logits = self.lm_head(hidden_states) # [B, L, V]

            if labels is not None:
                # Shift labels for next-token prediction
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                ce_loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

                # Aggregate Lagrangian dual router penalties across layers
                lagrangian_penalties = [
                    aux["lagrangian_loss"] for aux in layer_aux_list if "lagrangian_loss" in aux
                ]
                total_lagrangian = sum(lagrangian_penalties) if lagrangian_penalties else 0.0

                loss = ce_loss + total_lagrangian

        if use_cache_bool:
            if labels is not None:
                if return_aux_info:
                    return logits, loss, layer_aux_list, presents
                return logits, loss, presents
            if return_aux_info:
                return logits, presents, layer_aux_list
            return logits, presents

        if labels is not None:
            if return_aux_info:
                return logits, loss, layer_aux_list
            return logits, loss

        if return_aux_info:
            return logits, layer_aux_list
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        use_cache: bool = True,
        top_k: int = 50,
        use_exact_inference: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive generation loop with causal innovation routing.
        Supports both 2-phase O(1) step decoding with past_key_values (use_cache=True)
        and full-sequence recomputation fallback (use_cache=False).
        """
        self.eval()
        generated = input_ids.clone()
        if max_new_tokens <= 0:
            return generated

        if not use_cache:
            for _ in range(max_new_tokens):
                ctx = generated[:, -self.config.max_position_embeddings:]
                logits = self.forward(
                    ctx,
                    use_exact_inference=use_exact_inference,
                    logits_to_keep=1,
                )
                next_token_logits = logits[:, -1, :]

                if temperature > 0.0:
                    next_token_logits = next_token_logits / temperature
                    if top_k > 0:
                        v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                        next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                generated = torch.cat([generated, next_token], dim=1)

            return generated

        # Fast-path: O(1) step generation with ThreeZone KV & SSM caching
        # Phase 1: Prefill prompt sequence
        logits, past_key_values = self.forward(
            input_ids=input_ids,
            use_exact_inference=use_exact_inference,
            use_cache=True,
            logits_to_keep=1,
        )
        next_token_logits = logits[:, -1, :]
        if temperature > 0.0:
            next_token_logits = next_token_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")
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
                use_exact_inference=use_exact_inference,
                use_cache=True,
                logits_to_keep=1,
            )
            next_token_logits = logits[:, -1, :]
            if temperature > 0.0:
                next_token_logits = next_token_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

        return generated
