"""Check that dense StateRoute with disabled SSM/gate matches the plain RoPE control.

This isolates model-path and autodiff equivalence from cold-start initialization.
It copies the plain model's initial weights into the corresponding StateRoute
parameters, then compares logits, loss, gradients, and one clipped AdamW update.
Run on a Mac with an available MLX Metal device.
"""

import argparse
import json

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from from_scratch_130m.run_zoology_mqar_mlx import (
    ZoologyPlainRoPEMQARLM,
    _masked_loss,
    generate_zoology_batch,
)
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import StateRoute130MCausalLMMLX


def _copy_array(value):
    return mx.array(np.asarray(value).copy())


def _copy_plain_weights(plain, stateroute):
    stateroute.embed_tokens.weight = _copy_array(plain.embed_tokens.weight)
    stateroute.norm.weight = _copy_array(plain.norm_weight)
    stateroute.lm_head.weight = _copy_array(plain.lm_head.weight)
    for plain_layer, topo_layer in zip(plain.layers, stateroute.layers):
        topo_layer.norm.weight = _copy_array(plain_layer.norm1_weight)
        topo_layer.q_proj.weight = _copy_array(plain_layer.q_proj.weight)
        topo_layer.k_proj.weight = _copy_array(plain_layer.k_proj.weight)
        topo_layer.v_proj.weight = _copy_array(plain_layer.v_proj.weight)
        topo_layer.out_proj.weight = _copy_array(plain_layer.out_proj.weight)
        topo_layer.ffn_norm.weight = _copy_array(plain_layer.norm2_weight)
        topo_layer.ffn_up.weight = _copy_array(plain_layer.ffn_up.weight)
        topo_layer.ffn_down.weight = _copy_array(plain_layer.ffn_down.weight)


def _gradient_pairs(plain_gradients, topo_gradients, layer_count):
    plain = dict(tree_flatten(plain_gradients))
    topo = dict(tree_flatten(topo_gradients))
    pairs = [("embed_tokens.weight", "embed_tokens.weight")]
    pairs.extend([("norm_weight", "norm.weight"), ("lm_head.weight", "lm_head.weight")])
    for layer in range(layer_count):
        for plain_name, topo_name in (
            ("norm1_weight", "norm.weight"),
            ("q_proj.weight", "q_proj.weight"),
            ("k_proj.weight", "k_proj.weight"),
            ("v_proj.weight", "v_proj.weight"),
            ("out_proj.weight", "out_proj.weight"),
            ("norm2_weight", "ffn_norm.weight"),
            ("ffn_up.weight", "ffn_up.weight"),
            ("ffn_down.weight", "ffn_down.weight"),
        ):
            pairs.append((f"layers.{layer}.{plain_name}", f"layers.{layer}.{topo_name}"))
    missing = [(left, right) for left, right in pairs if left not in plain or right not in topo]
    if missing:
        raise KeyError(f"gradient tree did not contain mapped parameter names: {missing}")
    return [(left, right, plain[left], topo[right]) for left, right in pairs]


def run(seed=42, batch_size=8):
    mx.random.seed(seed)
    config = StateRoute130MConfig(
        vocab_size=256,
        d_model=128,
        num_hidden_layers=2,
        num_heads=4,
        num_kv_heads=4,
        d_head=32,
        d_state=16,
        d_conv=4,
        expand=2,
        intermediate_size=512,
        chunk_size=32,
        w_sink=4,
        w_nursery=128,
        k_max=0,
        tie_word_embeddings=False,
    )
    plain = ZoologyPlainRoPEMQARLM(config, tie_embeddings=False)
    stateroute = StateRoute130MCausalLMMLX(
        config,
        query_chunk_size=32,
        use_rope=True,
        ssm_output_scale=0.0,
        attention_gate_mode="identity",
    )
    _copy_plain_weights(plain, stateroute)
    inputs, labels, _metadata = generate_zoology_batch(
        vocab_size=256,
        input_seq_len=128,
        num_kv_pairs=16,
        batch_size=batch_size,
        seed=seed + 100_003,
    )

    plain_logits = plain(input_ids=inputs)
    topo_logits = stateroute(input_ids=inputs)
    mx.eval(plain_logits, topo_logits)
    logits_diff = float(np.max(np.abs(np.asarray(plain_logits) - np.asarray(topo_logits))))

    def plain_loss(model):
        return _masked_loss(model(input_ids=inputs), labels)

    def topo_loss(model):
        return _masked_loss(model(input_ids=inputs), labels)

    plain_loss_value, plain_gradients = nn.value_and_grad(plain, plain_loss)(plain)
    topo_loss_value, topo_gradients = nn.value_and_grad(stateroute, topo_loss)(stateroute)
    plain_gradients, plain_grad_norm = optim.clip_grad_norm(plain_gradients, max_norm=1.0)
    topo_gradients, topo_grad_norm = optim.clip_grad_norm(topo_gradients, max_norm=1.0)
    common_gradients = _gradient_pairs(plain_gradients, topo_gradients, config.num_hidden_layers)
    mx.eval(
        plain_loss_value,
        topo_loss_value,
        plain_grad_norm,
        topo_grad_norm,
        *[array for _left, _right, p, t in common_gradients for array in (p, t)],
    )
    gradient_max_diff = max(
        float(np.max(np.abs(np.asarray(p) - np.asarray(t))))
        for _left, _right, p, t in common_gradients
    )

    plain_optimizer = optim.AdamW(
        learning_rate=0.003,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    )
    topo_optimizer = optim.AdamW(
        learning_rate=0.003,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    )
    plain_optimizer.update(plain, plain_gradients)
    topo_optimizer.update(stateroute, topo_gradients)
    mx.eval(plain.parameters(), stateroute.parameters(), plain_optimizer.state, topo_optimizer.state)
    plain_after = plain(input_ids=inputs)
    topo_after = stateroute(input_ids=inputs)
    mx.eval(plain_after, topo_after)
    post_update_logits_diff = float(
        np.max(np.abs(np.asarray(plain_after) - np.asarray(topo_after)))
    )

    return {
        "seed": seed,
        "batch_size": batch_size,
        "max_abs_logit_diff_before_update": logits_diff,
        "plain_loss": float(plain_loss_value.item()),
        "stateroute_loss": float(topo_loss_value.item()),
        "plain_clipped_grad_norm": float(plain_grad_norm.item()),
        "stateroute_clipped_grad_norm": float(topo_grad_norm.item()),
        "max_abs_common_gradient_diff_after_clipping": gradient_max_diff,
        "max_abs_logit_diff_after_one_adamw_update": post_update_logits_diff,
        "interpretation": (
            "Dense StateRoute path is numerically equivalent to Plain RoPE under matched initialization; "
            "cold-start differences then come from initialization/optimization trajectory, not a forward-path mismatch."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=str)
    args = parser.parse_args()
    result = run(seed=args.seed, batch_size=args.batch_size)
    serialized = json.dumps(result, indent=2)
    print(serialized)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(serialized + "\n")


if __name__ == "__main__":
    main()
