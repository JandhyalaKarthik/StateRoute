"""Compare RoPE controls against the dense StateRoute MLX MQAR baseline."""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch

from from_scratch_130m.run_mqar_isolation_mlx import (
    _fixed_batch,
    _generate,
    _learning_rate,
    _task,
    _validate,
)
from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.mlx_model import (
    StateRoute130MCausalLMMLX,
    _apply_rope,
    _linear_init,
    _rms_norm,
)


class PlainRoPEBlock(nn.Module):
    """Pre-norm causal RoPE attention and a conventional 4x-width FFN."""

    def __init__(self, config):
        super().__init__()
        d_model = config.d_model
        inner = config.intermediate_size
        self.config = config
        self.norm1_weight = mx.ones((d_model,), dtype=mx.float32)
        self.q_proj = nn.Linear(d_model, config.num_heads * config.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, config.num_kv_heads * config.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, config.num_kv_heads * config.d_head, bias=False)
        self.out_proj = nn.Linear(config.num_heads * config.d_head, d_model, bias=False)
        self.norm2_weight = mx.ones((d_model,), dtype=mx.float32)
        self.ffn_up = nn.Linear(d_model, inner, bias=False)
        self.ffn_down = nn.Linear(inner, d_model, bias=False)
        for layer in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.out_proj,
            self.ffn_up,
            self.ffn_down,
        ):
            _linear_init(layer)

    def __call__(self, x, *, return_attention=False):
        config = self.config
        batch, length, _ = x.shape
        normalized = _rms_norm(x, self.norm1_weight, config.rms_norm_eps)
        q = self.q_proj(normalized).reshape(
            batch, length, config.num_heads, config.d_head
        ).transpose(0, 2, 1, 3)
        k = self.k_proj(normalized).reshape(
            batch, length, config.num_kv_heads, config.d_head
        ).transpose(0, 2, 1, 3)
        v = self.v_proj(normalized).reshape(
            batch, length, config.num_kv_heads, config.d_head
        ).transpose(0, 2, 1, 3)
        q = _apply_rope(q)
        k = _apply_rope(k)
        if config.num_heads != config.num_kv_heads:
            repeats = config.num_heads // config.num_kv_heads
            k = mx.repeat(k, repeats, axis=1)
            v = mx.repeat(v, repeats, axis=1)
        scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(config.d_head)
        positions = mx.arange(length)
        causal = positions[None, :] <= positions[:, None]
        scores = mx.where(causal[None, None, :, :], scores, -1e9)
        weights = mx.softmax(scores, axis=-1)
        attended = mx.matmul(weights, v).transpose(0, 2, 1, 3)
        attended = attended.reshape(batch, length, config.num_heads * config.d_head)
        x = x + self.out_proj(attended)
        normalized = _rms_norm(x, self.norm2_weight, config.rms_norm_eps)
        x = x + self.ffn_down(nn.silu(self.ffn_up(normalized)))
        return (x, weights) if return_attention else x


class PlainRoPEMQARLM(nn.Module):
    """Small conventional causal Transformer used only as an MQAR control."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_tokens.weight = mx.random.normal(self.embed_tokens.weight.shape) * 0.02
        self.layers = [PlainRoPEBlock(config) for _ in range(config.num_hidden_layers)]
        self.norm_weight = mx.ones((config.d_model,), dtype=mx.float32)

    def num_parameters(self):
        from mlx.utils import tree_flatten

        return sum(int(value.size) for _, value in tree_flatten(self.trainable_parameters()))

    def __call__(
        self,
        input_ids,
        labels=None,
        return_aux_info=False,
        target_density=None,
    ):
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = _rms_norm(hidden, self.norm_weight, self.config.rms_norm_eps)
        logits = mx.matmul(hidden, self.embed_tokens.weight.T)
        if labels is None:
            return (logits, []) if return_aux_info else logits
        shifted_logits = logits[:, :-1, :]
        shifted_labels = labels[:, 1:]
        valid = shifted_labels != -100
        safe_labels = mx.maximum(shifted_labels, 0)
        log_norm = mx.logsumexp(shifted_logits, axis=-1)
        target = mx.take_along_axis(
            shifted_logits, mx.stop_gradient(safe_labels[..., None]), axis=-1
        ).squeeze(-1)
        losses = mx.where(valid, log_norm - target, 0.0)
        loss = mx.sum(losses) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)
        return (logits, loss, []) if return_aux_info else (logits, loss)


def make_config():
    return StateRoute130MConfig(
        vocab_size=288,
        d_model=128,
        num_hidden_layers=2,
        num_heads=4,
        d_head=32,
        d_state=16,
        d_conv=4,
        expand=2,
        intermediate_size=128,
        chunk_size=32,
        w_sink=4,
        w_nursery=128,
        k_max=0,
        tau_init=0.5,
        temp=0.5,
        target_density=0.10,
        lambda_dual_init=0.01,
    )


def run_control(
    arm,
    steps=2000,
    batch_size=32,
    seq_len=128,
    queries=4,
    learning_rate=1e-3,
    warmup_steps=100,
    eval_every=100,
    val_batch_size=256,
    seed=42,
    output_dir="/private/tmp/stateroute_mlx_rope_controls",
):
    if arm not in {"plain_rope", "stateroute_rope"}:
        raise ValueError("arm must be plain_rope or stateroute_rope")
    if steps < 1 or not 1 <= warmup_steps < steps:
        raise ValueError("require steps > warmup_steps >= 1")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mx.random.seed(seed)

    config = make_config()
    if arm == "plain_rope":
        model = PlainRoPEMQARLM(config)
    else:
        model = StateRoute130MCausalLMMLX(
            config, query_chunk_size=32, use_rope=True
        )
    model.train()
    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=0.01,
        bias_correction=True,
    )

    def loss_fn(current_model, input_ids, labels):
        return current_model(input_ids=input_ids, labels=labels)[1]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    val_inputs, val_labels, val_metadata = _fixed_batch(
        config, seq_len, val_batch_size, 8, queries, seed + 100_003
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / f"mqar_rope_{arm}_metrics.csv"
    checkpoint = output / f"mqar_rope_{arm}.safetensors"
    fields = [
        "step", "learning_rate", "train_loss", "val_full_ce",
        "val_full_accuracy_pct", "val_full_exact_match_pct", "val_candidate_ce",
        "val_candidate_accuracy_pct", "val_candidate_exact_match_pct",
        "candidate_chance_pct", "val_target_count", "mean_active_tokens",
        "mean_zone3_tokens", "query_target_key_retention_pct",
        "query_target_value_retention_pct", "elapsed_seconds",
    ]
    print(
        f"arm={arm} seq={seq_len} pairs=8 queries={queries} batch={batch_size} "
        f"vocab=288 layers=2 d_model=128 heads=4 d_head=32 "
        f"steps={steps} lr={learning_rate} warmup={warmup_steps} "
        f"parameters={model.num_parameters()} seed={seed}"
    )
    started = time.perf_counter()
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, steps + 1):
            lr = _learning_rate(step, steps, warmup_steps, learning_rate)
            optimizer.learning_rate = lr
            input_ids, labels, _ = _generate(config, seq_len, batch_size, 8, queries)
            loss, gradients = loss_and_grad(model, input_ids, labels)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
            train_loss = float(loss.item())
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"non-finite loss at {arm} step {step}")
            if step == 1 or step % eval_every == 0 or step == steps:
                model.eval()
                logits, _val_loss, aux = model(
                    input_ids=val_inputs,
                    labels=val_labels,
                    return_aux_info=True,
                    target_density=config.target_density,
                )
                evals = [logits]
                if aux:
                    evals.extend((aux[-1]["sorted_router_scores"], aux[-1]["router_threshold"]))
                mx.eval(*evals)
                values = _validate(
                    logits, val_inputs, val_labels, val_metadata, aux, config
                )
                elapsed = time.perf_counter() - started
                row = {
                    "step": step,
                    "learning_rate": lr,
                    "train_loss": train_loss,
                    "val_full_ce": values["full_ce"],
                    "val_full_accuracy_pct": values["full_accuracy_pct"],
                    "val_full_exact_match_pct": values["full_exact_match_pct"],
                    "val_candidate_ce": values["candidate_ce"],
                    "val_candidate_accuracy_pct": values["candidate_accuracy_pct"],
                    "val_candidate_exact_match_pct": values["candidate_exact_match_pct"],
                    "candidate_chance_pct": values["candidate_chance_pct"],
                    "val_target_count": values["target_count"],
                    "mean_active_tokens": values["mean_active_tokens"],
                    "mean_zone3_tokens": values["mean_zone3_tokens"],
                    "query_target_key_retention_pct": values["query_target_key_retention_pct"],
                    "query_target_value_retention_pct": values["query_target_value_retention_pct"],
                    "elapsed_seconds": elapsed,
                }
                writer.writerow(row)
                handle.flush()
                print(
                    f"{arm} step={step}/{steps} train={train_loss:.4f} "
                    f"val={values['full_ce']:.4f} cand_ce={values['candidate_ce']:.4f} "
                    f"cand_acc={values['candidate_accuracy_pct']:.2f}% "
                    f"cand_em={values['candidate_exact_match_pct']:.2f}% "
                    f"elapsed={elapsed:.1f}s"
                )
                model.train()
    model.save_weights(str(checkpoint))
    print(f"metrics_csv={csv_path}")
    print(f"checkpoint={checkpoint}")
    del model, optimizer, loss_and_grad
    mx.clear_cache()
    return csv_path, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("plain_rope", "stateroute_rope"), required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--num-queries", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="/private/tmp/stateroute_mlx_rope_controls")
    args = parser.parse_args()
    run_control(
        arm=args.arm,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        queries=args.num_queries,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        val_batch_size=args.val_batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
