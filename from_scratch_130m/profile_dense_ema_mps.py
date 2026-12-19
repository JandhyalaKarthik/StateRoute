#!/usr/bin/env python3
"""Profile the 4K PyTorch/MPS EMA path against an equivalent dense-only bypass.

The bypass is deliberately limited to ``k_max == 0``-style dense attention
with ``target_density == 1`` and no cache. It removes only router-score
normalization; attention still uses the same dense causal key mask. The script
checks sampled logits, loss, and representative gradients before reporting
timings. It does not update model weights.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from benchmark_real_text_4k import batch_window, load_training_tokens, make_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "from_scratch_130m/metrics/real_text_pilot/data/"
            "fineweb_edu_sample10bt_gpt2_87f09149/manifest.json"
        ),
    )
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def synchronize(torch) -> None:
    torch.mps.synchronize()


def main() -> None:
    args = parse_args()
    if args.repeats < 1 or args.sequence_length < 2:
        raise SystemExit("repeats must be positive and sequence length at least 2")

    import torch
    from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")

    tokens, manifest = load_training_tokens(args.manifest)
    if args.sequence_length > len(tokens):
        raise ValueError("sequence length exceeds the available training shard")
    sample = batch_window(tokens, step=0, batch_size=1, seq_len=args.sequence_length)
    batch = torch.from_numpy(sample.copy()).to(device="mps", dtype=torch.long)

    torch.manual_seed(args.seed)
    config = make_config()
    if config.k_max != 0 or config.w_nursery < args.sequence_length:
        raise ValueError("this profile requires dense attention with k_max=0 and a full nursery")
    model = StateRoute130MCausalLM(
        config,
        use_rope=True,
        ssm_scale_init=0.1,
        attention_gate_mode="identity_tanh",
        predictive_router_scores=True,
        attention_query_chunk_size=64,
    ).to("mps")
    model.train()

    layers = tuple(model.layers)

    sample_positions = torch.tensor(
        sorted({0, args.sequence_length // 4, args.sequence_length // 2, args.sequence_length - 1}),
        device="mps",
    )
    reference = None
    reference_loss = None
    reference_grads = None
    timings: dict[str, list[float]] = {"ema": [], "bypass": []}
    order = [name for _ in range(args.repeats) for name in ("ema", "bypass")]

    for arm in order:
        model.zero_grad(set_to_none=True)
        synchronize(torch)
        started = time.perf_counter()
        result = model(
            input_ids=batch,
            labels=batch,
            target_density=1.0,
            return_aux_info=(arm == "ema"),
        )
        logits, loss = result[:2]
        sampled_logits = logits[0, sample_positions].detach().float().cpu()
        loss_value = float(loss.detach().item())
        loss.backward()
        synchronize(torch)
        timings[arm].append(time.perf_counter() - started)

        selected_names = (
            "embed_tokens.weight",
            "layers.0.ssm.b_proj.weight",
            "layers.0.q_proj.weight",
            "layers.0.gate_proj.weight",
            "layers.0.tau",
        )
        named_parameters = dict(model.named_parameters())
        grads = {
            name: (
                None
                if named_parameters[name].grad is None
                else named_parameters[name].grad.detach().float().cpu().clone()
            )
            for name in selected_names
        }

        if arm == "ema" and reference is None:
            reference = sampled_logits
            reference_loss = loss_value
            reference_grads = grads
        elif arm == "bypass":
            assert reference is not None and reference_grads is not None
            logit_max_diff = float((sampled_logits - reference).abs().max())
            loss_abs_diff = abs(loss_value - reference_loss)
            gradient_diffs = {}
            for name, grad in grads.items():
                ref_grad = reference_grads[name]
                if grad is None and ref_grad is None:
                    gradient_diffs[name] = 0.0
                elif grad is None:
                    gradient_diffs[name] = float(ref_grad.abs().max())
                elif ref_grad is None:
                    gradient_diffs[name] = float(grad.abs().max())
                else:
                    gradient_diffs[name] = float((grad - ref_grad).abs().max())
            print(
                f"parity after {arm}: max_sampled_logit_abs_diff={logit_max_diff:.8g} "
                f"loss_abs_diff={loss_abs_diff:.8g} gradient_max_abs_diffs={gradient_diffs}",
                flush=True,
            )

        print(
            f"arm={arm} repeat={len(timings[arm])} "
            f"step_s={timings[arm][-1]:.4f} loss={loss_value:.6f}",
            flush=True,
        )
        del result, logits, loss, sampled_logits, grads
        model.zero_grad(set_to_none=True)
        torch.mps.empty_cache()

    ema_median = statistics.median(timings["ema"])
    bypass_median = statistics.median(timings["bypass"])
    print("=== PROFILE SUMMARY ===")
    print(f"manifest={manifest['source']['dataset']} tokens={manifest['splits']['train']['tokens']}")
    print(f"sequence_length={args.sequence_length} layers={len(layers)}")
    print(
        "reference_normalizer_python_iterations_per_forward="
        f"{len(layers) * args.sequence_length:,}; fast_path_iterations=0"
    )
    print(f"ema_step_median_s={ema_median:.4f} samples={timings['ema']}")
    print(f"bypass_step_median_s={bypass_median:.4f} samples={timings['bypass']}")
    print(f"speedup={ema_median / bypass_median:.3f}x")
    print(f"time_removed_per_step_s={ema_median - bypass_median:.4f}")


if __name__ == "__main__":
    main()
