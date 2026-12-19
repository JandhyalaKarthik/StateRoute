"""Local synthetic forward/cache diagnostic for StateRoute.

This utility measures elapsed time, router activity, and actual bounded-cache
KV storage on random vectors. It is not a retrieval benchmark and does not
estimate competitor quality or claim a fixed sparsity rate.
"""

import argparse
import time

import torch

from stateroute.models.stateroute_block import StateRouteSSMBlock


def run_diagnostic(
    seq_lengths=(128, 256, 512, 1024),
    d_model: int = 256,
    d_state: int = 32,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    w_sink: int = 4,
    w_nursery: int = 128,
    k_max: int = 256,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> None:
    torch.manual_seed(42)
    dev = torch.device(device)
    block = StateRouteSSMBlock(
        d_model=d_model,
        d_state=d_state,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        w_sink=w_sink,
        w_nursery=w_nursery,
        k_max=k_max,
    ).to(device=dev, dtype=dtype).eval()

    print("Synthetic random-vector diagnostic; no retrieval or model-quality claim.")
    print("| Length | Router activation rate | Active KV tokens | KV bytes/layer | Forward ms |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for length in seq_lengths:
        x = torch.randn(1, length, d_model, device=dev, dtype=dtype)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        start = time.perf_counter()
        with torch.no_grad():
            _, aux, (_, _, cache) = block(x, return_loss_terms=True, use_cache=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - start) * 1000
        active_tokens = cache.get_active_token_count()
        kv_bytes = (
            2 * active_tokens * num_kv_heads * head_dim * x.element_size()
        )
        print(
            f"| {length:,} | {aux['router_activation_rate']:.4f} | {active_tokens:,} | "
            f"{kv_bytes:,} | {elapsed_ms:.2f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=128)
    parser.add_argument("--k-max", type=int, default=256)
    args = parser.parse_args()
    run_diagnostic(args.lengths, device=args.device, w_sink=args.w_sink,
                   w_nursery=args.w_nursery, k_max=args.k_max)
