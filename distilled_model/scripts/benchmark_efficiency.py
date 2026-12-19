"""Analytic KV-storage bound calculator; this is not a runtime benchmark."""

import argparse


def calculate_kv_memory_mb(
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    max_tokens_per_layer: int,
    bytes_per_elem: int = 2,
    batch_size: int = 1,
) -> float:
    """Return persistent KV bytes at the configured per-layer token cap."""
    if min(seq_len, num_layers, num_kv_heads, head_dim, bytes_per_elem, batch_size) < 1:
        raise ValueError("dimensions, sequence length, and dtype size must be positive")
    if max_tokens_per_layer < 0:
        raise ValueError("max_tokens_per_layer must be nonnegative")
    active_tokens = min(seq_len, max_tokens_per_layer)
    total_bytes = (
        2 * batch_size * num_layers * active_tokens * num_kv_heads * head_dim * bytes_per_elem
    )
    return total_bytes / (1024 * 1024)


def run_scaling_benchmark(
    num_layers: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    batch_size: int = 1,
    w_sink: int = 4,
    w_nursery: int = 128,
    k_max: int = 2048,
    bytes_per_elem: int = 2,
) -> None:
    """Print dense and bounded-cache storage under explicitly supplied sizes."""
    capacity = w_sink + w_nursery + k_max
    seq_lengths = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]

    print("Analytic KV storage only; assumes the configured cache in every layer.")
    print(
        f"layers={num_layers}, kv_heads={num_kv_heads}, head_dim={head_dim}, "
        f"dtype_bytes={bytes_per_elem}, batch={batch_size}, token_cap={capacity}"
    )
    print("| Sequence length | Dense KV | Three-zone upper bound | Dense/cache ratio |")
    print("| ---: | ---: | ---: | ---: |")

    for length in seq_lengths:
        dense_mb = calculate_kv_memory_mb(
            length, num_layers, num_kv_heads, head_dim, length, bytes_per_elem, batch_size
        )
        bounded_mb = calculate_kv_memory_mb(
            length, num_layers, num_kv_heads, head_dim, capacity, bytes_per_elem, batch_size
        )
        ratio = dense_mb / bounded_mb if bounded_mb else 1.0
        print(f"| {length:,} | {dense_mb:.2f} MiB | {bounded_mb:.2f} MiB | {ratio:.2f}x |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-layers", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--w-sink", type=int, default=4)
    parser.add_argument("--w-nursery", type=int, default=128)
    parser.add_argument("--k-max", type=int, default=2048)
    parser.add_argument("--bytes-per-elem", type=int, default=2)
    args = parser.parse_args()
    run_scaling_benchmark(**vars(args))
