# StateRoute-130M from-scratch model

This directory contains a PyTorch training and serving prototype with a
Mamba-2-style scan and bounded three-zone KV cache. The operational router is
causal EMA innovation thresholding. The offline exact-persistence function is
available for analysis but does not select model keys.

## Model configuration

The canonical parameter configuration is 12 layers, vocabulary 32,000,
`d_model=768`, `d_state=64`, and tied word embeddings (129,906,876 parameters).
The expanded projection dimension is 1,536, while the configured recurrent
path is `num_heads * d_head = 768`; the other 768 convolution channels bypass
the recurrent update before output projection.

For SSM consensus magnitude `m_t`, the router updates causal EMA mean and
variance, forms the absolute normalized innovation `s_t`, and selects a token
when `s_t > tau`. Decode carries EMA state in the layer cache. Full-sequence
forward and one-token decode use the same score and learned threshold.

The cache holds `w_sink` pinned positions, up to `w_nursery` recent positions,
and at most `k_max` tenured positions per batch row. The zones are disjoint.
Its persistent KV bound is `w_sink + w_nursery + k_max` tokens per row and
layer. The 130M defaults give a 1,156-token cap. Cache updates currently use
tensor concatenation and sorting; this is not a hardware ring buffer. Full-
sequence attention simulates the same per-query bounded tenured policy as
incremental decode. The regression suite compares full forward with
token-by-token cached decode.

The training sparsity loss is an upper-budget hinge penalty. A 10% target does
not imply that every batch or trained checkpoint reaches exactly a 10% router
activation rate. Router rate, active-history fraction, and cache-capacity
utilization are separate metrics; see [`diagnostics/telemetry.md`](../diagnostics/telemetry.md).
The full PyTorch prefill path materializes dense `[B,H,L,L]` attention scores
and masks, so it has quadratic attention memory. No block-sparse attention
kernel is included here.

## Data and scripts

- `train.py`: PyTorch training loop for MQAR, telemetry, and streamed data.
- `src/mlx_model.py`: full-prefill MLX port of the configured 130M model;
  query chunking bounds the temporary attention score tiles but attention work
  remains quadratic in sequence length.
- `train_mlx.py`: MLX training of the complete 129.9M-parameter model on the
  synthetic MQAR generator.
- `eval_ruler_mlx.py`: no-injection synthetic Gaussian needle evaluation using
  the saved MLX checkpoint. It is not official text RULER.
- `eval.py`: local benchmark runner.
- `serve.py`: OpenAI-compatible local HTTP service and interactive CLI.
- `src/prominence.py`: offline bounded prominence and exact persistence
  diagnostics plus the STE threshold function.
- `src/three_zone_cache.py`: compatibility adapter over the shared
  batch-aware cache implementation.

Run the provided training wrappers from the repository root:

```bash
./from_scratch_130m/run_train_mqar.sh
./from_scratch_130m/run_train_telemetry.sh
```

## Verification

Focused correctness tests are documented in
[`../diagnostics/formal_verification.md`](../diagnostics/formal_verification.md).
The PyTorch model is the reference path. The MLX scripts require the local MLX
runtime and Apple GPU support. Their sample run is documented in
[`../diagnostics/mlx_training.md`](../diagnostics/mlx_training.md); it checks
that the full model trains and runs, but does not claim convergence or language
quality from a short synthetic run.
