# Zoology MQAR MLX results

## Task and protocol

This experiment uses the current upstream Zoology `multiquery_ar` task
semantics: vocabulary size 256, input length 64, four unique key/value pairs,
all four keys queried, `power_a=0.01`, and random non-query tokens. These match
the upstream basic example defaults. The generator uses a local NumPy port of
the upstream algorithm; it preserves the distributions and label positions,
but does not promise byte-identical RNG output to running the upstream
PyTorch package. The task generator and example configuration are linked below.

Training uses fresh examples each update (batch 64), 8,000 updates, AdamW
`lr=0.003`, 100-step warmup plus cosine decay, and zero weight decay. The
models are two layers, `d_model=128`, four 32-wide heads, and a 512-wide FFN.
The standard Transformer and StateRoute both use RoPE and untied output heads.
Dense StateRoute has `w_nursery=64`, `k_max=0`, so Zone 3 is inactive. Each run
uses a fixed 1,000-example validation set during training; final comparisons
use the same independent 10,000-example holdout (40,000 query targets).

Zoology pre-shifts labels so a query key's position is labeled with its paired
value. The runner scores that position directly. It does not shift the labels
again. Candidate accuracy is restricted to the four values present in that
sequence; chance is 25%. Query 0 is the earliest query position in the sequence.

## Results

| Model/run | Held-out candidate accuracy | Query 0 accuracy | Sequence exact match | Candidate CE |
|---|---:|---:|---:|---:|
| Plain RoPE, tied, LR `1e-3`, 4k | 26.80% | 31.10% | 0.00% | 1.4600 |
| Plain RoPE, tied, LR `3e-3`, 4k | 49.73% | 57.20% | 4.40% | 1.0620 |
| Plain RoPE, tied, LR `1e-2`, 4k | 25.25% | 29.80% | 0.00% | 2.2759 |
| Plain RoPE, tied, LR `3e-3`, 8k | 98.925% | 99.95% | 95.78% | 0.0544 |
| Plain RoPE, untied, LR `3e-3`, 8k | **99.965%** | **100.00%** | **99.86%** | **0.0041** |
| Dense StateRoute RoPE, seed/data 42/42 | 96.555% | 98.36% | 86.97% | 0.0923 |
| Dense StateRoute RoPE, seed/data 43/43 | **99.9925%** | **100.00%** | **99.97%** | **0.0010** |
| Dense StateRoute RoPE, seed/data 43/42 | 97.625% | 98.32% | 90.78% | 0.0610 |

The plain Transformer is a working positive control when its output head is
untied. Its 10k holdout is near-perfect. Tied embeddings were much slower and
seed 42 narrowly missed the 99% candidate-accuracy threshold; untied weights
solve that control on this setup.

Dense StateRoute can solve the task: the seed-43 run is near-perfect. It is not
yet a reliable two-seed result: the seed-42 run misses the `>98% accuracy` and
`>95% exact match` criterion, and an initialization-43 run on the seed-42 data
stream reaches only 97.625% / 90.78%. Holding model initialization at 43 while
changing the training data stream from seed 43 to seed 42 changes final
performance substantially. This points to sensitivity to optimization/data
order at the tested budget; it does not isolate a residual, RMSNorm, or SSM
implementation defect. Since the dense comparison is short of the two-seed
criterion, Zone 3 was not evaluated on this task.

The zero-filler ablation (same tied Transformer, LR `3e-3`, 8k) ended at 27.00%
candidate accuracy and 0% exact match, while the upstream-default random-filler
task learned better. Thus the pasted assumption that zero filler is the easier
positive control was not supported by these runs.

## Artifacts

- Runner and data adapter: [`run_zoology_mqar_mlx.py`](../../from_scratch_130m/run_zoology_mqar_mlx.py)
- LR sweep metrics: `from_scratch_130m/metrics/zoology_mqar_gate0/`
- Tied 8k metrics/checkpoint: `from_scratch_130m/metrics/zoology_mqar_gate0_8k/`
- Untied baseline metrics/checkpoint: `from_scratch_130m/metrics/zoology_mqar_untied/`
- Untied baseline 10k holdout: `from_scratch_130m/metrics/zoology_mqar_untied/plain_rope_10k_heldout_eval.json`
- Constant-filler ablation: `from_scratch_130m/metrics/zoology_mqar_constant_fill/`
- Dense StateRoute two-seed runs: `from_scratch_130m/metrics/zoology_mqar_toporoute_dense/`
- Matched-data repeat: `from_scratch_130m/metrics/zoology_mqar_toporoute_matched_seeds/toporoute_model43_data42_10k.json`

The two-seed comparison holdout reports are `stateroute_seed42_10k.json` and
`stateroute_seed43_10k.json` in the dense-results directory. The plain model
was evaluated on the identical holdout in `plain_10k.json`.

## Upstream references

- [Zoology `multiquery_ar` generator](https://github.com/HazyResearch/zoology/blob/main/zoology/data/multiquery_ar.py)
- [Zoology basic MQAR config](https://github.com/HazyResearch/zoology/blob/main/zoology/experiments/basic_examples/basic.py)
- [Zoology paper](https://arxiv.org/abs/2312.04927)
