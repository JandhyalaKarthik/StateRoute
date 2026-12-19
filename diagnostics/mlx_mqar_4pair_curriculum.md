# Four-pair MLX MQAR curriculum sanity check

Run date: 2026-11-21. Hardware: Apple M5 Max, 128 GiB unified memory; MLX
Metal GPU. This is a synthetic MQAR experiment, not a language benchmark.

## Training setup and result

The full 129,906,876-parameter model trained from random initialization for
500 AdamW updates. Settings: sequence length 128, batch size 1, four key/value
pairs, four queries per sequence, learning rate `1e-4`, seed 42, and target
routing density 0.10. The learning rate matches the trainer's default and the
earlier 130M MQAR run. Fixed validation used 128 generated sequences and 512
query targets. The trainer seeded Python, NumPy, and Torch with `100045`
(`training seed 42 + 100003`) to generate this fixed MQAR batch, then restored
the training RNG state. Each training update used a newly generated example.
The run took 215.12 seconds through the final training-step log and saved
weights only.

| Update | Fixed validation CE | Query-token accuracy | Sequence exact match |
|---:|---:|---:|---:|
| 0 | 10.492556 | 0.00% | 0.00% |
| 100 | 10.345555 | 0.39% (2/512) | 0.00% |
| 200 | 9.961952 | 0.00% | 0.00% |
| 300 | 9.686939 | 0.20% (1/512) | 0.00% |
| 400 | 9.589930 | 0.20% (1/512) | 0.00% |
| 500 | 9.453697 | 0.00% | 0.00% |

Held-out CE improved by 1.039 nats, but the final model answered none of the
512 targets correctly. It did not show useful exact-match accuracy. Per-step
training metrics are in [`mlx_mqar_4pair_500_metrics.csv`](mlx_mqar_4pair_500_metrics.csv).
Training-batch accuracy was 100% on updates 1 and 2, 25% on update 3, then
almost always 0%; its mean across the 500 post-update batches was 0.50%.
This shows that the one-step smoke's 100% score was batch memorization, not
generalization.

## Weights-only extension to 1,000 updates

The 500-update checkpoint was loaded as initialization for 500 more updates.
This is a weights-only continuation: AdamW optimizer state was reset, so this
is not a full optimizer-state resume. The cumulative update count is 1,000.
For a direct comparison, the 1,000-update checkpoint was evaluated on the
same fixed batch as the 500-update run: seed `100045`, 128 sequences, 512
query targets, sequence length 128, four key/value pairs, and four queries.
The value candidate set for each sequence consists of its four unique value
IDs in the context prefix, before the query suffix. It does not use the query
targets to construct candidates.

| Checkpoint | Batch size in extension | Full-vocabulary CE | Full-vocabulary top-1 / exact match | All-value conditional CE / top-1 / exact match | Four-candidate CE | Candidate top-1 / exact match |
|---:|---:|---:|---:|---:|---:|---:|
| 500 updates | 1 (from scratch) | 9.453698 | 0/512 (0.00%) / 0/128 (0.00%) | 8.946830 / 0/512 (0.00%) / 0/128 (0.00%) | 2.362319 | 128/512 (25.00%) / 0/128 (0.00%) |
| 1,000 updates | 1 | 9.004394 | 0/512 (0.00%) / 0/128 (0.00%) | 8.608220 / 0/512 (0.00%) / 0/128 (0.00%) | 2.128660 | 127/512 (24.80%) / 0/128 (0.00%) |
| 1,500 updates | 4 | 8.202172 | 1/512 (0.20%) / 0/128 (0.00%) | 8.121669 / 1/512 (0.20%) / 0/128 (0.00%) | 1.808420 | 128/512 (25.00%) / 0/128 (0.00%) |

The 500- and 1,000-update metrics above were evaluated on the same fixed batch;
the 1,500-update checkpoint was then evaluated on that identical batch too.
The 1,000-to-1,500 extension used batch size 4 and initialized from the
1,000-step weights with a fresh AdamW optimizer, resetting optimizer state.
Candidate count was exactly four per sequence. CE fell across these
weights-only extensions, but candidate top-1 remained at the approximately
25% four-way chance level and no sequence was answered exactly. This does not
establish learned key-to-value retrieval or useful MQAR accuracy. These are
synthetic MQAR metrics, not official RULER results.

Per-step metrics for the 500-to-1,000 continuation are in
[`mlx_mqar_4pair_1000_metrics.csv`](mlx_mqar_4pair_1000_metrics.csv); its first
row is the step-500 baseline and its last row is cumulative update 1,000.
Metrics for the 1,000-to-1,500 batch-4 continuation are in
[`mlx_mqar_4pair_batch4_1500_metrics.csv`](mlx_mqar_4pair_batch4_1500_metrics.csv);
its first row is the step-1,000 baseline and its last row is cumulative update
1,500. The evaluated checkpoint is
`/private/tmp/stateroute_mlx_130m/mqar_4pair_batch4_1500.safetensors` (496 MiB).
The fixed-batch GPU evaluation took 2.359 seconds, processing eight sequences
per model call.

## Candidate-restricted retrieval at 500 updates

For each validation sequence, the candidate set was the unique value-token IDs
in the context prefix before the query section. It contained exactly four
values on average, with no future query tokens used to form the set. On the
500-update checkpoint, over 512 targets:

- Full-vocabulary CE: 9.453697.
- CE restricted to all 1,990 valid value-token IDs: 8.946831.
- CE restricted to the four context values: 2.362319, versus uniform `ln(4)`
  of 1.386294.
- Candidate-restricted top-1 accuracy: 25.00%, equal to chance; sequence exact
  match: 0%.

The model still fails to rank the correct value above the other three known
values. Vocabulary calibration alone does not explain the result.

## Routed-cache-capacity ablation

Compared the 500-update checkpoint with default `k_max=1024` and `k_max=0` on
the same fixed 16-sequence batch at each length. `k_max=0` disables Zone 3 admissions;
the sink and local nursery attention remain active, so this is not an
attention-off ablation. The configuration has `w_sink=4` and `w_nursery=128`:
at length 128 the nursery covers the full causal prefix, so the normal path
already admits every past token locally and there are no graduates. At length
256, `k_max=0` still attends to the four sinks and the most recent 128 tokens;
it removes only the graduated Zone 3 entries from older positions.

| Length | Default CE | `k_max=0` CE | CE delta (`0 - default`) | Max absolute logit delta | Mean Zone 3 entries per sequence across layers |
|---:|---:|---:|---:|---:|---:|
| 128 | 9.830286 | 9.830286 | 0.000000 | 0 | 0 |
| 256 | 9.829303 | 9.829205 | -0.000098 | 0.00448036 | 83.312 |

At length 128, the 128-token nursery covers the entire prefix, so the router
admits no Zone 3 entries and both logits are identical. At length 256, Zone 3
admits entries, but the logits and loss barely change; `k_max=0` is marginally
lower in CE on this small batch. The default mean Zone 3 counts by layer at
length 256 were `43.875, 25.750, 1.750, 1.000, 1.000, 5.812, 0, 1.000, 0,
0, 3.125, 0`; `k_max=0` admitted zero in every layer. This indicates the cache
capacity is unused at length 128 and has little measured predictive effect at
length 256 for this checkpoint and batch.

## Gradient-flow probe

Gradient L2 norms were computed on the first 16 sequences of the same fixed
length-128 validation set (64 target tokens), at the 500-update checkpoint.
`q_proj`,
`k_proj`, `v_proj`, and `gate_proj` had nonzero norms in all 12 layers. The
`q_proj` norms ranged from `4.62e-5` to `3.31e-3`; `k_proj` from `6.27e-5` to
`2.56e-3`; `v_proj` from `1.50e-2` to `3.27e-2`; and `gate_proj` from
`1.36e-2` to `6.62e-2`. The `tau` gradient was nonzero in layers 0 and 1
(`4.129e-3` and `4.081e-3`) and exactly zero in layers 2–11 for this batch.
These measurements show nonzero query/key gradient paths, with smaller norms
than value/gate gradients, and inactive `tau` gradients in most layers for this
probe. Nonzero gradients establish gradient flow on this batch only; they do
not prove that these paths are useful or improve retrieval. They identify
possible training bottlenecks but do not establish their cause.

Per-layer norms are in
[`mlx_mqar_4pair_gradient_norms.csv`](mlx_mqar_4pair_gradient_norms.csv). The
500-update weights-only checkpoint is
`/private/tmp/stateroute_mlx_130m/mqar_4pair_500.safetensors`.

Reproduction command:

```sh
.venv/bin/python from_scratch_130m/train_mlx.py \
  --steps 500 --seq-len 128 --batch-size 1 \
  --num-kv-pairs 4 --num-queries 4 --learning-rate 0.0001 \
  --seed 42 --log-every 100 --eval-every 100 --val-batch-size 128 \
  --metrics-file /private/tmp/stateroute_mlx_130m/mqar_4pair_500_metrics.csv \
  --checkpoint /private/tmp/stateroute_mlx_130m/mqar_4pair_500.safetensors
```
