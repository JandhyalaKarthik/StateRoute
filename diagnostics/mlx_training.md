# Local MLX training and RULER-style evaluation

Run date: 2026-11-21. Hardware: Apple M5 Max, 128 GiB unified memory. Runtime:
MLX 0.32.x on `Device(gpu, 0)`.

## Training run

The complete configured 130M model trained for 50 MLX GPU optimizer updates
using fresh synthetic MQAR examples at batch size 1 and sequence length 128.
The model had 129,906,876 trainable parameters, matching the PyTorch model's
count. The run processed 6,400 input tokens and four supervised query targets
per example (200 supervised targets total). It took 13.84 seconds; the final
reported throughput was 462.5 input tokens/second.

| Step | Cross-entropy plus routing loss |
|---:|---:|
| 1 | 10.556653 |
| 10 | 10.008904 |
| 20 | 10.294584 |
| 30 | 10.030533 |
| 40 | 10.481482 |
| 50 | 10.678607 |

Loss did not decrease monotonically and finished above its step-1 value. This
short run validates full-model forward, backpropagation, optimizer updates, and
checkpoint save/load; it does not establish convergence, MQAR generalization,
or language-model quality. The checkpoint was written outside the repository
to `/private/tmp/stateroute_mlx_130m/model.safetensors`.

Reproduce the run with:

```sh
.venv/bin/python from_scratch_130m/train_mlx.py \
  --steps 50 --seq-len 128 --batch-size 1 \
  --checkpoint /private/tmp/stateroute_mlx_130m/model.safetensors
```

## Synthetic RULER-style run

The checkpoint was evaluated without forced needle insertion using the local
Gaussian-vector fixture at four needles per sequence. The accuracy metric asks
whether the target needle's value span receives the greatest final-query
attention mass and exceeds the uniform-mass baseline. Retention asks only
whether any token from the target key/value span remains in the final active
set. KV MiB is for one layer's active K/V tensors at float32.

| Sequence length | Trials | Attention top-1 | Target key retained | Target value retained | Mean active keys | Active K/V MiB per layer |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2 | 0% | 100% | 100% | 223.5 | 1.31 |
| 512 | 2 | 0% | 100% | 50% | 257.0 | 1.51 |
| 1,024 | 2 | 0% | 100% | 100% | 255.5 | 1.50 |

This is a synthetic diagnostic, not the official text RULER benchmark. The
zero attention top-1 result means the run provides no positive retrieval
evidence. Two trials per length are smoke-scale measurements, not a benchmark
estimate. The candidate-mass cutoff described below was corrected later; this
two-trial run was rerun and its numbers were unchanged.

## Implementation checks

- A tiny configuration loaded the PyTorch weights into MLX and matched logits
  within `2.3e-8` maximum absolute error; cross-entropy differed by less than
  `1e-6`.
- The same MLX path produced finite gradients for every trainable leaf.
- The first full-model gradient attempt exposed NaNs from exponentiating the
  unused upper triangle of the SSD decay matrix before masking. MLX now masks
  those differences before exponentiation, matching the safe PyTorch path.
- Tied embedding/output weights are projected directly from one registered
  MLX weight array, so the optimizer and parameter count do not double-count
  the shared matrix.

## Fixed-set MQAR validation run

After adding held-out metrics, a fresh full 129,906,876-parameter model was
trained for 200 AdamW updates on new synthetic MQAR batches (batch size 1,
sequence length 128, learning rate `1e-4`, seed 42). The fixed validation set
contains 32 generated sequences and 128 query targets; its seed is 100045. The
training loop reached step 200 in 92.66 seconds; the final validation point was
logged at 93.32 seconds. This was trained from random initialization,
not resumed from the earlier 50-step checkpoint. Optimizer state is not saved
in the weights-only checkpoint format.

| Step | Fixed validation cross-entropy | Query-token accuracy | Sequence exact match |
|---:|---:|---:|---:|
| 0 | 10.425622 | 0.00% | 0.00% |
| 50 | 10.214317 | 0.00% | 0.00% |
| 100 | 10.029517 | 0.78% (1/128) | 0.00% |
| 150 | 9.909474 | 0.00% | 0.00% |
| 200 | 9.980128 | 0.00% | 0.00% |

The final validation loss was 0.445494 nats below initialization, but rose
0.070654 nats from step 150. Accuracy was zero at the end, and the best point
was one correct token out of 128. This is a small loss movement without
demonstrated predictive accuracy or convergence. The final train-batch loss
was 8.570864, which is not comparable to validation loss because each training
step uses newly generated examples.

The CSV with step-zero and periodic validation metrics is
[`mlx_mqar_200_metrics.csv`](mlx_mqar_200_metrics.csv); the weights-only
checkpoint is at `/private/tmp/stateroute_mlx_130m/mqar_200.safetensors`.
Reproduction command:

```sh
.venv/bin/python from_scratch_130m/train_mlx.py \
  --steps 200 --seq-len 128 --batch-size 1 --learning-rate 0.0001 \
  --seed 42 --log-every 50 --eval-every 50 --val-batch-size 32 \
  --metrics-file /private/tmp/stateroute_mlx_130m/mqar_200_metrics.csv \
  --checkpoint /private/tmp/stateroute_mlx_130m/mqar_200.safetensors
```

The new checkpoint's separate Gaussian-vector RULER-style diagnostic used four
trials per length. With the corrected candidate-mass cutoff, attention top-1
was 25%, 0%, and 0% at lengths 256, 512, and 1024. Target value retention was
100%, 100%, and 75%, respectively. One hit in four trials at one length is
smoke-scale evidence only. This fixture is not official text RULER and does
not measure language-model answer accuracy.

The trainer now supports `--init-weights` for weight initialization from a
saved file; it intentionally reports that AdamW state starts fresh. It logs a
fixed validation baseline at step zero plus periodic validation CE, query-token
accuracy, and per-sequence exact match to `--metrics-file` when supplied. The
validation metrics are specifically MQAR metrics and should not be read as
domain-general accuracy.

## Warm-started run to 1,000 total updates

The 200-update checkpoint was then used to initialize 800 additional full-model
updates with a new AdamW optimizer (`3e-4`, seed 42). The run skipped the first
200 deterministic MQAR batches so it consumed the next part of the seeded data
stream. This is a weights-only warm start, not an optimizer-state resume. It
completed in about 5 minutes 40 seconds of reported phase time. The fixed
validation set was expanded to 256 sequences and 1,024 query targets; the
same set is used for every row below.

| Total updates | Validation cross-entropy | Query-token accuracy | Sequence exact match |
|---:|---:|---:|---:|
| 200 | 9.974756 | 0.0000% | 0.00% |
| 300 | 9.972418 | 0.0977% (1/1,024) | 0.00% |
| 400 | 9.614382 | 0.0000% | 0.00% |
| 500 | 9.595716 | 0.0977% (1/1,024) | 0.00% |
| 600 | 9.506044 | 0.0977% (1/1,024) | 0.00% |
| 700 | 9.403107 | 0.0000% | 0.00% |
| 800 | 9.552652 | 0.0977% (1/1,024) | 0.00% |
| 900 | 9.165367 | 0.0977% (1/1,024) | 0.00% |
| 1,000 | 9.373863 | 0.0000% | 0.00% |

Loss improved by 0.601 nats from the 200-update baseline to the best point at
900 updates, then rose 0.208 nats by update 1,000. At the final step none of
the 1,024 held-out queries was answered with the correct token. The one-token
hits at intermediate checkpoints did not yield any exact-match sequences, so
this run still does not demonstrate useful MQAR prediction accuracy or
convergence.

To test whether the loss movement came only from assigning more probability
to the broad value-token class, the 200- and 1,000-update checkpoints were
decomposed on the same 256-sequence validation set. For these MQAR examples,
valid values occupy IDs 2010 through 3999 (1,990 IDs). Total CE decomposes into
the loss of assigning probability to that class plus CE conditional on being
within it:

| Checkpoint | Total CE | Value-class mass CE | Conditional value CE | Mean value-class probability mass | Top-1 within value IDs |
|---:|---:|---:|---:|---:|---:|
| 200 updates | 9.974756 | 0.677603 | 9.297153 | 50.78% | 0.00% |
| 1,000 updates | 9.373863 | 0.322700 | 9.051163 | 72.43% | 0.00% |

The model learned to put more probability on the value-token range, and its
conditional value CE moved down modestly. But it still never ranked a correct
value first, even when the prediction was restricted to valid value IDs. The
remaining conditional CE is also above the 7.595-nat uniform baseline over
1,990 values. So class calibration explains some of the full-vocabulary loss
change; it does not explain away the lack of key-to-value retrieval accuracy.

The final checkpoint's Gaussian-vector RULER-style results were:

| Sequence length | Trials | Attention top-1 | Target key retained | Target value retained | Mean active keys | Active K/V MiB per layer |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4 | 25% | 100% | 100% | 190.8 | 1.12 |
| 512 | 4 | 0% | 100% | 100% | 316.5 | 1.85 |
| 1,024 | 4 | 0% | 50% | 100% | 567.5 | 3.33 |

This is the repository's synthetic Gaussian-vector attention diagnostic, not
official text RULER. It has one attention top-1 hit in four trials at length
256 and none at the other lengths; these smoke-scale measurements do not
establish retrieval quality.
The full 1,000-update CSV is
[`mlx_mqar_1000_metrics.csv`](mlx_mqar_1000_metrics.csv), and the 200-update
run's CSV is [`mlx_mqar_200_metrics.csv`](mlx_mqar_200_metrics.csv). The
weights-only checkpoints are `/private/tmp/stateroute_mlx_130m/mqar_200.safetensors`
and `/private/tmp/stateroute_mlx_130m/mqar_1000.safetensors`.

Reproduce the second phase from the 200-update checkpoint with:

```sh
.venv/bin/python from_scratch_130m/train_mlx.py \
  --steps 800 --step-offset 200 \
  --init-weights /private/tmp/stateroute_mlx_130m/mqar_200.safetensors \
  --data-skip-batches 200 --seq-len 128 --batch-size 1 \
  --learning-rate 0.0003 --seed 42 --log-every 100 --eval-every 100 \
  --val-batch-size 256 \
  --metrics-file /private/tmp/stateroute_mlx_130m/mqar_1000_metrics.csv \
  --checkpoint /private/tmp/stateroute_mlx_130m/mqar_1000.safetensors
```

## OpenCode

OpenCode initially failed before sending a prompt because it could not write
`~/.local/share/opencode/log/opencode.log` under the workspace sandbox. Setting
`XDG_DATA_HOME=/private/tmp/stateroute-opencode-data` let it write logs/session
data in an allowed directory while continuing to read the existing
`~/.config/opencode/opencode.json` local MLX provider configuration. The
retested `opencode run` call returned exactly `LOCAL_MLX_OK`; details and
commands are in [`opencode_setup.md`](opencode_setup.md).

## Four-pair curriculum and retrieval diagnostics

A full 129.9M model was trained from random initialization for 500 updates on
four random key/value pairs per sequence, with four queries, sequence length
128, batch size 1, and learning rate `1e-4`. Fixed validation used 128
sequences/512 targets. CE fell from 10.492556 to 9.453697, but final held-out
accuracy and exact match were both 0%. When logits were restricted to the four
values appearing in each context, top-1 was 25% (chance) and candidate CE was
2.362319, above uniform `ln(4)=1.386294`. This run does not demonstrate
associative retrieval or convergence. Full settings, training curves, gradient
norms, and the cache-capacity ablation are in
[`mlx_mqar_4pair_curriculum.md`](mlx_mqar_4pair_curriculum.md).

The 500-update checkpoint was then used to initialize 500 additional updates
with a fresh AdamW optimizer (weights-only continuation; optimizer state was
reset). On the same fixed 128-sequence/512-target validation batch, cumulative
update 1,000 reached full-vocabulary CE 9.004394, full-vocabulary accuracy
0/512, and exact match 0/128. CE conditional on the valid value IDs
`[2010,4000)` was 8.608220, but top-1 remained 0/512. Restricting each query to
the four value IDs present in its context gave CE 2.128660 and 127/512 top-1
(24.80%, approximately four-way chance), with 0/128 exact-match sequences.
The 500-update baseline on this same batch had candidate CE 2.362319 and
128/512 candidate top-1 (25.00%). This weights-only extension improves CE but
does not demonstrate successful associative retrieval. Its per-step metrics,
including the step-500 baseline and cumulative step-1,000 result, are in
[`mlx_mqar_4pair_1000_metrics.csv`](mlx_mqar_4pair_1000_metrics.csv).

A further 500-update extension used batch size 4, initialized from the
1,000-update weights, and reset AdamW state. The full 129.9M model reached
cumulative update 1,500 in a reported 247.9 seconds. On the same fixed
128-sequence/512-target MQAR validation batch, full-vocabulary CE was
8.202172, top-1 was 1/512 (0.20%), and sequence exact match was 0/128.
Conditional CE within the 1,990 valid value IDs `[2010,4000)` was 8.121669
with 1/512 top-1 and 0/128 exact match. Restricting logits to the four values
present in each context gave CE 1.808420, top-1 128/512 (25%, four-way
chance), and exact match 0/128. The exact held-out metrics are in
[`mlx_mqar_4pair_curriculum.md`](mlx_mqar_4pair_curriculum.md); per-update
metrics for this batch-4 extension are in
[`mlx_mqar_4pair_batch4_1500_metrics.csv`](mlx_mqar_4pair_batch4_1500_metrics.csv).
Evaluation loaded
`/private/tmp/stateroute_mlx_130m/mqar_4pair_batch4_1500.safetensors` and took
2.359 seconds on MLX Metal. This synthetic MQAR result still does not show
learned associative retrieval and is not an official RULER score.

The same 1,500-update checkpoint was also run through the repository's
Gaussian-vector RULER-style diagnostic, with four trials per sequence length.
This is a synthetic cache/attention fixture, not the official RULER language
benchmark.

| Sequence length | Trials | Attention top-1 | Target key retained | Target value retained | Mean active tokens | One-layer float32 KV MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4 | 0% | 100% | 100% | 202.0 | 1.18 |
| 512 | 4 | 0% | 100% | 100% | 332.8 | 1.95 |
| 1,024 | 4 | 0% | 100% | 100% | 594.2 | 3.48 |

The diagnostic retained each target key and value in all 12 trials, but the
attention ranking selected the correct target zero times. This retention
result does not establish accurate predictions or official RULER performance.
The evaluator's uniform-mass cutoff was also corrected: its candidate score
sums attention over the 12 value positions, so the uniform baseline now uses
12 positions rather than the full 16-token key-plus-value needle. Re-running
this checkpoint after that correction left the reported 0% attention top-1
unchanged.

For this model's `w_nursery=128`, Zone 3 is empty at sequence length 128.
Setting `k_max=0` therefore produced bit-identical logits there. At length
256, Zone 3 admitted entries, but removing them changed CE by only `-0.000098`
nats on a fixed 16-sequence probe. Q/K/V and attention-gate gradients were
nonzero in all 12 layers on the 4-pair validation probe. That confirms a
gradient path exists, not that it learns useful retrieval. Per-update train
and periodic held-out values are available in
[`mlx_mqar_4pair_500_metrics.csv`](mlx_mqar_4pair_500_metrics.csv); per-layer
gradient norms are in
[`mlx_mqar_4pair_gradient_norms.csv`](mlx_mqar_4pair_gradient_norms.csv).

## Dense, local, and Zone-3 isolation

A controlled 2,000-update MLX run compared a dense-prefix arm, a local-only
arm, and an active Zone-3 arm. The dense arm reached 17.97% top-1 over eight
in-context value candidates (12.5% chance), while local-only and Zone-3 stayed
near 16-way chance. None achieved sequence exact match. Query-position cache
inspection found that Zone-3 retained 0% of target values on the validation
queries, despite retaining about two graduated tokens on average at the final
sequence position. See the full protocol, interpretation, and per-step curves
in [`reports/mlx_mqar_three_arm_isolation.md`](reports/mlx_mqar_three_arm_isolation.md).

The follow-up added a Z3 proof for the posterior-EMA score ceiling and ran
standard Transformer+RoPE and Dense StateRoute+RoPE controls. Neither reached
exact match within the same 2,000-update budget. A same-threshold predictive
score counterfactual did not raise last-layer target-value admission above
zero. Results and caveats are in
[`reports/mlx_mqar_ema_rope_followup.md`](reports/mlx_mqar_ema_rope_followup.md).
