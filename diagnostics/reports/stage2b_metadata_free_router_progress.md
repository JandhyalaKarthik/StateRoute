# Stage 2B: metadata-free router progress

## Review of the attached arithmetic

The calculations from the matched `w_sink=0` comparison are correct to the
reported rounding: Pairwise is `+0.42` percentage points in graduated
candidate accuracy, `+5.31` points in graduated sequence exact match, and
`0.0028` nats lower in candidate CE than Dense. It is `+43.67` points over
Random and `+91.78` points over Local. The one-sided sign test for two wins in
three seeds against Dense is `p=0.5`; this is not evidence of a reliable Dense
accuracy improvement.

The `w_sink=0 -> 1` Pair-0 arithmetic is also correct: mean accuracy rises by
`0.68` points, mean errors fall by `4.29x`, and mean Pair-0 CE is `6.79x`
lower. The configured cache capacity is 48 positions at sink zero and 49 at
sink one. With `k_max=32` and successor span one, the implementation reserves
16 anchors and up to 16 successors; adding the 16-token nursery and sink gives
`1 + 16 + 32 = 49` positions. These are maximum per-query slots, not measured
average occupancy. The full-prefill attention implementation still evaluates
dense query-key tiles, so this ratio is not a prefill speedup claim.

The matched control metrics are assembled from the learned Pairwise runs in
`zoology_mqar_dense_warmstart_ramp_seed42_l0pairwise_lr2e4` and
`zoology_mqar_dense_warmstart_ramp_seeds43_44_l0pairwise_lr2e4`, plus Dense,
Random, and Local runs in `zoology_mqar_no_bos_matched_4k_controls_seed42_44`.
The saved reports show the same 4,000-step continuation, batch 64, peak LR
`2e-4`, 200-step warmup, 1,000-step mask ramp, and corresponding Dense
warm-start pattern. The comparison is therefore matched on the reported
training protocol, although its results live in multiple run directories.

## `w_sink=1` interpretation and remaining comparison gap

The `w_sink=1` Pairwise model was run separately; Dense, Random, and Local were
not trained under that setting. Dense sees the same full causal prefix either
way, but Local and Random do not. A strictly matched `w_sink=1` comparison
still needs Local and Random continuations from the same Dense warm starts.

The Pair-0 result with zero all-layer pair retention establishes that those
predictions do not require the measured Zone-3 cache to retain both tokens.
It does not identify the exact alternate path. A layerwise intervention that
zeros or masks the attention/SSM contributions is needed to attribute the
prediction to a particular branch. The attached explanation that Layer-0
attention on the key is sufficient is plausible given the separate edge
ablation, but the Pair-0 retention result alone is not that proof.

The reported negative `min positive - max negative` margin is a sequence-level
summary, not a per-query ranking statistic. A negative value can coexist with
high retention because eligibility and top-k competition vary by query, but
the proposed outlier explanation has not been verified by a per-query margin
calculation yet.

## Frozen Dense-teacher target diagnostic

The new diagnostic computes `max_{q >= j + 16, h} attention[h,q,j]` from frozen
Dense checkpoints. It uses the generated MQAR metadata only to report held-out
key precision/recall; the target scores themselves are computed from model
inputs and teacher attention only. The teacher was trained on MQAR answers, so
this is router-label-free distillation, not unsupervised learning.

The first implementation incorrectly treated score-sorted attention columns
as original token positions. That invalidated its initial target table and the
first thresholded training pilot. The model exposes `final_key_order` because
it sorts K/V by router score. The corrected extractor applies the inverse
permutation before positional eligibility and aggregation; the regression
tests cover a non-identity permutation.

For threshold `gamma=0.25`, the corrected 256-example diagnostic on seed 42's
training-validation stream reports:

| Layer | Seeds 42/43/44: selected positions per example | Precision on query-relevant keys | Recall of query-relevant keys |
|---|---:|---:|---:|
| 0 | 23.2 / 27.3 / 45.3 | 58.5% / 52.3% / 31.2% | 90.5% / 95.4% / 94.3% |
| 1 | 59.3 / 41.8 / 66.5 | 25.2% / 35.9% / 22.5% | 99.8% / 100.0% / 100.0% |

With 16 relevant keys among roughly 111 eligible graduated positions, the
uniform precision reference is about 14.4%. Layer 0 has a clear retrieval
signal and high key recall, though false positives and selected-token counts
vary across seeds. Layer 1 also has high recall but selects 42–67 positions
per example, above the 16-anchor Zone-3 budget. It needs a ranking objective
or lower layer weight; thresholded BCE alone would overfill it. `gamma=0.25`
is a pilot setting, not a proven universal threshold.

Correct machine-readable validation values are in
`from_scratch_130m/metrics/zoology_mqar_stage2b/teacher_target_validation_diagnostic.json`.
The corrected audit on the prior holdout is preserved separately as
`teacher_target_diagnostic_keyorderfix.json` and was not used to select
`gamma`.

## Stage 2B pilot

Both the first 100-step smoke and the first full 4,000-step seed-42 thresholded
pilot used the incorrectly ordered attention columns. Their outputs are
retained in their original run folders for audit, but are invalid and must not
be used as results. The first soft-KL run was interrupted before completion
for the same reason. These runs are not evidence for or against self-distilled
routing.

The corrected 100-step smoke passed with finite losses and gradients. The
corrected 4,000-step seed-42 thresholded pilot completed with the inverse
`final_key_order` applied. Validation graduated accuracy fell from 97.68% at
initialization to 80.10% at step 800, then recovered to 87.88% at step 4,000;
validation exact match ended at 11.3%. A separate 1,000-example evaluation at
seed `700043` reached 88.14% graduated accuracy, 0.4145 nats CE, 10.8% exact
match, and 74.95% all-layer pair retention. This is substantially above
Random-level accuracy, but it misses the proposed `>95%` gate and remains well
below Dense. The output is
`from_scratch_130m/metrics/zoology_mqar_stage2b_keyorderfix_thresholded_seed42/zoology_mqar_stage2b_thresholded_seed42_summary.json`.

The training runner used 1,000 examples for its in-run held-out checks; those
checks were used during method selection and are not the final test. The
corrected soft-KL objective passed the validation gate on all three seeds.
Thresholded supervision did not, so only soft-KL was replicated. The final
shared 10,000-example test uses a fresh data seed (`700047`) that was not used
in those pilots.

### Stage 2B final comparison

For a fair sink-policy comparison, Local and Random were also trained for
4,000 steps from the same Dense warm starts with `w_sink=1`, batch 64, peak
learning rate `2e-4`, 200-step warmup, and 1,000-step mask ramp. The Dense
control uses its existing matched 4,000-step checkpoint; Dense attention is
unchanged by the sink setting. All four arms were evaluated on the same fresh
10,000-example set at seed `700047`.

| Arm | Graduated candidate accuracy | Candidate CE (nats) | Graduated sequence exact match | Max active KV slots |
|---|---:|---:|---:|---:|
| Dense | 98.789% | 0.05100 | 83.680% | 128 |
| Learned soft-KL Zone 3 | **99.393%** | **0.02840** | **91.243%** | 49 |
| Random Zone 3 | 57.248% | 1.46790 | 0.000% | 49 |
| Local, no Zone 3 | 7.733% | 3.02060 | 0.000% | 17 |

Per-seed graduated accuracy / exact match on that same test set:

| Seed | Dense | Learned soft-KL | Random | Local |
|---:|---:|---:|---:|---:|
| 42 | 97.982% / 73.69% | **99.144% / 87.66%** | 55.812% / 0.00% | 7.535% / 0.00% |
| 43 | 99.056% / 86.86% | **99.846% / 97.73%** | 56.134% / 0.00% | 7.799% / 0.00% |
| 44 | **99.330% / 90.49%** | 99.188% / 88.34% | 59.796% / 0.00% | 7.866% / 0.00% |

Learned is `+42.145` percentage points over Random and `+91.660` over Local;
its mean candidate accuracy is `+0.603` points over Dense. The learned model
beats Dense on candidate accuracy and exact match in two of three seeds, so
the one-sided sign test is `p=0.5`; report Dense parity, not a demonstrated
accuracy win. The very large, consistent Random/Local gaps are descriptive
across three training seeds; a three-of-three sign test is `p=0.125`, so avoid
claiming a conventional seed-level significance result. At 49 of 128 maximum
slots, Learned uses 38.3% of Dense's maximum per-query KV capacity. This is a
memory-capacity comparison, not a prefill speedup: full prefill remains
quadratic.

The aggregate and per-seed metrics are in
`from_scratch_130m/metrics/zoology_mqar_stage2b_matched_10k_seed700047.json`.
The three training curves and their 1,000-example development checks are in
the `zoology_mqar_stage2b_keyorderfix_softkl_seed{42,43,44}` metric
directories. Each development held-out used seed `700044`; it was deliberately
excluded from the fresh final test seed. The earlier 10k check at seed 700045
is retained for audit but is not the headline result.

### Pair-0 path and margin checks

The independent 512-query Pair-0 intervention on the one-sink Pairwise
checkpoint found 99.22% baseline accuracy. Removing the query's Layer-0
attention edge to Key 0 reduced it to 8.01%; removing that key edge in both
layers gave 8.40%. Removing attention to Value 0's following token in both
layers left accuracy at 99.22%. Zeroing the Layer-0 SSM output scale reduced
accuracy to 24.80%, while zeroing Layer 1's SSM output scale left it at
99.41%. For this checkpoint and this intervention, Layer-0 attention to the
key and the Layer-0 SSM output both matter; attention to the paired value does
not. This does not establish that the attention edge alone is sufficient.
Machine-readable results are in
`from_scratch_130m/metrics/zoology_mqar_no_bos_sink1_pairwise_seed42_44/pair0_branch_ablation_seed700045.json`.

The final soft-KL 10k test also reports all-layer pair retention of 88.96% on
average (per seed: 88.45%, 93.24%, 85.18%); pair retention in at least one
layer averages 97.66%. Pair-0 candidate accuracy is 99.6%, 99.9%, and 98.9%
across the three seeds even though the cache's all-layer Pair-0 key/value
retention metric is 0%: the value at position 1 is not stored as a Zone-3
pair. This aligns with the branch ablation: the stream carries value
information, while the first-layer key edge provides a useful retrieval cue.

The sequence-wide positive-minus-negative margin is not a top-16 retention
test. On a separate 512-example diagnostic holdout, it was negative on average
(`-0.0549`), and the per-query target-versus-best-negative margin was also
usually negative (`-0.7858` mean). Yet the target key's rank in its own
eligible pool was median 7, 95th percentile 15, and within the 16-anchor
budget on 99.94% of queries; actual Layer-0 key retention was 99.94%.
Thus a target need not outrank every competing token to be retained by top-16.
The specific “late filler outlier” explanation remains a plausible example,
not a separately established cause. Results:
`from_scratch_130m/metrics/zoology_mqar_no_bos_sink1_pairwise_seed42_44/per_query_margins_seed700046.json`.

### What Stage 2B establishes, and what is still open

This is successful metadata-free **router-target** distillation on the local
Zoology-style MQAR task: per-example key/value-position metadata does not
construct router labels, and the router learns from a frozen Dense teacher's
attention importance. The task loss is still supervised by MQAR answer labels,
and the teacher itself learned from MQAR; this is not unsupervised or
task-agnostic learning. The model is the small two-layer `d_model=128`,
vocabulary-256, length-128 test configuration, not a full 130M model and not
training from random initialization.

The next stages are not completed by this result:

1. **Scale and source correspondence:** repeat the validated route on the full
   model and compare its PyTorch/MLX forward, gradients, and cache decisions on
   shared inputs. The Z3 obligations and finite tests do not prove arbitrary
   tensor-program refinement or predictive accuracy.
2. **Official RULER / language modeling:** the current MQAR checkpoint has no
   real-text tokenizer or long-context training. The local Gaussian
   RULER-style fixture is not official RULER. A valid run needs an appropriate
   tokenizer, text-trained checkpoint, supported context lengths, and the
   official task generator/scorer ([NVIDIA RULER](https://github.com/NVIDIA/RULER)).
3. **Real telemetry:** the repository's physical-sensor adapter is synthetic
   and this workspace has no SMAP/MSL data. A real-data experiment needs a
   numeric input front end, licensed dataset/splits, event metrics, and
   time-series baselines. The SMAP/MSL telemetry paper is a candidate starting
   point ([Telemanom paper](https://arxiv.org/abs/1802.04431)).
4. **Efficiency and matched architecture baselines:** measure prefill/decode
   latency, active KV bytes, and peak memory on the same Apple device; compare
   against a parameter/token-matched SSM-only and standard attention model.
   Bounded decode capacity alone is not evidence of faster prefill.

## Earlier formal checks and Metal-backed tests

- `z3 -smt2 formal/z3/ema_cache_invariants.smt2`: all eight stated
  counterexample queries returned `unsat`.
- `pytest from_scratch_130m/tests/test_spec_correspondence.py`: 3 passed.
- `pytest from_scratch_130m/tests/test_stage2b_teacher_targets.py`: 2 passed
  on MLX/Metal after adding the sorted-KV inverse permutation case.
- Earlier Metal-enabled repository-wide `pytest -q`: 358 passed, 10 skipped,
  and 8 subtests passed.
  The skips are the opt-in 64K/128K slow RULER-style diagnostics and tests that
  contact external data sources or download LongBench/LeRobot data; no MLX
  tests were skipped in this run.
- The final matched 10,000-example evaluation completed for all four arms and
  all three model seeds on MLX/Metal.

These results validate the encoded scalar obligations and selected source
checks. The Stage 2B accuracy result is empirical evidence for this specific
small MQAR setup, not a theorem about general retrieval accuracy or the full
130M architecture.

## Follow-up: arithmetic audit and PyTorch correspondence

The attached Stage 2B arithmetic is correct when calculated from its rounded
table values. Recomputing from the full-precision final metrics in
`zoology_mqar_stage2b_matched_10k_seed700047.json` gives:

| Soft-KL comparison | Accuracy delta | Candidate-error ratio | CE ratio | Sequence-EM delta |
|---|---:|---:|---:|---:|
| Dense | +0.603 pp | 1.994x fewer errors | 1.794x lower | +7.563 pp |
| Random | +42.145 pp | 70.41x fewer errors | 51.67x lower | +91.243 pp |
| Local | +91.660 pp | 151.96x fewer errors | 106.32x lower | +91.243 pp |

The rounded-input error ratios in the pasted note (`1.98x`, `70.08x`,
`151.26x`) differ slightly because the displayed accuracies round the very
small Soft-KL error rate. They do not change the interpretation. The exact
one-sided sign tests remain `p=0.50` for the two-of-three Dense wins and
`p=0.125` for three-of-three wins over Random or Local.

The pasted Stage 2B versus Stage 2A comparison is arithmetically right but is
not a matched comparison. The `99.174% / 0.04897 / 88.37%` Stage 2A Pairwise
means use evaluation seed `700042`, an 8,000-step protocol, peak LR `0.002`,
and `w_sink=0`; Stage 2B uses fresh test seed `700047`, a 4,000-step
warm-started adaptation at peak LR `2e-4`, and `w_sink=1`. Therefore the
`+0.22 pp`, `1.73x`, and `+2.87 pp` arithmetic does not establish that
Soft-KL outperforms metadata-supervised Pairwise routing.

The Pair-0 percentages map exactly to `508/512 = 99.21875%`, `41/512 =
8.00781%`, and `127/512 = 24.80469%`. The occupancy calculation is also
correct as an upper bound: across query positions `0..127`, the mean dense
causal prefix is `64.5` tokens and the capped `sink + nursery + Zone 3`
policy has a mean ceiling of `39.8125` (`61.72%`). It is not observed
occupancy or measured latency. Likewise, `516/L` at longer contexts is a
slot-count ratio; actual memory and decode cost also depend on layers, KV
head widths, dtype, cache metadata, and kernel implementation.

The PyTorch path now exposes the Stage 2B features needed for source checks:
predictive pre-update EMA scores, interleaved RoPE with absolute decode
positions, the MLX gate modes and trainable SSM LayerScale, successor-span
admission in both prefix masks and streaming cache groups, and frozen-dense
attention-importance plus Soft-KL helper functions. The streaming-cache test
checks that incremental active indices match the prefill mask under span
admission. The added MLX-versus-PyTorch test compares logits, router scores,
and teacher attention after undoing MLX's score-sort permutation.

CPU-side checks pass, including the new streaming equivalence coverage. At that
earlier stage, the sandboxed process could not execute the MLX-versus-PyTorch
numerical test: `mlx.core` aborted during Metal initialization, and PyTorch
reported MPS unavailable. MLX tests now check device availability before
importing the native runtime, so headless test collection skips with an explicit
reason instead of terminating Python. Full Stage 2B source parity and GPU
latency measurements still required rerunning the parity test in a Metal-enabled
process. That earlier repository run completed with `339 passed`,
`35 skipped`, and `8 subtests passed`; the 35 skips comprise Metal-dependent
MLX tests, opt-in long-context diagnostics, and tests requiring external
datasets. The focused new PyTorch/cache checks passed. A new Z3 file,
`formal/z3/zone3_successor_span_invariants.smt2`, returned `unsat` for both
counterexample queries: its fixed span-one capacity arithmetic and its
graduated-anchor successor causality condition. These are arithmetic
invariants, not a proof that the implementation refines the equations.

## Metal gate and systems microbenchmark (2026-11-23)

The earlier statement above that Metal parity could not run described the
sandboxed process, not the machine. The host is an Apple M5 Max with a 40-core
GPU and 128 GB unified memory. A normal sandboxed process reports MLX Metal and
PyTorch MPS unavailable; running the requested checks in the approved local
Metal-enabled process reports both available. OpenCode was not needed: direct
local test and benchmark commands had access to the device.

The completed Metal gate covers:

- PyTorch/MLX forward Soft-KL loss parity and backward gradient parity for
  `tau`, `b_proj.weight`, `ssm_scale`, and `gate_proj.weight`; all four
  gradients are nonzero and agree within the test's float32 tolerances.
- Chunked prefill across the sink, nursery, and Zone 3, followed by incremental
  single-token decode; logits match uncached full-context logits while RoPE
  absolute positions, convolution state, and cache state continue across the
  seam.
- Successor-span graduation and paired eviction, cache capacity, and matching
  equal-score tie decisions between prefix selection and streaming selection.
- Exact chunkwise teacher-importance extraction against the dense attention
  map, plus sampled-query extraction against its corresponding subset target.

The full Metal-targeted test modules pass: **29 passed**. The repository CPU
suite also passes: **342 passed, 39 skipped, 8 subtests passed**. The two new
Zone-3 Z3 counterexample obligations both return `unsat`; these establish the
encoded arithmetic properties, not full implementation refinement. The
changed Python entry points compile successfully.

### MPS systems microbenchmark

The benchmark used the 129,916,092-parameter PyTorch model in float32, batch 1,
one cold prefill, one warmup decode token, and four timed decode tokens per
configuration, at context lengths 2K–32K. KV budget for StateRoute was
`w_sink=4`, `w_nursery=256`, `k_max=256` (516 maximum slots). Attention query
tiles were 64. Full records are in
`from_scratch_130m/metrics/systems_microbenchmark_mps.json`; a focused
decode-crossover run is in
`from_scratch_130m/metrics/systems_microbenchmark_mps_break_even.json`.

| Arm | Decode ms/token at 2K / 4K / 8K / 16K / 32K | KV payload at 32K |
| --- | --- | --- |
| StateRoute bounded cache | 86.39 / 86.59 / 91.32 / 78.07 / 93.67 | 35.3 MiB |
| Dense hybrid attention | 23.83 / 29.09 / 49.26 / 103.27 / 189.05 | 2304.4 MiB |
| Fixed-window hybrid proxy | 17.38 / 18.58 / 20.78 / 27.48 / 23.32 | 36.3 MiB |
| SSM only | 6.72 / 5.43 / 6.31 / 7.69 / 7.96 | 0 MiB |

StateRoute's measured active KV occupancy stayed near 488–502 tokens per
layer. The sampled MPS driver-allocation readings at 32K were 10.11 GiB for
StateRoute, 12.10 GiB dense, 10.07 GiB fixed-window, and 10.04 GiB SSM-only.
The crossover refinement found dense decode still faster at 10,240 tokens,
near parity at 12,288, and StateRoute faster at 14,336 in that short run; read
this as a rough decode-only crossover around 12K–13K, not a stable exact
break-even. Dense prefill was faster through 16K; at 32K StateRoute prefill was
faster (81.4 s versus 92.7 s).

These are directional measurements: one repeat, only four timed decode steps,
cold prefill, and a 5 ms sampled driver-allocation estimate rather than a
hardware peak-memory counter. The fixed-window arm is an implementation proxy
with no learned meta-tokens; it is not a Hymba reproduction. The results show
the current Python-managed StateRoute cache has substantially higher decode
overhead than the fixed-window proxy at every tested context, despite its
bounded KV payload. It only begins to beat dense decode near 12K–13K here, so
cache gather/streaming overhead remains the key optimization target.

### Teacher-target memory behavior

The teacher path now accumulates attention-importance maxima inside query tiles
instead of retaining a full `[B,H,L,L]` attention tensor. Exact targets process
all eligible queries in chunks, using `O(B·H·C·L)` temporary score storage for
query chunk size `C`, and preserve the same max-over-heads-and-future-queries
target and Soft-KL objective. Optional query sampling is available as an
approximation for long sequences. Its default is now disabled, so long-context
training uses the exact chunked target unless a user explicitly opts into
sampling. The 128-row setting covers every eligible query in the current
128-token MQAR configuration, but would be approximate at longer lengths.

### Matched-budget meta-window rerun

The initial four-arm run above used a plain sliding-window hybrid as a quick
proxy. I added and benchmarked a closer Hymba-inspired reference: the same
parallel SSM/attention backbone plus four learned K/V meta slots per layer and
a 512-token fixed content window. This gives 516 effective attention slots,
matching the StateRoute budget. It is still a systems reference, not a faithful
Hymba reproduction or a trained quality comparison. All arms use the same
129,989,820-parameter model state; the meta slots are allocated in each arm,
but only used by the meta-window arm.

The updated full run is saved at
`from_scratch_130m/metrics/systems_microbenchmark_mps_meta_window.json`.
Per-arm decode latency (ms/token) was:

| Context | StateRoute | Dense hybrid | 512-window + 4 meta slots | SSM only |
| --- | ---: | ---: | ---: | ---: |
| 2K | 83.95 | 25.47 | 17.65 | 5.36 |
| 4K | 89.47 | 29.05 | 19.63 | 13.97 |
| 8K | 87.76 | 57.54 | 24.13 | 5.89 |
| 16K | 84.20 | 100.90 | 28.49 | 7.84 |
| 32K | 88.71 | 201.43 | 23.29 | 7.61 |

Prefill latency (ms) for those same rows was:

| Context | StateRoute | Dense hybrid | 512-window + 4 meta slots | SSM only |
| --- | ---: | ---: | ---: | ---: |
| 2K | 2639 | 1683 | 1839 | 168 |
| 4K | 4637 | 3630 | 3832 | 368 |
| 8K | 10694 | 9517 | 7810 | 524 |
| 16K | 23103 | 19457 | 19596 | 1572 |
| 32K | 81501 | 70490 | 72237 | 3806 |

At 32K the active KV payloads were 35.2 MiB for StateRoute (about 500 content
tokens per layer), 2304.4 MiB for dense attention, 36.3 MiB for the meta-window
arm (512 content slots plus 4 meta slots), and zero for SSM-only. The sampled
MPS driver allocations were 10.11, 12.08, 11.07, and 10.04 GiB respectively;
these include more than KV and are sampled estimates, not peak hardware
counters. StateRoute reduces KV memory substantially relative to dense
attention, but this implementation is slower than both fixed-window systems
at every context in this run. The results point to Python cache update/gather
work as a concrete next optimization target. Dense attention becomes slower
than StateRoute between 8K and 16K here; the earlier targeted run placed the
decode crossover around 12K–13K, with only a few decode steps and substantial
measurement noise.

After adding the meta-window reference, the repository CPU suite passes with
**342 passed, 39 skipped, and 8 subtests passed**. The Metal-targeted parity
suite remains **29 passed**.

### 32K ratio check and cache-path inspection

I recalculated the pasted ratios from the saved JSON rather than from rounded
table values. At 32K, the exact payloads are **2304.35 MiB dense**
(2.25034 GiB), **35.162 MiB StateRoute**, and **36.281 MiB meta-window**. The
pasted `2.30 GiB -> 2355.2 MiB` conversion starts from a rounded GiB value and
overstates the recorded dense payload. Using the recorded values, dense/Topo
is **65.54x** (98.47% less KV payload) and dense/meta-window is **63.52x**.
Theoretical `32768/516 = 63.50x` uses the configured maximum slot count; actual
StateRoute occupancy averaged about 500.08 content tokens per layer. Dense
occupancy was 32,773 tokens after the prompt plus five decode tokens, which
explains why the measured ratios are not exactly the theoretical slot ratio.

Latency arithmetic from the same record is sound: dense/StateRoute is **2.27x**,
dense/meta-window is **8.65x**, and StateRoute/meta-window is **3.81x**. The
observed gap is **65.42 ms/token**, 73.75% of StateRoute's measured latency.
Calling all of that “pure cache/routing overhead” is not yet justified: the
benchmark measures whole-model paths, not an isolated cache contribution.
The model has 12 layers, so dividing the gap gives 5.45 ms/layer/token as an
arithmetic average, not a separately measured per-layer cost.

The proposed cache optimization has direct support in the current code. A
single-step MPS instrumentation on a one-layer span-one decode counted **4
`Tensor.item()` calls and 14 `torch.cat()` calls**. The scalar reads are at
graduation/admission in `stateroute/core/three_zone_cache.py`; MPS must make
those tensor scalars available to Python. The repeated concatenations append
the nursery and rebuild active K/V. `get_active_kv()` then concatenates zone
parts, sorts token indices, removes duplicates, gathers K/V, and concatenates
the result. The model calls it from every streaming decode step. At 12 layers,
the same per-layer call pattern can multiply these operations across the
forward pass; the one-layer count is evidence of the hotspot, not a timing
decomposition of the full 65.42 ms.

This motivated implementing a fixed-capacity K/V slab and nursery ring. The
span-one correctness rule is handled with unique token slots and anchor
reference counts: adjacent anchors share a successor without duplicating it,
and evicting one anchor releases a token only when its final owner is removed.
The implementation preserves strict score/tie behavior, chronological IDs in
the compact diagnostic API, and a fixed slot order plus validity mask for
attention. The next section records the parity and 32K Metal benchmark results;
the earlier 27–30 ms/token target was an estimate, not a measured outcome.

### Static-slab implementation and repeated 32K MPS verification

I implemented the fixed-slab path in
`from_scratch_130m/src/three_zone_cache.py` and wired cached decode in
`from_scratch_130m/src/stateroute_block.py` to `step_static`. Each layer now
keeps one `[B,H,w_sink+w_nursery+k_max,d_head]` K/V slab, a nursery ring, an
anchor table, unique Zone-3 token slots, and per-token reference counts.
Attention sees the fixed slab plus `-1` validity indices; the compatibility
`step()`/`get_active_kv()` API still returns compact chronological tensors for
diagnostics. A Zone-3 successor that remains in the nursery is masked in its
tenured slot until it leaves the nursery, so attention does not count it twice.

The exactness checks compare the static streaming output against
`build_prefix_active_mask`, including a tie-heavy two-row stress test and a
specific overlapping-anchor eviction: evicting anchor 1 leaves shared token 1
owned by anchor 0 and frees token 2. Chunked-prefill followed by token decode
also remains logit-equivalent to full forward. Metal verification after the
compatibility-view adjustment passed **50 tests** across the MLX/PyTorch parity,
static-cache MPS test, cache invariants, and model architecture suites. The full
CPU suite passed **342 tests, 39 skipped, and 8 subtests**.

The diagnostic files are
`from_scratch_130m/metrics/mps_decode_stages_32k.json` (before) and
`from_scratch_130m/metrics/mps_decode_stages_32k_static.json` (after). In the
same 32K profile harness, uninstrumented decode averaged **93.70 ms/token**
before and **18.75 ms/token** after, a **5.00x** improvement. The old path
returned active-KV lengths ranging from 482 to 512 across layers; the new path
uses a constant **516-slot** shape. Instrumentation counted **48 `.item()` and
168 `torch.cat()` calls per full-model token** before, and **0 `.item()` and 48
`.cat()` calls** after. The remaining cats are outside active-KV assembly; the
count alone does not assign all of them to one subsystem.

The stage timers synchronize MPS around cache updates and attention, so their
per-layer times are diagnostic rather than additive end-to-end components.
Before the change, active-KV assembly averaged 3.52 ms/layer when measured with
a device synchronization; after the change, the accessor simply returns slab
views (about 1.2 microseconds of host time per layer, without a device wait).
The profile supports active-KV assembly as a major optimization target, but it
does **not** establish that MPSGraph recompilation caused the old delay. In this
sample each layer's dynamic active length was stable across the four measured
decode steps; the lengths differed across layers. The new fixed shape removes
that per-layer shape diversity, but no graph-compilation trace was collected.

The repeated benchmark is saved at
`from_scratch_130m/metrics/systems_microbenchmark_mps_static.json`. It used
three 32K prefill repeats and four warmup plus 32 timed one-token decode steps
for each arm:

| 32K MPS arm | Decode mean | Median | Decode range | Mean prefill | Active KV payload | Allocated content slab |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| StateRoute, span 1 | 18.36 ms/token | 18.25 ms/token | 17.32–21.62 ms | 172.44 s | 35.16 MiB | 36.28 MiB |
| 512-token window + 4 meta slots | 10.49 ms/token | 10.29 ms/token | 9.36–13.71 ms | 75.39 s | 36.28 MiB | 36.00 MiB content |

StateRoute's decode improved substantially over the earlier 88.71 ms/token
single-run result, but it remains **1.75x slower** than the matched fixed-window
arm. StateRoute prefill is also much slower in this run; the refactor targets
incremental decode and does not improve full-prompt prefill. The 32-token
decode samples have low spread, but they are consecutive tokens rather than
independent seeds, and prefill times varied (StateRoute: 220.52, 152.94, and
143.86 s). Treat the mean as a measured run, not a broad hardware estimate.

The pasted memory arithmetic is correct for *active payload*: 2304.35 MiB /
35.162 MiB = **65.54x** (98.47% less) for StateRoute, and 2304.35 MiB /
36.281 MiB = **63.51x** for meta-window. The static StateRoute slab actually
reserves 36.281 MiB, so its dense-to-allocated-slab ratio is **63.51x** (98.43%
less). This distinction matters: active occupancy is not allocated capacity.
The benchmark's sampled MPS driver allocations were 14.03 GiB for StateRoute
and 15.02 GiB for meta-window; these are sampled whole-process device
allocations, not KV-only memory or hardware peak counters.

The results justify keeping the static slab and treating it as the new decode
baseline. The next systems work should target the remaining per-token cache
update cost and the attention path, while separately optimizing prefill. The
fixed-window arm remains the latency reference. None of these systems results
proves retrieval accuracy or language-model quality; those still require the
Zoology MQAR and RULER quality evaluations on trained checkpoints.
