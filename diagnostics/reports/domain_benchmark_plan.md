# StateRoute: benchmark and domain plan

Status: research plan from the repository state on 2026-11-21. This document
defines experiments to run; it reports no new model performance results.

## Recommendation

Treat this as two research tracks:

1. **A selective SSM implementation track.** Establish the scan and its state
   handoff against an independent recurrence, then benchmark an SSM-only stack.
2. **A StateRoute hybrid track.** Measure whether the causal router and bounded
   event cache improve task quality at a chosen memory/latency budget over that
   SSM-only model.

The current evidence supports calling the project a *custom Mamba-2-style SSD
scan with a bounded-attention hybrid*. It does not support calling the full
model a pure SSM or claiming high-kurtosis event accuracy. Those claims require
the experiments below.

## What is implemented now

- The from-scratch 130M model uses a custom chunked selective state recurrence
  in [`from_scratch_130m/src/mamba2_ssd.py`](../../from_scratch_130m/src/mamba2_ssd.py).
  Each block also computes causal attention through the three-zone cache in
  [`from_scratch_130m/src/stateroute_block.py`](../../from_scratch_130m/src/stateroute_block.py).
  Thus a full block is a hybrid, even when all attention keys are bounded at
  decode time.
- In that 130M configuration, the input expands to 1,536 channels, but the
  recurrent scan covers 12 x 64 = 768 channels; the other 768 channels pass
  around the recurrence before the output projection. The block uses separate
  projections for delta, B, and C and has no Mamba-2-style SSM `z` gate. Upstream
  Mamba-2 uses a packed `[z, x, B, C, dt]` projection, a selected SSM width,
  gated output, and a fused/chunk scan path. Align these definitions before
  describing this as an implementation of the canonical Mamba-2 block. See the
  [upstream Mamba-2 module](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)
  and its [minimal SSD reference](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py).
- Full-sequence hybrid attention constructs dense `[B,H,L,L]` scores/masks in
  the PyTorch block. The MLX path chunks queries to cap temporary score tiles,
  but still visits the sequence's keys for each query. The current hybrid
  prefill is therefore quadratic in sequence length. Cached one-token decode
  attends to a bounded active set; this does not make prefill linear.
- The recorded MLX experiment trained 50 optimizer updates on fresh synthetic
  MQAR with sequence length 128. The loss did not decrease overall, there is
  no measured validation curve, and the synthetic Gaussian needle diagnostic
  is not official RULER. These facts are documented in
  [`diagnostics/mlx_training.md`](../mlx_training.md).
- The Z3 artifact proves stated algebraic and abstract-cache obligations, not
  source-code refinement or predictive quality. Tests provide finite
  implementation evidence; held-out task benchmarks are needed for accuracy.

## Benchmark protocol

### 1. Establish scan correctness before model quality

Make a small, plainly named implementation of the token-by-token recurrence
the reference oracle. For fixed projections, compare the custom chunk scan to
the oracle on deterministic random tensors in float64 and float32, including
lengths 1, below/equal/above chunk boundaries, non-multiples of chunk size,
nonzero initial SSM states, and multiple concatenated chunks. Compare every
output and final SSM/conv state. Add gradient comparisons (including finite
differences on tiny fixtures) for input, A, delta, B, and C. Include both
PyTorch and MLX backends, and report max absolute/relative error and tolerances.

Separately compare full prefill against chunked and tokenwise execution. Check
that the same inputs, initial state, and fixed weights produce the same output,
router score/decision, cache keys, and final carried state. Keep these as
source-level differential tests; the SMT proof remains a specification proof,
not a proof of arbitrary tensor program refinement.

### 2. Name and ablate the model variants

Train and evaluate the following variants with the same tokenizer, data order,
parameter budget, optimizer, context lengths, and token budget:

| Variant | Definition | Question answered |
|---|---|---|
| SSM-only | Selective SSD backbone and FFN; bypass/remove StateRoute attention | What does the recurrent backbone do by itself? |
| Dense-attention LM | Standard causal transformer, matched parameter count | Quality reference without the custom cache |
| Local-attention LM | Same transformer budget with a declared local window | Practical sparse-attention baseline |
| SSM + dense attention | Same SSM backbone with full causal attention | Is memory retrieval useful before routing? |
| SSM + StateRoute | Current routed three-zone attention | Does learned admission help at fixed budget? |
| SSM + random/top-score cache | Same cache capacity, random or score-blind admission | Is the router better than a trivial cache policy? |

For a canonical Mamba-2 comparison, also run the upstream/reference Mamba-2
block with documented dimensions. Either align StateRoute's SSD block to that
implementation or label it as a custom selective SSD variant. Include
parameter counts both with and without tied embeddings, all training tokens,
data/tokenizer versions, seeds, and optimization settings. On Apple silicon,
compare implementations available on the same MLX/MPS device and precision;
do not compare those timings directly with CUDA kernel numbers from another
hardware stack.

### 3. Demonstrate training progress and predictive quality

For language modeling, replace MQAR-only training with a disclosed real text
corpus and fixed train/validation/test splits. Log train and held-out
negative-log-likelihood/perplexity per token, learning rate, gradient norm,
tokens seen, router density, and active cache size. Save optimizer state and
RNG state for true resume. Run multiple seeds and retain the best validation
checkpoint. A falling training loss alone is not convergence evidence; report
the validation curve and test metrics after model selection.

Use WikiText-103 as a small smoke/equivalence check, PG-19 for longer document
language modeling, and Paloma for domain-level language-model fit. Keep
tokenizer, tokenization, context/stride handling, and metric implementation
fixed across model variants. Paloma's authors explicitly frame domain-wise
evaluation across hundreds of English/code domains as more informative than
assuming a single corpus represents fit everywhere. Primary references:
[PG-19 benchmark and evaluation notes](https://github.com/google-deepmind/pg19),
[Paloma paper](https://arxiv.org/abs/2312.10523).

For long-context behavior, run the official NVIDIA RULER generator/scorer, not
the repo's Gaussian fixture. RULER contains varied needle retrieval,
multi-hop tracing, aggregation, and QA tasks; its paper evaluates quality over
multiple context lengths and examples per task. Begin only at lengths on which
the model was trained, then extend the training context and measure degradation
by length. Report per-task exact/recall-based accuracy, average by task and
length, and a length-vs-quality curve. Also run a small real-document task;
RULER is synthetic and cannot establish real-document usefulness. References:
[RULER paper](https://arxiv.org/abs/2404.06654),
[NVIDIA RULER code](https://github.com/NVIDIA/RULER).

### 4. Run a domain-first time-series benchmark

The closest initial application hypothesis is **streaming telemetry and
physical-sensor event monitoring**: a continuous state path can summarize
routine dynamics, while a bounded memory may retain rare prior events. This is
a hypothesis to test, not a result. High kurtosis is not itself the router's
objective: the active score is an EMA-normalized magnitude of the learned
SSM's B projection. It must be measured against labels and simple baselines.

Build a task-specific numeric-input model and head, then use expert-labeled
NASA SMAP/MSL telemetry as an initial real-data benchmark. NASA's report
describes these as expert-labeled anomaly data. Use a second independent
telemetry dataset for external validation if licensing/access permits. The
Time-Series-Library provides reusable forecasting, imputation, anomaly, and
classification baselines; its current README also cautions that some older
benchmark results may no longer be meaningful, so use it as a harness and
reproduce its exact splits/protocols rather than treating its leaderboard as
ground truth. References: [NASA NTRS report](https://ntrs.nasa.gov/citations/20210008188),
[TSLib code and task scripts](https://github.com/thuml/Time-Series-Library).

Compare against a rolling z-score/MAD detector, an EMA baseline, GRU/LSTM or
TCN, a standard Mamba/SSM, the SSM-only variant, and the StateRoute ablations.
Use chronological, episode- or spacecraft-level splits where possible; fit
normalization and thresholds on training/validation data only. Never derive
test labels from the evaluated model's router scores. Report:

- event precision, recall, F1 and PR-AUC, using an explicitly described event
  matching rule;
- false alarms per hour/day, event detection delay, and recall at fixed alert
  rate;
- forecasting MAE/MSE (and an appropriate scale-normalized metric) where
  forecasting is the task;
- router event recall, cache-token fraction, retained-event recall, active KV
  bytes, and model quality as a curve over memory budget;
- per-channel and per-regime results, including calm vs event-heavy slices.

Point-adjusted anomaly F1 must not be the only score: it can award a full event
hit after only part of an anomaly interval is detected. Include raw pointwise
and eventwise results.

Robotics/PushT is a possible follow-up, but the current data adapter should not
be used as real-world contact evidence without validation. It concatenates
streamed frames into fixed-length snippets, derives velocity/acceleration by
finite differences, standardizes using each snippet's full-sequence mean/std,
and heuristically labels local acceleration peaks. Those choices can create
episode-boundary artifacts, leak future statistics, and make labels agree by
construction with the chosen shock heuristic. First preserve episode IDs and
timestamps, verify the dataset schema and units, fit preprocessing on training
episodes only, and use independent contact/event annotations.

### 5. Measure efficiency separately from quality

On a pinned device/runtime/precision, measure prefill tokens/s and latency,
decode tokens/s and latency, peak unified/GPU memory, persistent SSM-state
bytes, active K/V bytes per layer, and throughput as sequence length and batch
size grow. Warm up, synchronize device work, report repeated-run median and
spread, and state whether measurements include tokenization/data loading.
Benchmark SSM-only and hybrid separately. Until prefill uses an actual sparse
kernel, label the StateRoute prefill attention as quadratic even if the active
decode cache is bounded.

## Domain prioritization

| Priority | Candidate | Why it fits the design | Evidence gate before a claim |
|---|---|---|---|
| 1 | Spacecraft/industrial telemetry event monitoring | Long streaming sensor sequences and rare deviations make bounded event memory testable | Expert labels, chronological split, event recall vs false-alert rate/latency, independent dataset |
| 2 | Robotics/embodied sensor streams | Continuous kinematics plus occasional contact/landmark events match the intended use | Real episode metadata and independent contact labels; no per-test normalization |
| 3 | Long-context language modeling/retrieval | Existing causal LM, token cache, and RULER path already exist | Real-text training convergence, official RULER, PG-19/Paloma, accuracy-memory-quality ablations |
| Later | Audio, genomics, video, recommendation | These are sequence domains in general, but no validated modality front-end, loss, or dataset pipeline is present here | Build the modality-specific data path and compare with domain-standard baselines first |

## Decision criteria for a positive result

Do not summarize the model as “accurate” or “converged” based on training loss,
cache retention, or an untrained synthetic test. A defensible positive result
requires: (a) recurrence and state parity at declared tolerances; (b) stable
held-out loss improvement across seeds; (c) task accuracy on an untouched test
set; (d) a fair parameter/token-matched baseline comparison; and (e) measured
quality/latency/memory tradeoffs on the claimed hardware. Publish negative or
inconclusive outcomes with the same protocol.

## Primary benchmark references

- Dao & Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, [paper](https://arxiv.org/abs/2405.21060), [official implementation](https://github.com/state-spaces/mamba).
- Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, [paper](https://arxiv.org/abs/2404.06654), [official implementation](https://github.com/NVIDIA/RULER).
- Tay et al., *Long Range Arena*, [paper](https://arxiv.org/abs/2011.04006), [benchmark code](https://github.com/google-research/long-range-arena). LRA is useful for controlled sequence tasks, but should supplement rather than replace language-modeling or real telemetry evaluation.
- NASA, *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, [NASA Technical Reports Server record](https://ntrs.nasa.gov/citations/20210008188).
- TSLib, [official repository and scripts](https://github.com/thuml/Time-Series-Library).
- Rae et al., *Compressive Transformers for Long-Range Sequence Modelling* / PG-19 benchmark, [official dataset repository](https://github.com/google-deepmind/pg19).
- Magnusson et al., *Paloma: A Benchmark for Evaluating Language Model Fit*, [paper](https://arxiv.org/abs/2312.10523).
