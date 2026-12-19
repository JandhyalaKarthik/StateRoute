# StateRoute: evidence, next gates, and project value

Updated 2026-12-02. This report separates results from the original StateRoute
SSM, the frozen-Qwen cache-policy pilot, and the synthetic MQAR benchmark.

## Update 2026-12-02: 1K dense MQAR prerequisite failed

The first long-context Zoology MQAR gate used a 1,024-token sequence, 16 random
key/value pairs, a 2,048-token vocabulary, uniform query gaps, and fresh
mappings. Both matched dense plain-RoPE controls trained for 8,000 MLX/Metal
updates remained at chance on 32,768 independent held-out queries: the untied
head scored `6.22%` (chance `6.25%`, candidate CE `2.8138`) and the tied head
scored `6.27%` (candidate CE `2.9772`); both had `0%` sequence exact match.
Uniform 16-way CE is `2.7726` nats. A fixed batch from the same generator
reached `100%` training candidate accuracy by update 100 while fresh-mapping
validation stayed near chance and worsened in CE. This supports an
in-context-generalization failure at this task scale, not a broken label/loss
path or a Zone-3 fault; it does not prove that the architecture cannot learn
the task.

The resulting detailed report is
`from_scratch_130m/metrics/zoology_mqar_longcontext_1k/REPORT.md`; raw runs and
independent evaluations are under `from_scratch_130m/metrics/` in the
`zoology_mqar_longcontext_1k*` directories. The next action is a controlled
dense curriculum. An 8,000-update tied plain-RoPE control at `L=128` with the
same `vocab=2048`, 16 pairs, and `power_a=1.0` also stayed at chance on an
independent 32,768-query evaluation (`6.31%`, candidate CE `3.5544`). Since an
earlier successful dense StateRoute setup used `L=128`, `vocab=256`, 16 pairs,
and `power_a=0.01`, first reproduce that known-positive setting, then isolate
vocabulary and gap-distribution changes at `L=128`. Only after the high-vocab
task learns should context length be increased. Defer sparse-router comparisons
until the dense model clears that retrieval gate.

## Executive assessment

**The project is worth one more tightly scoped research cycle. It is not yet
validated as a practical long-context language model or as a speed-winning
attention architecture.** The strongest evidence is a successful toy-scale
associative-recall result and a bounded streaming cache that runs correctly on
Apple Metal. The strongest counter-evidence is that the learned 516-slot cache
still trails dense Qwen3 substantially on the 25-example RULER pilot, while the
static-slab StateRoute decode remains slower than a matched fixed window. A new
three-seed, one-pass FineWeb output-KL pilot also found the SSM-derived route
behind a detached random-score route on sampled held-out outputs; no learned
sparse arm matched the dense reference on that slice.

The valuable question is specific: can a **causal write-time event signal from
an SSM state** decide which old K/V entries to retain, with enough retrieval
quality at a fixed memory budget to justify the policy? The Qwen experiment is a
useful isolation study, but it does not answer that question because it uses a
frozen Transformer and a learned linear hidden-state scorer, not the SSM
\(\|B_t\|\)-derived signal. The output-KL experiment now gives a negative,
but short, result for the SSM signal. Do not scale another large training run;
continue only with the longer matched ablation below if this question is still
worth resolving.

## Close review of the latest pasted analysis

The arithmetic and chunk geometry check out, with an important distinction
between the full unpruned history and the cache that is actually resident:

- Exact gradient ratio: `0.50482319 / 0.00123496994 = 408.7737×`. The
  `410.4×` result uses the rounded minimum `0.00123`.
- At 256-token chunks, `w_sink=4`, and `k_max=256`, chunk 2 has 252 graduated
  candidates and does not prune. Chunk 3 has 508 candidates, attends before
  pruning, then retains 256 Zone-3 positions. Chunk 4 is the first chunk whose
  queries encounter that earlier eviction.
- At chunk 4, **512 candidates are present in the cache**: 256 previously
  retained Zone-3 tokens plus the 256 tokens that just left the nursery. `764`
  counts every eligible position in the unpruned historical prefix; it is not
  the live candidate set at chunk 4.
- A 4,096-token prefill has 16 chunks. Chunks 4–16 cover 3,328 post-pruning
  token positions (`768–4095`). Sampling 128 rows across those chunks averages
  9.85 rows per chunk; 10 rows from 12 chunks and 8 from one is one valid
  deterministic allocation.

The proposed multi-chunk row gathering is the right next code change. Apply the
model's final norm to each chunk's output before taking its sampled rows, then
concatenate rows in the same position order used by the teacher. Teacher and
student must use exactly the same indices. The current diagnostic returns only
the final chunk's hidden states; increasing `--sequence-length` alone will not
implement this correctly.

One memory qualification deserves emphasis: reducing the language-model head
to 128 sampled rows reduces the logits projection and logits tensors by 32×,
but it does **not** reduce the attention work or the saved activations needed by
the differentiable full-history shadow path. A 4K backward dry run must measure
actual peak memory and runtime before assuming the full training step fits.
The 1,024-token smoke proves a connected gradient path on one window, not
4K-trainability or optimizer convergence.

## Evidence ledger

| Claim | Evidence | What it supports and what it does not |
|---|---|---|
| The cache algebra and encoded invariants have formal coverage | Eight Z3 counterexample queries are reported `unsat` for the specified EMA/cache obligations. | Proves those abstract obligations. The proof artifact does not prove that every Python/MLX code path refines the specification, nor that learned predictions are accurate. |
| The implementation has meaningful systems correctness coverage | Saved reports record 342 CPU tests passing (39 skipped) and 50 Metal parity/cache checks passing. | Supports tested numerical parity, causality, cache budget, and streaming behavior. These are recorded results, not a fresh full-suite rerun for this report. |
| Bounded Zone 3 can preserve associative recall in a toy task | In the three-seed Zoology MQAR evaluation at 49 active slots, the later matched holdout reports learned `99.39%` candidate accuracy / `91.24%` sequence exact match, dense `98.79% / 83.68%`, random `57.25% / 0%`, and local `7.73% / 0%`. A second evaluation seed reports learned `99.35% / 90.78%`. | Strong evidence for the trained router on this synthetic, 128-token MQAR setup. It is not evidence for natural language, 4K+ context, the Qwen pilot, or general SSM superiority. |
| The 1.7B Qwen pilot's learned scorer has useful selection signal | On the first 25 examples per RULER task, learned Zone 3 scores `35.16%` overall versus random `17.59%` and local-512 `18.64%`. | Evidence that this scorer is better than these controls on this development slice. The slice is small and reused; do not treat it as a final test. |
| Sparse Qwen currently preserves dense RULER quality | Dense scores `88.16%`; learned Zone 3 scores `35.16%`, a paired difference of `−52.995` points (95% bootstrap interval `−56.774` to `−49.184`). | **Not established.** This is the largest quality gap still to close. Span dilation improved UUID-span retention but did not fix answer accuracy. |
| Sparse cache improves next-token quality | On the 39.04M scratch model, dense FineWeb validation PPL is `123.18`; Soft-KL Zone 3 is `129.08` (span 0) and `128.84` (span 1). | **Not established.** Sparse adaptation slightly worsened validation PPL. The scratch model itself scored essentially zero on NIAH, so that RULER comparison was at a floor. |
| Static cache provides a real KV-memory bound | At 32K in the 130M-shape MPS system profile, active StateRoute KV payload is `35.16 MiB`; its allocated slab is `36.28 MiB`. Dense-equivalent KV payload is `2,304.35 MiB`, about `65.5×` larger than active StateRoute payload. | Strong cache-payload reduction. This is not a 65× reduction in whole-process memory: sampled process allocations were about 14.0 GiB versus 15.0 GiB for the window arm. |
| StateRoute currently wins end-to-end inference speed | At 32K, StateRoute decode is `18.36 ms/token` versus `10.49 ms/token` for the 512-window-plus-meta arm; prefill is `172.44 s` versus `75.39 s`. | **False in the current measured configuration.** StateRoute decode is about 1.75× slower and prefill about 2.29× slower. The fixed slab improved the prior StateRoute decode path about 5×, but has not made it faster than the fixed window. |
| The full project demonstrates topological routing | The operational model uses causal EMA innovation scoring of SSM-derived `B` magnitude. Exact 0-D persistence is an offline diagnostic and is not the live routing mechanism. | The defensible claim is causal event/innovation-based write-time routing. A claim that persistent homology is performing inference-time routing would be inaccurate. |

The relevant local artifacts are `diagnostics/formal_verification.md`,
`diagnostics/reports/zoology_mqar_matched_4k_and_sink1.md`,
`from_scratch_130m/metrics/zoology_mqar_stage2b_matched_10k_seed700047.json`,
`from_scratch_130m/metrics/real_text_pilot/qwen3_516slot_pilot25_comparison.md`,
`from_scratch_130m/metrics/real_text_pilot/RESULTS_100M_AND_RULER.md`, and
`from_scratch_130m/metrics/systems_microbenchmark_mps_static.json`.

### Held-out comparison of the SSM-derived signal and baselines

The signal here is the predictive EMA innovation of the max-over-head
\(\|B_t\|_2\) projection magnitude, not raw \(\|B_t\|_2\) alone. I evaluated
the existing 1,000-step sparse checkpoint on 32 evenly spaced 4K FineWeb
validation windows. A separate per-layer linear scorer and scalar score
controls were fitted on 128 disjoint 4K windows from the FineWeb train split.
Both model checkpoints stayed frozen; only these small baselines were trained.
The evaluation used the same dense teacher and eligible-position mask for all
scorers. The scalar controls are one train-fitted, unconstrained signed
multiplier per layer; they are score-shape controls, not conventional
probability calibration. A negative multiplier reverses a layer's ranking.

| Scorer | Top-256 overlap with teacher top-256 (95% window bootstrap CI) | Teacher importance-proxy mass captured (95% window bootstrap CI) |
|---|---:|---:|
| Random selection (analytic expectation) | 6.67% | 6.67% |
| Raw \(\|B_t\|_2\), uncalibrated | 10.53% (10.15–10.92) | 22.32% (19.17–25.57) |
| Predictive EMA SSM innovation | 20.73% (20.22–21.24) | 53.73% (50.79–56.71) |
| Raw \(\|B_t\|_2\), train-fitted signed scalar | 21.41% (20.81–21.99) | 49.00% (45.69–52.27) |
| Raw pre-RMSNorm hidden-state norm | 6.87% (6.44–7.33) | 13.59% (11.19–16.01) |
| Post-RMSNorm hidden-state norm | 3.79% (3.55–4.05) | 6.46% (4.70–8.30) |
| Trainable linear scorer on normalized hidden states | **39.25% (38.51–40.01)** | **73.23% (70.55–75.89)** |

The linear scorer exceeded the SSM score by **18.52 percentage points** in
top-256 overlap (paired 95% CI **17.97–19.06**) and **19.49 points** in
teacher importance-proxy mass captured (paired 95% CI **16.73–22.20**). The
SSM signal captured substantially more proxy mass than random and the
uncalibrated magnitude/norm controls. Compared with a train-fitted signed
scalar multiplier on raw \(B\) magnitude, its top-256 overlap was lower by
**0.68 points** (paired 95% CI **0.33–1.04**), while its captured
teacher-importance proxy mass was higher by **4.74 points** (paired 95% CI
**2.14–7.51**).

The target is a proxy: for each eligible key, the dense teacher's attention
weight is max-pooled over heads and causal future queries, then those per-key
scores are softmaxed at temperature `0.05`. “Mass captured” is the share of
that resulting distribution on the selected top-256 keys. It is not raw
attention mass from one query, an output-logit distribution, or a causal test
that retaining a key improves the model's prediction. The linear scorer and
scalar controls received one optimizer update for each of the 128 training
windows (one pass, one seed); this is a baseline comparison, not a capacity or
training-horizon sweep. Uniform random selection has expected overlap and
expected proxy mass exactly `256 / 3836 = 6.6736%`.

The teacher distribution in layer 0 is nearly uniform: mean entropy is
**8.239 nats** versus \(\ln(3836)=8.252\), so top-256 membership there is
tie-sensitive. The uniform-baseline KL is only about **0.014 nats** in that
layer, making normalized skill unstable; the script omits it when the
denominator is at most `0.1`. Over the other seven layers, the mean skill
versus a uniform student is **0.221** for the SSM score and **0.444** for the
trained linear scorer. The identity
\(D_{KL}(p\Vert u)=\ln N-H(p)\) is correct, and `ln(N)` is not an upper bound
on \(D_{KL}(p\Vert q)\). The attached arithmetic examples check out. Raw
score KLs use the train-fitted scalar multipliers; raw-score top-k rankings do
not.

The latest pasted arithmetic is consistent with the saved run after rounding:
SSM proxy mass is **8.05×** random and its top-k overlap is **3.11×** random;
the linear scorer is **10.97×** / **5.88×** random. The linear-to-SSM rounded
mass difference is `19.50` points, while the unrounded paired difference is
`19.491` points (`19.49` in the report). The signed raw-\(B\) scalar has
`4.736` points less proxy mass than SSM innovation and `0.684` points more
top-k overlap. These are arithmetic comparisons of the proxy metrics, not
model-quality ratios.

The fitted raw-\(B\) multipliers are negative in layers 0, 1, 4, 5, and 7,
and positive in layers 2, 3, and 6. This supports an inverse-ranking tendency
for some layers under the training proxy and scalar objective. It does not by
itself show that teacher-useful tokens intrinsically have smaller \(\|B_t\|\),
nor prove that the absolute EMA innovation wins because it detects troughs.
The latter is a plausible explanation; separating positive and negative
predictive innovations is a follow-up ablation.

This is evidence that the SSM-derived score predicts the dense teacher's
attention-importance distribution on held-out text. The learned linear scorer
is a stronger predictor for that proxy, so the result does **not** establish
that the SSM signal is uniquely useful or that its retained positions improve
language modeling or retrieval. It is one fixed checkpoint and one baseline
training seed; the window-bootstrap intervals do not measure seed or checkpoint
variation. The sparse checkpoint still has worse FineWeb PPL than dense.

The full run, including per-layer entropy/KL, train/evaluation window starts,
calibration scales, and scorer weights, is saved at
`from_scratch_130m/metrics/real_text_pilot/ssm_router_baseline_comparison_32val_calibrated.json`.
It is reproducible with
`from_scratch_130m/diagnose_ssm_router_baselines.py`.

## What remains to do

### Gate 1: train the SSM-routed model against dense outputs

The held-out ranking diagnostic and a 4K PyTorch/Metal output-KL STE smoke are
complete. The new smoke uses the 39.04M dense checkpoint, a 516-slot hard route
(`w_sink=4`, `w_nursery=256`, `k_max=256`), a 10%-quantile threshold fit on one
FineWeb training window, and 128 final query rows at positions 3968–4095. Its
teacher/student output KL was **0.02432**. Enabling the STE changed hard-route
logits by exactly **0.0**; cached versus full-prefix logits differed by at most
**2.58e-5**. The cache's final active indices matched the full-prefix policy
exactly in all eight layers, with 516 live slots per layer.

The route-score gradients were finite and nonzero in all layers
(`1.19e-4`–`6.24e-3`). To separate the SSM recurrence from the route path, the
smoke compared `b_proj` gradients with STE disabled and enabled while keeping
the hard forward fixed. The added route component was nonzero in all layers
(`9.44e-4`–`7.72e-2`). The two backward passes together took **2.85 s**. A
50-ms sampler observed peak live MPS allocations of **17.03 GiB** and peak
driver allocation of **18.52 GiB**; this is a sampled peak, not a hardware
high-water counter. After backward, live allocated memory was **0.42 GiB**,
while the MPS driver allocator still held about **18.52 GiB** until process
exit. The cached 4K seam check took **13.49 s**. This establishes
that the training graph is connected and fits this one-window run; it does not
establish optimizer convergence or output-quality improvement.

The diagnostic is in
`from_scratch_130m/diagnose_ssm_output_kl_ste.py`; its result is
`from_scratch_130m/metrics/real_text_pilot/ssm_output_kl_ste_smoke4k.json`.
The STE is opt-in and non-cached; deployment still uses the production hard
mask. The fixed slot cap usually determines the cutoff when 10% of 3,836
eligible positions exceed `tau` but only 256 fit. Therefore a nonzero `tau`
gradient is not a required pass condition; inspect score and `b_proj` route
gradients, and freeze or calibrate `tau` consistently across arms.

#### Matched 4K output-KL pilot result

The proposed comparison was run on PyTorch MPS. All three learned arms started
from the same 39.04M dense checkpoint, used the same 50 FineWeb training
windows/order, 128 trailing output rows, dense-teacher output KL, AdamW
(`1e-5`, no weight decay), and 516-slot hard budget. Each arm made 50 updates
(one pass over those 50 windows). `b_proj` was trainable in every learned arm;
the linear arm also trained one `d_model → 1` scorer per layer. `tau` was held
at `-1e9` so the test used an exact top-k budget without a moving threshold.
This isolates the routing-score family while keeping SSM adaptation matched;
it does not test threshold learning.

| Arm | Initial held-out output KL | Final held-out output KL | Final held-out PPL | Final top-1 |
|---|---:|---:|---:|---:|
| Dense reference | 0.00000 | 0.00000 | 151.51 | 26.76% |
| SSM predictive-EMA innovation | 0.04449 | 0.04391 | 160.66 | 25.91% |
| Detached random-score route | 0.04327 | **0.04277** | **159.68** | 25.98% |
| Linear hidden-state route | 0.04831 | 0.04749 | 161.60 | 26.04% |
| Fixed 512-window + 4-meta reference | — | 0.03149 | 155.05 | 26.50% |

Held-out metrics cover 12 evenly spaced windows and 1,536 target tokens; they
are descriptive point estimates with no seed or window uncertainty interval.
The fixed-window/meta checkpoint was trained with a 512-token nursery and
evaluated with 508 so its active budget matched 516; treat it as a budget-matched
reference, not a fully matched training comparison. Dense PPL here is measured
on the same small sampled slice and should not be compared directly to the
full-validation PPL elsewhere in this report.

All arms lowered their sampled training KL over the pass, but that alone is not
convergence evidence. On these 12 windows, SSM routing finished behind the
random-score control by `0.00114` KL and about `0.98` PPL. This was only an initial screen, so
the comparison was repeated with three seeds and 32 held-out windows.

The saved results and adapters are in
`from_scratch_130m/metrics/real_text_pilot/output_kl_router_pilot_50step_rerun/summary.json`.
The pilot harness now checkpoints completed-arm metrics and skips gradient
retention on intentionally detached fixed-random scores.

#### Three-seed check on 32 held-out windows

The follow-up used seeds `42032`, `42033`, and `42034`, with the same dense
initialization, 50 training windows and one update per window in each seed. The
held-out set was the same 32 evenly spaced FineWeb windows for all seeds, with
128 trailing targets per window (4,096 targets per seed). Mean metrics across
seeds were:

| Arm/reference | Output KL (nats) | Sampled PPL | Top-1 |
|---|---:|---:|---:|
| Dense reference | 0.00000 | 110.57 | 29.10% |
| SSM predictive-EMA innovation | 0.04418 ± 0.00012 | 116.84 ± 0.04 | 28.62% |
| Detached random-score route, trainable `b_proj` | **0.04034 ± 0.00063** | **116.70 ± 0.25** | 28.52% |
| Linear hidden-state route | 0.04614 ± 0.00033 | 117.51 ± 0.39 | 28.54% |
| Fixed 512-window + 4-meta reference | 0.02668 | 110.95 | 29.05% |

The SSM-minus-random paired output-KL difference was `+0.003844` nats; it was
positive in all three seed means, and in `77.1%` of the seed/window pairs. A
hierarchical paired bootstrap over seeds and windows gave `[+0.001898,
+0.005870]` nats. This is evidence that, **for this one-pass training setup**,
the SSM route did not preserve the dense teacher outputs as well as a random
route while training the same `b_proj` parameters. The SSM route had lower mean
KL than the linear scorer by `0.001958` nats, but that result is marginal: the
bootstrap interval was `[-0.003819, -0.000023]`, and the SSM route was worse on
52.1% of individual seed/window pairs. Do not treat that comparison as a
reliable SSM win.

All three learned sparse arms had sampled PPL about `5.5–6.3%` above Dense;
the fixed-window/meta reference was close to Dense but has a nursery-size
training/evaluation mismatch. Thus the larger held-out set reinforces the
negative result against random routing while not showing that any learned
sparse arm matches dense quality. The conclusion is still bounded: these were
50 updates (one pass over 50 windows), only 3 seeds, and a 39M teacher with weak
retrieval ability. This tests next-token distribution preservation on FineWeb,
not MQAR or RULER retrieval. The bootstrap is descriptive with three seeds.

Per-seed summaries and per-window metrics are in
`from_scratch_130m/metrics/real_text_pilot/output_kl_router_multiseed_50step_seed42032/summary.json`,
`from_scratch_130m/metrics/real_text_pilot/output_kl_router_multiseed_50step_seed42033/summary.json`,
and
`from_scratch_130m/metrics/real_text_pilot/output_kl_router_multiseed_50step_seed42034/summary.json`.
The aggregation is in
`from_scratch_130m/metrics/real_text_pilot/output_kl_router_multiseed_50step_aggregate.json`
and can be regenerated with
`from_scratch_130m/aggregate_output_kl_router_runs.py`.

#### 500-step extension: completed

The planned longer comparison completed on Metal with the same three arms and
seeds `42032`, `42033`, and `42034`: 500 updates per arm, 10 passes over 50
4K windows, and the same 32-window held-out set. Mean final output KL was
`0.040691` for SSM innovation, `0.039239` for fixed random, and `0.043981` for
linear hidden. Thus SSM innovation beat the learned linear scorer on this
teacher-KL metric, but random remained best. SSM-minus-random was `+0.001452`
nats (95% exploratory hierarchical paired-bootstrap interval
`[-0.000738, +0.003421]`); SSM-minus-linear was `-0.003289` nats
(`[-0.005495, -0.000975]`). Both intervals are descriptive with only three
training seeds and one fixed validation set.

All three arms reduced their own initial held-out KL. SSM improved from
`0.044834` to `0.040691` on average, but label top-1 was essentially flat at
`28.47%` versus the dense teacher's `29.10%`. The SSM route received nonzero
router-score gradients in all eight layers, so this run does not point to a
disconnected STE path. It does not establish a retrieval gain: the loss was
FineWeb teacher-output KL and the 39M dense checkpoint is weak on RULER. Full
results, per-seed values, and limitations are in
`from_scratch_130m/metrics/real_text_pilot/qwen3_output_kl_ste_4k_adaptation50_segmented/REPORT.md`.

The next gate is a held-out long-context retrieval task on a StateRoute teacher
that first clears a retrieval floor, with SSM innovation, random, and
learned-hidden routing compared at the same cache budget. Do not use the
current teacher-KL result as evidence of RULER or general retrieval quality,
and do not scale the model before that gate.

The matched arms used were:

| Arm | Trainable routing/backbone parameters | Purpose |
|---|---|---|
| SSM innovation route | `b_proj` in every layer; hard-forward SSM route with STE | Test whether output loss can improve the SSM-derived route while allowing SSM adaptation |
| Detached random-score route | The same `b_proj` parameters; random scores are detached from the loss | Controls for output improvement from `b_proj` changing the SSM recurrence alone |
| Linear hidden-state route | The same `b_proj` parameters plus one `d_model → 1` scorer per layer; linear route with STE | Compares SSM-score routing with the stronger proxy-alignment baseline under matched `b_proj` trainability |

The pasted proposal froze `b_proj` in its linear-router arm while training it
in the SSM arm; that would confound scorer type with SSM adaptation. The run
reported here kept `b_proj` trainable across all three learned arms. The
random-score arm samples detached admission scores on training batches, so its
route-score gradients are correctly zero while `b_proj` still receives
recurrence/output gradients.

Sampling LM-head rows reduces logits storage, not the full differentiable
attention/backward graph. The measured 4K all-layer path fits on Metal but
peaked near 17 GiB of live allocation, so use batch size one initially and
monitor allocator retention while training. A last-layer-only shadow would
give only that layer's router a direct STE gradient and is a different staged
ablation. This 39M dense teacher is at the RULER retrieval floor; this gate
tests language-model preservation and routing-signal utility, not RULER.

### Gate 2: use a retrieval-capable teacher for a separate RULER test

The first 25 Qwen3 RULER prompts per task have been reused and are development
data. The 50-update output-KL/STE adaptation and 25-example/task RULER pilot
are complete: span 7 scored `36.04%`, span 0 scored `34.56%`, and the paired
span-7 advantage was `+1.48 pp` with 95% interval `[-1.65, +4.59] pp`. This is
not a demonstrated gain, and the scorer uses Qwen hidden states rather than
StateRoute's SSM `B_t` signal. Details and per-task scores are in
`from_scratch_130m/metrics/real_text_pilot/qwen3_output_kl_ste_4k_adaptation50_segmented/REPORT.md`.

The next Qwen cache-policy gate is a larger evaluation on prompts not used in
this development pilot (or a newly generated matched seed), comparing dense,
learned, random, local, and fixed-window/meta at the same budget. Report all 13
tasks, paired intervals, and occupancy. This can test whether output
distillation improves a frozen Transformer cache policy, but it cannot validate
the StateRoute SSM signal because Qwen3 has no `B_t` SSM branch.

The Qwen proxy's `35.16%` starting score came from attention-target Soft-KL
training. The 50-step output-KL adaptation reached `36.04%` for span 7 on the
same small pilot; the paired interval includes zero, so the increase is
inconclusive. If the goal is SSM-derived routing on a retrieval-capable model,
that requires either a capable trained StateRoute hybrid or an explicit SSM
router branch on the Qwen backbone, with a matched hidden-state scorer control.

### Gate 3: evaluate quality and system value

Use unseen prompts only after the dense teacher clears a retrieval floor. Report
all RULER task scores, paired confidence intervals, FineWeb PPL, and exact cache
occupancy. A proxy-KL reduction or attention-mass alignment is not a retrieval
pass. Then compare 4K, 8K, and 32K quality, prefill/decode latency, and
whole-process memory against fixed-window, attention-based eviction, and
query-aware retrieval baselines. The current 32K cache result supports bounded
KV payload; it does not support an end-to-end speedup claim.

## Is it worth continuing?

**Yes, for the gated experiment above; no, for an open-ended scale-up today.**
There is a real systems problem: long contexts consume substantial KV memory,
and the cache bound is implemented and measured. There is also a nontrivial
toy-scale result where a metadata-free learned Zone 3 route approaches dense
MQAR while beating local and random retention. Those results justify finding
out whether output-preservation training can close the gap on a capable real
language model.

The project has not yet shown a general language-quality or end-to-end speed
win, and much of its current novelty is narrower than “a new SSM.” KV retention
and retrieval-aware hybridization already have substantial prior work: H2O
uses accumulated attention importance; StreamingLLM preserves sink and recent
tokens; SnapKV selects prompt tokens based on head attention patterns; Quest
uses query-aware page selection; and ICML 2026's Retrieval-Aware Distillation
explicitly trains Transformer–SSM hybrids to preserve retrieval. The strongest
candidate contribution is therefore a **causal SSM-state-derived event score
used to allocate persistent attention memory at write time**, plus a correct
bounded streaming implementation—not KV compression in general.

Keep the project if it can demonstrate, on unseen long-context prompts, that
the SSM event score adds value beyond the same architecture with a generic
scorer and matches a practical fixed-window/eviction baseline at comparable
quality. If it cannot do that after the output-KL gate and one direct SSM-signal
ablation, stop scaling the current method or narrow the contribution to the
cache/systems result. That gives the project a concrete falsifiable outcome.

## External context

- Mamba-2's Structured State Space Duality frames the SSM/attention connection
  and reports a parallel algorithmic advantage; it is the relevant SSM
  baseline, not evidence for this router: [ICML 2024 paper](https://proceedings.mlr.press/v235/dao24a.html).
- Existing cache-selection approaches establish that the broad KV-cache
  compression problem is not novel by itself: [H2O](https://arxiv.org/abs/2306.14048),
  [StreamingLLM](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html),
  [SnapKV](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html),
  and [Quest](https://arxiv.org/abs/2406.10774).
- Retrieval preservation in Transformer–SSM hybrids is an active and directly
  related line: [Retrieval-Aware Distillation for Transformer-SSM Hybrids,
  ICML 2026](https://proceedings.mlr.press/v306/bick26a.html).
- A closely related KV-gating preprint, [The Gating Mechanism of KV Cache
  Eviction](https://arxiv.org/abs/2611.07605), reports Qwen3-0.6B RULER-8K
  ablations at 75% cache compression: reverse-KL scores 67.60 versus 66.84 for
  forward KL, and a 7.5M-parameter MLP scores 67.60 versus 53.53 for a 0.5M
  linear scorer. This motivates testing output distillation and scorer capacity,
  but is not a matched StateRoute comparison. Its gate is explicitly renormalized
  inside attention; the current Qwen STE's `weights * gate / sum(weights * gate)`
  is algebraically equivalent for positive gates, so rewriting it as an
  additive `log(gate)` bias is not by itself a needed fix.
- The official [NVIDIA RULER repository](https://github.com/NVIDIA/RULER)
  describes 13 tasks across four categories, so a single needle task is not an
  adequate final evaluation.
