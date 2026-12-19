# StateRoute: Evidence, Limits, and Research Decision

**Status:** Internal technical-report draft
**Evidence cutoff:** 2026-12-10
**Purpose:** Consolidate the current architecture, formal checks, benchmark results, systems measurements, and the next defensible research steps. This is an evidence audit, not a claim that the architecture has been validated for general long-context language modeling.

## Executive summary

StateRoute is a hybrid sequence model with a Mamba-2-style state-space branch and causal attention. Its research hypothesis is that an SSM-derived, causal write-time score can choose which old attention keys and values remain in a bounded cache. The main proposed score is based on a norm of the SSM's input-dependent `B_t` projection, normalized by a causal EMA. The cache divides history into fixed sink tokens, a rolling nursery, and a bounded Zone-3 set of admitted older tokens.

The project has established useful engineering and controlled-task results, but it has **not** established that this routing policy improves real language or general long-context retrieval:

- The abstract EMA/cache obligations currently encoded in the SMT files were checked with Z3: all eight queries in `ema_cache_invariants.smt2` and both successor-span queries returned `unsat`. These prove the stated algebraic and cache-count properties, not that all implementation paths refine the specification or that model predictions are accurate.
- A fresh unified workspace test run completed **383 passed, 10 skipped, 8 subtests passed** with MPS available; its exact source revision, skip breakdown, and a test-only correction are recorded in §2.2. The workspace was dirty, so these results must not be presented as a clean release-commit run.
- Stage 2B reported strong sparse MQAR scores, but its 128-token task places all 32 key/value tokens at positions 0–31 and its 49-slot budget can cover that prefix. Without a fixed-prefix baseline or variable-placement replication, it does not establish that content-based routing was necessary.
- At `L=512`, Plain RoPE cleared the predeclared variable-placement retrieval bar, while dense StateRoute with the SSM active stayed near 8-way chance. Adding parameter-free QK-RMSNorm improved StateRoute but still failed the bar. These runs had `k_max=0`; they do not evaluate Zone 3.
- The 39.04M from-scratch language model trained on 100M FineWeb-Edu tokens reached validation PPL 123.18, but scored 0% on every NIAH task in the full 4K NVIDIA RULER run. Sparse adaptation did not fix this weak dense retrieval baseline.
- A separate frozen Qwen3-1.7B pilot found that a learned hidden-state cache scorer beat random and local policies on a 25-example-per-task RULER slice, but remained far below dense. That scorer was not SSM-derived. It is a diagnostic pilot, not full-set RULER evidence.
- In a separate three-seed 500-update FineWeb output-KL pilot, the SSM route did not beat fixed-random selection on the primary held-out teacher-KL metric; it did beat the learned linear scorer. This is mixed proxy evidence, not a retrieval result.
- The bounded cache materially reduces the *KV payload* at long contexts, but current Python/MPS implementations are slower than the matched fixed-window arm in measured decode and prefill. Physical sparse prefill acceleration is not implemented.

**Decision:** Stop further L512 dense-MQAR stabilization after the completed one-fix QK-RMSNorm gate. Do not use that failed dense checkpoint to make a Zone-3 accuracy claim. The primary near-term output should be the systems and failure-analysis package; the central SSM-routing claim remains open and high-risk. Reopen routing experiments only after a dense teacher solves the exact placement task and a position-only policy is controlled.

## 1. Architecture and the claim being tested

### 1.1 Model path

The model combines a causal SSM branch and a causal attention branch, followed by a feed-forward sublayer. The SSM uses a chunked selective state-space recurrence. In the long-context PyTorch systems configuration, the attention cache is partitioned into:

1. **Sinks:** a small fixed set of early positions.
2. **Nursery:** a rolling window of the most recent tokens.
3. **Zone 3:** up to `k_max` older tokens admitted by a write-time score and evicted by score priority.

For a candidate SSM signal, the implementation derives a magnitude from the `B_t` projection (per-head state-vector norm, with a max over heads/groups in the relevant path), then scores its deviation from an EMA baseline. A hard threshold selects candidates; a top-k policy enforces the Zone-3 budget. Optional successor admission can retain a following token with a selected anchor, subject to an adjusted anchor budget.

The important operational distinction is **write-time admission**: the cache decision is made from information available when a token arrives, before a future query reveals which old token will matter. This differs from methods that rank cached tokens using a later query. It is also distinct from read-time dense attention, where all available history remains eligible.

### 1.2 Do not overstate the word “topological”

The live router is not persistent homology. Exact 0-D persistence and related prominence calculations are offline diagnostics; the operational score is a causal EMA-normalized SSM-derived magnitude with threshold/top-k admission. The defensible description is **SSM-derived causal event scoring for bounded write-time KV admission**. A claim that persistent homology is doing inference-time routing would be inaccurate.

There are multiple implementation paths, so “PyTorch uses post-update scoring” is too broad. The shared-library `stateroute.core.CausalEMANormalizerTorch` implements post-update scoring only. The standalone `from_scratch_130m` PyTorch normalizer and the MLX model both expose `predictive_router_scores` (default `false`), which scores against the pre-update EMA state when enabled. The real-text trainer, the Stage-2B learned MLX arm, and the L1024 Stage-4 `B_t` adaptations set it to `true` (the latter runs record it in their manifests). Use each run manifest/config to identify the actual mode. The L512 dense-retrieval runs used `k_max=0`, so the router score did not affect those accuracy outcomes. Cross-backend parity claims must identify both the implementation path and mode.

### 1.3 Current scientific question

The central question is not whether hybrid SSM-attention models can work in general. It is whether an SSM-derived event signal provides a useful, causal ordering of past tokens for a fixed KV budget, and whether that signal preserves retrieval better than matched alternatives such as local-window, fixed-prefix, random, or learned hidden-state scoring.

## 2. Formal and implementation verification

### 2.1 What Z3 proves

The current SMT files encode ten counterexample queries:

| Artifact | Encoded obligations | Z3 result |
|---|---|---|
| `formal/z3/ema_cache_invariants.smt2` | EMA residual identity; variance preservation; one-step state congruence; denominator positivity; posterior-score ceiling for positive beta; hard-route congruence; abstract disjoint-cache token bound; KV storage bound | 8 × `unsat` |
| `formal/z3/zone3_successor_span_invariants.smt2` | Span-1 anchor reservation stays within the slot budget; a graduated anchor's successor is not in the future | 2 × `unsat` |

I reran both files for this report. Z3's `unsat` result means no counterexample exists under the formulas and assumptions encoded in each query. For the EMA ceiling, the strict bound is conditional on `0 < beta < 1`; it is not a proof that the score will retain useful tokens or that a chosen threshold gives a desired density.

These are proofs of a scalar recurrence and an abstract cache-count model. They do **not** prove that every Python, PyTorch, or MLX execution path implements those formulas, nor that training converges, that the `B_t` signal is semantically useful, or that predictions are accurate. The connection to code relies on differential/oracle tests and finite regression tests.

### 2.2 Recorded code-level checks

The repository's verification notes record tests for:

- token-by-token versus chunked SSM recurrence, including carried state and partial final chunks;
- cache capacity, per-row masks, causality, dense-prefill versus streaming-cache key sets, and forward/decode parity;
- PyTorch/MLX parameter and output parity, finite gradients, and router-distillation behavior;
- the offline persistence implementation against a finite exhaustive/union-find oracle.

On 2026-12-10, I ran `.venv/bin/python -m pytest -q --junitxml=/tmp/stateroute_v1_unified_pytest_final.xml` from the StateRoute directory. The run completed in **71.97 s: 383 passed, 10 skipped, and 8 subtests passed** (401 JUnit cases). The 10 skips were two opt-in synthetic 64K/128K slow diagnostics and eight optional external-data/download tests (the same four test types occur in both the main and distilled forks). No Metal-gated test was skipped. MPS was available to the unsandboxed host process; the sandboxed process itself could not access the device.

The run was based on workspace `HEAD` **`7d422ddbccc271d79d79f2e92637d69cddff906c`**, with a dirty working tree, so it is a verification of that local workspace—not a clean release-commit verification. Its first pass found a test-file `NameError`: a finite-gradient assertion referenced `gradient_leaves` in the `dt`-capture test, where that variable was undefined. I moved that assertion into the preceding MLX parity test, which computes `gradient_leaves`, then reran the complete suite for the result above. The test now checks the finite gradients described by its test name.

I also reran both solver files with Z3 5.5.0: `z3 -smt2 formal/z3/ema_cache_invariants.smt2` returned **8 `unsat`** results and `z3 -smt2 formal/z3/zone3_successor_span_invariants.smt2` returned **2 `unsat`** results. These prove no counterexample exists under the encoded formulas and assumptions; they do not prove Python/MLX source refinement or predictive accuracy.

## 3. Empirical findings

### 3.0 Results at a glance

| Regime | Main result | Scope / caveat |
|---|---|---|
| `L=64`, staggered curriculum, 3 seeds | Plain RoPE `99.97%` accuracy / `99.89%` EM; dense StateRoute `98.67%` / `95.07%` | Dense attention (`k_max=0`); small synthetic task |
| `L=128`, Stage 2B, 49 max slots | Learned Soft-KL Zone 3 `99.39%` / `91.24%` EM | Fixed prefix positions `0–31`; max cache budget can hold all 32 task tokens; no fixed-prefix control |
| `L=512`, staggered variable placement | Plain RoPE `76.815%` / `12.22%` EM; StateRoute `12.524%` / `0%`; QK-RMSNorm StateRoute `18.225%` / `0%` | Dense controls (`k_max=0`); StateRoute misses preregistered gate |
| `L=1024`, fixed-layout Stage 4 | Learned `B_t` `87.229%` / `9.99%` EM; fixed-prefix `95.326%` / `48.65%`; answer-aware replacement `95.998%` / `54.56%` | Fixed-prefix shortcut; replacement is an oracle intervention |
| FineWeb-Edu, 100M tokens | Dense validation PPL `123.18`; full 4K RULER NIAH `0%` | Weak dense retrieval baseline; RULER cache comparison is at floor |
| Qwen3-1.7B, first 25 prompts/task | Dense `88.159%`; learned hidden-state route `35.164%`; Random `17.585%`; Local-512 `18.641%` | Not SSM-derived; pilot slice only, 25 examples/task |

### 3.1 Fixed-layout MQAR exposed a benchmark shortcut

On the fixed-layout `L=1024`, 16-pair generator, all key-value pairs occur in the early prefix. At a 128-slot budget, a zero-learning fixed-prefix-plus-local policy reached **95.33% accuracy / 48.65% exact match**, compared with **87.23% / 9.99%** for the learned `B_t` route in the reported Seed 42 run. An answer-aware replacement intervention reached **95.998% / 54.56%**, pointwise close to the aligned dense checkpoint (**96.043% / 54.81%**), but it both inserted missing values and displaced filler; it is not a pure test of either effect alone.

The L1024 Stage-4 audit makes the admission bottleneck more specific: 90.61% of target values were retained, 73.01% of dropped values had crossed the score threshold but lost top-32 anchor competition, and Zone 3 was 58.02% filler slots on average. Filler attribution found 97.97% of filler slots were direct filler anchors or their successors. A metadata-free linear hidden-state scorer trained with the same Soft-KL recipe reached **44.3556% accuracy / 0% exact match** versus `B_t` at **87.2294% / 9.99%**; paired sequence-bootstrap accuracy difference was `-42.8738 pp` (95% interval `[-43.1088, -42.6369]`). This is a one-seed result on the same fixed-layout task, not a general ranking of router families. The answer-aware replacement result shows that budget-preserving insertion of the missing values can recover most of the gap, but it does not show that a deployable policy can identify them.

In the same fixed-layout Seed 42 experiment, the 4K sparse student initialized from a dense checkpoint pretrained with `dt_cap=5` reached 87.229% accuracy; the uncapped-pretrained student, adapted with the same student cap and schedule, reached 65.463%. The paired difference was **+21.767 pp** for cap-5 pretraining (95% interval `[+21.531, +22.002]`). This is a single-seed pretraining-condition result on the fixed-layout task. The uncapped dense source was slightly stronger before sparse adaptation, so the result is consistent with a difference in sparse distillability, but it does not prove that `dt_cap=5` universally helps or that scan scale alone mediates the effect.

The result invalidates the fixed-layout score as evidence that content-based routing is necessary. It does not invalidate the engineering work: it shows why fixed-prefix baselines and placement controls are essential. The experiment is specific to that generator, layout, seed, and budget. The larger Stage-2B result below has a related layout caveat: its 16 key-value pairs occupy positions 0–31, while the learned policy has up to 49 active slots (one sink, a 16-token nursery, and 32 Zone-3 positions). That budget can, in principle, cover every task-bearing prefix position; no fixed-prefix control was reported for that experiment.

### 3.2 Dense curriculum succeeds at short length; the L512 result is a boundary

At `L=64`, four KV pairs and four queries, a four-stage positional curriculum raised Plain RoPE from randomized-from-scratch chance (about 25%) to nearly perfect performance on the tested prequery and staggered layouts across three seeds. The final staggered Plain RoPE mean was **99.97% accuracy / 99.89% exact match**. Matched dense StateRoute, with the SSM branch active and Zone 3 disabled, reached **98.67% / 95.07%**. It learned the task, but trailed Plain RoPE by about **1.30 percentage points in accuracy and 4.82 points in exact match**. This is a small synthetic task, not evidence of long-context generalization.

The randomized-from-scratch baseline was near four-way chance (three-seed mean 25.08%). A Seed 42 chance-checkpoint diagnostic found the same predicted value ID across all four queries in 68.71% of sequences. This supports an output-collapse description; it does not establish that one attention head or a last-seen-token heuristic caused the collapse. The staged curriculum then solved the task, showing that optimization/data ordering was a major factor at this short length.

The next gate used `L=512`, eight pairs and queries, a shared Plain RoPE initialization, the same fresh 10K holdout, and 16,000 uninterrupted MLX AdamW updates. Plain RoPE achieved **61,452/80,000 = 76.815%** candidate accuracy, **0.692463** candidate CE, and **12.22%** exact match. Dense StateRoute with the SSM active and `k_max=0` achieved **10,019/80,000 = 12.52375%**, **2.079784** CE (uniform 8-way CE is `ln(8)=2.079442`), and **0%** exact match. Thus the data and evaluation were learnable in the matched Plain RoPE control, but dense StateRoute failed in this configuration and seed.

A single parameter-free QK-RMSNorm intervention then reduced the extreme Layer-1 QK-logit scale seen in the diagnostic trace: QK-logit RMS went from about **391.30** to **1.657** (about **236×** lower); normalized attention entropy rose from **0.020** to **0.847**; paired-value attention mass rose from **0.00586** to **0.02058** (**3.51×** the unnormalized StateRoute value). Plain RoPE's paired-value mass on that same diagnostic was `0.5485`, **26.66×** the QK-RMSNorm value. The L512 StateRoute recipe used a `learned_sigmoid` attention gate, no post-scan RMSNorm, and active SSM; this is not an L512 experiment showing scale migration after post-scan normalization. On the canonical 80K-query holdout QK-RMSNorm scored **14,580/80,000 = 18.225%**, **1.961411** candidate CE (0.118031 nats below uniform `ln(8)`), and **0/10,000** exact sequences. Its same-holdout accuracy difference from Plain RoPE was `-58.590 pp` (QK-RMSNorm did not save per-sequence outcomes, so no paired interval is available for that comparison). The predeclared gate was 71.815% candidate accuracy and 5% exact match. It failed both, despite passing the trace's operational branch-scale checks: fixed-trace gated-attention RMS was `24.14` versus a `59.0` maximum, and SSM RMS / pre-SSM residual RMS was `0.6092 / 5.5706 = 0.1093` versus a `0.10` minimum. This is one seed and one recipe; it does not prove QK-RMSNorm or StateRoute can never work.

The result is informative because it falsifies the simple explanation “only raw QK scale caused the L512 failure.” It does not isolate the remaining cause to a specific module. Residual coupling, optimization trajectory, SSM-conditioned representations, and other architectural differences remain possible; the fixed-batch attention probes are diagnostic correlations, not causal proofs.

The fixed-batch trace also shows why this is a coupled-scale problem rather than a clean single-module diagnosis. Before QK-RMSNorm, Layer-1 raw/gated attention-output RMS was **1,380.6 / 1,323.9**. In the `g >= 0.5` feature subset, 2 of 128 channels carried 99.99994% of gated-branch squared energy; their raw-attention RMS was 10,591.02, matching the energy-aware lower bound of 10,591.01. This is a feature-wise statistic from one 16-sequence trace, not evidence that those two channels alone caused the holdout failure. After QK-RMSNorm, paired-value attention mass was still **26.66× below** Plain RoPE on the same probe.

### 3.3 Toy-scale sparse success is real but narrowly scoped

The project status report records a three-seed, 128-token Zoology-style MQAR result in which a trained Soft-KL Zone-3 route with 49 active slots reached **99.39% candidate accuracy / 91.24% exact match**, against dense **98.79% / 83.68%**, random **57.25% / 0%**, and local **7.73% / 0%**. A second reported evaluation seed was similar. This is meaningful evidence that the cache policy can preserve associative recall in that synthetic task after the particular training/distillation recipe. However, the generator uses the default fixed-prefix layout: all 32 task-bearing tokens lie at positions 0–31. Since the maximum cache budget is 49, it can hold that entire prefix alongside the sink and nursery; the reported result therefore does not establish that content-based routing is needed. A matched fixed-prefix policy and an equal-budget variable-placement rerun are required before interpreting this as evidence for a useful content router.

It does not establish performance at 512 or 4K context, natural-language quality, or a general SSM routing advantage. The later L512 curriculum is a different task regime and its dense StateRoute prerequisite failed. A sparse comparison must not be treated as unconfounded unless its dense teacher solves the exact placement distribution first.

### 3.4 Variable placement and the proposed signal

The variable-placement work corrected a major position shortcut, but a single generator is not distribution-free: the recorded 10K draw placed queries in `[512, 1023)` and ensured each referenced pair preceded its query. The L1024 StateRoute run stayed near 16-way chance; its Plain RoPE control was also initially tested under a different protocol. Later, a shorter `L=64` curriculum solved staggered placement, while the L512 dense StateRoute gate did not.

On real-text windows, a separate held-out routing diagnostic found that predictive EMA innovation from the SSM `B_t` magnitude carried signal about a **teacher-defined attention-importance proxy**: top-256 overlap was **20.73%** and proxy mass captured **53.73%**, versus 6.67% random expectations. A train-fitted linear hidden-state scorer did better (**39.25% overlap / 73.23% proxy mass**). These measurements used 32 held-out 4K windows; the small scorer controls were fit on 128 disjoint training windows in one pass and one seed. The target is attention-derived proxy mass, not causal evidence that retaining selected tokens improves predictions. The diagnostic supports “the SSM score is informative” but not “the SSM score is the best router.”

A separate three-seed 4K output-KL adaptation is mixed evidence. After 500 updates on 50 repeated training windows, mean held-out teacher-output KL was **0.04069** for SSM innovation, **0.03924** for fixed-random selection, and **0.04398** for a learned linear hidden-state score. Lower is better: SSM was worse than random by `+0.00145` nats (paired 95% interval `[-0.00074, +0.00342]`) and better than linear by `-0.00329` (`[-0.00550, -0.00098]`). The SSM arm had marginally lower label CE/PPL than random but slightly lower top-1, so the objectives do not rank the arms identically. The three seeds share the same 32 held-out windows and model checkpoint; this is exploratory proxy distillation, not independent-corpus replication or a retrieval result.

### 3.5 Real-text and RULER results are not a successful retrieval demonstration

The 39.04M GPT-2-tokenizer model trained from scratch for one pass over 100M FineWeb-Edu tokens reached **CE 4.8136 / PPL 123.18 / top-1 28.66%** on the fixed 1M-token validation set. The reported PPL uses the unrounded CE (`4.8136448`, whose exponential is `123.1798`); exponentiating the displayed rounded CE `4.8136` gives `123.17`. On the full 6,500-prompt NVIDIA RULER run, its dense score averaged **0.101%** across 13 tasks and **0%** on all NIAH tasks. This weak dense floor makes the matching sparse RULER comparison uninformative about the router. Zone-3 Soft-KL variants scored 0.181% macro on the saved runs and did not improve FineWeb PPL (129.08 and 128.84 versus dense 123.18).

A different experiment used a frozen Qwen3-1.7B teacher and a learned linear hidden-state route. On the first 25 prompts per task, dense scored **88.159%** all-task macro and learned Zone 3 **35.164%**; random scored **17.585%** and local-512 **18.641%**. Learned Zone 3 beat these two baselines on the pilot slice but remained far below dense and is not the SSM `B_t` router. A separate 50-step span-0/span-7 adaptation scored **34.56% / 36.04%** macro; the paired difference was `+1.48 pp` with 95% interval `[-1.65, +4.59]`, so it does not establish a benefit from successor-span admission. The separate 500-step FineWeb output-KL arm is also not RULER: its objective/limits are described in §3.4. These are 25-example-per-task diagnostics, not full-set RULER evaluations. Per-task scores vary substantially; the macro should not obscure that.

## 4. Systems results and limits

### 4.1 What works

- A static-slab bounded KV cache has been measured on Apple MPS/Metal at the 130M model shape. At 32K, active KV payload was **35.16 MiB** and the allocated slab **36.28 MiB**, compared with a dense-equivalent KV payload of about **2,304.35 MiB**: **65.54×** lower active payload and **63.52×** lower allocated cache payload. This is a KV-payload comparison, not a whole-process memory reduction.
- An earlier instrumented decode profile reduced per-token `.item()` calls from 48 to 0 and measured an uninstrumented decode change from **93.70 to 18.75 ms/token** (**5.00×**). This is a before/after systems optimization in that test configuration; the later repeated 32K comparison still found StateRoute slower than the matched fixed-window-plus-meta proxy.
- A repeated 4K EMA profile measured the associative prefix scan at **2.29 ms** versus **0.783 s** for the serial normalizer, **341.92×** faster. Because FP32 reassociation changes rounding, worst observed score-forward differences were around `2.9e-6` on CPU and `3.2e-6` on MPS; direct 4K gradient differences were below `1e-6`. This is close numerical parity, not strict `max_abs < 1e-6` forward identity.
- The 20-step sparse 4K throughput smoke ran at about **2,904 input tokens/s** and **1.381 s median step** versus the dense smoke's roughly **2,989 tokens/s / 1.344 s**. The smoke showed a falling training loss, but it had only 20 steps and no dense-teacher Soft-KL pass; it does not show convergence or retrieval quality.

### 4.2 What does not yet work as a speed claim

| Context | Arm | Prefill mean (s) | Decode pooled mean / trial-median (IQR), ms/token | Active / allocated content slab (MiB) |
|---:|---|---:|---:|---:|
| 4K | StateRoute | 3.895 | 18.029 / 17.735 (17.525–18.005) | 34.37 / 36.28 |
| 4K | 512-window + 4 meta | 3.507 | 10.019 / 9.933 (9.856–10.040) | 36.28 / 36.00 |
| 8K | StateRoute | 9.600 | 20.704 / 21.006 (19.725–21.180) | 34.90 / 36.28 |
| 8K | 512-window + 4 meta | 9.126 | 11.988 / 11.392 (11.354–11.555) | 36.28 / 36.00 |
| 32K | StateRoute, post-fast-path rerun | 75.670 | 18.407 / 17.630 (17.625–17.818) | 35.16 / 36.28 |
| 32K | 512-window + 4 meta, post-fast-path rerun | 56.730 | 10.139 / 10.032 (9.986–10.177) | 36.28 / 36.00 |

The 4K/8K decode statistics are from five independent trials in the repeated 4K/8K artifact. The refreshed 32K measurement used three prefill repeats plus five independent 32-token decode trials per arm; each decode trial rebuilt the same 32K prompt cache, then timed 32 tokens after four warmup tokens. Across the five trial means, StateRoute's decode median was **17.63 ms/token** (IQR **17.625–17.818**, range **17.43–21.54**); the fixed-window-plus-meta proxy was **10.03 ms/token** (IQR **9.986–10.177**, range **9.87–10.63**). The exact IQR widths are 0.193 and 0.191 ms, or about 1.10% and 1.90% of each arm's median. The median ratio is **1.76×**; pooled token-time means were 18.407 and 10.139 ms/token (**1.82×**). Prefill averaged **75.67 s** vs. **56.73 s** (**1.33×**). The proxy is a Hymba-inspired hybrid with four learned meta slots, not a full Hymba reproduction. StateRoute remains slower at both stages in this comparison.

In the older static benchmark, the displayed per-token medians were 18.250 ms and 10.290 ms from one 32-step continuation. The fresh figures are medians of five trial-level means, so the apparent median changes (about `-3.4%` and `-2.5%`) are descriptive across different aggregations. The old pooled means were 18.358/10.485 ms, versus 18.407/10.139 ms in the new run; this small sample does not isolate a decode-speed effect. The large prefill reduction (172.44/75.39 s to 75.67/56.73 s) coincides with changes to the stationarity path, including the multi-token associative scan; it cannot be attributed to the single-token fast path alone without a matched code-path ablation. The old one-continuation 32K latency is superseded by the repeated measurement. The additional 10K–14K break-even sweep used only one repeat and four decode steps; its near tie at 12K is not robust. These measurements are specific to the Apple M5 Max/MPS setup.

The memory columns are different accounting quantities. At 32K, the fixed-window proxy has **36.28 MiB active KV payload** but a **36.00 MiB content slab**, because its four meta-token K/V entries count as active payload but are excluded from the content-only slab field. StateRoute has **35.16 MiB active** and **36.28 MiB slab**. Do not read the 36.00 MiB slab as less total active KV than 36.28 MiB; the two columns intentionally include different allocations. The separate dense-equivalent record's **2,304.35 MiB** corresponds to **32,773 active tokens**: the 32,768-token prompt plus one decode warmup token and four measured decode tokens. It is not evidence of five meta or padding slots. The per-slot reconciliation is for the recorded 12-layer FP32 configuration; it should not be labeled FP32/FP16 interchangeably.

Prefill still constructs dense attention score/mask work and is quadratic in sequence length. Bounded cache storage and correct streaming decode are useful system properties; they do not imply faster end-to-end inference. Cache tensor gathers, sorting, and Python-level policy work remain possible optimization targets.

## 5. Novelty, value, and next steps

### 5.1 Novelty boundary

Hybrid SSM/attention and bounded-memory routing have substantial prior art. Mamba-2 develops structured state-space duality ([paper](https://arxiv.org/abs/2405.21060)); Zoology formalizes recall-oriented tasks including MQAR ([paper](https://arxiv.org/abs/2312.04927)); StreamingLLM uses sinks plus a rolling window ([paper](https://arxiv.org/abs/2309.17453)); and Hymba combines SSM/attention heads, meta tokens, and sliding-window attention ([paper](https://arxiv.org/abs/2411.13676)). Retrieval-Aware Distillation preserves retrieval-critical attention heads while distilling other computation into recurrent heads ([ICML 2026 paper](https://proceedings.mlr.press/v306/bick26a.html)).

Three especially close lines of work narrow the novelty claim. Hybrid Associative Memories (HAM) routes tokens that a recurrent model predicts poorly to an attention cache ([paper](https://arxiv.org/abs/2603.22325); [project description](https://www.zyphra.com/our-work/ham)). *A Hippocampus for Linear Attention: An Exact Memory for What the Recurrent State Forgets* (HOLA) adds a bounded exact KV cache to a delta-rule state and writes tokens using the magnitude of the recurrent update, `β ||e||` ([arXiv:2607.02303](https://arxiv.org/abs/2607.02303)). *DeltaS: Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video* uses normalized chunk-level state drift to select KV entries in a frozen hybrid video model ([arXiv:2609.27470](https://arxiv.org/abs/2609.27470)). These works overlap the broad idea of using recurrent-state surprise or change for write-time bounded memory. StateRoute's candidate distinction is narrower: a Mamba-2 `B_t` projection norm with causal EMA normalization and token-level admission, rather than HAM-style prediction error, HOLA's committed delta-rule update, or DeltaS's chunk-level state drift. This distinction has not yet been shown to improve a matched task or system metric.

Other adjacent cache methods include State Space Attention, which learns context-dependent retention over fixed-capacity memory ([paper](https://arxiv.org/abs/2611.33625)); Dynamic Memory Sparsification, which learns per-token eviction and delays deletion ([NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0d781fa5f639bf2caf728a68e9678362-Abstract-Conference.html)); and Universal Attention, which learns token decay/pruning in a self-pruning Transformer ([paper](https://arxiv.org/abs/2610.09051)). A sensor-domain pivot also has adjacent Mamba anomaly-detection systems, including MambaAD ([paper](https://www.sciencedirect.com/science/article/pii/S0925231225020570)) and SensitiveMamba ([paper record](https://scholarx.skku.edu/item/0c51dfe8-4e90-4851-9b6a-3c17ae1408ac)); using Mamba for sensor anomaly detection is not itself a novel claim. A defensible sensor contribution would need to test online bounded-memory event admission against prediction error, amplitude, learned scores, and fixed-rate policies on task-relevant real data.

Accordingly, novelty should not be claimed for “combining an SSM with attention,” “using a bounded KV cache,” or “distilling a hybrid.” Even “recurrent surprise drives causal cache admission” overlaps HAM and HOLA. The remaining candidate contribution is **the specific Mamba-2 `B_t`-norm/EMA signal and its measured behavior relative to true recurrent update magnitude, prediction error, and learned scoring under a matched cache budget**. The existing results do not yet establish that contribution: the L512 dense gate failed, the Stage-2B benchmark permits a prefix shortcut, and the real-text output-KL comparison did not beat random on its primary metric. A full literature review and a clean matched-budget task result are prerequisites for a positive architecture claim.

### 5.2 Is the project worth continuing?

Yes, if the success criterion is a research-engineering or diagnostic/systems contribution. The code, test infrastructure, formalized invariants, benchmark audit, cache implementation, and measured failure modes are valuable artifacts. A publishable architecture claim is substantially less certain: close prior work now includes recurrent prediction-error and recurrent-update-magnitude routing, and the current evidence has not shown that `B_t` beats these alternatives or matched fixed-position controls. The project is not presently supported as a general-purpose long-context LM or as a decode-speed winner. Continuing to tune the L512 dense hybrid without a new falsifiable hypothesis would have low expected value; the QK-RMSNorm one-fix gate has already failed.

An event-focused application such as streaming sensor or telemetry data is plausible because write-time admission may match a setting where event timing matters. It is only a research direction: none of the cited MQAR or text results establishes sensor-domain utility, and high marginal kurtosis alone does not demonstrate that detected events are task-relevant.

### 5.3 Recommended gates

**Primary deliverable now:** Freeze and package the systems/diagnostics result. Preserve the L512 QK-RMSNorm gate, code-path flags, run manifests, cache/profiling conditions, benchmark shortcut findings, and negative real-text/RULER results. This can stand on its evidence without claiming a router win.

**Deferred architecture track:** Do not spend more compute on L512 dense tuning or reuse the fixed-layout Stage-2B result as proof of content routing. Reopen only with a predeclared task where the dense teacher solves the exact placement distribution and the 49-slot prefix shortcut is controlled. Then compare local, fixed-prefix, random, `B_t` norm, HAM/HOLA-style prediction error or actual state-update magnitude, and a learned hidden-state scorer at equal budget. Report retained answer spans, accuracy/CE/exact match, paired sequence uncertainty, latency, and memory; add seeds only if the first controlled run clears its bar.

**Deferred domain tracks:** Do not treat the current weak 100M-token language model as a retrieval-capable baseline; do not treat the Qwen pilot as full RULER or as SSM-derived. A sensor study should start with real task-labeled streams and distinguish heavy-tailed noise, clustered shocks, and task-relevant events.

## Reproduction map

Primary local evidence and source code:

- [MQAR curriculum and L512/QK-RMSNorm results](../../from_scratch_130m/metrics/ZOOLOGY_MQAR_KV_POSITION_CURRICULUM_REPORT.md)
- [Formal and systems verification scope](../formal_verification.md)
- [Z3 obligations and runner instructions](../../formal/z3/README.md)
- [100M FineWeb and NVIDIA RULER results](../../from_scratch_130m/metrics/real_text_pilot/RESULTS_100M_AND_RULER.md)
- [Qwen3 516-slot RULER pilot](../../from_scratch_130m/metrics/real_text_pilot/qwen3_516slot_pilot25_comparison.md)
- [Project evidence ledger and routing-signal comparison](../../from_scratch_130m/metrics/real_text_pilot/PROJECT_STATUS_AND_VALUE_ASSESSMENT.md)
- [Repeated MPS 4K/8K benchmark](../../from_scratch_130m/metrics/systems_microbenchmark_mps_decode_repeat5_4k_8k_final.json)
- [MPS 32K cache systems benchmark](../../from_scratch_130m/metrics/systems_microbenchmark_mps_static.json)
- [Fresh 32K MPS repeats after the stationarity fast path](../../from_scratch_130m/metrics/systems_microbenchmark_mps_32k_post_fastpath_2026-12-10.json)
- [EMA scan profile and sparse training smoke](../../from_scratch_130m/metrics/real_text_pilot/ema_scan_mps/ema_scan_profile.json)
- [QK-RMSNorm L512 run summary](../../from_scratch_130m/metrics/zoology_mqar_l512_curriculum_toporoute_seed42_qk_rmsnorm_staggered8k_2026-12-10/summary.json)
- [QK-RMSNorm canonical holdout](../../from_scratch_130m/metrics/zoology_mqar_l512_curriculum_toporoute_seed42_qk_rmsnorm_staggered8k_2026-12-10/final_holdout_seed700142.json)
- [Stage-2B learned Zone-3 comparison and scope caveats](stage2b_metadata_free_router_progress.md)
- [L1024 Stage-4 retention, oracle, and positional-shortcut audit](../../from_scratch_130m/metrics/stage4_seed42_horizon4k_2026-12-08/FOLLOWUP_AUDIT.md)
- [L1024 cap-5 versus uncapped pretraining comparison](../../from_scratch_130m/metrics/stage4_seed42_uncappedpre_horizon4k_2026-12-08/PRETRAINING_COMPARISON.md)
- [L1024 learned linear hidden-state router comparison](../../from_scratch_130m/metrics/stage4_seed42_linear_hidden_softkl_4k_2026-12-09/LINEAR_ROUTER_COMPARISON.md)
- [Qwen3 RULER pilot and 500-step output-KL analysis](../../from_scratch_130m/metrics/real_text_pilot/qwen3_output_kl_ste_4k_adaptation50_segmented/REPORT.md)

## External references

- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927)
- [Transformers are SSMs: Structured State Space Duality / Mamba-2](https://arxiv.org/abs/2405.21060)
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- [Hymba: A Hybrid-head Architecture for Small Language Models](https://arxiv.org/abs/2411.13676)
- [Retrieval-Aware Distillation for Transformer-SSM Hybrids, ICML 2026](https://proceedings.mlr.press/v306/bick26a.html)
- [Hybrid Associative Memories (HAM)](https://arxiv.org/abs/2603.22325)
- [A Hippocampus for Linear Attention: An Exact Memory for What the Recurrent State Forgets (HOLA)](https://arxiv.org/abs/2607.02303)
- [DeltaS: Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video](https://arxiv.org/abs/2609.27470)
- [State Space Attention: Learning Context-Dependent Memory Retention](https://arxiv.org/abs/2611.33625)
- [Dynamic Memory Sparsification (DMS), NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0d781fa5f639bf2caf728a68e9678362-Abstract-Conference.html)
- [A Self-Pruning Transformer: Universal Attention](https://arxiv.org/abs/2610.09051)
- [MambaAD: Multivariate time series anomaly detection in IoT via multi-view Mamba](https://www.sciencedirect.com/science/article/pii/S0925231225020570)
- [SensitiveMamba: Selective State Space Modeling for Robust Time Series Anomaly Detection](https://scholarx.skku.edu/item/0c51dfe8-4e90-4851-9b6a-3c17ae1408ac)
- [NVIDIA RULER repository](https://github.com/NVIDIA/RULER)
