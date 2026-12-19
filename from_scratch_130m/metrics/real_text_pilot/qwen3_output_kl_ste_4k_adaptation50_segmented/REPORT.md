# 4K output-KL router adaptation: span 0 vs. span 7

## Summary

The paired Metal run completed 50 updates for each span policy and evaluated both on the same 25 examples from each of the 13 pinned Qwen-tokenized NVIDIA RULER tasks. The result is mixed: `span_ahead=7` has a lower two-window held-out output KL than its starting point and a slightly higher RULER macro mean than `span_ahead=0`, but it does not consistently improve individual tasks or close the gap to dense Qwen.

This experiment uses frozen Qwen3-1.7B-Base as the language model and dense output teacher. The trainable router reads Qwen hidden states. **It does not use StateRoute's SSM `B_t` signal, so these results do not validate SSM-derived routing.** A separate, earlier three-seed experiment using the actual SSM innovation signal is summarized below.

## Arithmetic and chunk geometry audit

- Exact gradient ratio from the supplied diagnostic: `0.50482319 / 0.00123496994 = 408.7737x`. Using the rounded values gives `0.50482 / 0.00123 = 410.4228x`.
- A 4,096-token sequence with 256-token chunks has 16 chunks. With `w_sink=4`, `w_nursery=256`, and `k_max=256`, pruning first happens after chunk 3 (positions 512–767); chunk 4 (positions 768–1023) is the first query chunk to see the bounded cache.
- At the end of chunk 2, positions 4–255 give 252 graduated candidates, so no eviction is required. At the end of chunk 3, positions 4–511 give 508 candidates, which are reduced to 256. At the start of chunk 4, those 256 retained candidates plus the 256 newly graduated nursery tokens give a 512-candidate pool. The unpruned eligible history would have been 764 tokens (positions 4–767).
- There are 13 post-pruning chunks, covering positions 768–4095 (3,328 tokens). The 128 sampled positions are deterministic, evenly spaced across this span. Their chunk counts are 10 in 11 chunks and 9 in 2 chunks (128 total).

The cache logic in `qwen3_routing_mlx.py` matches this accounting: it computes graduated positions against the final absolute position, applies top-k after each chunk, and returns the full current chunk for its own causal queries before storing the bounded state for the next chunk.

## 4K dry-forward and gradient check

Both span settings ran on `Device(gpu, 0)`. The 128 sampled hidden rows span all 13 post-pruning chunks, and student and dense teacher use the same absolute positions.

| Span ahead | Initial sampled output KL | Hard-forward max logit difference vs. production chunked route | Cache-position masks match | Finite nonzero scorer gradients |
|---:|---:|---:|---:|---:|
| 0 | 0.0154118 | 0.0 | all layers | 28/28 layers |
| 7 | 0.0244156 | 0.0 | all layers | 28/28 layers |

The dense-teacher hidden rows and student rows were gathered from identical positions. The forward check establishes exact hard-mask/logit agreement for these tested windows; it does not establish that the router learns useful retention choices.

The original `span_ahead=7` diagnostic used a pairwise position matrix. Replacing it with the equivalent causal rolling maximum reduced dry-check time from 97.85 s to 53.87 s, with the same sampled positions, output KL, masks, and hard-forward logits. The rolling-max implementation is shared by the diagnostic and production cache.

## Adaptation protocol

- Model: frozen Qwen3-1.7B-Base MLX, 28 layers, Qwen model files converted locally.
- Router initialization: the same existing 1,000-step FineWeb router checkpoint for both arms.
- Data: 8 fixed 4K FineWeb training windows and 2 held-out windows, selected once and shared by the arms. RULER examples were excluded from router training.
- Objective: dense-teacher output KL with a hard sparse forward pass and soft straight-through backward surrogate; 128 logits rows sampled evenly over positions 768–4095.
- Optimizer: fresh AdamW per arm, learning rate `1e-5`, betas `(0.9, 0.95)`, weight decay `0`; 50 updates per arm. The MLX process restarted every two updates and reloaded saved model and optimizer state.
- Routing budget: `4` sink + `256` nursery + `256` Zone-3 slots = `516` maximum active tokens per layer.
- Span setting was the only planned arm difference (`0` vs `7`). Both runs recorded finite gradients in all 28 layers at all 50 updates.

## Held-out output KL

Mean output KL over two held-out windows:

| Span | Step 0 | Step 25 | Step 32 | Step 50 | Step 50 vs. step 0 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0143478 | 0.0137153 | — | 0.0148815 | +3.72% (worse) |
| 7 | 0.0141288 | 0.0135555 | 0.0135619 | 0.0133873 | −5.25% (better) |

Span 0 improved at step 25 and then regressed by step 50. Span 7's held-out mean improved modestly by step 25 and remained near that value through step 32, then reached its lowest measured value at step 50. With only two held-out windows, this is an early optimizer diagnostic, not evidence of convergence or broad generalization.

**Arithmetic correction to the pasted follow-up:** the span-0 calculation must use its own step-0 value (`0.0143478`), not span 7's (`0.0141288`). Span 0 therefore changed by `+0.0005337` (`+3.72%`) at step 50, not `+5.33%`. The span-7 result remains `−5.25%`.

## Official RULER pilot

Pinned scorer checkout: NVIDIA/RULER commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`. Inference ran with MLX on Metal, greedy cached decoding, the official base prompt/task generation limits, maximum 4,096 input-plus-generation tokens, and the same 25 validation examples per task for both arms. All 325 predictions per arm were scored; null count was zero for every task.

Scores below are official per-task scores. The final column is `span 7 - span 0` in percentage points. The reported macro means are an unweighted arithmetic mean across these 13 task scores, not an official aggregate metric.

| Task | Dense Qwen | Random Zone 3 | Local 512 | Existing 1K router | Adapted span 0 | Adapted span 7 | Δ span7−span0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| niah_single_1 | 100.00 | 12.00 | 16.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| niah_single_2 | 100.00 | 12.00 | 28.00 | 48.00 | 44.00 | 32.00 | −12.00 |
| niah_single_3 | 100.00 | 0.00 | 16.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_multikey_1 | 96.00 | 4.00 | 24.00 | 28.00 | 16.00 | 28.00 | +12.00 |
| niah_multikey_2 | 100.00 | 16.00 | 16.00 | 20.00 | 20.00 | 16.00 | −4.00 |
| niah_multikey_3 | 88.00 | 0.00 | 0.00 | 4.00 | 4.00 | 4.00 | 0.00 |
| niah_multivalue | 100.00 | 7.00 | 16.00 | 24.00 | 21.00 | 21.00 | 0.00 |
| niah_multiquery | 95.00 | 6.00 | 13.00 | 27.00 | 24.00 | 20.00 | −4.00 |
| vt | 96.00 | 1.60 | 2.40 | 71.20 | 77.60 | 66.40 | −11.20 |
| cwe | 88.40 | 38.00 | 1.60 | 37.60 | 48.00 | 50.40 | +2.40 |
| fwe | 66.67 | 84.00 | 57.33 | 41.33 | 38.67 | 74.67 | +36.00 |
| qa_1 | 76.00 | 24.00 | 32.00 | 28.00 | 28.00 | 28.00 | 0.00 |
| qa_2 | 40.00 | 24.00 | 20.00 | 28.00 | 28.00 | 28.00 | 0.00 |
| **Unweighted mean** | **88.16** | **17.58** | **18.64** | **35.16** | **34.56** | **36.04** | **+1.48** |

The span-7 gain is concentrated in FWE and CWE and is offset by lower NIAH task 2 and VT scores. Against the existing 1K router, span 0 is down 0.60 mean points and span 7 is up 0.87 points. These small, mixed changes across only 25 examples per task do not establish a RULER improvement.

As a paired uncertainty check, I recomputed the pinned task metrics per example, verified matching example IDs, and bootstrapped examples within each fixed task (50,000 replicates; seed 117). The macro-score deltas and percentile 95% intervals were:

| Paired comparison | Mean delta | 95% interval |
|---|---:|---:|
| span 7 − span 0 | +1.48 pp | [−1.65, +4.59] pp |
| span 0 − existing 1K router | −0.61 pp | [−2.53, +1.29] pp |
| span 7 − existing 1K router | +0.87 pp | [−2.52, +4.25] pp |

All intervals include zero. These intervals quantify prompt-sampling uncertainty for the fixed 13 tasks; they do not generalize to unseen RULER task families.

### Target-position cache diagnostics

For the eight tasks containing `token_position_answer`, span 0 retained that position in an average of 1,957/5,600 layer-example pairs (34.95%); span 7 retained it in 2,192/5,600 (39.14%). It survived in every layer for 18/200 examples with span 0 and 21/200 with span 7. This modest increase does not consistently track task accuracy, so successor-span retention alone is not sufficient evidence that the model can use the retained position.

## Separate experiment that does use the SSM-derived signal

The repository already contains a distinct three-seed, 4K output-KL pilot using the actual StateRoute SSM innovation route derived from `B_t`, alongside fixed-random and linear-hidden controls. It fine-tuned only `b_proj` in the SSM and random arms, for 50 updates per arm, against a dense FineWeb-trained StateRoute checkpoint; it was not RULER.

| Route arm | Mean held-out output KL (3 seeds) | SD across seeds |
|---|---:|---:|
| SSM innovation | 0.044184 | 0.000117 |
| Fixed random | 0.040340 | 0.000625 |
| Linear hidden | 0.046142 | 0.000326 |

Paired-window hierarchical bootstrap contrasts were `SSM − random = +0.003844` nats (95% interval `[+0.001898, +0.005870]`; positive means SSM was worse) and `SSM − linear-hidden = −0.001958` nats (95% interval `[−0.003819, −0.000023]`; SSM was slightly better). That is mixed evidence: the SSM innovation arm beat the learned hidden scorer narrowly, but lost to fixed random on this short adaptation. The checkpoint's dense reference was itself weak (`PPL 110.57`, top-1 `29.10%`), and the experiment did not measure retrieval accuracy or RULER.

### 500-step matched extension

To check whether the 50-step result was only an early optimizer transient, the same three arms were extended to 500 updates on Metal with seeds `42032`, `42033`, and `42034`. Each arm started from the same dense FineWeb StateRoute checkpoint within a seed. The SSM-innovation arm ranked tokens using the causal EMA-normalized innovation of the SSM `B_t` magnitude; the fixed-random arm used detached random ranking; and the linear-hidden arm learned a per-layer linear scorer. All arms trained the SSM `b_proj`; the linear arm also trained its scorer. The cache budget was 4 sink + 256 nursery + 256 Zone-3 slots, `span=0`, with the Zone-3 cutoff fixed to fill the 256-slot budget. Training used AdamW at `1e-5`, no weight decay, gradient clipping at 1.0, and dense-teacher output KL on the final 128 output rows of each 4K window.

Each seed cycled through 50 fixed 4K training windows for 500 updates (10 passes; 2,048,000 input-token exposures per arm, covering 204,800 unique token positions). Evaluation used the same 32 held-out windows and 4,096 next-token targets per seed. The three seeds changed training-window selection and control RNG, while sharing the same teacher, initial StateRoute checkpoint, and held-out windows; they are not three independent validation corpora.

| Router arm | Held-out KL, initial → final (mean across seeds) | Final KL (mean ± SD) | Final CE (mean ± SD) | Final PPL (mean ± SD) | Final top-1 (mean ± SD) |
|---|---:|---:|---:|---:|---:|
| SSM innovation | 0.044834 → 0.040691 (−9.24%) | 0.040691 ± 0.000788 | 4.75669 ± 0.00259 | 116.36 ± 0.30 | 28.47% ± 0.07 pp |
| Fixed random | 0.040894 → 0.039239 (−4.05%) | **0.039239 ± 0.000649** | 4.75906 ± 0.00186 | 116.64 ± 0.22 | 28.52% ± 0.14 pp |
| Linear hidden | 0.047270 → 0.043981 (−6.96%) | 0.043981 ± 0.000259 | 4.76400 ± 0.00410 | 117.22 ± 0.48 | 28.56% ± 0.12 pp |

Lower output KL is better. The random router had the lowest final output KL. The SSM router had slightly better ground-truth CE/PPL than random, but slightly lower top-1; these small differences show that teacher-distribution matching and label prediction are not interchangeable metrics. All three adapters reduced their own initial held-out KL, but that is evidence of adaptation on this setup, not proof of convergence.

| Seed | SSM innovation final KL | Fixed-random final KL | Linear-hidden final KL |
|---:|---:|---:|---:|
| 42032 | 0.041601 | 0.039760 | 0.043706 |
| 42033 | 0.040252 | 0.039446 | 0.044220 |
| 42034 | 0.040221 | 0.038512 | 0.044016 |

Paired held-out-window contrasts use `SSM − comparator`; positive means the SSM route had worse output KL. Against random, the mean was `+0.001452` nats, with seed deltas `[+0.001841, +0.000806, +0.001709]` and a descriptive hierarchical paired bootstrap 95% interval `[-0.000738, +0.003421]`. Against linear-hidden, the mean was `−0.003289` nats, with seed deltas `[-0.002105, -0.003968, -0.003795]` and interval `[-0.005495, -0.000975]`. The bootstrap resamples three training seeds and paired windows; the small seed count and single fixed validation set make these intervals exploratory, not a final significance claim.

The differentiable route path was active: at the final logged update, router-score gradients were nonzero in all 8 SSM layers in each seed (mean layer norm ranged from `0.000438` to `0.01675`). The fixed-random arm had zero router-score gradient by design, while its `b_proj` still trained. This rules out a completely disconnected STE path in this run; it does not show that the SSM signal is a useful retrieval ranking.

Dense-teacher validation was `PPL 110.57` and `29.10%` top-1. The separate fixed-window + meta-token reference scored `KL 0.02668`, `PPL 110.95`, and `29.05%` top-1 at the same nominal 516 active slots, but it used a separately CE-trained checkpoint and evaluated at nursery 508 after training at 512. These are reference points, not fully matched training controls.

**Conclusion from the extension:** the native SSM innovation route improves on the learned linear-hidden route in held-out teacher KL, but does not beat the random route on that primary metric. It did not produce a measurable retrieval result. This is evidence that the SSM-derived score can participate in a differentiable write-time router, but not that it is a better cache policy or a better long-context retrieval architecture.

## What this establishes and the next gate

Established:

1. Multi-chunk sampled-row collection is aligned between teacher and student, including chunks after the first Zone-3 eviction.
2. The hard-forward path is identical to the production chunked route on the dry-check windows, with gradients reaching all 28 Qwen router layers.
3. Short output-KL adaptation can make finite updates; span 7 gave a modest two-window KL decrease, while span 0 regressed by step 50.
4. The matched 25-example RULER pilot completed on Metal and shows mixed task-level results, with no meaningful aggregate gain demonstrated.
5. Extending native SSM-derived routing to 500 updates reduced held-out output KL, beat the linear-hidden control, and remained behind fixed random on mean KL; the comparison still has only three seeds and one fixed validation set.

Not established:

1. Convergence or robust generalization. The Qwen router arms had 50 updates over eight training windows and two held-out windows; the native SSM extension had 500 updates over 50 training windows but still uses one fixed held-out set and only three seeds.
2. A significant RULER gain; the per-task pilot has only 25 examples and the span-7 deltas vary in sign.
3. That the Qwen hidden-state scorer is equivalent to or better than an SSM-derived router.
4. That the SSM `B_t` innovation route improves retrieval. Its current three-seed output-KL result is mixed and has not been evaluated on RULER.

Next, keep the checkpoints fixed and expand the paired RULER comparison (at least 100 examples per task, then the official 500 where runtime allows), adding dense, random Zone-3, and fixed-window/meta controls under the same 516-slot budget. In parallel, test the actual `B_t` innovation policy against fixed-random and learned-hidden policies on held-out long-context retrieval with the same trained StateRoute checkpoint and a retrieval metric. Do not describe the current Qwen span experiment as an SSM-signal validation.

## Artifacts

- `span_ahead_0/metrics.jsonl`, `span_ahead_0/heldout.jsonl`, and `span_ahead_0/router.safetensors`
- `span_ahead_7/metrics.jsonl`, `span_ahead_7/heldout.jsonl`, and `span_ahead_7/router.safetensors`
- `../output_kl_router_multiseed_50step_aggregate.json` contains the earlier three-seed native SSM pilot.
- `../output_kl_router_multiseed_500step_aggregate.json` contains the paired 500-step aggregate and bootstrap contrasts; `../output_kl_router_multiseed_500step_seed42032/`, `seed42033/`, and `seed42034/` contain per-seed summaries, resumable states, adapters, and logs.
- `ruler_span_ahead_0/` and `ruler_span_ahead_7/` contain predictions, route diagnostics, official summaries, and submissions.
- `paired_ruler_bootstrap.json` contains the paired prompt bootstrap output; `from_scratch_130m/analyze_qwen3_ruler_paired.py` reproduces it.
- `../qwen3_output_kl_ste_4k/` contains the dry-check records.
- `../output_kl_router_multiseed_50step_aggregate.json` contains the earlier three-seed SSM-innovation pilot aggregation.
