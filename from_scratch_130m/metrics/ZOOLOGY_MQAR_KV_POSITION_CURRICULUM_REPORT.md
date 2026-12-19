# Zoology MQAR KV-Position Curriculum Report

## Question

Does expanding the KV write-position support gradually let a small dense RoPE model learn the same associative-recall task that stalls when KV positions are randomized from the start?

This experiment uses the controlled **all-pairs-before-first-query** layout. It keeps the task mappings and late query positions matched across layouts and changes the KV write positions. It is an extension of Zoology MQAR, not an official Zoology placement mode.

## Audit of the supplied diagnostics

The supplied histograms reconcile exactly:

| Layout | Sequences with 0/1/2/3/4 correct queries | Correct queries | Accuracy | Exact match |
|---|---:|---:|---:|---:|
| Random KV before queries | 854 / 8,300 / 818 / 28 / 0 | 10,020 / 40,000 | 25.05% | 0.00% |
| Staggered variable | 960 / 7,527 / 1,440 / 71 / 2 | 10,628 / 40,000 | 26.57% | 0.02% |

With 6,871 single-candidate-output sequences removed from the randomized-prequery histogram, the remaining 3,129 sequences have 3,149 hits (`25.1598%`). For staggered placement, removing 5,582 such sequences leaves 4,418 sequences with 5,046 hits (`28.5536%`). The collapsed sequences account for 82.78% and 74.16% of all one-hit sequences, respectively.

These are output-prediction patterns, not proof of a one-slot attention failure. The last-visible-value argmax check does not support simple copying of the final KV value; it cannot rule out every form of recency influence. The `accuracy^4` exact-match figures are independence heuristics only.

The fixed-checkpoint transfer arithmetic also checks: shifted KV positions 8–15 versus randomized prequery gives `+3.69 pp` accuracy, `−0.60` candidate CE, and `+5.49 pp` exact match. Fixed-checkpoint transfer to randomized prequery beats the separately trained randomized model by `+31.8125 pp` accuracy and `+7.64 pp` exact match.

## Replication before the curriculum

All fixed-position models solve their trained layout, while randomized-prequery models trained from scratch remain at four-way chance on matched per-seed holdouts:

| Seed | Fixed-position accuracy / CE / EM | Randomized-prequery accuracy / CE / EM | Fixed-minus-random accuracy |
|---|---:|---:|---:|
| 42 | 99.935% / 0.001503 / 99.74% | 25.050% / 1.564320 / 0.00% | +74.885 pp |
| 43 | 99.428% / 0.020366 / 97.78% | 25.075% / 1.579746 / 0.01% | +74.353 pp |
| 44 | 99.953% / 0.001807 / 99.81% | 25.113% / 1.669061 / 0.00% | +74.840 pp |

The 10K holdouts are matched within each seed. Their paired sequence-bootstrap intervals exclude zero. These intervals describe holdout-sequence variation; they do not quantify variation across training seeds.

## Curriculum protocol

Each curriculum run used the same 2-layer Plain RoPE model, 918,144 parameters, `d_model=128`, four heads, sequence length 64, four KV pairs, four queries, vocab size 2,048, and an untied output head. Each run trained 8,000 fresh batches of 64 sequences, with one continuous MLX AdamW optimizer state.

| Setting | Value |
|---|---:|
| AdamW betas / epsilon | (0.9, 0.95) / 1e-8 |
| Peak LR / warmup / schedule | 0.002 / 300 steps / cosine over 8K steps |
| Weight decay / gradient clipping | 0 / global norm 1.0 |
| Optimizer resets | 0 |
| Stage 1 | steps 1–2,500: fixed KV positions 0–7 |
| Stage 2 | steps 2,501–5,000: randomized adjacent KV pairs within 0–15 |
| Stage 3 | steps 5,001–8,000: randomized adjacent KV pairs within 0–31 |

Seeds 42, 43, and 44 were evaluated on corresponding 10,000-sequence holdouts (40,000 queries each). For every holdout, mappings and late query positions matched exactly across fixed, bounded 0–15, bounded 0–31, and full-prequery layouts. The generator change also preserved the original full-prequery context positions on all 10,000 examples for the Seed 42 training seed and holdout.

The Seed 42 initialization hash matched its prior fixed-position run exactly. Attention-capture and ordinary forward logits matched bit-for-bit in the smoke check; causal future attention mass was zero. Each Metal run took about 172 seconds.

## Results by seed and stage

Each cell reports candidate accuracy / candidate CE / sequence exact match on the same 10K holdout.

| Seed | Step 2,500: fixed / 0–15 / 0–31 / full prequery | Step 5,000: fixed / 0–15 / 0–31 / full prequery | Step 8,000: fixed / 0–15 / 0–31 / full prequery |
|---|---|---|---|
| 42 | 98.440 / .07304 / 93.89; 79.928 / 2.20125 / 36.72; 63.123 / 3.44677 / 12.05; 58.883 / 3.70391 / 8.72 | 99.538 / .01683 / 98.20; 99.543 / .01650 / 98.20; 90.133 / 1.00958 / 64.58; 85.358 / 1.43816 / 52.16 | 99.955 / .00121 / 99.82; 99.953 / .00132 / 99.82; 99.945 / .00161 / 99.78; **96.243 / .35835 / 86.06** |
| 43 | 53.418 / 1.53316 / 3.71; 25.860 / 5.92467 / 0.01; 25.223 / 5.28121 / 0.00; 25.052 / 5.11641 / 0.00 | 99.348 / .02153 / 97.43; 99.340 / .02161 / 97.40; 70.923 / 2.37812 / 21.12; 65.080 / 2.68449 / 14.43 | 99.908 / .00201 / 99.63; 99.918 / .00183 / 99.68; 99.913 / .00195 / 99.66; **99.118 / .05850 / 96.55** |
| 44 | 91.597 / .45840 / 70.46; 43.020 / 5.55832 / 0.25; 32.420 / 5.20448 / 0.08; 31.277 / 5.07128 / 0.07 | 99.730 / .01046 / 98.94; 99.728 / .01031 / 98.91; 70.333 / 2.82287 / 19.90; 64.550 / 3.18060 / 13.98 | 99.970 / .00102 / 99.88; 99.973 / .00109 / 99.89; 99.948 / .00160 / 99.80; **99.935 / .00202 / 99.75** |

At step 8,000, the mean across the three seeds is:

| Evaluation layout | Mean candidate accuracy | Mean candidate CE | Mean exact match |
|---|---:|---:|---:|
| Fixed 0–7 | 99.944% | 0.00141 | 99.777% |
| Random 0–15 | 99.948% | 0.00141 | 99.797% |
| Random 0–31 | 99.935% | 0.00172 | 99.747% |
| Full prequery | **98.432%** | **0.13962** | **94.120%** |

The full-prequery result exceeds the separately trained randomized-prequery baseline by `+71.19`, `+74.04`, and `+74.82 pp` accuracy on Seeds 42, 43, and 44; corresponding exact-match gains are `+86.06`, `+96.54`, and `+99.75 pp`. Candidate CE falls by `1.206`, `1.521`, and `1.667` nats. Across the three seeds, the full-prequery curriculum improves every holdout from chance-level accuracy to at least 96.24%.

For full prequery minus fixed on the same sequence draw, the paired 95% accuracy intervals were Seed 42 `[-3.905, -3.520] pp`, Seed 43 `[-0.878, -0.700] pp`, and Seed 44 `[-0.0575, -0.0125] pp`. Exact-match deltas were `−13.76`, `−3.08`, and `−0.13 pp`. Those are within-seed paired holdout intervals, not across-seed uncertainty intervals.

## Attention probe

On Seed 42’s final checkpoint under full-prequery placement, mean attention to the paired key from each paired-value row in Layer 0 was `22.99%` (causal-uniform reference `8.97%`). Layer 1 placed `90.81%` mean attention mass on the paired value from the query row (uniform reference `2.16%`). The pattern is consistent with a lower-layer key-to-value-position copy followed by upper-layer query-to-value retrieval. These attention correlations do not prove that either edge causes the predictions.

## Interpretation and limits

The earlier randomized-from-scratch chance result was not a hard inability of this dense model to perform associative recall. A three-seed curriculum learns the fixed-position task, expands to randomized positions through 0–31, and reaches at least 96.24% accuracy on the full-prequery holdouts. This is strong evidence that training order and positional support caused most of the original failure on this particular task setup.

Two limits matter:

1. The curriculum trains **all KV pairs before the first query**. It does not establish success on the staggered layout where KV pairs become available before their respective queries, nor on official Zoology MQAR layouts.
2. This is a dense Plain RoPE control. It says nothing directly about StateRoute’s sparse cache, SSM-derived routing, or matched-budget accuracy.

The most informative next checks are a matched curriculum on the staggered variable-placement generator and a longer final expansion through the entire prefix before the first query. Keep Zone 3 and any router claims separate until dense performance on the intended placement distribution is established.

## Artifacts

- Curriculum implementation: [run_mqar_position_curriculum_mlx.py](../run_mqar_position_curriculum_mlx.py)
- Seed 42 run: [summary.json](zoology_mqar_kv_position_curriculum_plain_rope_seed42_2026-12-09/summary.json), [training.csv](zoology_mqar_kv_position_curriculum_plain_rope_seed42_2026-12-09/training.csv), [stage evaluations](zoology_mqar_kv_position_curriculum_plain_rope_seed42_2026-12-09/stage_evaluations.json)
- Seed 43 run: [summary.json](zoology_mqar_kv_position_curriculum_plain_rope_seed43_2026-12-09/summary.json)
- Seed 44 run: [summary.json](zoology_mqar_kv_position_curriculum_plain_rope_seed44_2026-12-09/summary.json)

## Update — four-stage staggered transfer and dense StateRoute control (2026-12-10)

The follow-up adds a 2,000-step staggered-placement stage after the original 8,000-step position curriculum. The three Plain RoPE runs used a single 10K cosine schedule and continuous AdamW state across all four stages (fixed positions 0–7, randomized prequery positions 0–15, randomized prequery positions 0–31, then staggered variable placement). This is a new 10K schedule, not a continuation of the earlier 8K checkpoints.

### Arithmetic audit of the supplied three-stage table

The displayed rounded values give means of `98.4333%` accuracy, `0.139633` CE, and `94.1200%` EM for full-prequery curriculum; `99.9367%` mean accuracy on positions 0–31; and `25.0800%` for the randomized-from-scratch baseline. Across the three seeds, population SDs are `1.5866 pp` (accuracy), `0.1564` (CE), and `5.8471 pp` (EM) for full prequery; `0.0189 pp` for positions 0–31; and `0.0245 pp` for the randomized baseline. The displayed per-seed curriculum gains are `+71.19`, `+74.04`, and `+74.83 pp`; the previously reported `+74.82 pp` for Seed 44 uses the unrounded values (`99.935% − 25.1125% = 74.8225 pp`). The reported attention ratios (`2.56×` and `42.04×`) also follow from the supplied means. The `accuracy^4` values are independence heuristics, not predictions of exact match.

One inference needs a qualifier: the full-prequery versus 0–31 aggregate accuracy gaps alone do not identify which positions caused each error. That needs accuracy conditioned on the target KV write position. The direct subgroup evidence reported below comes from the separate staggered-placement runs and should not be retroactively treated as a subgroup breakdown of the earlier three-stage full-prequery evaluation. Likewise, attention localization is consistent with an induction circuit but is not causal evidence by itself.

### Plain RoPE four-stage result

On the matched 10K staggered holdout for each seed, final results were:

| Seed | Candidate accuracy | Candidate CE | Sequence exact match | In-range value positions (0–31) | Out-of-range value positions (≥32) |
|---|---:|---:|---:|---:|---:|
| 42 | 99.9425% | 0.001701 | 99.77% | 99.9482% | 99.9274% |
| 43 | 99.9875% | 0.000342 | 99.95% | 99.9896% | 99.9819% |
| 44 | 99.9875% | 0.000585 | 99.95% | 99.9966% | 99.9636% |

The stage-8K staggered accuracies were 98.930%, 92.123%, and 99.503%; after the 2K staggered stage they were 99.943%, 99.988%, and 99.988%. This supports learning the tested staggered layout after curriculum training. It does not establish success on other MQAR generators or real language.

### Matched dense StateRoute control

Dense StateRoute used the same 10K, four-stage schedule, data and holdout seeds, batch size 64, and model dimensions (2 layers, `d_model=128`, 4 heads, `L=64`, 4 KV pairs, 4 queries, vocab 2,048). It copied each Plain RoPE run’s shared embedding/attention/norm/FFN initialization; all three SHA-256 comparisons match. The StateRoute-only SSM branch was active, but `k_max=0`, so causal attention remained dense and Zone 3 routing was disabled. Optimizer: MLX AdamW, betas `(0.9, 0.95)`, epsilon `1e-8`, peak LR `0.002`, 300-step warmup, 10K cosine decay, weight decay 0, global gradient clip 1, no optimizer resets. `dt_cap=5` was configured.

| Seed | Plain RoPE accuracy / CE / EM | Dense StateRoute accuracy / CE / EM | StateRoute − Plain accuracy / CE / EM |
|---|---:|---:|---:|
| 42 | 99.9425% / 0.001701 / 99.77% | 98.4950% / 0.041044 / 94.42% | −1.4475 pp / +0.039343 / −5.35 pp |
| 43 | 99.9875% / 0.000342 / 99.95% | 98.7975% / 0.034372 / 95.65% | −1.1900 pp / +0.034031 / −4.30 pp |
| 44 | 99.9875% / 0.000585 / 99.95% | 98.7175% / 0.039452 / 95.15% | −1.2700 pp / +0.038866 / −4.80 pp |
| Mean across these three seeds | 99.9725% / 0.000876 / 99.89% | 98.6700% / 0.038289 / 95.073% | −1.3025 pp / +0.037413 / −4.817 pp |

Dense StateRoute learned the staggered task on all three seeds rather than staying at chance. However, at the end of this run it remained below the matched Plain RoPE control by 1.1900–1.4475 accuracy points and 4.30–5.35 exact-match points. From the full-precision summaries, the mean accuracy gap is **−1.3025 pp** (the rounded display gives −1.3000 pp); the mean EM gap is **−4.8167 pp**. These are descriptive three-seed results; no across-seed confidence interval is implied. The precise Plain RoPE accuracy mean is `99.9725%` (population SD `0.0212 pp`), and StateRoute’s is `98.6700%` (population SD `0.1280 pp`). SDs calculated from the two-decimal values differ slightly (`0.0236` and `0.1268 pp`).

The SSM-to-attention output RMS ratios at the final staggered evaluation were:

| Seed | Layer 0 SSM / attention RMS | Layer 1 SSM / attention RMS | Layer 0/1 `dt` clip fraction |
|---|---:|---:|---:|
| 42 | 16.204 | 0.384 | 0 / 0 |
| 43 | 12.630 | 0.295 | 0 / 0 |
| 44 | 6.815 | 0.388 | 0 / 0 |

Thus the SSM branch was much larger than attention at Layer 0 and smaller at Layer 1. The configured `dt_cap=5` never clipped on the final eval samples (`dt` maxima were below 1.14), so these runs do not test the effect of active `dt` clipping. The branch ratios are measured associations; they do not isolate why StateRoute trails Plain RoPE.

### Layer-0 output-scale screen

The baseline driver had `ssm_scale_init=None`, so it did **not** create a trainable `ssm_scale` LayerScale parameter; it used fixed `ssm_output_scale=1.0`. The screen added a fixed, Layer-0-only `--layer0-ssm-output-scale 0.1`, leaving Layer 1 at `1.0`, keeping the learned attention gate and all other settings unchanged. This leaves the SSM path active and scales its task gradient by `0.1`.

| Seed | Scale 1.0 acc / CE / EM | Layer-0 scale 0.1 acc / CE / EM | Paired accuracy delta (95% sequence-bootstrap CI) | Paired EM delta (95% sequence-bootstrap CI) |
|---|---:|---:|---:|---:|
| 42 | 98.4950% / 0.041044 / 94.42% | 98.7625% / 0.037662 / 95.37% | +0.2675 pp `[+0.1000, +0.4350]` | +0.95 pp `[+0.34, +1.55]` |
| 43 | 98.7975% / 0.034372 / 95.65% | 98.5675% / 0.045406 / 94.65% | −0.2300 pp `[−0.4000, −0.0625]` | −1.00 pp `[−1.61, −0.41]` |
| 44 | 98.7175% / 0.039452 / 95.15% | 98.5575% / 0.046641 / 94.79% | −0.1600 pp `[−0.3300, +0.0075]` | −0.36 pp `[−0.97, +0.23]` |
| Mean across seeds (descriptive) | 98.6700% / 0.038289 / 95.073% | 98.6292% / 0.043236 / 94.937% | −0.0408 pp | −0.1367 pp |

The screen did not replicate: Seed 42 improved, Seed 43 worsened with paired intervals below zero, and Seed 44’s paired intervals include zero. The mean across these three training seeds slightly favors scale 1.0. The improvement on Seed 42 is a within-holdout effect, not evidence of a general scale benefit.

The numerator/denominator check also shows why `0.1` did not enforce a small effective branch. At final evaluation, Layer-0 SSM RMS / gated-attention RMS / ratio were `57.85 / 3.57 / 16.20` → `36.18 / 3.89 / 9.31` for Seed 42; `36.96 / 2.93 / 12.63` → `39.79 / 3.07 / 12.98` for Seed 43; and `21.23 / 3.11 / 6.82` → `68.08 / 4.40 / 15.46` for Seed 44. The attention gate means were around `0.28–0.30` in Layer 0. Although the output multiplier was 0.1, the **unscaled** SSM output RMS rose to `361.79`, `397.93`, and `680.84`; the Layer-0 pre-norm scan RMS rose to `79.82`, `89.89`, and `181.20`. This is consistent with the trained upstream branch compensating for a small fixed output multiplier. The multiplier therefore failed to keep the effective branch near the proposed 0.5–1.5× range.

The phrase “setting `ssm_scale=0` reduces StateRoute to Plain RoPE” is not correct for this implementation. Zeroing only the SSM output would leave StateRoute’s learned sigmoid attention gate in place (mean Layer-0 gate about 0.29 rather than Plain RoPE’s unit attention multiplier), so it would not be the same function; it would also remove task gradients to the upstream SSM path. An exact architecture comparison would need to control the gate as well. The active 0.1 screen avoided that confound, but its cross-seed result was null or negative.

### Updated decision and remaining work

The small-task dense learning gate is now complete: Plain RoPE solves staggered placement after the four-stage curriculum, and dense StateRoute learns it on all three seeds, though it has a consistent final gap from Plain RoPE. The active Layer-0 scale screen did not yield a cross-seed improvement, and a fixed 0.1 multiplier did not hold the effective SSM branch to a small ratio. Do not spend more time tuning this short task. Move to G3: first run an `L=512` throughput/data smoke, then a dense variable-placement curriculum with Plain RoPE and StateRoute controls, logging branch RMS and `dt`. Preserve sufficient cache headroom for the later sparse test (for example, 8 pairs with a 32+32 slot budget, or 16 pairs with a 32+64 budget); avoid the 16-pair 32+32 `span=1` configuration that has no headroom for filler admissions. Only after the dense `L=512` controls learn should G4 compare equal-budget Zone 3 policies.

These runs do **not** establish sparse StateRoute performance, SSM-derived routing quality, bounded-cache accuracy, long-context generalization, or real-text/RULER performance. Those remain separate experiments.

### Follow-up artifacts

- Four-stage Plain RoPE trainer: [run_mqar_position_curriculum_mlx.py](../run_mqar_position_curriculum_mlx.py)
- Dense StateRoute trainer: [run_mqar_stateroute_staggered_curriculum_mlx.py](../run_mqar_stateroute_staggered_curriculum_mlx.py)
- Seed 42 dense StateRoute run: [summary.json](zoology_mqar_staggered_toporoute_dense_curriculum_seed42_2026-12-10/summary.json)
- Seed 43 dense StateRoute run: [summary.json](zoology_mqar_staggered_toporoute_dense_curriculum_seed43_2026-12-10/summary.json)
- Seed 44 dense StateRoute run: [summary.json](zoology_mqar_staggered_toporoute_dense_curriculum_seed44_2026-12-10/summary.json)
- Four-stage Plain RoPE runs: [Seed 42](zoology_mqar_staggered_final_curriculum_plain_rope_seed42_2026-12-10/summary.json), [Seed 43](zoology_mqar_staggered_final_curriculum_plain_rope_seed43_2026-12-10/summary.json), [Seed 44](zoology_mqar_staggered_final_curriculum_plain_rope_seed44_2026-12-10/summary.json)
- Layer-0 scale screen trainer: [run_mqar_stateroute_staggered_curriculum_mlx.py](../run_mqar_stateroute_staggered_curriculum_mlx.py)
- Layer-0 scale screen summaries: [Seed 42](zoology_mqar_staggered_toporoute_dense_l0scale0p1_seed42_2026-12-10/summary.json), [Seed 43](zoology_mqar_staggered_toporoute_dense_l0scale0p1_seed43_2026-12-10/summary.json), [Seed 44](zoology_mqar_staggered_toporoute_dense_l0scale0p1_seed44_2026-12-10/summary.json)
- Paired bootstrap comparisons: [Seed 42](zoology_mqar_staggered_toporoute_l0scale0p1_paired_eval_seed42_2026-12-10/results.json), [Seed 43](zoology_mqar_staggered_toporoute_l0scale0p1_paired_eval_seed43_2026-12-10/results.json), [Seed 44](zoology_mqar_staggered_toporoute_l0scale0p1_paired_eval_seed44_2026-12-10/results.json)
- Paired checkpoint evaluator: [compare_stateroute_scale_checkpoints_mlx.py](../compare_stateroute_scale_checkpoints_mlx.py)

## Update — L512 dense retrieval gate (2026-12-10)

The L64 table above is an arithmetic and small-task result. The next L512 experiment tested whether the same curriculum transfers to a materially longer context. This is a dense-model gate: `k_max=0` in both runs, so it does not yet test Zone 3 or sparse routing.

### Matched 16K curriculum and fresh holdout

Both runs used seed 42, the same Zoology-style generator, the same stage schedule, 16,000 uninterrupted AdamW updates, and a fresh 10,000-sequence holdout generated from seed `700142` (80,000 query targets). The model had 2 layers, `d_model=128`, 4 heads, 8 KV pairs/queries, vocabulary 2,048, and context length 512. Batch size was 16; optimizer was MLX AdamW with betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay 0, global gradient clipping 1, LR `0.001`, 300-step warmup, cosine decay, and no optimizer resets. The four stages were fixed positions 0–15 for 2,500 steps, randomized 0–31 for 2,500, randomized 0–63 for 3,000, then staggered variable placement for 8,000.

| Model | Candidate accuracy (correct / 80K) | Candidate CE (8-way; chance `ln(8)=2.079442`) | Exact match (10K sequences) |
|---|---:|---:|---:|
| Plain RoPE | 76.815% (`61,452`) | 0.692463 | 12.22% (`1,222`) |
| Dense StateRoute, shared Plain RoPE initialization, SSM active | 12.52375% (`10,019`) | 2.079784 | 0% (`0`) |

The same held-out sequence draw was scored by both checkpoints. Sequence-level paired bootstrap (20,000 resamples, RNG seed `20261210`) gives StateRoute-minus-Plain differences of `−64.29125 pp` accuracy (95% interval `[−64.59750, −63.99125]`) and `−12.22 pp` exact match (95% interval `[−12.86, −11.58]`). StateRoute is effectively at the 12.5% candidate baseline; its CE is `0.000343` nats above uniform chance. Plain RoPE learned the task on this draw. Thus the L512 generator and evaluation are learnable under this schedule, while the matched dense StateRoute implementation did not learn retrieval. This establishes a dense-backbone/training failure for this configuration and seed, not an impossibility result for the architecture.

The preliminary 10K-step Plain run had only 2,000 staggered-placement steps and reached 16.70% on its final diagnostic; it is not the full-horizon result. A first StateRoute run was stopped at step 8,000, just as its staggered stage began, and is excluded. The comparison above uses only the completed 16K runs and their fresh matched holdout.

### Where the dense StateRoute run failed

Attention probability rows were finite and normalized to one on the diagnostic batch, which argues against a basic causal-mask sign or softmax-normalization bug. Yet the attention weights did not localize to the retrieval circuit: Layer 0 value-to-paired-key mass was `0.015328`, essentially its actual-position causal-uniform reference `0.015273`; Layer 1 query-to-paired-value mass was `1.17e-6`, below its `0.002666` causal-uniform reference. Mean target rank in Layer 1 was 35.5 among a mean prefix length of 388.6. These are probe-batch observations, not whole-holdout averages.

This L512 run did **not** enable post-scan RMSNorm (`post_scan_rmsnorm` defaults to false in this trainer). Therefore it cannot support the claim that “normalizing the SSM made instability migrate into attention”; that would require an otherwise matched L512 run with post-scan RMSNorm enabled. In the run actually measured, the final raw SSD scan RMS was moderate (Layer 0/1 `1.14 / 1.41`), pre-norm scan RMS `0.95 / 1.21`, and maximum `dt` `1.43 / 1.47`; `dt_cap=5` was effectively inactive at that endpoint. However, the saved stage evaluations reveal a transient Layer 1 scan/SSM increase, so the endpoint alone cannot rule out an earlier SSM contribution:

| Step | Candidate accuracy | Layer 1 SSM branch RMS | Layer 1 gated attention RMS | Layer 1 raw SSD scan RMS | Layer 1 gate mean |
|---:|---:|---:|---:|---:|---:|
| 2,500 | 11.99% | 1.15 | 236.66 | 0.29 | 0.03017 |
| 5,000 | 12.56% | 22.97 | 644.06 | 14.04 | 0.01750 |
| 8,000 | 12.45% | 3.61 | 1,114.64 | 1.85 | 0.01579 |
| 16,000 | 12.53% | 3.39 | 1,321.70 | 1.41 | 0.01586 |

The most persistent scale problem is Layer 1 attention. The run used the **`learned_sigmoid`** gate (`0 < g < 1`), not `identity_tanh` (`0 < g < 2`). Thus, pointwise `|g| ≤ 1` implies `RMS(y_attn) ≥ RMS(g * y_attn)`. A new fixed-batch trace measures raw/gated Layer 1 attention RMS `1,380.564 / 1,323.877`, directly confirming that bound. It also measures the gate/output joint distribution rather than inferring it from the gate mean: only `1.5625%` of feature entries have `g ≥ 0.5`, but those entries carry `99.99994%` of the gated-branch squared energy. Their raw-attention RMS is `10,591.02`; the energy-aware lower bound `1,323.877 × sqrt(0.99999936 / 0.015625) = 10,591.01` matches. This is **feature-wise**, not token-wise: every token has at least one feature with `g ≥ 0.5`. The shortcut `RMS_active = RMS_total / sqrt(f)` assumes all branch energy is in the selected subset; in general the factor is `sqrt(e/f)`, where `e` is the subset's share of branch energy. The earlier `661` lower bound applies to a different gate mode and is not relevant here.

In the separate 16-sequence activation trace, Layer 1 Q/K/V projection RMS was about `0.23 / 0.23 / 0.23` at initialization and `11.26 / 8.26 / 113.79` at the trained checkpoint; attended-value RMS was `125.77`. These are probe-batch measurements, not holdout-wide averages. Its gated attention/SSM branch ratio was about `390×`. The new fixed-batch trace gives a different same-batch ratio, `1,323.877 / 2.289 = 578×`; these ratios are batch-specific. Dividing attention branch RMS by raw SSD scan RMS is not a matched branch ratio because the latter is an internal pre-projection tensor.

The evidence now supports a much more specific diagnosis: Layer 1's Q/K scale grows until attention becomes extremely sharp, but it sharpens on the wrong positions; V and the projected attention output also grow enough to dominate the residual. On the fixed batch at step 16K, StateRoute's Layer 1 has Q/K/V activation RMS `11.27 / 8.27 / 113.87`, valid causal QK-logit RMS/max `391.30 / 824.80`, normalized attention entropy `0.020`, and paired query-to-value mass `0.00586` versus `0.00266` causal uniform. Plain RoPE on that same batch has Q/K/V RMS `4.33 / 4.21 / 3.42`, normalized entropy `0.130`, and paired mass `0.5485`. StateRoute's Layer 1 Q/K gradients are nonzero, but their L2 norms on this full-vocabulary query loss are only `2.79e-5 / 3.23e-5`, versus `2.00 / 2.62` for Plain RoPE. These co-occurring large logits, low entropy, wrong-position attention, and much smaller Q/K gradients are strong evidence consistent with a saturated attention path; a Q/K-normalization intervention is still needed to establish causality.

The residual measurements locate where the scale manifests, without proving its unique training-time cause. At step 2.5K, Layer 1 RMS rises from `4.06` before the SSM to `4.22` after it, then to `238.78` after attention; attention contribution RMS is `236.79` while SSM contribution RMS is `1.14`. At step 5K the SSM branch also spikes (`71.73` RMS), taking the residual from `7.42` to `71.92` before attention raises it to `650.14`; by 16K the SSM contribution is `2.29` while attention remains `1,323.88`. So the early and persistent runaway is the attention branch, with an additional temporary SSM excursion at 5K. This does not establish whether projection growth, SSM-conditioned inputs, residual coupling, optimizer trajectory, or another interaction starts it. RMSNorm is differentiable, but its input normalization does not bound the downstream projection or residual scale. The L64 Layer-0 scale ablation is not a causal test of this L512 Layer-1 behavior.

### Fixed-batch checkpoint trace (zero training)

The trace compared Plain RoPE and dense StateRoute on the same independently generated `16`-sequence, `L=512`, 8-pair variable-placement batch (`128` supervised queries; data seed `500042`, SHA-256 `58d02021…b1fb6f34`) at reconstructed step 0 and saved steps `2,500`, `5,000`, `8,000`, and `16,000`. Both common step-0 weight hashes match the saved run's `6dc5f95c…f1c555f`; the run summary did not save a StateRoute-only full initialization hash, so that part is reconstructed rather than provenance-verified. The instrumented Plain and StateRoute logits each matched their ordinary forward exactly (`max |Δlogit| = 0`) at all five checkpoints. This was a diagnostic forward/backward measurement only; no optimizer steps were run.

| Step | StateRoute L1 Q/K/V RMS | QK-logit RMS | Normalized entropy | Paired value mass / uniform | Raw / gated attention RMS | SSM branch RMS | Fixed-batch accuracy (Plain / StateRoute) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `0.229 / 0.229 / 0.228` | `0.052` | `1.000` | `0.00267 / 0.00266` | `0.009 / 0.002` | `0.022` | `14.06% / 11.72%` |
| 2,500 | `5.13 / 3.82 / 34.2` | `76.54` | `0.0936` | `0.000655 / 0.00266` | `253.81 / 236.79` | `1.14` | `14.06% / 11.72%` |
| 5,000 | `6.48 / 5.58 / 64.4` | `140.48` | `0.0491` | `0.00717 / 0.00266` | `683.93 / 645.61` | `71.73` | `14.06% / 11.72%` |
| 8,000 | `9.81 / 8.19 / 105.9` | `329.98` | `0.0255` | `0.00196 / 0.00266` | `1,163.74 / 1,112.66` | `11.39` | `19.53% / 13.28%` |
| 16,000 | `11.27 / 8.27 / 113.87` | `391.30` | `0.0200` | `0.00586 / 0.00266` | `1,380.56 / 1,323.88` | `2.29` | `77.34% / 11.72%` |

The fixed batch is small and its accuracy is not a replacement for the 10K-sequence holdout. It does show the onset: by step 2.5K, attention output is already hundreds of RMS units while the SSM contribution is about `1.14`; at 16K StateRoute's target attention mass is about `94×` lower than Plain RoPE's on this same batch despite StateRoute having lower normalized entropy. This is focused attention with poor target localization, not diffuse attention. The gate's high-energy concentration and the Q/K/V gradient norms are included in the machine-readable trace.

### Predeclared next experiment (completed below)

The zero-cost trace is complete. Do not turn on Zone 3 yet. It selects one stabilization test: add **parameter-free per-head RMS normalization to Q and K before their dot product**, keeping RoPE, the learned sigmoid gate, the active SSM, the optimizer, data order, and schedule unchanged. This directly targets the measured QK-logit growth and sharply declining attention entropy. It does not directly cap the V/output branch, so the same run must log both attention-branch RMS and SSM-branch RMS; failure of the predeclared branch-integrity criterion means stop rather than add a second fix. Run one matched `L=512`, 16K arm, save checkpoints every 2K, and evaluate the canonical seed `700142` 10K holdout. Replicate only if the first arm passes.

Keep the proposed retrieval bar: at least `71.815%` (`57,452/80,000`) candidate accuracy and `5%` (`500/10,000`) exact match versus Plain RoPE's `76.815%` / `12.22%`. Require Layer 1 target-value attention above the query-position causal-uniform reference as a diagnostic, but do not treat that condition as sufficient: this failed checkpoint is `2.20×` above uniform on the trace batch yet remains at chance accuracy. Before launch, make the branch criterion numerical. One interpretable proposal is Layer 1 gated-attention RMS no more than `10×` the matched Plain RoPE attention-output RMS (`59.0` on this trace batch), while the SSM contribution remains at least `0.1×` its pre-SSM residual RMS. Those cutoffs are an operating policy, not a theorem; record them before training to prevent post-hoc adjustment. If the single Q/K-normalization arm misses the retrieval or branch bar, stop L512 MQAR stabilization and report the dense failure as the boundary; only a pass unlocks the equal-budget sparse policy comparison.

### Artifacts

- Plain RoPE trainer: [run_mqar_position_curriculum_mlx.py](../run_mqar_position_curriculum_mlx.py)
- Dense StateRoute trainer and new branch activation telemetry: [run_mqar_stateroute_staggered_curriculum_mlx.py](../run_mqar_stateroute_staggered_curriculum_mlx.py), [mlx_model.py](../src/mlx_model.py)
- Plain RoPE run summary: [summary.json](zoology_mqar_l512_curriculum_plain_seed42_staggered8k_2026-12-10/summary.json)
- StateRoute run summary: [summary.json](zoology_mqar_l512_curriculum_toporoute_seed42_staggered8k_full_2026-12-10/summary.json)
- Zero-training fixed-batch checkpoint trace driver: [trace_l512_dense_branch_onset_mlx.py](../trace_l512_dense_branch_onset_mlx.py)
- Fixed-batch trace metrics and per-tensor gradient norms: [trace.json](zoology_mqar_l512_fixedbatch_onset_trace_seed42_2026-12-10/trace.json)
- Paired fresh holdout: [Plain metrics](zoology_mqar_l512_curriculum_plain_seed42_staggered8k_2026-12-10/final_holdout_seed700142.json), [StateRoute metrics](zoology_mqar_l512_curriculum_toporoute_seed42_staggered8k_full_2026-12-10/final_holdout_seed700142.json)
- Per-sequence paired outcomes: [Plain outcomes](zoology_mqar_l512_curriculum_plain_seed42_staggered8k_2026-12-10/final_holdout_seed700142_outcomes.json), [StateRoute outcomes](zoology_mqar_l512_curriculum_toporoute_seed42_staggered8k_full_2026-12-10/final_holdout_seed700142_outcomes.json)

## Update — QK-RMSNorm L512 gate (2026-12-10)

The one predeclared stabilization arm is complete. It added parameter-free per-head RMS normalization to Q and K immediately before the attention dot product, after RoPE. Zone 3 remained off (`k_max=0`); the learned sigmoid gate and active SSM remained enabled. No other stabilization change was stacked.

### Gate-bound arithmetic audit

For the fixed trace, let `f` be the fraction of feature entries in the `g >= 0.5` subset and `e` that subset's share of squared gated-attention energy. Since `0 <= g <= 1`,

`RMS(raw attention on subset) >= RMS(gated attention) * sqrt(e / f)`.

With `f=2/128=0.015625`, `e=0.99999936`, and gated-attention RMS `1323.8767`, the lower bound is `10591.01`, matching the measured subset raw RMS `10591.02`; the total raw-RMS upper bound is `11044.48`. The two channels account for `91.96%` of raw attention energy, and the other 126 channels have raw RMS `394.62`. The rounded-input effective gate ratio `1.000002` is physically impossible as an exact value; it is a rounding artifact and supports only the conclusion that those channels are nearly fully open.

Two other ratios from the trace should remain descriptive. `V` RMS `113.87` divided into raw attention-output RMS `1380.56` is `12.12x`, but this crosses the attention aggregation and output projection and is not a measured gain of one linear projection. The step-2500 RMS identity `sqrt(4.06^2 + 1.14^2) ~= 4.22` is consistent with near-orthogonal aggregate residual terms at the displayed precision; rounded RMS values do not prove exact orthogonality. The Q/K gradient ratios (`~71,400x` and `~81,250x` smaller than Plain RoPE) also remain fixed-batch, same-loss observations rather than causal attribution by themselves.

### Protocol and outcome

The run used the existing matched L512 curriculum: 2-layer, `d_model=128`, 4 heads, 8 pairs/queries, vocabulary 2048, batch 16, seed 42; 16,000 uninterrupted MLX AdamW updates (`beta=(0.9,0.95)`, epsilon `1e-8`, weight decay 0, global clip 1.0, peak LR `0.001`, 300-step warmup, cosine decay); `dt_cap=5`; stages at steps 2500/5000/8000/16000; 8,000 final staggered-variable steps. The canonical holdout is 10,000 sequences / 80,000 queries from seed `700142`.

Metal preflight showed per-head Q/K RMS `~1.0` and QK-logit RMS `~1.0` at initialization. The parameter-free flag added no tensors; the model remained at `1,152,410` parameters. Both the shared Transformer hash (`6dc5f95c…f1c555f`) and full StateRoute initialization hash (`b0d89ee2…c9af`) were unchanged by the flag; the trace later reproduced both hashes.

| Model / result | Candidate accuracy | Candidate CE (8-way chance `ln(8)=2.07944`) | Exact match |
|---|---:|---:|---:|
| Plain RoPE reference, same canonical holdout | `76.815%` (`61,452/80,000`) | `0.692463` | `12.22%` (`1,222/10,000`) |
| Dense StateRoute before QK-RMSNorm | `12.52375%` (`10,019/80,000`) | `2.079784` | `0%` |
| Dense StateRoute with QK-RMSNorm | `18.225%` (`14,580/80,000`) | `1.961411` | `0%` (`0/10,000`) |

QK-RMSNorm raised accuracy by `+5.70125 pp` (`+4,561` queries) over the prior StateRoute checkpoint on the same holdout, and reduced candidate CE by `0.11837` nats. This is a descriptive same-draw comparison; the QK-RMSNorm run did not save per-sequence outcomes, so no paired confidence interval is available. The result is above chance but remains far from Plain RoPE.

On the independent fixed 16-sequence trace batch, QK-RMSNorm reached `30/128` (`23.4375%`) versus Plain RoPE `99/128` (`77.34375%`). Layer 1 QK-logit RMS fell to `1.657` from the unnormalized StateRoute `391.30`; normalized attention entropy rose to `0.847` from `0.020`; paired-value attention mass rose to `0.02058` from `0.00586`, or `7.72x` the position-specific causal-uniform reference. Plain RoPE's paired-value mass on this probe was `0.5485`, `26.66x` the QK-RMSNorm value. The attention is less saturated and more target-localized than before, but that localization is not sufficient for retrieval.

The two branch-integrity checks passed on the fixed trace batch: Layer 1 gated-attention RMS was `24.14` (below the predeclared `59.0` limit), and SSM branch RMS divided by pre-SSM residual RMS was `0.6092 / 5.5706 = 0.1093` (just above the `0.1` minimum). The final holdout's Layer 1 gated-attention RMS was `24.42`. Thus the retrieval failure did not come with a violation of those operational branch checks, although Layer 1 SSM remains much smaller than its attention branch.

### Decision

The predeclared retrieval bar was `>=71.815%` (`57,452/80,000`) accuracy and `>=5%` (`500/10,000`) exact match. The run reached `18.225%` and `0%`, so it **fails the gate** despite passing both trace branch checks. Following the one-trace/one-fix cutoff, stop L512 MQAR stabilization here; do not add another dense fix or start Zone-3 comparisons from this checkpoint. This result is scoped to this seed, schedule, and task distribution; it does not establish that QK-RMSNorm or the architecture cannot work under other settings.

### Artifacts

- QK-RMSNorm implementation and trainer flag: [mlx_model.py](../src/mlx_model.py), [run_mqar_stateroute_staggered_curriculum_mlx.py](../run_mqar_stateroute_staggered_curriculum_mlx.py), [run_zoology_mqar_mlx.py](../run_zoology_mqar_mlx.py)
- QK-RMSNorm run summary and stage curve: [summary.json](zoology_mqar_l512_curriculum_toporoute_seed42_qk_rmsnorm_staggered8k_2026-12-10/summary.json), [training.csv](zoology_mqar_l512_curriculum_toporoute_seed42_qk_rmsnorm_staggered8k_2026-12-10/training.csv)
- Canonical 10K holdout: [final_holdout_seed700142.json](zoology_mqar_l512_curriculum_toporoute_seed42_qk_rmsnorm_staggered8k_2026-12-10/final_holdout_seed700142.json)
- Fixed-batch trace and branch/attention metrics: [trace.json](zoology_mqar_l512_curriculum_toporoute_seed42_qk_rmsnorm_staggered8k_2026-12-10/fixed_batch_trace/trace.json)
- Trace driver: [trace_l512_dense_branch_onset_mlx.py](../trace_l512_dense_branch_onset_mlx.py)
