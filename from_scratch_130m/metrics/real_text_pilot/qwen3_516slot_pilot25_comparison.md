# Qwen3 516-slot RULER pilot (25 examples/task)

Pinned RULER commit: `db43f92`; Qwen3-tokenized 4K data; first 25 validation examples per task. Same prompts and references across all arms; official scorer means reproduced from row-level scoring. Bootstrap: 20,000 task-stratified paired resamples, seed `20261127`; intervals quantify this pilot only.

| Arm | All-task macro (95% bootstrap CI) | NIAH 8-task macro (95% bootstrap CI) |
|---|---:|---:|
| Dense | 88.16% (85.63, 90.63) | 97.38% (95.25, 99.12) |
| Learned Zone 3 | 35.16% (31.63, 38.71) | 31.38% (27.12, 35.75) |
| Random Zone 3 | 17.59% (14.87, 20.45) | 7.12% (4.25, 10.50) |
| Local 512 | 18.64% (15.29, 22.21) | 16.12% (11.88, 20.75) |

## Per-task point scores

| Task | Dense | Learned Zone 3 | Random Zone 3 | Local 512 |
|---|---:|---:|---:|---:|
| niah_single_1 | 100.00% | 100.00% | 12.00% | 16.00% |
| niah_single_2 | 100.00% | 48.00% | 12.00% | 28.00% |
| niah_single_3 | 100.00% | 0.00% | 0.00% | 16.00% |
| niah_multikey_1 | 96.00% | 28.00% | 4.00% | 24.00% |
| niah_multikey_2 | 100.00% | 20.00% | 16.00% | 16.00% |
| niah_multikey_3 | 88.00% | 4.00% | 0.00% | 0.00% |
| niah_multivalue | 100.00% | 24.00% | 7.00% | 16.00% |
| niah_multiquery | 95.00% | 27.00% | 6.00% | 13.00% |
| vt | 96.00% | 71.20% | 1.60% | 2.40% |
| cwe | 88.40% | 37.60% | 38.00% | 1.60% |
| fwe | 66.67% | 41.33% | 84.00% | 57.33% |
| qa_1 | 76.00% | 28.00% | 24.00% | 32.00% |
| qa_2 | 40.00% | 28.00% | 24.00% | 20.00% |

## Paired bootstrap differences

| Difference | All-task macro (95% CI) | NIAH macro (95% CI) |
|---|---:|---:|
| Learned Zone 3 - Dense | -53.00 (-56.77, -49.18) pp | -66.00 (-70.50, -61.38) pp |
| Learned Zone 3 - Random Zone 3 | +17.58 (+14.44, +20.80) pp | +24.25 (+20.25, +28.38) pp |
| Learned Zone 3 - Local 512 | +16.52 (+12.55, +20.47) pp | +15.25 (+10.12, +20.12) pp |

## Interpretation

These pilot results compare policies at equal nominal cache capacity; they do not establish full-set RULER performance. Learned Zone 3 outperforming random/local is evidence that the scorer carries useful signal, while any substantial dense gap means it does not yet preserve enough retrieval capability. The frozen Qwen experiment trains a linear write-time scorer on FineWeb dense-attention importance; it is not an SSM or a test of an SSM B-signal router.

## Answer-span retention diagnostic

For the first 25 examples of each single-needle task, I matched the answer string back to the Qwen-tokenized prompt and checked every token against each layer's final cache. The UUID answer spans 26–35 tokens (median 31), so a one-token anchor did not describe the full retrieval target.

| Task | Exact accuracy | Answer span | Mean span-token coverage per layer | Span fully present in ≥1 layer | Fully present in every layer | Union of layers covers span |
|---|---:|---:|---:|---:|---:|---:|
| niah_single_1 | 100% | 7 tokens | 81.76% | 25/25 | 1/25 | 100.00% |
| niah_single_2 | 48% | 7 tokens | 37.39% | 20/25 | 3/25 | 100.00% |
| niah_single_3 | 0% | 26–35 tokens | 22.78% | 0/25 | 0/25 | 99.87% |

The hardest task's UUID tokens are nearly all present somewhere across the layer caches, but no single layer retains a complete UUID in any example. This is stronger evidence for span fragmentation than the anchor-only probe. It still does not prove that span admission alone fixes retrieval: in niah_single_2, a complete span exists in at least one layer for 20 examples but only 12 are answered correctly. Per-example active positions are in `qwen3_learned_answer_span_diag25`; the runner records them with `--routing-diagnostics`.

### Per-layer localization

Layer indices below are zero-based. On `niah_single_1`, layers 2, 3, 4, 6, 8, 9, 11, 13, 14, 16, 18, 19, 20, and 27 each retained all 7 answer tokens in all 25 examples. On `niah_single_2`, the strongest layer retained the complete 7-token answer in 15/25 examples (layer 11); layers 3 and 6 did so in 8/25 and 7/25. On the UUID task, no layer retained the complete answer in any of the 25 examples. The UUID's start token itself was retained in several layers, so the clearest failure is incomplete answer-span coverage, not that every candidate retrieval layer drops the answer anchor. This localizes a real admission problem while leaving a separate retrieval/readout problem unresolved.

## Causal score-dilation ablation

I added `--span-ahead N`, which propagates a token's raw score to up to `N` following positions before top-k selection, while retaining the same 516-token cap. It is a score-dilation ablation, not a guarantee that each selected event reserves an indivisible span.

| Forward dilation | niah_single_1 | niah_single_2 | niah_single_3 | 3-task macro | UUID answer fully present in ≥1 layer | Key and full answer in same layer |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (baseline) | 25/25 | 12/25 | 0/25 | 49.33% | 0/25 | 0/25 |
| 7 (8-token span) | 25/25 | 10/25 | 0/25 | 46.67% | 17/25 | 15/25 |
| 31 (32-token span) | 25/25 | 4/25 | 2/25 | 41.33% | 24/25 | 18/25 |

The 32-token setting fixes the measured UUID-span omission in the final cache but recovers only 2 answers, while hurting the seven-token task. Span retention is part of the failure; it is not sufficient. The next training experiment should optimize final-logit preservation and preserve the same span/no-span comparison as a separate factor. These three-task ablations are diagnostics, not full RULER results. Detailed row-level metrics are in `qwen3_span_dilation_75_example_ablation.json` and official per-task summaries are in the `qwen3_learned_span7_diag25` and `qwen3_learned_span31_diag25` directories.

Task-stratified paired bootstrap over the same 25 examples/task gives span 7 minus span 0 a macro change of -2.67 percentage points (95% CI [-9.33, +4.00]); span 31 minus span 0 is -8.00 points (95% CI [-16.00, 0.00]). These intervals are descriptive for this small three-task diagnostic. Full results are in `qwen3_span_dilation_75_example_bootstrap.json`.

## Recommended next gate: optimize output preservation

The next experiment should retain the frozen Qwen3 backbone and 516-slot hard forward route, but train the scorer against sampled final-layer output distributions rather than attention maps. For sampled post-nursery query rows `q`, compute detached dense teacher logits `z_T(q)` and routed student logits `z_S(q)`, then minimize `T² · KL(softmax(z_T/T) || softmax(z_S/T))`. Project only the sampled final hidden rows through the vocabulary head to avoid materializing `[B, L, vocab]` logits. Keep model weights frozen and train only router parameters.

Use a straight-through admission mask whose forward values are the deployed hard route and whose backward values come from a soft score gate. Apply that gate only to graduated Zone-3 candidates; sink and nursery behavior remains unchanged. The smoke must use the same chunking as the RULER runner and sample output rows that have actually seen an eviction. With the runner's 256-token prefill chunks, chunk two ends at position 511 with only 252 graduated candidates, fewer than `k_max=256`, so no Zone-3 candidate is evicted. Chunk three ends at position 767 with 508 candidates and prunes to 256, but its own queries still use the pre-pruned keys. Chunk four (positions 768–1023) is the first whose queries see that pruning. Therefore neither a 512-token nor a 768-token smoke can check output-KL routing gradients at the standard budget. Start with a 1,024-token FineWeb window and sample query rows from positions 768–1023.

The current cache selection uses `argsort`/`take` and stores only selected K/V rows, so its inference path has no gradient through the selection indices. Output-KL training needs a separate differentiable forward that preserves the hard selected set in the forward pass while retaining the candidate score/KV graph needed for a soft backward surrogate. The surrogate cutoff should be the detached per-layer, per-cache-update k-th candidate score when the candidate count exceeds `k_max`; when the set fits under budget, all candidates are retained and there is no selection boundary to train. Verify bit-identical hard masks and close routed outputs, plus finite nonzero scorer gradients, on chunk four before training. The current scorer makes one decision per token per layer and shares it across attention heads. WG-KV instead uses per-KV-head gates, so head-specific utility is a defensible later ablation; the present layer-level retention diagnostic does not establish it as this pilot's cause.

The 4K full vocabulary projection is 2,374 MiB (2.318 GiB) in FP32 or 1,187 MiB (1.159 GiB) in BF16 for one logits tensor. Projecting 128 rows is 74.2 MiB or 37.1 MiB respectively, a 32× reduction in LM-head logits storage and projection FLOPs versus 4,096 rows. This is only the logits component; it does not include model activations, teacher/student copies, softmax/log-probability intermediates, or the backward graph. Finally, `256 / 32 = 8` is only an idealized count of disjoint 32-token spans. The implemented dilation max-pools scores and then selects individual positions by top-k; it does not reserve indivisible spans, so the eight-anchor count is not an observed or enforced limit.

Then run matched `span_ahead=0` and `span_ahead=7` adaptations with the same seed and FineWeb-only data. Compare held-out FineWeb output KL and the same fixed RULER examples before scaling the evaluation set. This Track-2 experiment tests an output-preservation objective for a frozen Transformer router; it does not by itself validate an SSM `B_t` router.

### One-step Metal smoke

I added `diagnose_qwen3_output_kl_ste_mlx.py` and ran it on the M5 Metal device with one fixed FineWeb window, seed 42, the existing 1K-step linear scorer checkpoint, `w_sink=4`, `w_nursery=256`, `k_max=256`, `span_ahead=0`, and four 256-token chunks. The 128-row run sampled evenly spaced query positions from 768–1023, used logit temperature 1.0, and centered a sigmoid surrogate of width `0.5 ×` the per-update candidate-score standard deviation on the detached k-th score cutoff.

- Production and smoke active cache positions matched in all 28 layers; sampled logits had max absolute difference 0.0. This verifies the surrogate wrapper preserves the hard route because its forward is explicitly `soft + stop_gradient(hard − soft)` and it calls the production cache/SDPA for the hard branch.
- The output KL was 0.00677 for these 128 sampled rows. All 28 scorer layers had finite, nonzero gradients. Their L2 norms ranged from 0.00123 to 0.50482 (about 409×), so the path is connected but gradients are uneven by layer; this does not establish stable optimization.
- Temperature ratio sweeps on the same sample found lower max/min layer-gradient ratios as the surrogate was smoothed: 0.05→1,515×, 0.10→910×, 0.25→548× at 64 rows; at 128 rows, 0.25→596× and 0.50→409×. Use 128 rows and ratio 0.50 as the first short-training setting, then monitor per-layer norms. This is a provisional smoke choice from one window, not a tuned optimum.
- The one-tensor logits cost for 128 rows is 74.2 MiB FP32 or 37.1 MiB BF16. That excludes the model's activation/backward graph and the teacher, student, and KL intermediates. No optimizer step or training-convergence claim was made.

The per-run measurements are saved in `qwen3_output_kl_ste_smoke1024/`; the diagnostic source is `diagnose_qwen3_output_kl_ste_mlx.py`.
