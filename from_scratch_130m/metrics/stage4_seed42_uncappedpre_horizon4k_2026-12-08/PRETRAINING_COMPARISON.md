# Matched 4K Stage 4 adaptation: pretraining `dt_cap` comparison

## Result

Both Seed 42 students received the same 4,000-step sparse adaptation (student `dt_cap=5`, uncapped Soft-KL teacher, identical optimizer/schedule, data seed, and 700042 holdout). The dense checkpoint used for pretraining was the intended difference: `dt_cap=5` versus uncapped.

On the identical canonical 10,000-sequence holdout, cap-5 pretraining retained a large advantage after 4K adaptation:

- **Candidate accuracy:** 87.229% versus 65.463%, a paired gain of **21.767 pp** (sequence-bootstrap 95% CI **[21.531, 22.002] pp**).
- **Candidate CE:** 0.5037 versus 1.5564, a difference of **-1.0526 nats**.
- **Exact match:** 9.99% versus 0.02%, a paired gain of **9.97 pp** (95% CI **[9.38, 10.56] pp**).

This is a direct paired comparison of final adaptation checkpoints, not a comparison of separate dense baselines. Each arm uses the same 10K synthetic examples and each bootstrap resamples sequences.

| Adaptation step | Cap-5 pretrain accuracy / CE / EM | Uncapped pretrain accuracy / CE / EM | Accuracy difference |
|---:|---:|---:|---:|
| 1K | 83.537% / 0.6791 / 4.47% | 61.046% / 1.7563 / 0.01% | +22.491 pp |
| 2K | 85.901% / 0.5644 / 7.50% | 64.323% / 1.5962 / 0.00% | +21.578 pp |
| 3K | 86.714% / 0.5300 / 9.11% | 65.109% / 1.5678 / 0.02% | +21.604 pp |
| 4K | 87.229% / 0.5037 / 9.99% | 65.463% / 1.5564 / 0.02% | +21.767 pp |

The uncapped dense source itself was not a weak retrieval checkpoint: on this holdout it scored 96.389% accuracy and 57.26% exact match, compared with 96.048% and 54.73% for the cap-5 dense source. The large divergence appears during sparse adaptation, rather than in dense MQAR competence.

## What the run says about horizon and pretraining

The longer 4K cosine schedule does not erase the pretraining-cap effect. The cap-5-pretrained student reaches 87.23% accuracy / 9.99% EM; the uncapped-pretrained student reaches 65.46% / 0.02% EM. The 1K, 2K, 3K, and 4K results keep approximately the same 21–22 pp accuracy difference.

The schedule itself still helped both trajectories relative to their earlier 1K screens, but the lift was smaller for the uncapped-pretrained arm. The 4K schedule's 1K checkpoint gained 6.68 pp over the prior cap-5-pretrained 1K result, versus about 1.43 pp over the earlier uncapped-pretrained / cap-5-adaptation result. These single-seed deltas show that schedule and pretraining interact in this run; they are not multi-seed effect estimates.

The two adaptation manifests verify exact step-0 loading parity with their respective dense source (`max_abs_diff=0`). Applying cap 5 to the uncapped-pretrained source changed its step-0 logits by up to 1.8172, while cap-5 pretraining followed by the same cap-5 adaptation produced no such intervention difference. The uncapped arm continued to log Layer-0 raw scan RMS around 2,889–2,948 with roughly 18% of sampled `dt` values clipped; the cap-5-pretrained arm logged raw scan RMS around 52.9–58.1 with no clipping. This is consistent with persistent internal-scale / representation differences. It does **not** prove that scan RMS alone mediates the performance gap: only Seed 42 has this matched 4K comparison so far.

## Interpretation

The current evidence supports a specific result: **cap-5 dense pretraining produced a much more Zone-3-distillable Seed 42 checkpoint than uncapped dense pretraining, even though the uncapped dense model was slightly better on dense MQAR.** Merely clipping the uncapped checkpoint during adaptation did not reproduce the cap-5-pretrained behavior. The result does not establish that `dt_cap=5` universally improves models, nor that it is the only mechanism; multi-seed cap-5/uncapped pretraining is still needed.

The next efficient test is not another Seed 42 horizon extension. Repeat the matched 4K adaptation on uncapped Seeds 43 and 44 and, if resources permit, add cap-5 pretraining for those seeds. That separates whether the large cap effect is repeatable from a Seed 42-specific basin. In parallel, compare a retrieval-supervised linear hidden-state router against the native `B_t` score at identical slots; the separate dropped-value audit shows that many useful values clear the threshold but lose top-32 anchor competition, while filler positions occupy 58% of Zone 3.

## Artifacts

- [`stage4_horizon_10k_eval_seed700042.json`](stage4_horizon_10k_eval_seed700042.json): uncapped-pretraining checkpoint trajectory and dense-reference comparisons.
- [`cap5_vs_uncapped_pretraining_paired_seed700042.json`](cap5_vs_uncapped_pretraining_paired_seed700042.json): paired final-checkpoint results and bootstrap intervals.
- [`stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_horizon4k_uncappedpre_adaptcap5.csv`](stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_horizon4k_uncappedpre_adaptcap5.csv): adaptation curve.
- Four checkpoint snapshots (`*.step1000.safetensors` through `*.step4000.safetensors`) are preserved.
