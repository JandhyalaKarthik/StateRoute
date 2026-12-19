# Zoology MQAR: matched continuations and `w_sink=1`

## Protocol

All arms use the same three 8k-step Dense checkpoints (seeds 42–44), then receive a fresh 4,000-step continuation with batch size 64, peak learning rate `2e-4`, 200-step warmup, zero weight decay, gradient clipping at 1.0, and a 1,000-step mask ramp for sparse arms. Data batches are generated deterministically from `(seed, step)`. Evaluation uses the same 10,000-example holdout (seed 700042): 160,000 candidate targets overall and 149,393 graduated queries. The task has 16 key-value pairs and 16 queries at sequence length 128.

The optimizer state is reinitialized for each continuation because these checkpoints contain model weights, not Adam moments. This reset is matched across arms. Dense, Local, and Random were newly trained here; Learned Pairwise reuses the already completed matched 4k run. All four use the same Dense warm starts and no-BOS, `w_sink=0` task for this comparison.

## Matched 4k continuation results (`w_sink=0`)

Graduated candidate accuracy and sequence exact match are percentages. Candidate CE is in nats.

| Arm | Seed 42 accuracy / CE / EM | Seed 43 accuracy / CE / EM | Seed 44 accuracy / CE / EM | Mean accuracy / CE / EM |
|---|---:|---:|---:|---:|
| Dense | 97.93 / 0.0882 / 72.93 | 99.02 / 0.0417 / 86.35 | 99.29 / 0.0254 / 89.90 | 98.75 / 0.0518 / 83.06 |
| Local (`k_max=0`) | 7.70 / 3.1059 / 0.00 | 7.19 / 2.9506 / 0.00 | 7.27 / 3.1553 / 0.00 | 7.39 / 3.0706 / 0.00 |
| Random Zone 3 | 54.25 / 1.6086 / 0.00 | 55.71 / 1.5494 / 0.00 | 56.54 / 1.5123 / 0.00 | 55.50 / 1.5568 / 0.00 |
| Learned Pairwise Zone 3 | 99.57 / 0.0290 / 93.74 | 98.62 / 0.0747 / 81.07 | 99.33 / 0.0432 / 90.30 | 99.17 / 0.0490 / 88.37 |

Learned Pairwise exceeds Local and Random on all three seeds, with much higher exact match. Its comparison to equally trained Dense is mixed: graduated-accuracy deltas are `+1.64`, `−0.41`, and `+0.04` percentage points; exact-match deltas are `+20.81`, `−5.28`, and `+0.40` points. Both metrics favor Learned on two of three seeds. The one-sided exact sign test is `p=0.5` for two wins out of three, so this small study does not establish an accuracy advantage over Dense. The defensible result is that learned admission approaches Dense while strongly outperforming Local and Random on this task.

## Check of the attached arithmetic

The rounded table means and paired BCE-to-Pairwise means are correct: accuracy `93.34% → 99.17%` (`+5.83 pp`), sequence exact match `32.63% → 88.37%` (`+55.74 pp`), Layer-0 all-query pair retention `88.61% → 92.75%` (`+4.14 pp`), and candidate CE `0.241305 → 0.048973` (about `4.93×` lower). All three paired seeds improve for these metrics; the one-sided sign-test result is `p=0.125` (two-sided `p=0.25`), which is descriptive rather than conventionally significant.

Exact miss diagnostics refine several counts that were estimated from rounded percentages:

| Seed | BCE rank-eviction misses | Pairwise rank-eviction misses | Pairwise non-position-0 target-pair misses / 139,393 | Non-position-0 pair retention |
|---|---:|---:|---:|---:|
| 42 | 6,907 | 135 | 135 | 99.903% |
| 43 | 7,499 | 852 | 1,557 (705 threshold + 852 rank) | 98.883% |
| 44 | 6,627 | 490 | 788 (298 threshold + 490 rank) | 99.435% |

The per-seed rank-eviction reduction is `51.2×`, `8.8×`, and `13.5×` respectively. Thus the attached range should be stated as roughly `8.8×–51.2×`, not `8×–55×`. The rounded-retention arithmetic slightly misstates Pairwise misses for seeds 42–44 as 129, 1,563, and 786; the exact artifact counts are 135, 1,557, and 788.

The Pair-0 error lower-bound method is valid but loose. Using the exact graduated correct counts, seed 42 has 642 errors total and hence a Pair-0 accuracy lower bound of `93.58%`; seed 44 has 997 errors and a lower bound of `90.03%` (not `89.99%` from rounded accuracy). Direct evaluation below is much more informative.

## No-BOS `w_sink=1` check

`w_sink=1` automatically retains the key at position 0. It does not automatically retain the following value at position 1. The exact same 4k warm-started Pairwise setup was run for seeds 42–44, changing only `w_sink` from 0 to 1. Pair-0 is evaluated as the query referring to context positions `(0, 1)`.

| Seed | Pair-0 accuracy `w_sink=0 → 1` | Pair-0 CE `w_sink=0 → 1` | `w_sink=1` Pair-0 key retention (all layers) | Pair-0 value retention (all layers) | Pair-0 pair retention (all layers) | `w_sink=1` graduated accuracy / EM |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 99.36% → 99.60% | 0.04868 → 0.01743 | 100% | 0% | 0% | 99.65% / 94.94% |
| 43 | 98.17% → 99.86% | 0.12359 → 0.00838 | 100% | 0% | 0% | 99.82% / 97.30% |
| 44 | 99.81% → 99.92% | 0.02398 → 0.00307 | 100% | 0% across both layers | 0% across both layers | 99.87% / 98.13% |

Pair-0 accuracy improves on all three seeds (`+0.24`, `+1.69`, `+0.11 pp`; mean `+0.68 pp`) and Pair-0 CE decreases on all three. Mean Pair-0 CE drops from `0.06542` to `0.00963`. However, `w_sink=1` does **not** solve Pair-0 value admission: the key is pinned but its paired value is still absent from the all-layer cache in every seed. Seed 44 has value retention on one layer for only 5 of 10,000 examples, which still yields zero all-layer pair retention.

Layer-0 threshold misses are zero in all three sink-1 runs; rank-eviction misses are 110, 57, and 6. The measured mean positive-minus-maximum-negative score margin remains negative (`−0.0598`, `−0.0572`, `−0.0557`), so near-perfect retention does not mean the router scores globally separate every positive from every negative.

The high Pair-0 accuracy despite zero pair retention indicates the prediction can be made without Zone-3 attention retaining the full pair. The SSM/residual route is a plausible explanation, but this experiment alone does not identify which route carries that information; a targeted SSM/attention ablation would be needed to prove it.

Across the three seeds, `w_sink=1` mean graduated accuracy is `99.78%` and exact match `96.79%`, compared with `99.17%` and `88.37%` for the matched `w_sink=0` Pairwise runs. This is promising but still only three seeds; the exact one-sided sign-test value is `p=0.125`.

## Code and artifacts

- The Stage 2A runner now allows a Dense arm to be trained from a supplied Dense warm-start checkpoint. Previously the no-BOS Dense branch always reused that checkpoint without continuation, preventing a matched extra-training control. It also records that a Dense checkpoint was continued and includes a four-arm-completeness flag in the run summary.
- The MQAR metric code now reports Pair-0 candidate accuracy and CE directly, in addition to its retention diagnostics.
- The two edited Python modules passed `py_compile`; all reported metrics come from MLX/Metal training or full 10,000-example held-out evaluation.
- Matched controls, including per-step CSV metrics and `train.log`: `from_scratch_130m/metrics/zoology_mqar_no_bos_matched_4k_controls_seed42_44/`.
- Sink check, including per-step CSV metrics and `train.log`: `from_scratch_130m/metrics/zoology_mqar_no_bos_sink1_pairwise_seed42_44/`.
- Refreshed `w_sink=0` Pair-0 evaluation: `from_scratch_130m/metrics/zoology_mqar_no_bos_pairwise_w0_refresheval_seed42_44/`.
