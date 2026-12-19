# Follow-up audit: 4K Seed 42 horizon

This audit checks the pasted arithmetic against `stage4_horizon_10k_eval_seed700042.json`, the training CSV and manifest, and an inference-only pass over the same 10K holdout.

## Arithmetic and schedule comparison

The headline arithmetic is correct. At 4K, candidate accuracy is 87.229375% versus dense 96.048125%, a -8.81875 pp difference; the paired bootstrap interval is [-9.001875, -8.634375] pp. Exact match is 9.99% versus 54.73%, or -44.74 pp. The CI midpoint is -8.815 pp, which rounds to -8.82 pp.

| Interval | Accuracy change | Candidate CE change | Exact-match change |
|---|---:|---:|---:|
| Standalone 1K → 1K checkpoint in 4K schedule | +6.6794 pp | -0.30774 | +3.73 pp |
| 1K → 2K in 4K schedule | +2.3638 pp | -0.11467 | +3.03 pp |
| 2K → 3K | +0.8131 pp | -0.03440 | +1.61 pp |
| 3K → 4K | +0.5156 pp | -0.02628 | +0.88 pp |
| 1K → 4K | +3.6925 pp | -0.17536 | +5.52 pp |

The standalone 1K and 4K-schedule runs use the same Seed 42 dense teacher/checkpoint, holdout seed 700042, batch size, peak learning rate, warmup, mask ramp, teacher temperature, loss weight, and student cap. Their intended change is the cosine horizon (1K versus 4K); both record exact step-0 parity. Thus the +6.68 pp result is strong evidence that the longer LR schedule helped this Seed 42 run. It is not yet a multi-seed estimate of the schedule effect. The 4K curve has diminishing gains, but one 4K run does not establish that 8K/16K cannot help.

The `acc^16` values are a useful independence reference, not a prediction or a test that query errors are independent. On the 4K sparse model actual EM is about 0.89× that reference; dense is about 1.04×. These ratios describe this holdout and should not be used to infer an error-correlation mechanism on their own.

## Exact Layer-1 target-value diagnostic

The holdout has 160,000 queries. The local nursery covers 7,939 target values (4.961875%); the other 152,061 (95.038125%) are outside it. Layer 1 retains 144,970 target values overall (90.60625%), including all nursery targets, and retains 137,031 of 152,061 outside-nursery targets (90.11581%). This replaces the pasted estimate of 94.30% outside-nursery queries, which was inferred by halving the 128-token local-window percentage. The actual query positions are not uniformly distributed across those two nested windows, so that interpolation is not exact.

The saved query-conditioned results partition exactly by Layer-1 value retention:

| Layer-1 target value | Queries | Candidate accuracy | Candidate CE |
|---|---:|---:|---:|
| Retained | 144,970 | 95.7081% | 0.1031 |
| Dropped | 15,030 | 5.4491% | 4.3684 |

Weighting these groups by their query counts reconstructs the overall 87.2294% accuracy. The retained group is close to dense's 96.0481%; the dropped group is near the 6.25% 16-candidate chance rate. This makes value visibility the dominant measured bottleneck on this holdout, although the conditional split is observational rather than a randomized mask intervention.

Using the dense score as a reference, the group decomposition allocates 8.51 pp of the 8.82 pp accuracy gap to dropped-value queries and 0.31 pp to the lower accuracy within the retained-value group. This is a descriptive partition, not an intervention estimate. The pasted availability ceiling calculation is directionally close, but its `94.30%` outside-nursery estimate is not the observed mask rate; the exact rate and conditional group accuracies above are preferable. Its claim that 98.8–99.9% retention alone guarantees dense-like accuracy is also too strong: under a fixed-mixture extrapolation using this run's observed conditional accuracies, 95% aggregate accuracy needs about 99.2% availability, while 96% is above the retained-group accuracy and would also require improving the reader. Neither extrapolation predicts exact match without sequence-level counterfactual outcomes.

The inference-only routing diagnostic matches the 15,030 dropped-value count and further resolves their admission path:

- For 26.99% of dropped values, neither the value token nor its preceding key crossed the router threshold.
- For 73.01%, at least one crossed the threshold but did not win the top-32 anchor selection used by `k_max=64, span=1`.
- The Layer-1 Zone-3 cache was nearly full for these cases: 63.52 of 64 slots on average. Its contents were 58.02% filler positions, 20.14% context keys, 21.35% context values, and 0.48% query-key positions.
- In 85.39% of dropped-value cases, the corresponding context key was still in Layer 1, but accuracy remained 5.45%. Retaining that key alone was not enough for this model to produce the answer.

This supports focusing the next router experiment on Layer-1 value admission and competition with high-scoring filler tokens. It does not prove that simply raising value retention to 100% will reach dense exact match: retained-value accuracy is slightly below dense, and interactions between admitted tokens may matter. A forced-retention counterfactual would be the causal test.

## Follow-up experiment completed

The suggested Seed 42 uncapped-pretraining 4K run is complete. Under the same 4K adaptation, cap-5 pretraining scored 87.229% / CE 0.5037 / 9.99% EM; uncapped pretraining scored 65.463% / CE 1.5564 / 0.02% EM on the same 10K holdout. The paired cap-5-minus-uncapped differences were +21.767 pp accuracy (95% CI [+21.531, +22.002]) and +9.97 pp exact match (95% CI [+9.38, +10.56]). Thus, the longer schedule did not remove the cap-5-pretraining advantage in this seed.

The uncapped dense source was slightly stronger than the cap-5 dense source on dense MQAR (96.389% versus 96.048% accuracy), so the sparse adaptation gap is not explained by weaker dense recall. The uncapped source continued to exhibit much larger Layer-0 scan RMS despite cap-5 during adaptation; this is consistent with persistent representation/scale differences but does not prove mediation. Full trajectory and limits are in [`PRETRAINING_COMPARISON.md`](../stage4_seed42_uncappedpre_horizon4k_2026-12-08/PRETRAINING_COMPARISON.md).

## Forced-retention counterfactual

I ran the proposed zero-training oracle intervention on all 10,000 holdout sequences. For every one of the 15,030 Layer-1 target values missing from Zone 3, it forced the value into that query's Layer-1 attention set. If Zone 3 was full, it replaced the lowest-score selected filler; all **14,304** required replacements were filler tokens. The remaining 726 forced values fit in otherwise unused Zone-3 slots. The maximum Zone-3 occupancy stayed at 64.

| Metric | Baseline 4K checkpoint | Forced target-value retention |
|---|---:|---:|
| Candidate accuracy | 87.2294% | **95.9981%** |
| Candidate CE | 0.50374 | **0.09687** |
| Sequence exact match | 9.99% | **54.56%** |

The paired changes were +8.7688 pp accuracy (95% sequence-bootstrap CI [+8.6388, +8.8975]), -0.40688 nats CE (CI [-0.41522, -0.39851]), and +44.57 pp exact match (CI [+43.62, +45.54]). On the forced subset itself, accuracy rose from 819/15,030 (5.45%) to 14,849/15,030 (98.80%). These results show that **one-for-one insertion of the correct values at the existing KV budget is sufficient to recover almost all of the dense model's accuracy and exact match on this holdout**. The dense point values are 96.0481% accuracy and 54.73% exact match; the intervention is 0.05 pp higher in accuracy and 0.17 pp lower in EM, descriptively. The forced mask uses answer-linked oracle information, so this is an upper-bound causal intervention, not a deployable routing policy or evidence that the learned router can identify those values.

The exact observed gap decomposition is also consistent: `dense − observed = p_retained × (dense − retained-group accuracy) + p_dropped × (dense − dropped-group accuracy)`. Using unrounded group values, this assigns about 0.308 pp to the retained-group fidelity gap and 8.511 pp to dropped-value availability. The pasted telescoping form, `(dense − retained-group accuracy) + p_dropped × (retained-group accuracy − dropped-group accuracy)`, is algebraically equivalent and yields 0.340 pp plus 8.479 pp. Both sum to the observed 8.819 pp gap. The forced-retention intervention now provides a causal check beyond this observational partition.

Two arithmetic details in the pasted script use rounded percentages as if they were exact counts. The saved 4K metrics imply **139,567** correct queries (`87.229375% × 160,000`) versus **104,740** (`65.4625% × 160,000`), a difference of **34,827**. Also, `round(15,030 × 73.01%)` gives 10,972 because 73.01% is rounded; the diagnostic's exact integer count is **10,973** (73.0073%). The approximate filler-slot calculation of 37.1/64 is fine; dividing that by two to infer 18.6/32 *anchors* is not justified because retained filler slots include anchors and successor tokens in varying proportions.

## Next gate

The forced-retention test confirms that Layer-1 value availability is the dominant measurable ceiling and that replacing filler slots can recover performance. The metadata-free Soft-KL linear hidden-state comparison is now complete and substantially underperformed `B_t`; see [`LINEAR_ROUTER_COMPARISON.md`](../stage4_seed42_linear_hidden_softkl_4k_2026-12-09/LINEAR_ROUTER_COMPARISON.md). A retrieval-supervised linear scorer is a separate next diagnostic: it can test whether the hidden representation supports useful admission with direct retrieval targets, but it must be labeled as supervised/oracle and not conflated with the metadata-free result. Multi-seed cap-5 pretraining/adaptation remains the generality gate.

## Artifacts

- [`stage4_horizon_10k_eval_seed700042.json`](stage4_horizon_10k_eval_seed700042.json): full holdout metrics and conditional retention split.
- [`dropped_value_router_diagnostic_seed700042.json`](dropped_value_router_diagnostic_seed700042.json): dropped-value threshold, top-k and Zone-3 composition statistics.
- [`diagnose_stage4_dropped_values_mlx.py`](../../diagnose_stage4_dropped_values_mlx.py): inference-only diagnostic implementation.
- [`forced_value_retention_swap_seed700042.json`](forced_value_retention_swap_seed700042.json): budget-preserving answer-aware counterfactual.

## Anchor-source and positional-shortcut follow-up

The completed anchor attribution does not support context-value successor spillover as the main source of filler occupancy: only 2.03% of filler slots came from successors of context-value anchors; 49.28% were direct filler anchors and 48.69% were successors of filler anchors. See [`ANCHOR_AND_POSITION_AUDIT.md`](ANCHOR_AND_POSITION_AUDIT.md) and [`dropped_value_anchor_source_seed700042.json`](dropped_value_anchor_source_seed700042.json).

A same-budget fixed-prefix policy (positions 0–63 plus a causal local window of 64) reached 95.3256% accuracy / 48.65% exact match on the same adapted checkpoint, versus 87.2294% / 9.99% for the learned `B_t` route. This Zoology generator places all context key/value pairs at positions 0–31, so the position-only result exposes a benchmark-layout shortcut. A frozen supervised linear probe on this fixed layout would be position-confounded and is deferred. The next informative test is variable-placement MQAR with a position-only control, then repeat the content-based comparison there. The fixed-prefix row uses the 4K sparse-adapted checkpoint in dense-attention mode for the dense comparator; it is not the separately pretrained dense reference.
