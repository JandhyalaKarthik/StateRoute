# Fixed-batch MQAR and Zone-3 follow-up

## Dense fixed-batch result

This diagnostic used the repository's `generate_mqar_batch` generator, a
two-layer 468,378-parameter MLX model, sequence length 64, two key/value pairs,
two queries, and one fixed four-sequence training batch. It trained for 2,000
AdamW updates and evaluated 256 independently generated sequences (512 query
targets).

The model fit the fixed batch: candidate accuracy rose from 50% to 100% by
update 100, and candidate CE reached zero. It did not generalize to the fresh
mappings: final held-out candidate accuracy was 50.00%, candidate CE was
1.4884 nats, and sequence exact match was 1.95%. The two-choice chance CE is
`ln(2) = 0.6931`, so the held-out CE is 0.7953 nats above that baseline.

The proposed 94.6%/5.4% confidence calculation is a symmetric illustrative
case, not an inference from CE and accuracy alone. On the saved checkpoint,
the actual held-out mean top-candidate probability was 66.0%, mean probability
assigned to the true target was 49.9%, and the 90th percentile of top-candidate
probability was 99.99%. This is a skewed confidence distribution with a highly
confident tail, not a uniform 94.6% confidence on every prediction.

The fixed-batch run establishes that the generated labels, causal shift, loss,
and MLX training path can fit these examples. It cannot establish the learned
algorithm. “Static weight memorization” is consistent with the train/held-out
gap, but these metrics do not identify the exact internal circuit. Earlier
fresh-stream controls also found that a standard RoPE Transformer and
StateRoute with RoPE did not solve the larger eight-pair task in 2,000 steps;
those runs did not isolate a unique architectural fault.

## Zone-3 changes and result

The hard cache policy now supports a forward admission span. Selecting an old
key anchor can also retain its next `zone3_admission_span` tokens, while the
causal query mask still hides a successor until it arrives. The anchor budget
is `floor(k_max / (span + 1))`, which keeps the additional Zone-3 tokens within
`k_max`. For one-token MQAR values, span 1 carries the value following an
admitted key.

Hard admission is discrete, so retrieval CE cannot teach a rejected token's
router score by itself. The MQAR runner now has an explicit class-balanced
auxiliary loss: queried context keys are positive admission anchors; old
non-key candidates are negatives. The selected key's successor is retained by
the span policy. This is training supervision derived from MQAR metadata; it
does not provide query labels at inference.

The first soft-attention STE attempt had a causal-mask ordering error: K/V
vectors had been sorted by router score, but the surrogate compared sorted
slot numbers with query positions. Correcting that comparison fixed the mask
semantics, but repeated Metal training still produced non-finite gradients
through the soft admission/threshold path. Detaching only the threshold delayed
the failure but did not remove it. I removed that unstable STE path rather
than leave it enabled. The supported experiment uses the hard bounded mask and
the explicit router supervision loss.

On the fixed four-sequence batch, 500 supervised Zone-3 updates were finite.
Training candidate accuracy and exact match reached 100%, and query-time
target key/value retention reached 100%/100%. On 256 fresh sequences, candidate
accuracy was 47.85% (50% chance), candidate CE was 1.5544, exact match was
9.38%, and target key/value retention was 11.13%/12.50%. Held-out router loss
ended at 0.9109, above its initial 0.8695. This is evidence that the new
training signal can fit the selected examples and that span retention works;
it is not evidence of a generalizing Zone-3 router.

## Checks and limits

The focused MLX suite passed: **7 tests** covering PyTorch/MLX parity,
normalizer recurrence, causal mask behavior, successor retention, and finite
router-supervision gradients. The full `from_scratch_130m/tests` suite passed:
**52 tests in 38.05 seconds**. The 500-update Zone-3 run completed on Metal
without non-finite loss. Formal cache proofs and these tests cover mask
properties and numerical plumbing; they do not prove retrieval accuracy or
generalization.

Next, train the router on freshly generated batches rather than a four-sequence
fixed set, and evaluate across several seeds. For a broader benchmark, use
Zoology's MQAR/associative-recall tasks before moving to robot trajectories;
robot action prediction is a different task and cannot diagnose key/value
retrieval by itself.

## Artifacts

- Dense per-step metrics: [`mqar_dense_fixed_batch_metrics.csv`](../../from_scratch_130m/metrics/mqar_dense_fixed_batch/mqar_dense_fixed_batch_metrics.csv)
- Dense checkpoint and summary: `from_scratch_130m/metrics/mqar_dense_fixed_batch/`
- Zone-3 per-step metrics: [`mqar_zone3_fixed_batch_metrics.csv`](../../from_scratch_130m/metrics/mqar_zone3_supervised_span1_fixed_batch/mqar_zone3_fixed_batch_metrics.csv)
- Zone-3 checkpoint and summary: `from_scratch_130m/metrics/mqar_zone3_supervised_span1_fixed_batch/`
- Prior fresh-stream controls: [`mlx_mqar_ema_rope_followup.md`](mlx_mqar_ema_rope_followup.md)
