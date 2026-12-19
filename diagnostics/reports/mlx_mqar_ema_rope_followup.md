# MQAR follow-up: EMA score bound and RoPE controls

## Summary

The posterior-update EMA score does have the proposed mathematical ceiling.
For the default `beta=0.95`, Z3 proves the strict bound is
\(s_t < \sqrt{19}\approx4.359\), and the trained Zone-3 checkpoint reaches
maxima of 4.3557 and 4.3522 in its two layers. But the ceiling alone does not
explain the missing target values: with the existing learned thresholds, a
counterfactual pre-update score calculation still puts **0%** of layer-1
queried values over threshold. The pre-update score was not trained end to end;
this is only a same-checkpoint, same-threshold diagnostic.

Neither RoPE control solved dense 8-pair MQAR within the same 2,000-step
schedule. The conventional Transformer stayed at chance, and adding RoPE to
StateRoute did not produce a phase transition or exact matches. This leaves the
short training/task regime as a common bottleneck candidate, while the Zone-3
score/admission problem remains a separate issue.

## EMA ceiling: proof and measured scope

The implemented update first defines
\(d_t=m_t-\mu_{t-1}\). Its post-update residual is
\(r_t=m_t-\mu_t=\beta d_t\), and its variance update is

\[
v_t=\beta v_{t-1}+\beta(1-\beta)d_t^2
   =\beta v_{t-1}+\frac{1-\beta}{\beta}r_t^2.
\]

For \(0<\beta<1\), nonnegative prior variance, and positive \(\epsilon\),
the standard-deviation denominator is strictly greater than
\(\sqrt{(1-\beta)/\beta}\,|r_t|\). The relative floor only raises it. Therefore
the score obeys

\[
|s_t|<\sqrt{\frac{\beta}{1-\beta}}.
\]

The strict statement requires \(\beta>0\); at the API boundary \(\beta=0\),
the score is zero and the bound is non-strict. The proof obligation was added
to [`ema_cache_invariants.smt2`](../../formal/z3/ema_cache_invariants.smt2).
Z3 returned `unsat` for all eight obligations, including this bound.

The cap is real and nearly active for the largest observed score, but it is
not by itself a retention diagnosis. On the Zone-3 checkpoint, learned
thresholds were 0.8907 and 0.7477. In the final model layer, the 90th percentile of
queried target-value scores was 0.2007, and no queried target values exceeded
the 0.7477 threshold. The target-key exceedance rate was only 1.37%.

I recomputed the same checkpoint's router scores using the proposed predictive
formula \(|m_t-\mu_{t-1}|/\max(\sqrt{v_{t-1}+\epsilon},0.1|\mu_{t-1}|+10^{-4})\),
without changing the model, threshold, or cache policy. In the final model layer this
changed queried-key threshold crossings from 1.37% to 1.56%, but queried-value
crossings stayed at 0%. The last-layer target-value score mean/p90 changed only
from 0.1416/0.2007 to 0.1454/0.2062. This rejects the claim that switching to
pre-update scoring alone, at the current threshold, fixes the observed value
retention. A retrained predictive-score model with recalibrated thresholds may
behave differently.

The forward-span proposal addresses a separate structural failure: when a key
trigger is admitted, its following value token may need to be admitted with
it. But the final model layer currently recognizes very few target keys as triggers,
so span admission alone would still be limited. The score objective,
threshold calibration, and pair-span policy should be tested separately.

## RoPE controls

Both controls used the dense 8-pair task, 4 queries, `vocab_size=288`, sequence
length 128, batch 32, seed 42, learning rate `1e-3`, 100-step warmup, cosine
decay, and 2,000 uninterrupted AdamW updates. Validation used the same fixed
256 sequences (1,024 targets). That is 64,000 training sequences and 256,000
supervised query labels per run.

The standard Transformer used two pre-norm causal attention layers with
interleaved RoPE, a conventional 4x FFN, and tied token embeddings. It has
430,720 parameters, close to the dense StateRoute model's 468,378. The StateRoute
control differs from the existing Dense run only by enabling RoPE on q/k; its
parameter count is unchanged.

| Model | Parameters | Full validation CE, step 1 → 2,000 | Candidate CE at 2,000 (`ln 8 = 2.0794`) | Candidate top-1 (12.5% chance) | Exact match |
|---|---:|---:|---:|---:|---:|
| Standard RoPE Transformer, FFN 4x | 430,720 | 5.6918 → 3.1387 | 2.3245 | 11.72% | 0/256 |
| Dense StateRoute, no RoPE | 468,378 | 5.6986 → 2.2861 | 2.0897 | 17.97% | 0/256 |
| Dense StateRoute + RoPE | 468,378 | 5.6986 → 2.2580 | 2.0819 | 16.70% | 0/256 |

The standard Transformer learned the output distribution but its candidate CE
got worse (2.0975 at step 1 to 2.3245 at step 2,000), and top-1 ended below
chance. StateRoute+RoPE finished slightly closer to uniform candidate CE than
StateRoute without RoPE, but its top-1 was lower by 1.27 percentage points.
Both have zero sequence exact matches. A single seed and a short run do not
support a reliable claim that RoPE helps or hurts. They do show that adding
RoPE alone does not fix the retrieval stall and that NoPE is not the only
plausible cause.

These outcomes make the user's proposed "once Dense passes 95% exact match"
gate unmet. I have not changed the normalizer recurrence, cache admission, or
STE training objective. Those architectural changes would confound the still
unresolved dense optimization control.

## Artifacts and checks

- [Standard Transformer per-step metrics](mqar_rope_plain_transformer_metrics.csv)
- [StateRoute+RoPE per-step metrics](mqar_rope_stateroute_metrics.csv)
- [Earlier dense/local/Zone-3 experiment and metrics](mlx_mqar_three_arm_isolation.md)
- [Per-layer posterior-versus-predictive EMA scores](mqar_zone3_ema_score_diagnostic.json)
- [Updated Z3 proof obligations](../../formal/z3/README.md)

The MLX control runner is
[`run_mqar_rope_controls_mlx.py`](../../from_scratch_130m/run_mqar_rope_controls_mlx.py).
The score diagnostic is
[`diagnose_mqar_ema_scores_mlx.py`](../../from_scratch_130m/diagnose_mqar_ema_scores_mlx.py).
Its StateRoute+RoPE mode uses an optional `use_rope=True` constructor flag; the
default model remains unchanged. Both controls completed on Metal. The new
score-ceiling tests exercise the PyTorch and MLX normalizer implementations.
