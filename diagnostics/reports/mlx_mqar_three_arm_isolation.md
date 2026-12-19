# MLX MQAR three-arm isolation

## Question and scope

This experiment separates dense associative retrieval, the short local window,
and the routed Zone-3 cache on the same small MLX model. It is a synthetic
MQAR diagnostic, not a language-model or official RULER benchmark. Each arm
trained from scratch for 2,000 uninterrupted AdamW updates; optimizer state was
not reset between updates.

The protocol used two layers, `d_model=128`, four heads, `d_state=16`, sequence
length 128, batch size 32, four queries per sequence, learning rate `1e-3`, a
100-step linear warmup, and cosine decay. The fixed validation set had 256
sequences (1,024 query targets). Seed was 42. `vocab_size=288` gives the
generator 62 key IDs and 62 value IDs; its fixed token ranges would give only
22 of each at vocabulary size 128.

| Arm | KV pairs | Nursery | `k_max` | Candidate chance |
|---|---:|---:|---:|---:|
| Dense | 8 | 128 | 0 | 12.5% |
| Local | 16 | 8 | 0 | 6.25% |
| Zone-3 | 16 | 8 | 32 | 6.25% |

At sequence length 128, the dense arm's four sink positions plus 128-token
nursery cover the full causal prefix. The local and Zone-3 arms use the same
16-pair task and differ only in `k_max`.

## Results at update 2,000

Candidate CE and candidate top-1 are computed over the unique value tokens
present in that validation sequence. Cache retention is evaluated using the
final model layer's active-key set at each query's key position, not at the end
of the sequence. The reported Zone-3 token count is instead measured at the
final sequence position.

| Arm | Train loss, step 1 → 2,000 | Full validation CE, step 1 → 2,000 | Candidate CE | Candidate top-1 (chance) | Sequence exact match | Final-layer target key retained at query | Final-layer target value retained at query |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense, 8 candidates | 5.7231 → 2.3253 | 5.6986 → 2.2861 | 2.0897 (`ln 8 = 2.0794`) | 17.97% (12.5%) | 0/256 | 100% | 100% |
| Local, 16 candidates | 5.6884 → 4.1272 | 5.6906 → 4.1282 | 2.7730 (`ln 16 = 2.7726`) | 6.15% (6.25%) | 0/256 | 0% | 0% |
| Zone-3, 16 candidates | 5.6877 → 4.1256 | 5.6919 → 4.1276 | 2.7730 (`ln 16 = 2.7726`) | 6.35% (6.25%) | 0/256 | 1.37% | 0% |

The dense arm rose from 12.11% candidate top-1 at step 1 to 17.97% at step
2,000. That is a weak but measurable above-chance retrieval signal on this fixed
validation set; candidate CE is still slightly worse than uniform, and none of
the 256 sequences got all four queries correct. This rules out a literal
"attention cannot retrieve at all" conclusion, but it does not establish a
solved task or robust generalization across seeds.

The local arm stayed at its 16-way chance baseline. Adding Zone-3 did not
improve candidate CE or accuracy. At the final sequence position, Zone-3 kept
an average of about 2.04 graduated tokens per row (about 14.04 active tokens
including sinks and nursery). At each supervised query position, the final
layer's active-key set retained 1.37% of target keys and 0% of target values.
The local arm's final layer retained neither target keys nor values at those
positions. Thus this run isolates a concrete Zone-3 admission/retention
failure in addition to the dense arm's still-weak optimization signal.

The local and Zone-3 full-vocabulary CE fell by about 1.56 nats while their
candidate CE ended at the uniform baseline. Most of that total-loss decrease
therefore reflects learning which output class/range is valid, not learning
the key-to-value association.

## Interpreting candidate cross-entropy

For a uniform target over a candidate set of size $K$, if the model's
candidate distribution $p$ carries no information about which candidate is
correct, then

\[
\mathbb E[-\log p(Y)] = \log K + D_{\mathrm{KL}}(u_K\Vert p)\geq\log K,
\]

where $u_K$ is uniform over the candidates. This explains how candidate CE
can improve while remaining above `ln(K)`: the distribution is becoming less
miscalibrated without yet assigning enough probability to the paired value.
For the earlier four-candidate run, `2.362 → 1.808` corresponds to the
observed excess above `ln(4)` shrinking from about `0.976` to `0.422` nats.
It is not, by itself, evidence that an associative circuit formed.

Top-1 and cross-entropy measure different things. Dense top-1 is above chance
here even though candidate CE remains above `ln(8)`; a few more correct
argmaxes can coexist with poorly calibrated probabilities on all queries.
Conversely, candidate CE decreasing alone does not imply correct retrieval.

## What the implementation says about Zone-3 learning

In the MLX block, the straight-through `route_mask` is used for the routing
density penalty. Attention admission instead uses the hard predicate
`score > tau`, and `_build_active_mask` stop-gradients the resulting mask.
Consequently retrieval cross-entropy does not differentiate through the
discrete admission decision into `tau` or directly teach the admission scores
which old keys/values to retain. The one-sided density hinge can update `tau`
when measured density exceeds its target; it is zero below that target.
The SSM B projection still has a separate direct path through the SSM output
and residual, so it is not accurate to say that all B-projection gradients
come only from the hinge.

This makes the observed Zone-3 result plausible: the cache can satisfy its
budget while failing to retain the target value. The dense arm's above-chance
top-1 suggests that no positional encoding is not an absolute barrier at this
scale, but the run does not isolate positional encoding from training duration,
model capacity, or the SSM/attention interaction. A next experiment should
first make query-time target retention a supervised or otherwise
differentiable objective, then repeat the Zone-3 arm across multiple seeds.

## Artifacts and verification

Per-step curves are in [`dense metrics`](mqar_isolation_dense_metrics.csv),
[`local metrics`](mqar_isolation_local_metrics.csv), and
[`Zone-3 metrics`](mqar_isolation_zone3_metrics.csv). Corrected query-time
retention results are in the [dense JSON](mqar_isolation_dense_query_retention.json),
[local JSON](mqar_isolation_local_query_retention.json), and
[Zone-3 JSON](mqar_isolation_zone3_query_retention.json). Checkpoints and the
original raw CSVs remain under `/private/tmp/stateroute_mlx_isolation/`.

The runner records final-position cache contents and final-layer
query-position target key/value retention separately. The query-time diagnostic
maps the sorted attention mask back to original token positions before
checking targets. Focused
regressions passed after this change: 8 tests passed across the MLX model, MQAR,
and RULER evaluator tests. The formal cache proofs establish mask causality and
capacity bounds; they do not establish that training learns useful admission
scores or that predictions reach a target accuracy.
