# StateRoute: Causal State Space Routing for Bounded KV Memory

## Research note

StateRoute combines a selective state-space branch with causal attention and a bounded KV cache. The research question is whether a score derived from the magnitude of the input-dependent SSM projection `B_t` can select useful entries as tokens arrive.

## Design

The cache retains initial sink tokens, a rolling recent window and a bounded set of older entries. An EMA normalizes the projection magnitude. Admission and eviction use information available at write time. Optional successor spans retain adjacent tokens within the slot budget. The recurrent state and cached KV entries serve different roles.

The full sequence implementation still materializes dense attention scores or tiles. Bounded KV storage does not imply linear prefill. Persistent homology is an offline diagnostic and does not drive the live router.

## Evidence and limits

Short fixed-layout MQAR produced strong sparse accuracy, but the relevant pairs occupy a prefix that a position-only policy can retain. At L=1024 the fixed-prefix plus local policy outperformed the learned route at equal budget. The variable-placement L=512 dense StateRoute model failed the retrieval gate, so those runs do not establish sparse routing quality.

A 100M-token FineWeb-Edu run of the 39M model had validation perplexity 123.18 and zero NIAH score on the recorded full 4K RULER evaluation. An exploratory output-KL comparison did not show an advantage over random on its primary metric.

At 32K on the recorded Apple MPS setup, active StateRoute KV payload was 35.16 MiB. Dense equivalent payload was 2,304.35 MiB. The fixed-window plus meta proxy decoded faster at 10.03 ms/token versus 17.63 ms/token for StateRoute, using the median of five trial means.

## Verification

The Z3 files check ten encoded EMA and cache obligations. Differential and regression tests provide finite implementation evidence. Neither establishes predictive accuracy or a general routing advantage.

## Open question

A useful next experiment needs a dense teacher that solves the variable-placement task, equal-budget comparisons with positional, random and learned policies, and independent seeds. Measure answer retention, accuracy, exact match, latency and memory.

See the [canonical evidence report](diagnostics/reports/STATE_ROUTE_EVIDENCE_AND_RESEARCH_DECISION_2026-12-10.md), [verification scope](diagnostics/formal_verification.md) and [background guide](docs/WHY_STATEROUTE.md) for details.

## Discretization and routing gradients

For scalar continuous dynamics with constant A and input projection B over a step of duration dt, exact zero-order hold uses (exp(A dt) - 1) B / A, with limit dt B at A = 0. The first-order Euler input term is dt B. The next Taylor term is A dt² B / 2. For negative real A and nonnegative dt, the absolute error is at most |A| dt² |B| / 2. This scalar bound does not establish a bound on the trained model's prediction error.

The straight-through estimator uses a surrogate gradient for the hard admission decision. The density penalty method uses a one-sided hinge on density above the budget. A projected dual ascent update can adjust its multiplier. These updates do not establish global optimality or guarantee that density equals the target.
