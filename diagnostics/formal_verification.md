# StateRoute math and systems verification

This document describes the implementation after the cache and routing fixes.
It distinguishes proofs of stated invariants from finite numerical tests. The
model's operational router is causal EMA innovation thresholding; the exact
0-D persistence routine remains an offline diagnostic and is not used to route
model attention.

## 1. Causal stationarity score

For each batch row, the SSM produces a nonnegative consensus magnitude
\(m_t\). The normalizer initializes

\[
\mu_{-1}=m_0,\qquad
v_{-1}=(0.1|\mu_{-1}|+10^{-4})^2.
\]

For each observed token \(t\), it updates

\[
\begin{aligned}
\mu_t &= \beta\mu_{t-1}+(1-\beta)m_t,\\
v_t &= \beta v_{t-1}+(1-\beta)(m_t-\mu_{t-1})(m_t-\mu_t),\\
s_t &= \left|\frac{m_t-\mu_t}
{\max(\sqrt{v_t+\epsilon},\,0.1|\mu_t|+10^{-4})}\right|.
\end{aligned}
\]

The variance update is the exponentially weighted centered second-moment
recurrence: using \(\mu_t=\beta\mu_{t-1}+(1-\beta)m_t\), the correction term
\((m_t-\mu_{t-1})(m_t-\mu_t)\) is nonnegative for \(0\le\beta<1\). The
relative floor keeps the denominator positive. The initialization above is a
design convention, not an estimate from a preexisting sample history.

This posterior-update score has a finite algebraic ceiling. Let
\(d_t=m_t-\mu_{t-1}\) and \(r_t=m_t-\mu_t=\beta d_t\). Then

\[
v_t=\beta v_{t-1}+\beta(1-\beta)d_t^2
   =\beta v_{t-1}+\frac{1-\beta}{\beta}r_t^2
\quad (\beta>0).
\]

For \(v_{t-1}\ge0\), \(\epsilon>0\), and \(0<\beta<1\), the squared
denominator is strictly greater than \(\frac{1-\beta}{\beta}r_t^2\). The
relative floor can only increase it, so

\[
s_t^2 < \frac{\beta}{1-\beta},\qquad
|s_t| < \sqrt{\frac{\beta}{1-\beta}}.
\]

At the MLX normalizer's default \(\beta=0.95\), this ceiling is
\(\sqrt{19}\approx4.359\); the trained Zone-3 diagnostic reached maxima
4.3557 and 4.3522 in its two layers. The Z3 obligation proves this scalar
bound for arbitrary admissible real inputs. The strict inequality needs
\(\beta>0\); at the API's allowed boundary \(\beta=0\), the current score is
zero and satisfies only the non-strict zero bound. Scoring against the
pre-update state would remove this particular self-compression bound, but it
would change score calibration and does not by itself guarantee that the next
value token crosses the learned threshold.

The forward router decision is

\[
q_t=\mathbf 1[s_t>\tau].
\]

In training, the implementation uses the straight-through expression

\[
\tilde q_t=\operatorname{stopgrad}(q_t-\sigma((s_t-\tau)/T))
             +\sigma((s_t-\tau)/T).
\]

Its forward value is exactly \(q_t\); its backward derivative is the sigmoid
surrogate derivative. Since \(s_t\), \(\mu_t\), and \(v_t\) depend only on
\(m_0,\ldots,m_t\), induction on \(t\) proves that extending a sequence cannot
change any earlier score or hard routing decision. The cache stores the final
\((\mu_t,v_t)\) as a pair, so chunked decode applies the same recurrence as
one-pass processing. The normalizer API rejects a partial carried state or a
state whose shape is not \([B,1]\); omitting both states selects the documented
initialization convention.

The sparsity term is an **upper-budget hinge**:

\[
\mathcal L_{\text{sparse}}=\lambda\max(\bar q-\rho_0,0),\qquad
\bar q=\frac{1}{BL}\sum_{b,t}\tilde q_{b,t}.
\]

It penalizes density above \(\rho_0\), is zero below it, and does not enforce
equality or guarantee a particular realized density. The model's learned
\(\tau\) is passed unchanged to cache admission.

## 2. Attention causality and cache invariants

For a query at position \(t\), define the nursery start
\(a_t=\max(s,t-W+1)\) and the graduated-history end \(g_t=t-W\), where
\(s=\min(w_{\text{sink}},L)\), \(W=w_{\text{nursery}}\), and
\(K=k_{\max}\). The active-key set is

\[
A_t=\{j:0\le j<\min(s,t+1)\}\;\cup\;
    \{j:a_t\le j\le t\}\;\cup\;
    \operatorname{TopK}_{K}\{j:s\le j\le g_t,\ s_j>\tau\},
\]

where `TopK` orders by descending score and retains the earlier position on
ties. An empty range contributes the empty set. `build_prefix_active_mask`
constructs this set for every query in dense prefill. By induction over token
arrival, it matches the streaming cache: before overflow every non-sink token
is in the nursery; on overflow exactly the oldest nursery token graduates;
admitted graduates enter the score-priority pool, which retains the top \(K\)
and keeps the incumbent on equal priority. Thus full prefill and incremental
decode attend to the same keys at each query, assuming the same causal scores
and threshold. The set itself contains only \(j\le t\), and each \(s_j\) uses
only inputs through \(j\); extending the sequence cannot change an earlier
attention decision. Two-sided prominence, multiscale pooling, forward dilation,
and whole-block BSR activation are not used in this model path.

Let \(s=\min(w_{\text{sink}},L)\), \(W=w_{\text{nursery}}\), and \(K=k_{\max}\).
At the final prefill position, the disjoint zones are:

\[
Z_1=[0,s),\quad
Z_2=[\max(s,L-W),L),\quad
Z_3\subseteq[s,\max(s,L-W)).
\]

Zone 3 contains only scores above \(\tau\) and has at most \(K\) entries per
batch row. During decode, the nursery receives each non-sink token and graduates
its oldest item only after it leaves the last-\(W\) window. Thus sink positions
are never copied into the nursery or Zone 3. These disjoint ranges give

\[
|Z_1\cup Z_2\cup Z_3|\le \min(L, s+W+K)
\]

for every row. The cache maintains independent Zone-3 priorities and budgets
per row. When rows have different active lengths, `get_active_kv()` pads to the
largest row length with index \(-1\); attention masks those slots before
softmax. Returned valid indices are sorted and unique.

Persistent K/V storage for one layer and row is bounded by

\[
S_{\text{KV}}\le 2H_{\text{kv}}d_{\text{head}}
  \min(L,w_{\text{sink}}+w_{\text{nursery}}+k_{\max})\,b,
\]

where \(b\) is bytes per scalar. For the shared-model defaults the token cap
is 2,180; for the 130M configuration it is 1,156. The cache may evict
lower-priority Zone-3 keys, and the dense prefill mask simulates that same
policy at every query. This gives equality of selected key sets under the
stated recurrence and tie rule; numerical output parity is additionally
covered by a small deterministic regression test. Cache updates currently use
tensor concatenation, Python score decisions, and sorting; there is no
ring-buffer or block-sparse kernel implementation.

## 3. SSM scan recurrence

For each recurrent head, after causal convolution and projections, the scalar
decay is \(\alpha_t=\exp(-\exp(A_{\log})\Delta_t)\), with
\(\Delta_t=\operatorname{softplus}(d_t)>0\). The implemented recurrence is

\[
H_t=\alpha_tH_{t-1}+\Delta_t x_t^{(h)}B_t^\top,\qquad
y_t^{(h)}=H_tC_t+D_hx_t^{(h)}.
\]

Products of decays over a chunk satisfy
\(\prod_{r=j+1}^{t}\alpha_r=
\exp(-\exp(A_{\log})\sum_{r=j+1}^{t}\Delta_r)\), which is the factorization
used by the chunked scan. The independent token recurrence and split-chunk
handoff checks are recorded in the systems verification report. In the 130M
configuration, `num_heads * d_head` is 768 while `d_inner` is 1,536; the code
scans the former and passes the remaining convolution channels through the
output projection. Claims that all 1,536 expanded channels receive the
recurrent update would be incorrect.

The MLX scan uses the same chunk factorization. Its off-causal decay
differences are replaced with a finite sentinel before exponentiation, matching
the PyTorch reference and preventing overflow in an unused branch from
producing NaN gradients. The small-config MLX/PyTorch comparison and finite
gradient regression are in `from_scratch_130m/tests/test_mlx_model.py`.

## 4. Exact persistence diagnostic

`exact_cartesian_elder_rule_persistence` is an offline superlevel-filtration
operator with a finite global-minimum convention and leftmost-elder tie rule.
It is not differentiable through its Torch input: it detaches to CPU, computes
in float64 (including for bfloat16 input), then casts the result to the input
dtype. Its two monotonic-stack passes are linear because each index is pushed
once and popped at most once. The exhaustive union-find test checks every
integer signal of lengths 1 through 6 over values \(\{0,1,2,3\}\), in addition
to randomized and tie/plateau fixtures. This is strong finite validation plus
the stack argument; it is not a machine-checked proof for arbitrary real
inputs.

The bounded directional helper uses samples on both sides and is explicitly
an offline proxy. The multiscale maximum is not the exact persistence routine.
Neither is used for model routing.

## 5. Complexity that the code provides

| Path | Current implementation |
|---|---|
| SSM sequence scan | Linear in sequence length for fixed dimensions |
| PyTorch full-sequence attention prefill | Dense \([B,H,L,L]\) scores and masks; quadratic memory and attention work |
| Single-token cached attention | Attention over at most \(w_{\text{sink}}+w_{\text{nursery}}+k_{\max}\) keys per row |
| Persistent KV storage | Bounded by the per-layer token cap above |
| Physical sparse acceleration | Not implemented; the full-sequence path still materializes dense scores |

The separate synthetic needle diagnostic computes only a final-query attention
vector, so its attention memory is linear in the number of active keys. It uses
synthetic Gaussian vectors, a hand-configured block, and is not the official
RULER benchmark. Its result must not be presented as official RULER accuracy.

## 6. Verification scope

The following focused tests were run after the code changes:

- `tests/test_causal_router_fixes.py`: zone disjointness, per-row routing,
  sentinel padding, threshold use, empty-cache reads, EMA prefix/handoff
  properties, equality between per-query dense masks and incremental cache
  indices, and full-forward/token-by-token decode output parity.
- `from_scratch_130m/tests/test_cartesian_elder_rule.py`: offline persistence
  against an independent union-find filtration, including exhaustive short
  signals and bfloat16 input.
- `from_scratch_130m/tests/test_math_invariants.py`: EMA prefix and chunk
  invariance, the posterior-EMA score ceiling, finite persistence convention,
  and 130M cache-mask parity.
- `from_scratch_130m/tests/test_spec_correspondence.py`: independent
  token-by-token oracle for the chunked SSD recurrence (including a partial
  final chunk and carried convolution/SSM state), plus carried EMA-state
  shape/pair checks across both PyTorch implementations.
- `from_scratch_130m/tests/test_mlx_model.py`: PyTorch-to-MLX weight loading,
  logit/loss parity, the MLX posterior-EMA score ceiling, parameter-count
  parity, and finite MLX gradients.
- `from_scratch_130m/tests/test_ruler_eval_mlx.py`: the synthetic attention
  diagnostic's uniform-mass cutoff uses the value payload span being scored.
- Existing cache, model, SSM, and training tests are reported in the change
  summary with their exact commands and results.

The dense helper currently builds a \([B,L,L]\) boolean mask and performs
quadratic prefix ranking work. Together with dense attention's
\([B,H,L,L]\) scores, prefill remains quadratic in sequence length; this
change aligns semantics, not physical sparse-attention speed.

On 2026-11-21, the complete non-E2E run
`.venv/bin/python -m pytest -q --ignore=tests/e2e` reported **195 passed, 14
skipped, and 8 subtests passed** in 67.30 seconds with the Metal-backed MLX
tests enabled. This run includes the regression test for the RULER-style
candidate-span mass baseline. The end-to-end run
`.venv/bin/python -m pytest -q tests/e2e` reported **135 passed** in 7.55
seconds. The distilled fork was also tested in isolation from its project
root with `cd distilled_model && ../.venv/bin/python -m pytest -q tests`,
which reported **35 passed, 7 skipped**. Skips are external-data or
opt-in long-context cases. The distilled test package no longer inserts its
local `stateroute` directory into the shared process import path; combined
tests had otherwise resolved the shared package to the older fork based on
collection order.

Eight obligations in [`../formal/z3/README.md`](../formal/z3/README.md) were
machine-checked by Z3; each counterexample query returned `unsat`. They cover
the EMA residual identity, variance preservation, one-step state congruence,
denominator positivity, the positive-\(\beta\) posterior-score ceiling,
hard-route congruence, the abstract disjoint-cache token capacity, and its KV
byte bound. The proof artifact checks the scalar algebra
and cache-count specification; it does not prove that Python or MLX source
refines that specification. The source connection is checked with the
independent scan recurrence, prefix/chunk, dense/cache, and full-forward/decode
regression tests. The exact persistence stack has a source-level linear-time
argument and finite union-find comparison, not a general machine-checked proof.
MLX/PyTorch parity and finite gradients were checked on Apple Metal. Full-size
MLX training, fixed-validation metrics, retrieval ablations, and synthetic
RULER-style measurements are recorded in
[`mlx_training.md`](mlx_training.md).

OpenCode's original failure was its attempt to write under the sandbox-blocked
`~/.local/share/opencode/log/`. Relocating `XDG_DATA_HOME` to `/private/tmp`
preserves the user's existing `~/.config/opencode` provider configuration and
allows the CLI to use the configured local MLX endpoint. The verified command
and output are recorded in [`opencode_setup.md`](opencode_setup.md).

These checks do not establish retrieval quality on real text, exact 10% density,
end-to-end 9B/27B distillation, or long-context prefill scalability.
