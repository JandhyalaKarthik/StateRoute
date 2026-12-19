# Z3 machine checks

Run the SMT proof obligations from the repository root:

```sh
z3 -smt2 formal/z3/ema_cache_invariants.smt2
```

The script asks Z3 to search for counterexamples to the EMA residual identity,
variance preservation, state-step congruence, denominator positivity, the
posterior-update score ceiling, hard-route congruence, the disjoint cache token
bound, and the resulting KV storage bound. The expected output is eight
`unsat` results, one for each named obligation.

The EMA obligations include a relational one-step induction lemma: equal
previous means/variances and equal next samples yield equal next states. The
hard-route congruence lemma then shows that equal scores and thresholds yield
equal decisions. Repeating these steps establishes prefix invariance of the
specified recurrence.

These are machine-checked proofs of the scalar algebra and abstract cache-count
specification. They do not prove that Python or MLX source code refines that
specification. The source-level connection is covered by deterministic
regression tests (prefix/chunk invariance, dense/cache key-set equality, and
full-forward/decode parity) documented in `diagnostics/formal_verification.md`.

The posterior-update score bound is conditional on `0 < beta < 1`; at the
allowed boundary `beta = 0`, the current residual and score are zero, so only
the non-strict zero bound applies. For the default `beta = 0.95`, the strict
score ceiling is `sqrt(19)`, approximately `4.359`. This is an upper bound, not
an explanation by itself for the observed number of retained entries.
