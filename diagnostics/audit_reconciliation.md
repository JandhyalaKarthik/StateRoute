# Audit findings and current status

This file reconciles the supplied systems, claims, and math audit reports with
the current checkout. The supplied reports are adversarial snapshots from an
earlier code state; their findings are evidence to re-check, not instructions
or a description of current behavior.

## Systems findings

| Earlier finding | Current status | Evidence / remaining limit |
|---|---|---|
| Prefill and decode used different router statistics and threshold state. | Fixed. Both paths use causal EMA innovation and the model's `tau`; per-layer caches carry EMA mean and variance. | `from_scratch_130m/src/stateroute_block.py`, `stateroute/core/three_zone_cache.py`; prefix, split-handoff, and decode-equivalence tests. |
| Sink, nursery, and tenured zones overlapped; prefill tenure choices were shared across rows. | Fixed. Zone ranges are disjoint, Zone 3 is per-row, and padded active keys use index `-1`. | `stateroute/core/three_zone_cache.py`; `tests/test_causal_router_fixes.py`. |
| Cache reads failed when empty; the general block pinned four sinks regardless of configuration. | Fixed. Empty reads have well-formed shapes and masks use configured `w_sink`. | `stateroute/core/three_zone_cache.py`, `stateroute/models/stateroute_block.py`; focused regression tests. |
| 130M exact-persistence NumPy conversion rejected `bfloat16`. | Fixed for the standalone diagnostic by converting through float64; active routing no longer calls exact persistence. | `from_scratch_130m/src/prominence.py`; finite-dtype persistence tests. |
| Cache described as a ring buffer/O(1) implementation. | Still not implemented. Storage is bounded, but updates concatenate/sort tensors and use Python-side score decisions. | `diagnostics/formal_verification.md` explicitly separates bounded storage from update complexity. |
| Full prefill described as linear or physically sparse. | Not supported. PyTorch prefill materializes dense `[B,H,L,L]` scores and masks; attention work and storage are quadratic. | `README.md`, `stateroute_ssm_research_paper.md`; no block-sparse kernel exists. |

## Claims findings

- The repository benchmark uses synthetic Gaussian vectors, not official text
  RULER. Forced needle insertion was removed. The MLX experiment recorded
  at most one hit in four trials at length 256 on two checkpoints and zero at
  the other tested lengths; this is smoke-scale and makes no retrieval-quality
  claim. The evaluator's value-span uniform-mass cutoff was corrected and the
  affected checkpoints were rerun. See [`mlx_training.md`](mlx_training.md).
- Neither the 1,000-update 32-pair run nor the 500-update 4-pair run
  demonstrated held-out MQAR accuracy. The latter reached 25% top-1 over its
  four in-context value candidates (chance), with candidate CE above `ln(4)`.
  Its training/validation metrics and the Zone-3 ablation are reported in
  [`mlx_mqar_4pair_curriculum.md`](mlx_mqar_4pair_curriculum.md). The observed
  loss decline alone does not establish convergence or associative retrieval.
- The configured 130M model has 129,906,876 parameters. Its tied embedding
  accounts for 24,576,000 parameters (18.92%). Distillation scripts fit
  layer-local adapters with random/synthetic teacher features, not full 9B/27B
  students or pretrained Qwen activations.
- The density objective is `lambda * relu(density - rho)`, an upper-budget
  hinge. It does not enforce an equality target or guarantee the realized
  density. Cache bounds come from each configuration's `w_sink + w_nursery +
  k_max`; the paper's earlier 247x and 34.8 MB figures are not current claims.
- Superseded comprehensive reviews were removed from the release. Their
  corrections are recorded here and in the canonical evidence report.
  Historical versions remain available in Git history.

## Math findings

- The active router is causal EMA-normalized innovation thresholding, not
  topological persistence. The monotonic-stack persistence function remains an
  offline finite-lifetime diagnostic, is non-differentiable through its Torch
  input, and has an independent union-find comparison test.
- Bounded directional/multiscale prominence is an offline approximation with
  known plateau and window-boundary behavior. It is not used by the causal
  model path.
- The straight-through estimator has a surrogate gradient; the hard forward
  decision is discontinuous. The sparsity hinge penalizes only density above
  budget. Both facts are reflected in the current architecture docs.
- Z3 checks seven scalar-algebra and abstract cache-capacity obligations.
  Those solver proofs establish the stated specification, not source-code
  refinement. MLX/PyTorch parity, finite-gradient, cache, prefix, and
  split-decode tests provide the implementation checks; they are finite tests,
  not a proof for every model size and input.

Run the solver with `z3 -smt2 formal/z3/ema_cache_invariants.smt2`; every
counterexample query should return `unsat`.
