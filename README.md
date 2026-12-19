# StateRoute

*Causal State Space Routing for Bounded KV Memory*

StateRoute investigates how a sequence model can decide which past tokens to retain in a bounded attention cache. A Mamba-2-style state-space branch supplies a causal score derived from the norm of its input-dependent `B_t` projection and an exponential moving average. The cache keeps attention sinks, a recent window, and a limited set of older entries selected as tokens arrive.

Read [Why StateRoute?](docs/WHY_STATEROUTE.md) for the memory problem, design rationale and experimental limits.

## Research question

Can this write-time signal preserve useful retrieval at the same KV budget as simpler policies? Future queries are unknown at admission time. The key test is whether the signal selects information that later queries need.

**Current conclusion** — The cache and its checks work in the tested configurations. The experiments have not established a general retrieval advantage for native `B_t` routing. This repository supports a systems and diagnostic study of bounded memory and its limits.

## Results

| Experiment | Observation | Interpretation |
|---|---|---|
| Short MQAR, L=64, three seeds | Plain RoPE 99.97% accuracy and 99.89% exact match. Dense StateRoute 98.67% and 95.07%. | Dense models, synthetic task, Zone 3 disabled. |
| Stage 2B, L=128 | Learned sparse route 99.39% accuracy and 91.24% exact match with 49 slots. | All 32 task tokens are in the prefix. The budget can hold them, so this does not establish content selection. |
| Stage 4, L=1024, fixed layout | Learned B_t 87.23% accuracy and 9.99% exact match. Prefix plus local 95.33% and 48.65%. | Seed 42 comparison. A position policy wins at the same budget. Answer-aware replacement reached 96.00% accuracy. |
| Variable placement, L=512 | Plain RoPE 76.815% accuracy. Dense StateRoute 12.524%, or 18.225% with QK-RMSNorm. | The hybrid missed the dense retrieval gate. These runs disabled Zone 3. |
| FineWeb-Edu and RULER | A 39M model trained on 100M tokens reached validation PPL 123.18 and 0% on full 4K RULER NIAH tasks. | The dense model did not provide a useful retrieval baseline. |
| 4K text output KL | SSM 0.04069, random 0.03924, learned linear 0.04398 nats. | Lower is better. Exploratory three-seed comparison on shared held-out windows. |
| 32K Apple MPS systems | StateRoute 75.67 s prefill and 17.63 ms/token decode. Window plus meta proxy 56.73 s and 10.03 ms/token. | Decode is the median of five trial means. The fixed-window proxy was faster. |

At 32K the measured StateRoute active KV payload was 35.16 MiB and its allocated slab 36.28 MiB. Dense-equivalent FP32 KV payload was 2,304.35 MiB for 32,773 tokens in the recorded 12-layer configuration. These figures describe KV storage only. Prefill still performs dense attention work.

See the [canonical evidence report](diagnostics/reports/STATE_ROUTE_EVIDENCE_AND_RESEARCH_DECISION_2026-12-10.md) for run provenance, uncertainty, limitations and related work.

## Implementation and verification

- [stateroute](stateroute/) contains the PyTorch model, cache, scoring and serving code.
- [from_scratch_130m](from_scratch_130m/) contains training, MLX experiments and benchmarks.
- [formal/z3](formal/z3/) contains ten counterexample queries for EMA and cache properties. Z3 returning unsat establishes the encoded properties under their assumptions.
- [tests](tests/) contains regression and parity checks. Finite tests provide implementation evidence. They do not prove prediction accuracy or full implementation refinement.
- [Experiment reports](from_scratch_130m/metrics/) and [diagnostics](diagnostics/reports/) contain selected results and analysis.

## Reproduce

Use a Python environment with the project dependencies, PyTorch, pytest and Z3 installed. MLX and Metal checks require compatible Apple hardware and dependencies.

```bash
python -m pytest -q
z3 -smt2 formal/z3/ema_cache_invariants.smt2
z3 -smt2 formal/z3/zone3_successor_span_invariants.smt2
```

The solver files should return eight and two unsat results respectively. Some tests require optional data or hardware. See [test infrastructure](TEST_INFRA.md) and the evidence report for the recorded release checks. The StateRoute rename changes package paths, so the historical v1.0 verification does not certify this working tree.

See the [release guide and next steps](docs/RELEASE_AND_NEXT_STEPS.md) for publication checks and the rationale for further experiments.

## Next research gate

Use a dense teacher that solves the exact variable-placement task. Compare B_t with local, prefix plus local, random, prediction-error and learned hidden-state policies at equal cache budgets. Measure retained answer spans, accuracy, exact match, latency and memory across independent seeds. Current runtime scoring uses causal EMA normalization. Persistent homology is an offline diagnostic.

## Project history

The project was previously named TopoRoute-SSM. Historical run directories and release tags retain their original identifiers so saved results remain traceable.
