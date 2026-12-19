# Why StateRoute?

## The problem starts with memory

A sequence model reads tokens in order. When a question arrives, it may need a name or number introduced thousands of tokens earlier. The model needs some way to carry that information forward.

Causal attention can look back at earlier tokens. During generation, implementations commonly retain a key and value for each past token at each attention layer. This KV cache grows with context length. Each new query also has to access the retained entries. Long streams can therefore consume substantial memory and bandwidth.

A state space model (SSM) instead updates a compact recurrent state as it reads. With fixed state dimensions, that state does not grow with the stream. Compressing history into a fixed state can make exact details and associations harder to recover. The tradeoff depends on the model and task.

## The question we investigate

Can a model keep a small recurrent summary and a bounded set of exact KV entries, using signals available when each token arrives to decide what to retain?

StateRoute keeps three sets of entries

- **Sinks** hold a small set of early tokens.
- **Nursery** holds the most recent tokens in a rolling window.
- **Zone 3** holds a limited set of older entries selected by a causal score.

The proposed score uses the magnitude of the SSM's input-dependent `B_t` projection and a causal moving average. The score is a candidate indicator of interesting input. It does not directly measure the usefulness of a token to a future query, or the actual change in recurrent state.

A write-time decision must be made before the future query is known. A quiet token containing an important number may be discarded, while an unusual but irrelevant token may be kept. Once an entry is evicted, the exact KV entry is unavailable to later attention. The recurrent state may still contain some information about it.

## Why investigate it?

If the score reliably identifies useful entries, a model could preserve some long-range retrieval while keeping KV storage bounded. This could matter for streaming or memory constrained inference. The practical benefit depends on retrieval quality, cache overhead and the hardware.

A recent window is a strong simple baseline. Keeping a fixed prefix can also work when important information always occurs at the start. Random selection and a learned hidden-state scorer help test whether the SSM signal adds value. Compare policies with the same KV budget and the same underlying model and evaluation examples.

## What the experiments tell us

- **Cache engineering:** The tested implementation maintains bounded KV storage. At 32K on the recorded Apple MPS configuration, active StateRoute KV payload was 35.16 MiB versus 2,304.35 MiB for dense equivalent storage. These are KV payload figures, excluding other model memory.
- **Latency:** At 32K, StateRoute measured 17.63 ms/token versus 10.03 ms/token for the window plus meta proxy, using the median of five trial means. Prefill remained expensive and performed dense attention work.
- **Synthetic retrieval:** Short fixed-layout MQAR gave strong sparse results. Its key/value pairs occupied the beginning of the sequence, so a positional policy could retain them. In a longer fixed-layout comparison, prefix plus local beat the learned B_t route.
- **Variable placement:** At L=512, dense StateRoute failed the retrieval gate even with Zone 3 disabled. That limits the interpretation of a sparse routing test at that length.
- **Real text:** The small model had poor 4K RULER retrieval. A separate three-seed output-KL pilot did not show an advantage over random on the primary metric. The frozen Qwen pilot used a learned hidden-state scorer and cannot establish an SSM routing advantage.
- **Verification:** Z3 checks ten encoded EMA and cache obligations. Regression and parity tests check specific code paths. Neither establishes that the router predicts future relevance.

## What a successful routing result would require

First establish that a dense model solves the exact task with variable placement. Then compare B_t against local, prefix plus local, random and learned scorers under the same cache budget. Measure answer-span retention, accuracy, exact match, latency and memory across independent seeds. Include uncertainty estimates over sequences and report the task distribution.

## What this submission contributes

The current submission documents the bounded cache implementation, its verified properties, measured system costs and the experiments that exposed benchmark shortcuts and training limits. A general advantage for native B_t routing remains open. The live router uses causal EMA scoring. Persistent homology is an offline diagnostic.

See the [canonical evidence report](../diagnostics/reports/STATE_ROUTE_EVIDENCE_AND_RESEARCH_DECISION_2026-12-10.md) for experiment details and prior work.
