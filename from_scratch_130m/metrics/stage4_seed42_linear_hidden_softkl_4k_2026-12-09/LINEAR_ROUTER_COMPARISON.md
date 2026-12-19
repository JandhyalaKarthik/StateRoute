# Seed 42 Soft-KL linear hidden-state router

## Result

This run tested whether a learned scalar projection of each layer's normalized hidden state can replace the SSM innovation magnitude as the write-time routing score under the same metadata-free Soft-KL objective. Each projection feeds the existing causal predictive EMA normalizer. The router receives no key/value identity labels or task metadata.

The training recipe matched the Seed 42 `dt_cap=5` dense checkpoint and the 4K SSM-innovation adaptation: 1,024-token Zoology MQAR, 16 pairs, batch 64, 4,000 updates, AdamW peak learning rate `2e-4`, 200-step warmup, 1,000-step mask ramp, Soft-KL weight `0.1`, temperature `0.05`, uncapped dense teacher, and a 64-token nursery plus 64 Zone-3 slots with successor span 1. The final comparison uses the same 10,000-sequence holdout (`seed=700042`) for both routers.

| Matched 4K adaptation | Candidate accuracy | Candidate CE | Exact match | Outside-nursery L1 value retention |
|---|---:|---:|---:|---:|
| SSM innovation (`B_t`) | 87.2294% | 0.503745 | 9.99% | 90.1158% |
| Linear hidden-state score | 44.3556% | 2.141544 | 0.00% | 39.3441% |
| Linear minus SSM | **-42.8738 pp** | +1.637799 nats | **-9.99 pp** | -50.7717 pp |

Paired sequence-bootstrap 95% intervals for linear minus SSM were `[-43.1088, -42.6369]` pp candidate accuracy, `[-10.58, -9.40]` pp exact match, and `[-45.4032, -44.9257]` pp outside-nursery accuracy. The linear arm's outside-nursery accuracy was 41.6997%, compared with 86.8651% for `B_t`.

The 250-sequence validation snapshots were flat: accuracy was 44.95%, 44.775%, 45.65%, and 45.55% at steps 1K, 2K, 3K, and 4K; exact match remained zero. Outside-nursery L1 value retention stayed near 40.2–40.6%. The step-1 Soft-KL-only gradient norms were nonzero for both projections (`531.03` and `1,628.11`), so this failure is not explained by a disconnected gradient. The initialized projection did receive a learning signal, but this recipe did not turn that signal into useful value admission.

## What this establishes

- The answer-aware forced-retention test and this learned-router test separate cache capacity from the current admission policy. Replacing filler slots with the 15,030 missing target values at the same 64-slot cap raised the `B_t` checkpoint from 87.2294% to 95.9981% accuracy and from 9.99% to 54.56% exact match. Correct values can use the budget effectively on this holdout.
- A single linear hidden-state projection trained only by the tested Soft-KL objective is a poor replacement for the `B_t` score in this setup. Its value-retention rate and retrieval accuracy are both substantially lower.
- This is one seed and one initialization of the projection. It does **not** prove that all hidden-state routers fail, that the SSM innovation score is universally optimal, or that Soft-KL is incapable of training any other router.

The 58.02% filler figure is a share of Zone-3 **token slots**. Dividing it by two to infer a share of 32 span anchors is not justified: selected spans and other token categories do not have a fixed 2-slot composition.

## Execution note

The first long attempt stopped after update 1 because the step-1 Soft-KL gradient probe and evaluation activations were retained into the next update; the process then waited in MLX's GPU-capacity scheduler. The adaptation loop now releases those diagnostic tensors, drops per-step activations, clears unused MLX cache, and prints a heartbeat every 100 steps. A three-step Metal smoke including a non-evaluation update passed, followed by the completed 4K run. The final run took `8,318.7` seconds (`2 h 18 min`), reached exact step-0 dense parity, and ran on the Metal device.

## Artifacts

- [`paired_full_10k_eval_seed700042.json`](paired_full_10k_eval_seed700042.json): both full-holdout arms and paired bootstrap intervals.
- [`stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_linear_hidden_softkl_only.csv`](stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_linear_hidden_softkl_only.csv): training and validation curve.
- [`stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_linear_hidden_softkl_only.json`](stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_linear_hidden_softkl_only.json): run configuration and checkpoint provenance.
- [`stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_linear_hidden_softkl_only.safetensors`](stage4_ssm_innovation_seed42_L1024_w64_k64_span1_dtcap5.0_linear_hidden_softkl_only.safetensors) (artifact not distributed): final student checkpoint.
- [`FOLLOWUP_AUDIT.md`](../stage4_seed42_horizon4k_2026-12-08/FOLLOWUP_AUDIT.md): exact retention audit and forced-retention intervention.
