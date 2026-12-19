# 100M FineWeb validation and RULER results

## 1. Fixed 1M-token validation

All 244 evenly spaced 4K windows were evaluated on MPS (999,180 next-token targets).

| Checkpoint | CE | PPL | Top-1 |
|---|---:|---:|---:|
| Dense 100M | 4.8136 | 123.18 | 28.66% |
| Soft-KL Zone-3 span 0 | 4.8604 | 129.08 | 28.13% |
| Soft-KL Zone-3 span 1 | 4.8586 | 128.84 | 28.16% |
| 512-window + 4 meta tokens | 4.8231 | 124.35 | 28.51% |

## 2. Long-document diagnostic

The full 450,822-target diagnostic shard was scored in contiguous overlapping 4K windows, resetting context at each window. This covers all target transitions but does **not** test a 450K-token attention context.

- CE **4.9253**, PPL **137.73**, top-1 **28.20%**.

## 3. Official RULER v1 at 4K

The dense checkpoint was evaluated on all 13 NVIDIA RULER synthetic tasks, 500 prompts/task (6,500 total), using the official base prompt records, greedy decoding, each task’s configured output length, and the pinned NVIDIA scorer. The matched policy comparison uses the exact same first 100 prompts/task for each arm; those scores are a smaller diagnostic subset, not full-size official results.

| Arm | Mean across 13 tasks (%) | NIAH mean (%) | Other-task mean (%) |
|---|---:|---:|---:|
| Dense, full 500/task | 0.101 | 0.000 | 0.262 |
| Dense, matched 100/task | 0.264 | 0.000 | 0.686 |
| Learned Zone 3, span 0 | 0.181 | 0.031 | 0.420 |
| Learned Zone 3, span 1 | 0.181 | 0.031 | 0.420 |
| Random Zone 3 | 0.181 | 0.031 | 0.420 |
| Local 512 window | 0.187 | 0.000 | 0.486 |
| 512 window + 4 trained meta tokens | 0.187 | 0.000 | 0.486 |

### Per-task scores (%)

| Task | Dense full (500) | Dense matched | Learned span 0 | Learned span 1 | Random Zone 3 | Local 512 | 512 + 4 meta |
|---|---:|---:|---:|---:|---:|---:|---:|
| niah_single_1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_single_2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_single_3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_multikey_1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_multikey_2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_multikey_3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| niah_multivalue | 0.00 | 0.00 | 0.25 | 0.25 | 0.25 | 0.00 | 0.00 |
| niah_multiquery | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| vt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| cwe | 0.04 | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 |
| fwe | 0.07 | 0.33 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |
| qa_1 | 1.00 | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 | 2.00 |
| qa_2 | 0.20 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## What the result means

- The dense baseline scored **0% on every NIAH task** in the 500-example run. On the matched 100-example slice, seven of eight NIAH tasks scored 0% for every policy; multi-value scored 0.25% for learned span 0, span 1, and random Zone 3, and 0% for dense, local-512, and meta-token arms. This single tiny score shared by learned and random routing does not establish a retrieval advantage. The comparison is still at a floor because dense retrieval is not working.
- Span 0 and span 1 scores are nearly identical. Successor-span admission did not rescue retrieval at this training scale.
- Random Zone 3 matched span 0 on the coarse 100-example scores. This experiment does not show that the learned admission ranking helps RULER.
- The fixed 512-window and trained meta-token arm scored 0% on all eight NIAH tasks in the matched slice. Overall, RULER retrieval remains unsolved across the tested arms.
- Dense held-out next-token PPL was **123.18**. Sparse Soft-KL adaptation rose to **129.08** (span 0) and **128.84** (span 1); the fixed-window/meta control was **124.35**. Sparse adaptation slightly worsened next-token prediction and showed no meaningful retrieval improvement; its tiny multi-value score was shared by random routing.
- The immediate bottleneck is the base model’s retrieval capability after this 100M-token from-scratch run, not evidence that a particular cache router has won. A stronger or longer-trained dense control must first demonstrate nonzero RULER retrieval before comparing routing policies for retrieval quality.

## Reproducibility and caveats

- Model: 39.04M parameters, trained from scratch for one pass over 100M FineWeb-Edu tokens; GPT-2 tokenizer revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- RULER source: `db43f92ff634bbce1c33d1fb15858aec4bba509a`; the local inference adapter uses the official generated records, and scoring calls NVIDIA’s unmodified evaluator/metric functions. A small NeMo JSONL-I/O shim is used because the scorer imports NeMo only for manifest read/write.
- All inference used MPS, greedy decoding, cached autoregressive generation, and RULER task-specific token limits. No task-specific answer extraction was added.
- NVIDIA RULER sources: [README](https://github.com/NVIDIA/RULER/blob/main/README.md), [official data preparer](https://github.com/NVIDIA/RULER/blob/main/scripts/data/prepare.py), [official evaluator](https://github.com/NVIDIA/RULER/blob/main/scripts/eval/evaluate.py).

## Artifacts

- Dense full-validation report: `dense_fineweb_100m_wsd_seed42/full_validation.json`.
- Long-document report: `dense_fineweb_100m_wsd_seed42/long_document_validation.json`.
- Full dense RULER predictions and scores: `ruler_4k/dense/`.
- Matched 100-example per-task predictions and scores: `ruler_4k/matched100/`.
- Machine-readable per-task comparison: `ruler_4k/matched100/task_scores.csv`.
