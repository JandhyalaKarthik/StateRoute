# Zoology MQAR: BOS Attention Isolation and Stage 2A Decision

## Decision

The best-supported order was to isolate the BOS attention path first, then compare Dense, Local, Random, and Learned routing under one fixed BOS protocol. I ran that sequence on MLX. The result is clear enough to stop the proposed Stage 2A gate: Learned routing retains the annotated target pairs but does not learn to read them. Do not advance this configuration to metadata-free Stage 2B yet.

The next experiment should train retrieval-aware routing against a successful dense reader, then repeat the same three-seed comparison. The current anchor-label BCE and the tested attention-weight STE are not sufficient.

## Experiments and Results

All runs use Zoology MQAR, sequence length 128, 16 key/value pairs, 16 queries, batch size 64, 8,000 updates, peak learning rate 0.002, 300-step warmup, AdamW with zero weight decay, gradient clipping at 1.0, and fresh held-out mappings (10,000 examples, 160,000 query targets, 6.25% candidate chance).

### Dense BOS attention control

These are the same seed-42 Dense BOS run and training recipe, with the attention mask as the sole intervention. BOS stays in the input stream and SSM recurrence; only later attention queries lose access to position 0.

| Seed-42 Dense BOS condition | Graduated candidate accuracy | Candidate accuracy | Sequence exact match |
|---|---:|---:|---:|
| BOS available to attention | 8.14% | 7.79% | 0.00% |
| BOS masked from later attention | 97.11% | 97.10% | 62.56% |

The mask-only change raised graduated accuracy by 88.96 percentage points. That is strong causal evidence that attention to the constant BOS position was a blocker in this Dense run. It does not show that BOS explains every failed run; this paired Dense intervention is one seed.

### Matched masked-BOS Zone 3 arms

All three arms use `w_sink=0`, mask BOS from later attention, and share the same seed-specific data, initialization seed, optimizer, and schedule. Graduated accuracy evaluates queries whose associated value has left the 16-token nursery.

| Arm | Graduated candidate accuracy (mean ± population SD) | Graduated CE | 16-query exact match | Target pair retained in both layers |
|---|---:|---:|---:|---:|
| Local | 9.93% ± 3.02 | 2.765 | 0.00% | 0.00% |
| Random | **83.26% ± 0.55** | **0.490** | 4.89% | 32.88% |
| Learned | 9.02% ± 0.73 | 2.718 | 0.00% | **90.37%** |

Per-seed graduated accuracy:

| Seed | Local | Random | Learned |
|---:|---:|---:|---:|
| 42 | 14.21% | 83.55% | 8.55% |
| 43 | 7.73% | 83.75% | 8.46% |
| 44 | 7.86% | 82.49% | 10.06% |

The proposal’s Stage 2A gate required Learned to retain more than 90% of pairs and beat both Local and Random by 10 points on every seed. Learned meets the retention condition, but fails the accuracy condition by a wide margin on all three seeds. Random is the reliable sparse baseline in this setup. Its 4.89% sequence exact match is much lower than its per-query accuracy because a sequence is counted correct only when all 16 queries are correct.

## Read-Path Diagnosis

I captured attention weights for 1,024 fresh held-out examples and measured probability assigned to the true key position plus its following value position, averaged over heads and layers for graduated queries.

| Arm | Mean attention mass on true key/value pair | Mean mass on Zone 3 | Pair retained in both layers |
|---|---:|---:|---:|
| Dense, seed 42 | 0.1482 | 0.0000 (Dense has no Zone 3) | 100.00% |
| Random, seeds 42–44 | **0.1929** | 0.7583 | 32.57% |
| Learned, seeds 42–44 | 0.0538 | 0.7326 | **90.20%** |

Learned does use the Zone 3 region: its total Zone 3 attention mass is close to Random’s. It assigns about 3.6 times less attention to the correct key/value pair, despite retaining that pair in both layers on about 90% of graduated queries. This isolates a read/alignment failure after admission, rather than a shortage of admitted target pairs.

As a second check, I took the three Learned checkpoints and opened the full causal prefix at inference. Graduated accuracy barely changed:

| Seed | Learned sparse checkpoint | Same checkpoint with dense context |
|---:|---:|---:|
| 42 | 8.69% | 8.61% |
| 43 | 8.47% | 8.38% |
| 44 | 10.30% | 10.32% |

So adding the omitted context after training does not restore retrieval. The sparse-trained Learned weights did not form a reusable key/value reader.

## What Explains the Run-to-Run Swings

- **BOS attention is a real cause for the Dense seed-42 failure.** The controlled mask-only run moved from 8.14% to 97.11% graduated candidate accuracy.
- **The routing policy is another independent cause.** With BOS handling, optimizer, and schedule held fixed, Random is consistently around 83% across three seeds while Learned stays around 9%.
- **Seed variation is not the whole story.** Local varies more, but remains poor across these three masked-BOS runs. Random’s standard deviation is only 0.55 points. The dramatic switches in earlier runs came from changed protocol and routing conditions as well as seeds.
- **The optimizer is not the sole fault.** Random learns well with the same AdamW schedule used by Learned. Optimizer interactions remain possible, but changing the optimizer first would not address the measured difference in target-pair attention.
- **The task data and labels are usable.** Dense and Random generalize to 10,000 fresh mappings. This rules out a general generator, label-shift, or loss failure for these runs.
- **A general RMSNorm, residual, or SSM failure is unlikely.** The same MLX backbone solves the masked Dense task and performs well with Random sparse routing. These experiments do not rule out more specific interactions between SSM features and Learned routing.

The pasted checkpoint norms, gate values, and SSM scales are useful correlations, not causal explanations by themselves. The BOS mask and matched routing arms are stronger evidence because they intervene on one factor at a time or hold the protocol fixed.

## Zone Definitions and Arms

- **Zone 1 (sink):** the configured prefix tokens that remain eligible. In this experiment `w_sink=0`; the BOS attention mask separately removes position 0 from later attention queries.
- **Zone 2 (nursery):** the recent causal window. Here `w_nursery=16` for Local, Random, and Learned.
- **Zone 3 (graduated cache):** older causal tokens admitted by a routing rule, with `k_max=32` token slots. The `admission_span=1` policy admits an anchor and its following token, so at most 16 anchors plus their successors fit in that budget.
- **Dense:** `w_nursery=128`, `k_max=0`; all causal context fits in the nursery at sequence length 128.
- **Local:** 16-token nursery, no Zone 3.
- **Random:** 16-token nursery plus a random-priority Zone 3.
- **Learned:** same cache budget as Random, with predictive EMA scores and target-key anchor BCE.

## Why the `lambda_dual` Hinge Was Inactive Here

In the general MLX model loss, `lagrangian_loss` is added when the model is called with labels. But this Stage 2A trainer uses a custom objective in `train_arm`: masked language-model CE plus router BCE for Learned. It calls the model without labels and does not add `aux["lagrangian_loss"]`, so the hinge did not participate in these Stage 2A updates.

Also, `lambda_dual` is currently a fixed Python float initialized from config, not a dual variable with an ascent update. The measured `router_activation_rate` is a soft threshold rate, not the exact occupied Zone 3 cache fraction. The hard top-k/span mask already enforces the configured slot budget. Therefore the hinge’s inactivity does not explain this run’s Learned failure.

## Gradient Finding and STE Pilot

The hard attention mask is detached from gradients. The existing `route_mask` straight-through expression only feeds the activation-rate metric/hinge, not the attention mask. The Stage 2A custom loss omitted that hinge as noted above. Thus task CE originally had no gradient path to router scores or `tau`; anchor BCE was the only direct router supervision.

I added an optional hard-forward/soft-backward attention-weight surrogate. The regression test confirms that it preserves the forward logits within `1e-6`; without it, task-CE gradients to router `B` and `tau` are below `1e-7`, and with it both are nonzero. But the matched seed-42, 8,000-step pilot reached 8.42% graduated accuracy versus 8.55% for the original Learned run, with essentially unchanged pair retention. The tested STE is therefore not a fix and should not be expanded to more seeds in its current form.

## Recommended Next Step

Keep the BOS attention mask and Dense/Random controls fixed. Change the Learned router’s training target from “retain this annotated key” to “admit tokens that the successful dense reader actually uses for the query.” A controlled next experiment is dense-reader attention-mass distillation on graduated queries, followed by hard Zone 3 training, while preserving the same three seeds and 10,000-example holdout. Proceed to metadata-free Stage 2B only after that read-aware Learned arm clears the existing accuracy and retention gate.

## Artifacts and Checks

- Combined three-seed metrics: `from_scratch_130m/metrics/zoology_mqar_bos_masked_sink0_combined/zoology_mqar_stage2a_combined_summary.json`
- Dense BOS mask run: `from_scratch_130m/metrics/zoology_mqar_dense_bos_attn_masked/`
- Three-seed Local/Random/Learned runs: `from_scratch_130m/metrics/zoology_mqar_bos_masked_sink0_seed42/` and `from_scratch_130m/metrics/zoology_mqar_bos_masked_sink0_seeds43_44/`
- Attention-use diagnostic: `from_scratch_130m/metrics/zoology_mqar_attention_use_mlx/attention_use.json`
- Dense-context ablations: `from_scratch_130m/metrics/zoology_mqar_attention_use_mlx/context_ablation_seed{42,43,44}.json`
- CE-STE pilot: `from_scratch_130m/metrics/zoology_mqar_learned_ce_ste_seed42/`
- MLX model regression file: 21 passed.
