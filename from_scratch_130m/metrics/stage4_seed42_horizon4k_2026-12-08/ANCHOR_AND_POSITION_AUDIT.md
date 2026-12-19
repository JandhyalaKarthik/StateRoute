# Seed 42 anchor-source and position-only routing audit

## Successor-span filler attribution

The prior dropped-value JSON counted token roles in Zone 3 but did not retain the selected anchor positions, so it could not distinguish a filler chosen as an anchor from a filler admitted as an anchor's successor. The diagnostic now records both on the same 10,000-sequence holdout, restricted to queries whose Layer-1 target value was dropped.

| Filler slot source | Slots | Share of 553,957 filler slots |
|---|---:|---:|
| Direct filler anchor | 272,989 | 49.28% |
| Successor of a filler anchor | 269,721 | 48.69% |
| Successor of a context-value anchor | 11,232 | 2.03% |
| Successor of a context-key or query-key anchor | 15 | 0.003% |

The selected anchors themselves were context values 203,851 times, filler 274,309 times, context keys 313 times, and query keys 15 times (counts across query rows). Thus, the specific hypothesis that context-value anchors create most filler occupancy through their successors is **not supported** here. Span-1 wastes many slots because filler anchors and their successors occupy them. A span-0/64-anchor evaluation could still be informative, but the proposed value-successor explanation is not its justification.

## Retained-versus-dropped oracle subgroup check

The budget-preserving forced-value intervention was rerun with subgroup metrics. It left the 144,970 already-retained target queries unchanged: accuracy stayed 95.7081% and candidate CE stayed 0.103076. On the 15,030 originally dropped queries, accuracy moved from 5.4491% to 98.7957% and CE from 4.36835 to 0.03698. The exact hit counts are 138,748 on the retained group plus 14,849 on the restored group, totaling 153,597 (`95.998125%`). The 98.80% restored-subset accuracy is directly observed; it does not imply an improvement on already-retained queries.

This is a query-aware oracle intervention, and it shows that restoring the missing value is enough for the dropped subset on this holdout. It does not show that filler eviction improved predictions on retained queries.

## Fixed-prefix control exposes a Zoology MQAR layout shortcut

The local Zoology generator lays all 16 key/value pairs in positions 0–31 and places queries afterward. This creates a strong positional shortcut for any router on this task. I evaluated the same adapted 4K Seed-42 checkpoint with a metadata-free policy that keeps positions 0–63 plus the causal 64-token local window. Its maximum budget is the same 128 KV slots as the `64 + 64` learned route. It does not inspect token content, `B_t`, or KV metadata.

| Policy on the same 4K adapted checkpoint and 10K holdout | Candidate accuracy | Candidate CE | Exact match | Target-value retention |
|---|---:|---:|---:|---:|
| Full dense attention | 94.9519% | 0.137492 | 45.70% | 100% |
| Learned `B_t` route, 64+64, span 1 | 87.2294% | 0.503745 | 9.99% | 90.6063% overall; 90.1158% outside nursery |
| Fixed prefix 0–63 plus local 64 | 95.3256% | 0.113105 | 48.65% | 100% |

Against the learned `B_t` route, the fixed-prefix policy gained 8.0963 pp accuracy (paired sequence-bootstrap 95% CI `[7.9619, 8.2288]`), 38.66 pp exact match (CI `[37.6598, 39.65]`), and reduced CE by 0.39064 nats (CI `[-0.39878, -0.38261]`). On this synthetic layout, a fixed positional cache beats the learned write-time score at the same maximum KV budget.

The dense row above uses the **4K sparse-adapted checkpoint in dense-attention mode**. It is not the separately pretrained dense reference (96.0481% accuracy / 54.73% exact match). The fixed-prefix route's slight advantage over dense-attention mode reflects this checkpoint and holdout, not evidence that bounded attention beats the original dense model generally.

## Consequence for a frozen linear probe

A supervised linear probe trained on this generator to classify context KV positions against filler positions would have a severe position-label confound: the positive context always occupies positions 0–31. A position-only policy already retains every target value and reaches 95.33% on the held-out mappings. A good hidden-state probe result would therefore not establish that the representation learned content-based event semantics. I did not spend another run on that confounded probe.

The next discriminating probe should use a generator with randomized KV placement, keep queries and filler positions randomized independently, and compare hidden-state scoring with a position-only baseline on held-out mappings. For broader routing claims, include the fixed-prefix policy in the current Zoology comparison and use variable-placement MQAR or a real retrieval benchmark before attributing success to event detection.

## Artifacts

- [`dropped_value_anchor_source_seed700042.json`](dropped_value_anchor_source_seed700042.json): anchor roles and per-slot filler source counts.
- [`forced_value_retention_by_baseline_group_seed700042.json`](forced_value_retention_by_baseline_group_seed700042.json): unchanged retained group and restored dropped group metrics.
- [`fixed_prefix_64_window64_eval_seed700042.json`](fixed_prefix_64_window64_eval_seed700042.json): same-budget fixed-prefix full holdout metrics and paired intervals.
