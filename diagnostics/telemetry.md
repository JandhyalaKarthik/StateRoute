# Router and cache telemetry

The model reports router activity and cache occupancy as different metrics.
They have different numerators and denominators, so neither should be called
only `density`.

| Field | Definition | Interpretation |
|---|---|---|
| `router_activation_rate` | Mean of the hard-forward STE route mask over the batch and sequence | Fraction of tokens that cross the router threshold. `target_density` is the upper-budget target for this rate. |
| `router_activation_rate_tensor` | Tensor form of the same rate | Retains the STE gradient and is used by the routing penalty. |
| `cache_capacity_utilization` | Mean active KV count per row divided by `min(tokens_seen, w_sink + w_nursery + k_max)` | Fraction of the cache's current theoretical token capacity in use. |
| `active_history_fraction` | Mean active KV count per row divided by `tokens_seen` | Fraction of all observed history currently retained in the active cache. It can shrink as context grows even when the cache remains near capacity. |
| `active_token_count_mean` | Mean active KV count across rows | The actual number of keys available to attention, averaged over the batch. |

Training auxiliary output contains the router activation rate. Cache-enabled
PyTorch prefill reports both groups, while one-token decode reports cache
capacity utilization and active-history fraction. This applies to both shared
and 130M PyTorch blocks. MLX currently reports the router activation rate and
does not expose an incremental cache telemetry path.

During one-token decode, the query length is one while the active cache may
contain many keys. Dividing active-key count by that query length would not be
a fraction and can exceed 100%. The history fraction uses `tokens_seen`; cache
capacity utilization uses the current bounded capacity. Compare the training
target only with `router_activation_rate`.

The MLX trainer records `train_batch_router_activation_rate` and
`val_router_activation_rate` in its optional metrics CSV and includes the
validation rate in each validation log line. These are averages across model
layers, matching the interpretation of the 130M PyTorch training log.

Historical JSON snapshots under `distilled_model/checkpoints/` still use the
old key `density`. Their paired `violation` field confirms that it was the
router activation rate minus the 0.10 target; it does not describe cache
capacity or history retention.
