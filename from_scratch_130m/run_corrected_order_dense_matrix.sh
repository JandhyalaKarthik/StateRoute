#!/usr/bin/env bash
set -euo pipefail

# Matched dense MQAR matrix: SSM-output-off vs. active SSM, seeds 42/43/44.
# Shared Transformer weights are checksum-verified by run_zoology_mqar_mlx.py.
# Branch statistics are recorded at every 500-step validation, including 500
# and 8,000. Each arm is evaluated on the same fresh holdout seed for its pair.

ROOT="${MATRIX_ROOT:-from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_2026-12-06}"
PYTHON=".venv/bin/python"
TRAINER="from_scratch_130m/run_zoology_mqar_mlx.py"

for seed in 42 43 44; do
  eval_seed=$((700000 + seed))
  for arm in ssmoff active_ssm; do
    if [[ "$arm" == "ssmoff" ]]; then
      ssm_output_scale=0
    else
      ssm_output_scale=1
    fi

    out_dir="$ROOT/seed${seed}_${arm}"
    mkdir -p "$out_dir"

    summary=$(find "$out_dir" -maxdepth 1 -type f -name '*_summary.json' | head -n 1)
    holdout="$out_dir/holdout_10k_seed${eval_seed}.json"
    if [[ -n "$summary" && -f "$holdout" ]]; then
      echo "Already complete: $out_dir"
      continue
    fi
    if find "$out_dir" -mindepth 1 -maxdepth 1 -type f -print -quit | grep -q .; then
      echo "Incomplete or conflicting artifacts in $out_dir; refusing to overwrite." >&2
      exit 1
    fi

    caffeinate -is "$PYTHON" "$TRAINER" \
      --architecture stateroute_dense_rope \
      --steps 8000 \
      --batch-size 64 \
      --eval-every 500 \
      --checkpoint-every 1000 \
      --val-examples 32 \
      --learning-rate 0.002 \
      --warmup-steps 300 \
      --weight-decay 0 \
      --seed "$seed" \
      --model-seed "$seed" \
      --data-seed "$seed" \
      --vocab-size 2048 \
      --task-vocab-size 2048 \
      --filler-vocab-size 2048 \
      --seq-len 1024 \
      --num-kv-pairs 16 \
      --power-a 1.0 \
      --untied-output \
      --grad-clip-norm 1.0 \
      --lr-schedule cosine \
      --graduated-w-sink 0 \
      --graduated-w-nursery 16 \
      --ssm-output-scale "$ssm_output_scale" \
      --ssm-scale-init 0.1 \
      --attention-gate-mode identity \
      --post-scan-rmsnorm \
      --init-from-plain-rope \
      --capture-branch-stats \
      --output-dir "$out_dir" 2>&1 | tee "$out_dir/train.log"

    checkpoint=$(find "$out_dir" -maxdepth 1 -type f -name '*.safetensors' ! -name '*.step*.safetensors' | head -n 1)
    if [[ -z "$checkpoint" ]]; then
      echo "No final checkpoint found in $out_dir" >&2
      exit 1
    fi

    caffeinate -is "$PYTHON" "$TRAINER" \
      --architecture stateroute_dense_rope \
      --checkpoint "$checkpoint" \
      --eval-examples 10000 \
      --batch-size 250 \
      --eval-seed "$eval_seed" \
      --vocab-size 2048 \
      --task-vocab-size 2048 \
      --filler-vocab-size 2048 \
      --seq-len 1024 \
      --num-kv-pairs 16 \
      --power-a 1.0 \
      --untied-output \
      --ssm-output-scale "$ssm_output_scale" \
      --ssm-scale-init 0.1 \
      --attention-gate-mode identity \
      --post-scan-rmsnorm \
      --eval-output "$out_dir/holdout_10k_seed${eval_seed}.json" \
      --eval-outcomes-output "$out_dir/holdout_10k_seed${eval_seed}_outcomes.json" \
      2>&1 | tee "$out_dir/holdout.log"
  done

  python3 - "$ROOT/seed${seed}_ssmoff" "$ROOT/seed${seed}_active_ssm" <<'PY'
import json
import sys
from pathlib import Path

off_dir, active_dir = map(Path, sys.argv[1:])
off_manifest = next(off_dir.glob("*_init.json"))
active_manifest = next(active_dir.glob("*_init.json"))
off_hash = json.loads(off_manifest.read_text())["shared_parameter_sha256"]
active_hash = json.loads(active_manifest.read_text())["shared_parameter_sha256"]
if off_hash != active_hash:
    raise SystemExit(
        f"Matched-init checksum mismatch: SSM-off {off_hash}, active {active_hash}"
    )
print(f"seed-pair {off_dir.name.removeprefix('seed')}: shared init SHA-256 {off_hash}")
PY
done
