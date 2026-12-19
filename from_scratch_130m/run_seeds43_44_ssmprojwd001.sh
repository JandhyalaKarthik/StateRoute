#!/usr/bin/env bash
set -euo pipefail

# Matched selective SSM-projection weight-decay replication (wd=0.01) for Seeds 43 & 44.
# Compares step-0 shared_parameter_sha256 against the saved no-decay baselines.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

if ! pmset -g batt | grep -q "AC Power"; then
  echo "ERROR: Mac is not on AC Power. Reconnect AC before launching 8K Metal runs." >&2
  exit 1
fi

BASE_ROOT="${BASE_ROOT:-from_scratch_130m/metrics/zoology_mqar_corrected_order_3seed_matched_dense_restart1_2026-12-06}"
OUT_ROOT="${OUT_ROOT:-from_scratch_130m/metrics/zoology_mqar_seeds43_44_ssmprojwd001_2026-12-07}"
PYTHON=".venv/bin/python"
TRAINER="from_scratch_130m/run_zoology_mqar_mlx.py"

for seed in 43 44; do
  eval_seed=$((700000 + seed))
  out_dir="$OUT_ROOT/seed${seed}_active_ssm"
  base_dir="$BASE_ROOT/seed${seed}_active_ssm"
  mkdir -p "$out_dir"

  summary=$(find "$out_dir" -maxdepth 1 -type f -name '*_summary.json' | head -n 1 || true)
  holdout="$out_dir/holdout_10k_seed${eval_seed}.json"
  if [[ -n "$summary" && -f "$holdout" ]]; then
    echo "Already complete: $out_dir"
    continue
  fi
  if find "$out_dir" -mindepth 1 -maxdepth 1 -type f -print -quit | grep -q .; then
    echo "Incomplete or conflicting artifacts in $out_dir; refusing to overwrite." >&2
    exit 1
  fi

  echo "=== [$(date)] Launching Seed ${seed} active_ssm (wd=0.01 on 10 SSM proj weights) ==="
  caffeinate -is "$PYTHON" "$TRAINER" \
    --architecture stateroute_dense_rope \
    --steps 8000 \
    --batch-size 64 \
    --eval-every 500 \
    --checkpoint-every 1000 \
    --extra-checkpoint-steps 500 \
    --val-examples 32 \
    --learning-rate 0.002 \
    --warmup-steps 300 \
    --weight-decay 0 \
    --ssm-projection-weight-decay 0.01 \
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
    --ssm-output-scale 1 \
    --ssm-scale-init 0.1 \
    --attention-gate-mode identity \
    --post-scan-rmsnorm \
    --init-from-plain-rope \
    --capture-branch-stats \
    --output-dir "$out_dir" 2>&1 | tee "$out_dir/train.log"

  # Verify SHA-256 shared-init parity and selective-decay parameter scope
  "$PYTHON" - "$base_dir" "$out_dir" <<'PY'
import json, sys
from pathlib import Path

base_dir, wd_dir = map(Path, sys.argv[1:])
base_init = json.loads(next(base_dir.glob("*_init.json")).read_text())
wd_init   = json.loads(next(wd_dir.glob("*_init.json")).read_text())

bh, wh = base_init["shared_parameter_sha256"], wd_init["shared_parameter_sha256"]
assert bh == wh, f"SHA-256 mismatch: base={bh} vs wd={wh}"

names = wd_init["selective_decay_parameter_names"]
count = wd_init["selective_decay_parameter_count"]
assert len(names) == 10 and count == 135168, f"Unexpected decay scope: {len(names)} tensors, {count} params"
bad = [n for n in names if any(k in n for k in ("bias", "A_log", "ssm_scale", "norm", "out_proj"))]
assert not bad, f"Unexpected decayed tensors: {bad}"
print(f"VERIFIED {wd_dir.name}: SHA-256={wh[:12]}... | {len(names)} tensors ({count:,} params)")
PY

  checkpoint=$(find "$out_dir" -maxdepth 1 -type f -name '*.safetensors' ! -name '*.step*.safetensors' | head -n 1)
  if [[ -z "$checkpoint" ]]; then
    echo "No final checkpoint found in $out_dir" >&2
    exit 1
  fi

  echo "=== [$(date)] Running 10K fresh holdout (seed ${eval_seed}) for Seed ${seed} ==="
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
    --ssm-output-scale 1 \
    --ssm-scale-init 0.1 \
    --attention-gate-mode identity \
    --post-scan-rmsnorm \
    --eval-output "$out_dir/holdout_10k_seed${eval_seed}.json" \
    --eval-outcomes-output "$out_dir/holdout_10k_seed${eval_seed}_outcomes.json" \
    2>&1 | tee "$out_dir/holdout.log"
done
