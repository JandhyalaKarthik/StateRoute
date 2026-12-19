#!/usr/bin/env bash
# Autonomous Background Distillation Launcher with Sleep Inhibition & Resilient Checkpointing
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE"

MODEL_SCALE="${1:-9b}"
STEPS="${2:-500}"
EXTRA_ARGS="${@:3}"
LOG_FILE="checkpoints/distill_${MODEL_SCALE}.log"

mkdir -p checkpoints

echo "=========================================================="
echo " StateRoute Autonomous Distillation Daemon Launcher"
echo " Scale: $MODEL_SCALE | Target Steps: $STEPS"
if [ -n "$EXTRA_ARGS" ]; then
    echo " Extra arguments: $EXTRA_ARGS"
fi
echo " Log file: $LOG_FILE"
echo "=========================================================="

# Launch python script under caffeinate to prevent sleep
# caffeinate -dimsu keeps display, idle, disk, and system awake
echo "[Launcher] Starting training daemon with caffeinate..."
nohup caffeinate -dimsu .venv/bin/python scripts/run_distillation.py \
    --model-scale "$MODEL_SCALE" \
    --steps "$STEPS" \
    $EXTRA_ARGS \
    > "$LOG_FILE" 2>&1 &

DAEMON_PID=$!
echo "[Launcher] Daemon running in background with PID: $DAEMON_PID"
echo "[Launcher] You can safely disconnect or put the display to sleep."
echo "[Launcher] Monitor progress with: tail -f $LOG_FILE"
