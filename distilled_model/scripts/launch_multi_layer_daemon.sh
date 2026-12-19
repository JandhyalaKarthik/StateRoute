#!/usr/bin/env bash
# Autonomous Multi-Layer Distillation Daemon with Caffeinate & Atomic Saves
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE"

MODEL_SCALE="${1:-9b}"
STEPS_PER_LAYER="${2:-50}"
EXTRA_ARGS="${@:3}"
LOG_FILE="checkpoints/distill_all_${MODEL_SCALE}.log"

mkdir -p checkpoints

echo "=========================================================="
echo " StateRoute Multi-Layer Autonomous Distillation Daemon"
echo " Scale: $MODEL_SCALE | Steps/Layer: $STEPS_PER_LAYER"
if [ -n "$EXTRA_ARGS" ]; then
    echo " Extra arguments: $EXTRA_ARGS"
fi
echo " Log file: $LOG_FILE"
echo "=========================================================="

echo "[Launcher] Starting multi-layer distillation daemon with caffeinate..."
nohup caffeinate -dimsu .venv/bin/python -u scripts/distill_all_layers.py \
    --model-scale "$MODEL_SCALE" \
    --steps-per-layer "$STEPS_PER_LAYER" \
    $EXTRA_ARGS \
    > "$LOG_FILE" 2>&1 &

DAEMON_PID=$!
echo "[Launcher] Multi-layer daemon running in background with PID: $DAEMON_PID"
echo "[Launcher] You can safely disconnect, close your laptop lid, or let the display sleep."
echo "[Launcher] Monitor real-time progress with: tail -f $LOG_FILE"
