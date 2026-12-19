#!/usr/bin/env bash
# Autonomous Streaming Benchmark Daemon with Caffeinate & Zero Memory Bloat
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE"

MODEL_SCALE="${1:-9b}"
STEPS="${2:-50}"
EXTRA_ARGS="${@:3}"
LOG_FILE="checkpoints/stream_benchmark_${MODEL_SCALE}.log"

mkdir -p checkpoints

echo "=========================================================="
echo " StateRoute Autonomous Streaming Benchmark Launcher"
echo " Scale: $MODEL_SCALE | Target Steps: $STEPS"
if [ -n "$EXTRA_ARGS" ]; then
    echo " Extra arguments: $EXTRA_ARGS"
fi
echo " Log file: $LOG_FILE"
echo "=========================================================="

echo "[Launcher] Starting streaming benchmark daemon with caffeinate..."
nohup caffeinate -dimsu .venv/bin/python -u scripts/run_streaming_benchmark.py \
    --model-scale "$MODEL_SCALE" \
    --steps "$STEPS" \
    $EXTRA_ARGS \
    > "$LOG_FILE" 2>&1 &

DAEMON_PID=$!
echo "[Launcher] Streaming daemon running in background with PID: $DAEMON_PID"
echo "[Launcher] You can safely disconnect, close your laptop lid, or let the display sleep."
echo "[Launcher] Monitor real-time progress with: tail -f $LOG_FILE"
