#!/usr/bin/env bash
# OpenAI-Compatible Streaming API Server Launcher for StateRoute
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKSPACE"

MODEL_SCALE="${1:-9b}"
PORT="${2:-8000}"
HOST="${3:-127.0.0.1}"

echo "=========================================================="
echo " StateRoute OpenAI-Compatible API Server Launcher"
echo " Model: stateroute-$MODEL_SCALE | Port: $PORT | Host: $HOST"
echo " Endpoint: http://$HOST:$PORT/v1/chat/completions"
echo "=========================================================="

exec .venv/bin/python stateroute/serve/api_server.py \
    --host "$HOST" \
    --port "$PORT" \
    --model-scale "$MODEL_SCALE"
