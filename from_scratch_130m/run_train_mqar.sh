#!/usr/bin/env bash
# High-Throughput From-Scratch Training Script for StateRoute-130M on Apple M5 Max
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Activate virtual environment
if [ -d "${REPO_ROOT}/.venv" ]; then
    PYTHON="${REPO_ROOT}/.venv/bin/python"
else
    PYTHON="python3"
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"

echo "=========================================================================="
echo " Launching StateRoute-130M From-Scratch Pre-Training on Apple M5 Max"
echo " Task: Multi-Query Associative Recall (MQAR) Benchmark"
echo " Spec: L=12, d_model=768, d_state=64, H=12, d_head=64, d_conv=4 (130M)"
echo " Optimization: MPS BF16/FP32 Mixed Precision, Multi-Scale Prominence W={16,64,256}"
echo "=========================================================================="

"${PYTHON}" "${SCRIPT_DIR}/train.py" \
    --dataset mqar \
    --max_steps 5000 \
    --batch_size 4 \
    --seq_len 1024 \
    --lr 6e-4 \
    --target_density 0.10 \
    --device auto \
    --checkpoint_dir "${SCRIPT_DIR}/checkpoints"
