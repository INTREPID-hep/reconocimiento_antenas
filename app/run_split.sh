#!/bin/bash
# Legacy: starts the app with the SPLIT network: extractor (ResNet + 64 values) on the CPU and 64->32->5 head on the FPGA (via PYNQ).
# Before that, in ANOTHER terminal, start the head:
#   cd ~/fpga_head && sudo bash -c 'source /etc/profile.d/pynq_venv.sh && python3 head_server.py --bit antena_head.bit'
# Without the FPGA (same head in numpy, for comparison):  HEAD_MODE=cpu bash run_split.sh
#   bash run_split.sh                       # models/split_r50/embed.onnx
#   MODEL=models/other/embed.onnx bash run_split.sh
# Variables: VENV, MODEL, HEAD_MODE (fpga|cpu), HEAD_URL, ORT_THREADS (2), BATCH_SIZE (1), WINDOW_SIZE (3)
set -e
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/hand_demo_venv}"
export CLASSIFIER_BACKEND=split
export DEFAULT_MODEL_PATH="${MODEL:-models/split_r50/embed.onnx}"
export HEAD_MODE="${HEAD_MODE:-fpga}"
export ORT_THREADS="${ORT_THREADS:-2}"
export DECOUPLE_VIDEO="${DECOUPLE_VIDEO:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export WINDOW_SIZE="${WINDOW_SIZE:-3}"
[ -f "$DEFAULT_MODEL_PATH" ] || { echo "Missing $DEFAULT_MODEL_PATH (copy embed.onnx, class_names.json and head_weights.npz there)"; exit 1; }
exec sudo -E "$VENV/bin/python" main.py
