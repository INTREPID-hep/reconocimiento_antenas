#!/bin/bash
# Legacy: starts the app with the classifier on the CPU (ONNX Runtime), e.g. EfficientNetV2-S.
# It does not use the DPU: xmutil is not needed.
#   bash run_onnx.sh                              # models/efficientnet_v2_s/best.onnx
#   MODEL=models/other/best.onnx bash run_onnx.sh
# Variables: VENV, MODEL, ORT_THREADS (2), BATCH_SIZE (1), WINDOW_SIZE (3)
set -e
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/hand_demo_venv}"
export CLASSIFIER_BACKEND=onnx
export DEFAULT_MODEL_PATH="${MODEL:-models/efficientnet_v2_s/best.onnx}"
export ORT_THREADS="${ORT_THREADS:-2}"
# On the CPU each crop takes much longer than on the DPU: small batches and a short window
export DECOUPLE_VIDEO="${DECOUPLE_VIDEO:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export WINDOW_SIZE="${WINDOW_SIZE:-3}"
[ -f "$DEFAULT_MODEL_PATH" ] || { echo "Missing $DEFAULT_MODEL_PATH (copy best.onnx and class_names.json there)"; exit 1; }
exec sudo -E "$VENV/bin/python" main.py
