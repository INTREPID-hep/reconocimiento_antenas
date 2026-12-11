#!/bin/bash
# SPLIT network: extractor (ConvNeXt-S, 64 values) on the DPU and 64->32->5 head on the CPU (numpy).
# Needs a firmware with a DPU (the combined antena-dpu-head works; the head in the PL is simply not used):
#   sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
#   bash run_split_dpu.sh                       # compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel
# Variables: VENV, MODEL, BATCH_SIZE (1), WINDOW_SIZE (3)
set -e
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/hand_demo_venv}"
export CLASSIFIER_BACKEND=split_dpu
export DEFAULT_MODEL_PATH="${MODEL:-compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel}"
export DECOUPLE_VIDEO="${DECOUPLE_VIDEO:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export WINDOW_SIZE="${WINDOW_SIZE:-3}"
for f in "$DEFAULT_MODEL_PATH" "$(dirname "$DEFAULT_MODEL_PATH")/meta.json" "$(dirname "$DEFAULT_MODEL_PATH")/head_weights.npz"; do
  [ -f "$f" ] || { echo "Missing $f (copy the xmodel, meta.json and head_weights.npz into that folder)"; exit 1; }
done
v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0 2>/dev/null || true
exec sudo -E "$VENV/bin/python" main.py
