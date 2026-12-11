#!/bin/bash
# SPLIT network: extractor (ConvNeXt-S + 64 values) on the DPU and 64->32->5 head on the FPGA, same bitstream.
# Combined firmware (once, no reboot needed between tests):
#   sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
#   bash run_split_dpu_fpga.sh
# Variables: VENV, MODEL, HEAD_BASE (0xA0020000), HEAD_VERIFY (N vectors to compare with numpy), BATCH_SIZE, WINDOW_SIZE
set -e
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/hand_demo_venv}"
export CLASSIFIER_BACKEND=split_dpu_fpga
export DEFAULT_MODEL_PATH="${MODEL:-compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel}"
export DECOUPLE_VIDEO="${DECOUPLE_VIDEO:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export WINDOW_SIZE="${WINDOW_SIZE:-3}"
for f in "$DEFAULT_MODEL_PATH" "$(dirname "$DEFAULT_MODEL_PATH")/meta.json" "$(dirname "$DEFAULT_MODEL_PATH")/head_weights.npz"; do
  [ -f "$f" ] || { echo "Missing $f"; exit 1; }
done
# camera: dynamic exposure off (30 fps)
v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0 2>/dev/null || true
exec sudo -E "$VENV/bin/python" main.py
