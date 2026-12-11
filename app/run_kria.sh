#!/bin/bash
# Legacy: starts the full app on the Kria with a whole model on the DPU (camera + MediaPipe + DPU classifier).
#   bash run_kria.sh
# Variables: VENV (default ~/hand_demo_venv)
set -e
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/hand_demo_venv}"
APP=kv260-benchmark-b4096   # DPU B4096: the xmodel is compiled for this one

# The venv must see the system xir/vart (they live in /usr/lib/python3/dist-packages)
if grep -q "include-system-site-packages = false" "$VENV/pyvenv.cfg"; then
    echo "[run] enabling system-site-packages in $VENV (for xir/vart)"
    sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' "$VENV/pyvenv.cfg"
fi

echo "[run] loading DPU app $APP"
sudo xmutil unloadapp || true
sudo xmutil loadapp "$APP"

# Video at camera speed; MediaPipe and the classifier run in another thread
export DECOUPLE_VIDEO="${DECOUPLE_VIDEO:-1}"
# Model: the ResNet50 if compiled (or whatever you set in DEFAULT_MODEL_PATH)
if [ -z "$DEFAULT_MODEL_PATH" ] && [ -f compiled/b4096_r50/b4096_r50.xmodel ]; then
    export DEFAULT_MODEL_PATH=compiled/b4096_r50/b4096_r50.xmodel
fi

echo "[run] starting on the port from .env (APP_PORT)"
# sudo: the DPU needs root (same as with the tests). The venv python is used.
exec sudo -E "$VENV/bin/python" main.py
