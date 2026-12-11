#!/usr/bin/env bash
# Creates an isolated environment for MediaPipe on the Kria,
# separate from the PYNQ venv (so numpy is not broken if you later
# install VART/PYNQ-DPU on the same system).
set -euo pipefail

# If the pynq venv is active, leave it before running this:
#   deactivate

python3 -m venv ~/hand_demo_venv
source ~/hand_demo_venv/bin/activate

pip install --upgrade pip

# IMPORTANT: pin the exact mediapipe version.
# From some version on (~1.0.x) Google removed the legacy API
# (mp.solutions.*) used by services/mediapipe_hands.py. 0.10.14
# is the same minimum version used in the Jetson requirements
# and still ships the legacy API.
pip install mediapipe==0.10.14 opencv-python

# FastAPI + uvicorn (also listed in requirements-kria.txt)
pip install fastapi uvicorn

# Quick check:
python3 -c "import mediapipe as mp; print('mediapipe', mp.__version__); print('Legacy API available:', hasattr(mp, 'solutions'))"
