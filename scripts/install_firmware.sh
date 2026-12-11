#!/bin/bash
# Installs the DPU + head firmware in /lib/firmware/xilinx/antena-dpu-head/ (Kria, with sudo).
#   sudo bash scripts/install_firmware.sh [~/antena-dpu-head_firmware.tgz]
# Then:  sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
set -euo pipefail
TGZ="${1:-${SUDO_USER:+/home/$SUDO_USER}/antena-dpu-head_firmware.tgz}"
[ -f "$TGZ" ] || { echo "Cannot find $TGZ (download it with scripts/fetch_assets.sh)"; exit 1; }
tar xzf "$TGZ" -C /lib/firmware/xilinx
ls -l /lib/firmware/xilinx/antena-dpu-head
xmutil listapps | grep -i antena || true
