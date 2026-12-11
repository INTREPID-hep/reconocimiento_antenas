#!/bin/bash
# Generates and compiles ALL the probes of probe_ops.py for the KV260 DPU.
# Run in the Vitis AI 2.5 container (conda activate vitis-ai-pytorch), in
# the folder where probe_ops.py, compile.sh and inspect_xmodel.py are:
#
#   bash probe_all.sh              # all
#   bash probe_all.sh cut5 se28    # only some
#
# Result: compiled/probe_<name>/probe_<name>.xmodel (+ meta.json)
# and one log per probe in probe_result/<name>.log.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p probe_result

if [ "$#" -gt 0 ]; then NAMES="$@"; else NAMES="$(python probe_ops.py --list)"; fi

for n in $NAMES; do
  LOG="probe_result/$n.log"
  : > "$LOG"
  echo "== $n"
  if ! python probe_ops.py --probe "$n" --mode calib --output-dir "probe_result/$n" >> "$LOG" 2>&1; then
    echo "   FAILED in calibration (see $LOG)"; continue
  fi
  if ! python probe_ops.py --probe "$n" --mode test --output-dir "probe_result/$n" >> "$LOG" 2>&1; then
    echo "   FAILED in export (see $LOG)"; continue
  fi
  if ! bash compile.sh "probe_result/$n" "probe_$n" >> "$LOG" 2>&1; then
    echo "   FAILED in compilation (see $LOG)"; continue
  fi
  # Summary: which subgraphs there are and where they go
  grep '^=== Subgrafo' "$LOG" | sed 's/^=== /   /'
done

echo
echo "Done. Copy to the Kria (from the PC):"
echo "  scp -r $HERE/compiled/probe_* <user>@<KRIA_IP>:~/antenas/compiled/"
