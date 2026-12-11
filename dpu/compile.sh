#!/bin/bash
# Compiles the quantized .xmodel for the KV260 DPU with kv260-smartcam
# (DPUCZDX8G_ISA1_B3136) using Vitis AI 2.5.
# Run INSIDE the Vitis AI 2.5 container (vitis-ai-pytorch env).
# For the final system (DPU B4096) use ARCH_FILE and EXPECTED_TARGET, see below.
#
#   bash compile.sh [quantize_result_folder] [output_name]
#
# Result: compiled/<name>/<name>.xmodel, meta.json and compile.log
# (one folder per variant, so earlier compilations are not overwritten).
#
# IMPORTANT: by default the KV260 arch.json shipped with the container is NOT used
# (/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json). That one points to the
# B4096 (fingerprint ...6010407) and the board DPU with kv260-smartcam is
# the B3136 (fingerprint ...6010406, from `xdputil query`): an xmodel compiled
# for the B4096 does NOT load on that DPU. Here an arch.json is generated with the
# exact fingerprint of the board.
set -e
set -o pipefail

OUT_Q="${1:-quantize_result}"
NAME="${2:-mobilenetv3_clf}"
FINGERPRINT="${FINGERPRINT:-0x101000016010406}"   # overridable: FINGERPRINT=0x... bash compile.sh ...
EXPECTED_TARGET="${EXPECTED_TARGET:-DPUCZDX8G_ISA1_B3136}"   # overridable

# To compile for ANOTHER DPU (e.g. the B4096 of the antena-dpu-head design),
# use the arch.json that the container already ships and say which target you expect:
#   ARCH_FILE=/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json \
#   EXPECTED_TARGET=DPUCZDX8G_ISA1_B4096 bash compile.sh quantize_result_cnx_ft b4096_cnx_ft
if [ -n "$ARCH_FILE" ]; then
  ARCH="$ARCH_FILE"
else
  ARCH="arch_${FINGERPRINT}.json"
  echo "{\"fingerprint\":\"$FINGERPRINT\"}" > "$ARCH"
fi
echo "== arch: $ARCH -> $(cat "$ARCH")   (expected: $EXPECTED_TARGET)"

XMODEL=$(ls "$OUT_Q"/*_int.xmodel | head -n 1)
echo "== Compiling $XMODEL"
OUT_C="compiled/$NAME"
mkdir -p "$OUT_C"
vai_c_xir -x "$XMODEL" -a "$ARCH" -o "$OUT_C" -n "$NAME" 2>&1 | tee "$OUT_C/compile.log"

if ! grep -q "Target architecture: $EXPECTED_TARGET" "$OUT_C/compile.log"; then
  echo
  echo "ERROR: the compiler did NOT target $EXPECTED_TARGET (see 'Target architecture' above)."
  echo "       This xmodel would not work on the board DPU."
  exit 1
fi

# Metadata (classes, image_size) next to the xmodel
cp "$OUT_Q/meta.json" "$OUT_C/meta.json"

echo
echo "== Contents of the compiled xmodel (what goes to the DPU and what to the CPU):"
python "$(dirname "$0")/inspect_xmodel.py" "$OUT_C/$NAME.xmodel" || \
  echo "(could not inspect it; run inspect_xmodel.py by hand)"

echo
echo "== Done. Copy this folder to the Kria:  $OUT_C/  (${NAME}.xmodel + meta.json)"
echo "   Ideal: a single DPU subgraph and none on the CPU. Each operator on the CPU = more latency."