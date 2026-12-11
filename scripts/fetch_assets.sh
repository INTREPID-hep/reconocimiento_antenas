#!/bin/bash
# Downloads from the release the large files that are NOT in git and puts them where the app expects them.
# Run it on the KRIA.
#   bash scripts/fetch_assets.sh [app_folder]          # default ~/antenas
# Change RELEASE_URL (or export it) to the URL of your repository release:
#   https://github.com/<USUARIO>/<REPO>/releases/download/<TAG>
set -euo pipefail
RELEASE_URL="${RELEASE_URL:-https://github.com/<USUARIO>/<REPO>/releases/download/v1.0}"
APP="${1:-$HOME/antenas}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
case "$RELEASE_URL" in *'<'*) echo "Edit RELEASE_URL (or export it) with the real release URL."; exit 1;; esac

get() { curl -fL --retry 3 -o "$TMP/$1" "$RELEASE_URL/$1"; }
get SHA256SUMS
for f in b4096_cnx_ft.xmodel antena-dpu-head_firmware.tgz; do
  echo "== $f"; get "$f"
done
( cd "$TMP" && sha256sum -c --ignore-missing SHA256SUMS )

mkdir -p "$APP/compiled/b4096_cnx_ft"
mv "$TMP/b4096_cnx_ft.xmodel" "$APP/compiled/b4096_cnx_ft/"
mv "$TMP/antena-dpu-head_firmware.tgz" "$HOME/"
echo "xmodel -> $APP/compiled/b4096_cnx_ft/"
echo "firmware -> ~/antena-dpu-head_firmware.tgz (install with: sudo bash scripts/install_firmware.sh)"
