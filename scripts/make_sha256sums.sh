#!/bin/bash
# Generates SHA256SUMS of all the files of the assets folder (recursive).
#   cd antenas-kria_assets && bash /path/to/repo/scripts/make_sha256sums.sh
find . -type f ! -name SHA256SUMS -exec sha256sum {} + | sort -k2 | tee SHA256SUMS
