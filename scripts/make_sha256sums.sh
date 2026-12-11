#!/bin/bash
# For whoever publishes the release: generates SHA256SUMS of the files in a folder.
#   cd folder_with_the_assets && bash /path/to/repo/scripts/make_sha256sums.sh
sha256sum -- * | grep -v SHA256SUMS | tee SHA256SUMS
