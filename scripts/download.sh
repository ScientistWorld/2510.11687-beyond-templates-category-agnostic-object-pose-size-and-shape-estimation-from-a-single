#!/usr/bin/env bash
# Fetches every external artifact (needs internet; run on a login node, not inside a job).
# Estimated download size: CLIP ViT-L/14 weights ~1.7 GB.
# The benchmark data itself is generated locally by scripts/make_data.sh (public splits)
# and the public test inputs are tracked in git under data/test_inputs/.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -f data/downloads/clip-vit-large-patch14/config.json ]; then
  huggingface-cli download openai/clip-vit-large-patch14 --local-dir data/downloads/clip-vit-large-patch14
fi
