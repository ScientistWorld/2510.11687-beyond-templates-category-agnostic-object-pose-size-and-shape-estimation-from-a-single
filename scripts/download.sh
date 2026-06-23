#!/usr/bin/env bash
# Estimated download size: CLIP-L/14 weights ~1.7 GB.
# Dataset for the default reproduction is generated locally and is tracked/reproducible from data/synthetic_pose.py.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -f data/downloads/clip-vit-large-patch14/config.json ]; then
  huggingface-cli download openai/clip-vit-large-patch14 --local-dir data/downloads/clip-vit-large-patch14
fi
