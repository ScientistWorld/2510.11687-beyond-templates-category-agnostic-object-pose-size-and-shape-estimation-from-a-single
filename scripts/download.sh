#!/usr/bin/env bash
# Estimated download size: optional CLIP-L/14 weights ~1.7 GB; RADIOv2.5-L ~1.1 GB if enabled manually.
# Dataset for the default reproduction is generated locally and is tracked/reproducible from data/synthetic_pose.py.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/clip-vit-large-patch14 ]; then
  huggingface-cli download openai/clip-vit-large-patch14 --local-dir data/downloads/clip-vit-large-patch14
fi

# Verified reachable on 2026-06-23; not required by the default scaled job because CLIP is used as the
# paper-supported visual-backbone substitute. Uncomment to use RADIO weights in future extensions.
# [ -e data/downloads/radio-v2.5-l_half.pth.tar ] || wget -O data/downloads/radio-v2.5-l_half.pth.tar \
#   "https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-l_half.pth.tar?download=true"
