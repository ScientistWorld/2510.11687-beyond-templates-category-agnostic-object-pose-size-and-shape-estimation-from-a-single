#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Official scores use the held-out half of each test split and reload trusted
# labels from data/procedural_pose. They intentionally ignore any ground-truth
# arrays that older prediction artifacts may contain. Every method directory
# under checkpoints/predictions is scored if it provides the expected artifacts.
python -m eval.test.evaluate \
  --predictions-root checkpoints/predictions \
  --out scoring/scores.json

python validate.py --compare
