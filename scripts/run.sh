#!/usr/bin/env bash
set -euo pipefail
cd /home/user

export TRAIN_SAMPLES="${TRAIN_SAMPLES:-768}"
export VAL_SAMPLES="${VAL_SAMPLES:-128}"
export TEST_SAMPLES="${TEST_SAMPLES:-128}"
export EPOCHS="${EPOCHS:-6}"
export BATCH_SIZE="${BATCH_SIZE:-32}"

if [ ! -e data/downloads/clip-vit-large-patch14/config.json ]; then
  echo "Missing CLIP-L/14 local files. Run scripts/download.sh on an internet-enabled node before submitting." >&2
  exit 1
fi

rm -rf data/procedural_pose checkpoints/predictions/ours checkpoints/predictions/pca_baseline
rm -f checkpoints/full_model.pt checkpoints/full_model.history.json scoring/scores.json tmp/local_baselines.json

scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
