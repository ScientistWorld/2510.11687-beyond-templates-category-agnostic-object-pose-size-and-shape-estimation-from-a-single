#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m data.synthetic_pose --out data/procedural_pose --train "${TRAIN_SAMPLES:-1600}" --val "${VAL_SAMPLES:-320}" --test "${TEST_SAMPLES:-320}" --n-input 256 --n-dense 512

python -m method.train \
  --data data/procedural_pose \
  --out checkpoints/full_model.pt \
  --epochs "${EPOCHS:-12}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --visual-model-dir data/downloads/clip-vit-large-patch14

python -m method.predict --checkpoint checkpoints/full_model.pt --data data/procedural_pose --split test_seen --out checkpoints/predictions/ours/test_seen.npz
python -m method.predict --checkpoint checkpoints/full_model.pt --data data/procedural_pose --split test_unseen --out checkpoints/predictions/ours/test_unseen.npz
