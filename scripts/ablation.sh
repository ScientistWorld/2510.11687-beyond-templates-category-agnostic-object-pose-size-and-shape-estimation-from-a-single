#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

[ -e data/procedural_pose/test_seen.npz ] || python -m data.synthetic_pose --out data/procedural_pose --train "${TRAIN_SAMPLES:-768}" --val "${VAL_SAMPLES:-128}" --test "${TEST_SAMPLES:-128}" --n-input 256 --n-dense 512

ABLATION_EPOCHS="${ABLATION_EPOCHS:-4}"
ABLATION_BATCH_SIZE="${BATCH_SIZE:-32}"

python -m method.train \
  --data data/procedural_pose \
  --out checkpoints/depth_only.pt \
  --epochs "$ABLATION_EPOCHS" \
  --batch-size "$ABLATION_BATCH_SIZE" \
  --visual-model-dir data/downloads/clip-vit-large-patch14 \
  --no-rgb
python -m method.predict --checkpoint checkpoints/depth_only.pt --data data/procedural_pose --split test_seen --out checkpoints/predictions/depth_only/test_seen.npz

python -m method.train \
  --data data/procedural_pose \
  --out checkpoints/no_moe.pt \
  --epochs "$ABLATION_EPOCHS" \
  --batch-size "$ABLATION_BATCH_SIZE" \
  --visual-model-dir data/downloads/clip-vit-large-patch14 \
  --no-moe
python -m method.predict --checkpoint checkpoints/no_moe.pt --data data/procedural_pose --split test_seen --out checkpoints/predictions/no_moe/test_seen.npz

python -m method.train \
  --data data/procedural_pose \
  --out checkpoints/no_shape_completion.pt \
  --epochs "$ABLATION_EPOCHS" \
  --batch-size "$ABLATION_BATCH_SIZE" \
  --visual-model-dir data/downloads/clip-vit-large-patch14 \
  --no-shape-head
python -m method.predict --checkpoint checkpoints/no_shape_completion.pt --data data/procedural_pose --split test_seen --out checkpoints/predictions/no_shape_completion/test_seen.npz
