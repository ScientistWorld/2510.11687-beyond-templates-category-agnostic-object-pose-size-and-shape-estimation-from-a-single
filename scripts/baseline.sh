#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

[ -e data/procedural_pose/test_seen.npz ] || python -m data.synthetic_pose --out data/procedural_pose --train "${TRAIN_SAMPLES:-1600}" --val "${VAL_SAMPLES:-320}" --test "${TEST_SAMPLES:-320}" --n-input 256 --n-dense 512
python -m baseline.pca_baseline --data data/procedural_pose --split test_seen --out checkpoints/predictions/pca_baseline/test_seen.npz
python -m baseline.pca_baseline --data data/procedural_pose --split test_unseen --out checkpoints/predictions/pca_baseline/test_unseen.npz
