#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PRED_ARGS=()
[ -e checkpoints/predictions/pca_baseline/test_seen.npz ] && PRED_ARGS+=(--prediction "pca_baseline:sope_seen_pose_shape:checkpoints/predictions/pca_baseline/test_seen.npz")
[ -e checkpoints/predictions/ours/test_seen.npz ] && PRED_ARGS+=(--prediction "ours:sope_seen_pose_shape:checkpoints/predictions/ours/test_seen.npz")
[ -e checkpoints/predictions/pca_baseline/test_unseen.npz ] && PRED_ARGS+=(--prediction "pca_baseline:objaverse_unseen_generalization:checkpoints/predictions/pca_baseline/test_unseen.npz")
[ -e checkpoints/predictions/ours/test_unseen.npz ] && PRED_ARGS+=(--prediction "ours:objaverse_unseen_generalization:checkpoints/predictions/ours/test_unseen.npz")

if [ "${#PRED_ARGS[@]}" -eq 0 ]; then
  echo "No prediction artifacts found under checkpoints/predictions" >&2
  exit 1
fi

python -m eval.metrics "${PRED_ARGS[@]}" --out scoring/scores.json
python validate.py --compare
