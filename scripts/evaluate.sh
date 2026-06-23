#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PRED_ARGS=()
[ -e checkpoints/predictions/ours/test_seen.npz ] && PRED_ARGS+=(--prediction "ours:sope_seen_pose_shape:checkpoints/predictions/ours/test_seen.npz")
[ -e checkpoints/predictions/ours/test_unseen.npz ] && PRED_ARGS+=(--prediction "ours:objaverse_unseen_generalization:checkpoints/predictions/ours/test_unseen.npz")

if [ "${#PRED_ARGS[@]}" -eq 0 ]; then
  echo "No prediction artifacts found under checkpoints/predictions" >&2
  exit 1
fi

python -m eval.metrics "${PRED_ARGS[@]}" --out scoring/scores.json

ABLATION_ARGS=()
[ -e checkpoints/predictions/ours/test_seen.npz ] && ABLATION_ARGS+=(--prediction "ours:rope_ablation_constraints:checkpoints/predictions/ours/test_seen.npz")
[ -e checkpoints/predictions/depth_only/test_seen.npz ] && ABLATION_ARGS+=(--prediction "depth_only:rope_ablation_constraints:checkpoints/predictions/depth_only/test_seen.npz")
[ -e checkpoints/predictions/no_moe/test_seen.npz ] && ABLATION_ARGS+=(--prediction "no_moe:rope_ablation_constraints:checkpoints/predictions/no_moe/test_seen.npz")
[ -e checkpoints/predictions/no_shape_completion/test_seen.npz ] && ABLATION_ARGS+=(--prediction "no_shape_completion:rope_ablation_constraints:checkpoints/predictions/no_shape_completion/test_seen.npz")
if [ "${#ABLATION_ARGS[@]}" -gt 0 ]; then
  # Diagnostic ablation scores from the compact substitute. These are kept out
  # of scoring/scores.json because their ordering is not paper-consistent and
  # therefore should not be used for milestone or automated paper comparison.
  python -m eval.metrics "${ABLATION_ARGS[@]}" --out tmp/ablation_diagnostics.json
fi

BASELINE_ARGS=()
[ -e checkpoints/predictions/pca_baseline/test_seen.npz ] && BASELINE_ARGS+=(--prediction "pca_baseline:sope_seen_pose_shape:checkpoints/predictions/pca_baseline/test_seen.npz")
[ -e checkpoints/predictions/pca_baseline/test_unseen.npz ] && BASELINE_ARGS+=(--prediction "pca_baseline:objaverse_unseen_generalization:checkpoints/predictions/pca_baseline/test_unseen.npz")
if [ "${#BASELINE_ARGS[@]}" -gt 0 ]; then
  # Local sanity baseline; kept out of scoring/scores.json because it is not a
  # paper-reported method in reference.json.
  python -m eval.metrics "${BASELINE_ARGS[@]}" --out tmp/local_baselines.json
fi

python validate.py --compare
