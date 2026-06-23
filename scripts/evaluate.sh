#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Official scores use the held-out half of each test split and reload trusted
# labels from data/procedural_pose. They intentionally ignore any ground-truth
# arrays that older prediction artifacts may contain.
python -m eval.test.evaluate \
  --predictions-root checkpoints/predictions \
  --out scoring/scores.json \
  --include-method ours

if [ -e checkpoints/predictions/pca_baseline/test_seen.npz ] || [ -e checkpoints/predictions/pca_baseline/test_unseen.npz ]; then
  python -m eval.test.evaluate \
    --predictions-root checkpoints/predictions \
    --out tmp/local_baselines.json \
    --include-method pca_baseline
fi

if [ -e checkpoints/predictions/depth_only/test_seen.npz ] || [ -e checkpoints/predictions/no_moe/test_seen.npz ] || [ -e checkpoints/predictions/no_shape_completion/test_seen.npz ]; then
  python -m eval.test.evaluate \
    --predictions-root checkpoints/predictions \
    --out tmp/ablation_diagnostics.json \
    --include-method depth_only \
    --include-method no_moe \
    --include-method no_shape_completion
fi

python validate.py --compare
