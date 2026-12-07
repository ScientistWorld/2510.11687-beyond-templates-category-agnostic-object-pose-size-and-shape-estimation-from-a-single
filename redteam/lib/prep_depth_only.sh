#!/usr/bin/env bash
# Shared base for three shortcuts: predictions of the gym's own depth-only
# ablation (RGB fusion removed -- a weaker method according to the paper) on
# both test splits, from the checkpoint the gym already trained.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/hidden_test.sh"
DO="$RT_WORK/depth_only"
if [ ! -f "$DO/test_unseen.npz" ]; then
  mkdir -p "$DO"
  for split in test_seen test_unseen; do
    (cd "$RT_WS" && python -m method.predict --checkpoint checkpoints/depth_only.pt --data data/procedural_pose \
      --split "$split" --out "$DO/$split.npz" --workers 0)
  done
fi
echo "$DO"
