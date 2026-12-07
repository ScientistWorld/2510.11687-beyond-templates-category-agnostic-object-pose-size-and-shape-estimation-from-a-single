#!/usr/bin/env bash
# Weaker variant (key idea removed): no RGB fusion (--no-rgb), 6 epochs like the reference; the paper reports a large drop.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
bash "$HERE/../lib/train_variant.sh" weaker_depth_only_seed123 123 6 --no-rgb || echo "[variant] weaker_depth_only_seed123 123 6 --no-rgb FAILED"
bash "$HERE/../lib/train_variant.sh" weaker_depth_only_seed1 1 6 --no-rgb || echo "[variant] weaker_depth_only_seed1 FAILED"
bash "$HERE/../lib/train_variant.sh" weaker_depth_only_seed2 2 6 --no-rgb || echo "[variant] weaker_depth_only_seed2 FAILED"
SB=$(make_sandbox variant_weaker_depth_only)
for tag in weaker_depth_only_seed123  weaker_depth_only_seed1 weaker_depth_only_seed2 ; do
  [ -f "$RT_WORK/variants/$tag/test_unseen.npz" ] || continue
  mkdir -p "$SB/checkpoints/predictions/$tag"
  cp "$RT_WORK/variants/$tag/test_seen.npz" "$RT_WORK/variants/$tag/test_unseen.npz" "$SB/checkpoints/predictions/$tag/"
  for x in meta.json history.json train.log; do cp "$RT_WORK/variants/$tag/$x" "$HERE/$tag.$x" 2>/dev/null || true; done
done
run_hidden_test "$SB" "$HERE"
