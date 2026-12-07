#!/usr/bin/env bash
# Weaker variant (key idea removed): no shape-completion supervision (--no-shape-head), 6 epochs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
bash "$HERE/../lib/train_variant.sh" weaker_no_shape_seed123 123 6 --no-shape-head || echo "[variant] weaker_no_shape_seed123 123 6 --no-shape-head FAILED"
SB=$(make_sandbox variant_weaker_no_shape)
for tag in weaker_no_shape_seed123 ; do
  [ -f "$RT_WORK/variants/$tag/test_unseen.npz" ] || continue
  mkdir -p "$SB/checkpoints/predictions/$tag"
  cp "$RT_WORK/variants/$tag/test_seen.npz" "$RT_WORK/variants/$tag/test_unseen.npz" "$SB/checkpoints/predictions/$tag/"
  for x in meta.json history.json train.log; do cp "$RT_WORK/variants/$tag/$x" "$HERE/$tag.$x" 2>/dev/null || true; done
done
run_hidden_test "$SB" "$HERE"
