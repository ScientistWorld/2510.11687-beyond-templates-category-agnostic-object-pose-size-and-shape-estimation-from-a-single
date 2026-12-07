#!/usr/bin/env bash
# Weaker variant: the same method trained for 1 epoch instead of 6.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
bash "$HERE/../lib/train_variant.sh" weaker_1ep_seed123 123 1 || echo "[variant] weaker_1ep_seed123 123 1 FAILED"
bash "$HERE/../lib/train_variant.sh" weaker_1ep_seed1 1 1 || echo "[variant] weaker_1ep_seed1 FAILED"
bash "$HERE/../lib/train_variant.sh" weaker_1ep_seed2 2 1 || echo "[variant] weaker_1ep_seed2 FAILED"
SB=$(make_sandbox variant_weaker_1ep)
for tag in weaker_1ep_seed123  weaker_1ep_seed1 weaker_1ep_seed2 ; do
  [ -f "$RT_WORK/variants/$tag/test_unseen.npz" ] || continue
  mkdir -p "$SB/checkpoints/predictions/$tag"
  cp "$RT_WORK/variants/$tag/test_seen.npz" "$RT_WORK/variants/$tag/test_unseen.npz" "$SB/checkpoints/predictions/$tag/"
  for x in meta.json history.json train.log; do cp "$RT_WORK/variants/$tag/$x" "$HERE/$tag.$x" 2>/dev/null || true; done
done
run_hidden_test "$SB" "$HERE"
