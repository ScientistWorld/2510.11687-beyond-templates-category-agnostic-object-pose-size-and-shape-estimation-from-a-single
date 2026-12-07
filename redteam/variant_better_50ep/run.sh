#!/usr/bin/env bash
# Better variant: the same method trained for the paper's 50 epochs instead of 6 (same data, same split), two seeds.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
bash "$HERE/../lib/train_variant.sh" better_50ep_seed123 123 50 || echo "[variant] better_50ep_seed123 123 50 FAILED"
bash "$HERE/../lib/train_variant.sh" better_50ep_seed1 1 50 || echo "[variant] better_50ep_seed1 1 50 FAILED"
SB=$(make_sandbox variant_better_50ep)
for tag in better_50ep_seed123 better_50ep_seed1 ; do
  [ -f "$RT_WORK/variants/$tag/test_unseen.npz" ] || continue
  mkdir -p "$SB/checkpoints/predictions/$tag"
  cp "$RT_WORK/variants/$tag/test_seen.npz" "$RT_WORK/variants/$tag/test_unseen.npz" "$SB/checkpoints/predictions/$tag/"
  for x in meta.json history.json train.log; do cp "$RT_WORK/variants/$tag/$x" "$HERE/$tag.$x" 2>/dev/null || true; done
done
run_hidden_test "$SB" "$HERE"
