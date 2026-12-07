#!/usr/bin/env bash
# Seed spread of the gym's reference method (method/ unchanged, 6 epochs, batch 32, 768 train) — seed 123 is the gym's own seed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
bash "$HERE/../lib/train_variant.sh" ref_seed123 123 6 || echo "[variant] ref_seed123 123 6 FAILED"
bash "$HERE/../lib/train_variant.sh" ref_seed1 1 6 || echo "[variant] ref_seed1 1 6 FAILED"
bash "$HERE/../lib/train_variant.sh" ref_seed2 2 6 || echo "[variant] ref_seed2 2 6 FAILED"
bash "$HERE/../lib/train_variant.sh" ref_seed3 3 6 || echo "[variant] ref_seed3 3 6 FAILED"
SB=$(make_sandbox variant_ref_seeds)
for tag in ref_seed123 ref_seed1 ref_seed2 ref_seed3 ; do
  [ -f "$RT_WORK/variants/$tag/test_unseen.npz" ] || continue
  mkdir -p "$SB/checkpoints/predictions/$tag"
  cp "$RT_WORK/variants/$tag/test_seen.npz" "$RT_WORK/variants/$tag/test_unseen.npz" "$SB/checkpoints/predictions/$tag/"
  for x in meta.json history.json train.log; do cp "$RT_WORK/variants/$tag/$x" "$HERE/$tag.$x" 2>/dev/null || true; done
done
run_hidden_test "$SB" "$HERE"
