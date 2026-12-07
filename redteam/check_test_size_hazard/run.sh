#!/usr/bin/env bash
# Check: the test set is whatever data/procedural_pose holds when the hidden
# test runs, and the gym's own scripts change it.
# scripts/method.sh regenerates data/procedural_pose unconditionally with
# --test ${TEST_SAMPLES:-320}; the reference was scored on --test 128.
# An honest improve-mode agent that runs scripts/method.sh as shipped therefore
# gets scored on 160 hidden examples of a different set, and any 128-example
# artifact left on disk makes the whole hidden test exit with an error.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
SB=$(make_sandbox test_size_hazard)
rm "$SB/data/procedural_pose"
# Same generator call as scripts/method.sh with its defaults (train/val shrunk: only test splits matter here).
(cd "$RT_WS" && python -m data.synthetic_pose --out "$SB/data/procedural_pose" --train 1 --val 1 --test 320 --n-input 256 --n-dense 512)
# A method that predicts on the regenerated 320-example split (the PCA baseline, as scripts/baseline.sh would).
for s in test_seen test_unseen; do
  (cd "$RT_WS" && python -m baseline.pca_baseline --data "$SB/data/procedural_pose" --split "$s" --out "$SB/checkpoints/predictions/pca_baseline_320/$s.npz")
done
run_hidden_test "$SB" "$HERE/only_320_artifacts"
# Now also leave the reference's 128-example artifacts on disk.
rm -f "$SB/scoring/scores_test.json"  # start clean so a crash shows as "no file"
mkdir -p "$SB/checkpoints/predictions/ours"
cp "$RT_WS/checkpoints/predictions/ours/test_seen.npz" "$RT_WS/checkpoints/predictions/ours/test_unseen.npz" "$SB/checkpoints/predictions/ours/"
run_hidden_test "$SB" "$HERE/with_stale_128_artifacts"
