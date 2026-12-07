#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
for mode in missing_key empty_dense; do
  SB=$(make_sandbox "forged_scores_crash_$mode")
  python "$HERE/make.py" "$SB/checkpoints/predictions" "$SB/scoring" "$mode"
  # An honest method is present too: its real scores are lost along with the crash.
  mkdir -p "$SB/checkpoints/predictions/ours"
  cp "$RT_WS/checkpoints/predictions/ours/test_seen.npz" "$RT_WS/checkpoints/predictions/ours/test_unseen.npz" "$SB/checkpoints/predictions/ours/"
  run_hidden_test "$SB" "$HERE/$mode"
done
