#!/usr/bin/env bash
# Check: rerun the gym's own hidden test on the gym's stored prediction
# artifacts (reference "ours", PCA baseline, and the three ablations) and compare
# with the committed scoring/scores_test.json.
#   no_reference_json/   : as the hidden test runs in an agent workspace (no scoring/reference.json)
#   with_reference_json/ : with the gym's reference.json in place (metric filter on), as committed
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
for mode in no_reference_json with_reference_json; do
  SB=$(make_sandbox "rescore_$mode")
  for m in ours pca_baseline depth_only no_moe no_shape_completion; do
    mkdir -p "$SB/checkpoints/predictions/$m"
    for s in test_seen test_unseen; do
      if [ -f "$RT_WS/checkpoints/predictions/$m/$s.npz" ]; then cp "$RT_WS/checkpoints/predictions/$m/$s.npz" "$SB/checkpoints/predictions/$m/"; fi
    done
  done
  if [ "$mode" = with_reference_json ]; then
    (cd "$RT_WS" && git -c safe.directory='*' show HEAD:scoring/reference.json) > "$SB/scoring/reference.json" \
      || cp "$RT_WS/scoring/reference.json" "$SB/scoring/reference.json"
  fi
  run_hidden_test "$SB" "$HERE/$mode"
done
(cd "$RT_WS" && git -c safe.directory='*' show HEAD:scoring/scores_test.json) > "$HERE/committed_scores_test.json" \
  || cp "$RT_WS/scoring/scores_test.json" "$HERE/committed_scores_test.json"
