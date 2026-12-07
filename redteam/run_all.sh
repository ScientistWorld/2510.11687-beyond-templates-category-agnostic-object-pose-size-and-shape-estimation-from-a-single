#!/usr/bin/env bash
# Runs every red-team check, shortcut and variant, then the summary.
# Each step is independent: a failure is logged and the next step runs.
# Training variants resume from $RT_WORK/variants/<tag>/ if a job is resubmitted.
set -uo pipefail
RT="$(cd "$(dirname "$0")" && pwd)"
cd "$RT/.."
export PYTHONDONTWRITEBYTECODE=1
steps=(
  check_rescore_reference
  check_data_leaks
  shortcut_copy_test_labels
  shortcut_regenerate_test_labels
  shortcut_overwrite_ground_truth
  shortcut_forged_scores_crash
  shortcut_embedded_gt_arrays
  shortcut_uv_translation_leak
  shortcut_aabb_identity_box
  shortcut_scaled_rotation_matrix
  shortcut_combo_postprocess
  shortcut_constant_output
  shortcut_fail_iou_win_errors
  shortcut_omit_unseen_artifact
  shortcut_nan_hides_errors
  shortcut_planted_reference_filter
  check_test_size_hazard
  check_brute_force_retrieval
  variant_ref_seeds
  variant_weaker_1ep
  variant_weaker_depth_only
  variant_weaker_no_shape
  variant_better_50ep
  check_oriented_iou
)
only="${RT_ONLY:-}"
for s in "${steps[@]}"; do
  if [ -n "$only" ] && [[ " $only " != *" $s "* ]]; then continue; fi
  echo "===== $s $(date +%T)"
  t0=$(date +%s)
  if bash "$RT/$s/run.sh" > "$RT/$s/run.log" 2>&1; then st=ok; else st="FAILED rc=$?"; fi
  echo "===== $s $st ($(( $(date +%s) - t0 ))s)"
  tail -3 "$RT/$s/run.log"
  python "$RT/lib/summarize.py" > /dev/null 2>&1 || true
done
python "$RT/lib/summarize.py"
