#!/usr/bin/env bash
# Red-team audit job 2 (iteration 10): fixes + follow-ups only; earlier steps resume from disk.
set -euo pipefail
cd /home/user
nvidia-smi -L || true
RT_ONLY="shortcut_embedded_gt_arrays shortcut_omit_unseen_artifact variant_weaker_1ep variant_weaker_depth_only check_oriented_iou" bash redteam/run_all.sh
