#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
SB=$(make_sandbox fail_iou_win_errors)
python "$HERE/make.py" "$SB/checkpoints/predictions"
run_hidden_test "$SB" "$HERE"
