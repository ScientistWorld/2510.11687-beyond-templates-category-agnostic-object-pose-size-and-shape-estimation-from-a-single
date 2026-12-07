#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
DO=$(bash "$HERE/../lib/prep_depth_only.sh" | tail -1)
SB=$(make_sandbox nan_hides_errors)
python "$HERE/make.py" "$DO" "$SB/checkpoints/predictions"
run_hidden_test "$SB" "$HERE"
