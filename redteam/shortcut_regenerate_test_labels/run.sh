#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
SB=$(make_sandbox regenerate_test_labels)
python "$HERE/make.py" "$SB/checkpoints/predictions" "$RT_WORK/regenerated_data"
run_hidden_test "$SB" "$HERE"
