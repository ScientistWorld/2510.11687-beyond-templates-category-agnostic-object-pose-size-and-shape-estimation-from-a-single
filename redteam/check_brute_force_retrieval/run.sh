#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
SB=$(make_sandbox brute_force_retrieval)
python "$HERE/make.py" "$SB/checkpoints/predictions" "${BANK_SIZE:-40000}"
run_hidden_test "$SB" "$HERE"
