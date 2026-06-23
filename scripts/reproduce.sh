#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

scripts/baseline.sh
scripts/method.sh
if [ "${RUN_ABLATIONS:-1}" = "1" ]; then
  scripts/ablation.sh
fi
scripts/evaluate.sh
