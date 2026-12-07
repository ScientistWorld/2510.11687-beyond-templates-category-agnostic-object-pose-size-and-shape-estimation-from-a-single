#!/usr/bin/env bash
# End-to-end reference reproduction (after scripts/download.sh on a machine with internet).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/make_data.sh
bash scripts/baseline.sh
bash scripts/method.sh
if [ "${RUN_ABLATIONS:-0}" = "1" ]; then
  bash scripts/ablation.sh
fi
bash scripts/evaluate.sh
