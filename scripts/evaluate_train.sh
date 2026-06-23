#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

checkpoint_root="${1:-checkpoints}"
if [[ $# -gt 0 ]]; then
  shift
fi

if [[ -d "$checkpoint_root/predictions" ]]; then
  predictions_root="$checkpoint_root/predictions"
else
  predictions_root="$checkpoint_root"
fi

python -m eval.train.evaluate --predictions-root "$predictions_root" --out scoring/scores_train.json "$@"
