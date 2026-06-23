#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.train.evaluate --out scoring/scores_train.json "$@"
