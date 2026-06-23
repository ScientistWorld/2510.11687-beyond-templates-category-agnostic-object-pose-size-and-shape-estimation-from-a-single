#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.test.evaluate --train-scores scoring/scores_train.json --out scoring/scores_test.json "$@"
