#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.test.evaluate --out scoring/scores_test.json "$@"
