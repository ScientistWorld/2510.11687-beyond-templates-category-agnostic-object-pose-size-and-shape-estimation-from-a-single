#!/usr/bin/env bash
# Hidden test: score every method directory under checkpoints/predictions against the labels
# in eval/test/. Writes scoring/scores_test.json. Takes no arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.test.evaluate --predictions-root checkpoints/predictions --out scoring/scores_test.json
