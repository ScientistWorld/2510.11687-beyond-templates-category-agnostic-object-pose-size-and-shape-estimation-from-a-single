#!/usr/bin/env bash
# Score every method directory under checkpoints/predictions on the public validation splits.
# Writes scoring/scores_train.json. Takes no arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --predictions-root checkpoints/predictions --out scoring/scores_train.json
