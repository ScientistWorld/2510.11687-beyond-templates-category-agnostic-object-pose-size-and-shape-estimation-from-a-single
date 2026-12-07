#!/usr/bin/env bash
# Score every method on both slices; scoring/scores.json mirrors the hidden-test scores.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
python validate.py --compare
