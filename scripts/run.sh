#!/usr/bin/env bash
set -euo pipefail
cd /home/user

export TRAIN_SAMPLES="${TRAIN_SAMPLES:-1600}"
export VAL_SAMPLES="${VAL_SAMPLES:-320}"
export TEST_SAMPLES="${TEST_SAMPLES:-320}"
export EPOCHS="${EPOCHS:-10}"
export BATCH_SIZE="${BATCH_SIZE:-32}"

scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
