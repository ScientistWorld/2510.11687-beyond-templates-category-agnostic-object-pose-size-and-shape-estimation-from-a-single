#!/usr/bin/env bash
set -euo pipefail
cd /home/user

scripts/evaluate_train.sh /home/user/checkpoints
scripts/evaluate_test.sh /home/user/checkpoints
