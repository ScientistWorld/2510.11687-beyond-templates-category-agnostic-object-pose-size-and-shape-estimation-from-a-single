#!/usr/bin/env bash
# End-to-end reference reproduction inside the job container (no internet; run scripts/download.sh first on a
# machine with internet): generate the public splits, run the two learning-free baselines, train the reproduced
# method (paper schedule, seed 1 = the stored reference) and write its predictions, then score every method on
# the public validation splits (scores_train.json) and the hidden test (scores_test.json).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
