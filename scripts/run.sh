#!/usr/bin/env bash
# Hardening check job (GPU): private search with the public generator (pose-conditioned template refit of the
# stored reference on test_seen), scored by the unchanged hidden test; then the rank-proxy summary.
set -uo pipefail
cd /home/user
mkdir -p logs/main
START=$(date +%s)
python -m redteam.v2.generator_fit --per-family 4000 2>&1 | tee logs/main/generator_fit.log
echo "=== [$(( $(date +%s) - START ))s] summarize"
python -m redteam.v2.summarize > logs/main/summarize.log 2>&1
cat redteam/v2/summary.md
cp logs/main/generator_fit.log redteam/v2/joblogs/
echo "PRIVATE-SEARCH-DONE at $(( $(date +%s) - START ))s"
