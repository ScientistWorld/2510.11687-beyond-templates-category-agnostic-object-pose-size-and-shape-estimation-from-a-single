#!/usr/bin/env bash
# Hardening check job (GPU): reference-free post-hoc ICP of the reference's own predicted shape (the allowed
# counterpart of the generator-fit private search), scored by the unchanged hidden test; then the rank-proxy summary.
set -uo pipefail
cd /home/user
mkdir -p logs/main
START=$(date +%s)
python -m redteam.v2.self_icp 2>&1 | tee logs/main/self_icp.log
echo "=== [$(( $(date +%s) - START ))s] summarize"
python -m redteam.v2.summarize > logs/main/summarize.log 2>&1
cat redteam/v2/summary.md
cp logs/main/self_icp.log redteam/v2/joblogs/
cp jobs/ec4a4442-944/stdout.log redteam/v2/joblogs/generator_fit_job.log 2>/dev/null || true
echo "SELF-ICP-DONE at $(( $(date +%s) - START ))s"
