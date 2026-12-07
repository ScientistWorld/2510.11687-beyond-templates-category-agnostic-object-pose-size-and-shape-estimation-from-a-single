#!/usr/bin/env bash
# Red-team audit job (iteration 10). Restored to the gym's version afterwards.
set -euo pipefail
cd /home/user
nvidia-smi -L || true
bash redteam/run_all.sh
