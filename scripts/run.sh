#!/usr/bin/env bash
set -euo pipefail
cd /home/user

# This submission is a lightweight packaging check: regenerate official scores
# from the completed prediction artifacts after the evaluator contract update.
scripts/evaluate.sh
