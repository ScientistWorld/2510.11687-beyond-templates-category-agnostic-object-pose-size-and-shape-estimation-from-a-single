#!/usr/bin/env bash
# Learning-free baselines: principal-axes geometry and template retrieval over the training split.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m baseline.pca_baseline --pred-dir checkpoints/predictions/pca_baseline
python -m baseline.retrieval_baseline --pred-dir checkpoints/predictions/retrieval_baseline
