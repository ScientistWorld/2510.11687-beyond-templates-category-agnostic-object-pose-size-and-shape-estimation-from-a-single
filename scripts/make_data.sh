#!/usr/bin/env bash
# Generate the public splits (train 24000, val_seen 1000, val_unseen 1000) into data/downloads/pose_v2.
# Idempotent: existing splits of the right size are kept. CPU only, a few minutes with many cores.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m data.generate --out data/downloads/pose_v2 "$@"
