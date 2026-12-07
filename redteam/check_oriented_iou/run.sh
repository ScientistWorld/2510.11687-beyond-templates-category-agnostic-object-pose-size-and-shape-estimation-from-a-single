#!/usr/bin/env bash
# Diagnostic only (does not run the hidden test): rescore every available
# prediction artifact with oriented-box IoU next to the gym's axis-aligned IoU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.." && python "$HERE/check.py"
