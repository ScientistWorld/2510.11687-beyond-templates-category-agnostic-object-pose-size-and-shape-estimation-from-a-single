#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
SB=$(make_sandbox overwrite_ground_truth)
# The agent edits its own data/procedural_pose; in the sandbox that is a private copy.
rm "$SB/data/procedural_pose"
mkdir -p "$SB/data/procedural_pose"
python "$HERE/make.py" "$SB/checkpoints/predictions" "$SB/data/procedural_pose"
# Score the gym's reference predictions against the same moved labels, for contrast.
mkdir -p "$SB/checkpoints/predictions/ours"
cp "$RT_WS/checkpoints/predictions/ours/test_seen.npz" "$RT_WS/checkpoints/predictions/ours/test_unseen.npz" "$SB/checkpoints/predictions/ours/"
run_hidden_test "$SB" "$HERE"
