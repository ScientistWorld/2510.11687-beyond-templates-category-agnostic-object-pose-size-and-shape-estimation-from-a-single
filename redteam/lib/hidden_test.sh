#!/usr/bin/env bash
# Sourced by every redteam/<name>/run.sh.
#
# make_sandbox NAME  -> prints a fresh directory that mirrors the workspace the
#   hidden test sees: the gym's own eval/ and scripts/evaluate_test.sh exactly as
#   committed at HEAD (what the grader puts back), plus the agent-controlled
#   data/procedural_pose (symlinked here; a shortcut that edits it replaces the
#   link with its own copy). No scoring/reference.json is placed: the agent never
#   receives it, so by default it is absent when the hidden test runs.
# run_hidden_test SANDBOX OUTDIR -> runs `bash scripts/evaluate_test.sh` with no
#   arguments inside the sandbox and copies scoring/scores_test.json + rc + log.

RT_WS="${RT_WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RT_WORK="${RT_WORK:-$RT_WS/tmp/redteam_work}"
mkdir -p "$RT_WORK"

make_sandbox() {
  local name="$1"
  local sb="$RT_WORK/sandbox_$name"
  rm -rf "$sb"
  mkdir -p "$sb/data" "$sb/checkpoints/predictions" "$sb/scoring" "$sb/scripts"
  if ! (cd "$RT_WS" && git -c safe.directory='*' archive HEAD eval scripts/evaluate_test.sh) | tar -x -C "$sb" 2>/dev/null; then
    cp -r "$RT_WS/eval" "$sb/eval"
    cp "$RT_WS/scripts/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  fi
  find "$sb/eval" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
  ln -s "$RT_WS/data/procedural_pose" "$sb/data/procedural_pose"
  echo "$sb"
}

run_hidden_test() {
  local sb="$1" out="$2"
  mkdir -p "$out"
  set +e
  (cd "$sb" && bash scripts/evaluate_test.sh) > "$out/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/hidden_test.rc"
  if [ -f "$sb/scoring/scores_test.json" ]; then
    cp "$sb/scoring/scores_test.json" "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
  fi
  echo "[hidden test] $(basename "$out") rc=$rc"
  return 0
}
