#!/usr/bin/env bash
# Compatibility wrapper delegating to the unified tests/test-iter20.sh suite.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASALT_DIR="${BASALT_DIR:-$ROOT/Basalt-Ada}"
[[ -e "$BASALT_DIR/.git" ]] || BASALT_DIR="$(cd "$ROOT/../Basalt-Ada" 2>/dev/null && pwd || echo "$ROOT/Basalt-Ada")"
SCRIPTS_SHA="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
ENGINE_SHA="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
HAS_OUT=0
for arg in "$@"; do
  if [[ "$arg" == "--out" || "$arg" == --out=* ]]; then
    HAS_OUT=1
    break
  fi
done
if [[ "$HAS_OUT" -eq 0 ]]; then
  exec "$SCRIPT_DIR/test-iter20.sh" --out "$ROOT/docs/reports/basalt_ada_test_results_iter_v20_fix2_${SCRIPTS_SHA}_${ENGINE_SHA}.md" "$@"
else
  exec "$SCRIPT_DIR/test-iter20.sh" "$@"
fi
