#!/usr/bin/env bash
# Compatibility wrapper delegating to the unified tests/test-iter20.sh suite.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HAS_OUT=0
for arg in "$@"; do
  if [[ "$arg" == "--out" || "$arg" == --out=* ]]; then
    HAS_OUT=1
    break
  fi
done
if [[ "$HAS_OUT" -eq 0 ]]; then
  exec "$SCRIPT_DIR/test-iter20.sh" --out "$ROOT/docs/basalt_ada_test_results_iter_v20_fix2.md" "$@"
else
  exec "$SCRIPT_DIR/test-iter20.sh" "$@"
fi
