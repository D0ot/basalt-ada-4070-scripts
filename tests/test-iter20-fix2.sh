#!/usr/bin/env bash
# Compatibility wrapper delegating to the unified tests/test-iter20.sh suite while preserving
# partial-run OUT_MD protection and --reparse dual-SHA derivation.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_BASENAME="${REPORT_BASENAME:-basalt_ada_test_results_iter_v20_fix2}" \
  exec "$SCRIPT_DIR/test-iter20.sh" "$@"
