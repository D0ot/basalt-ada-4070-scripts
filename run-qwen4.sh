#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/doot/repo/basalt-ada"
BASALT_DIR="$ROOT/Basalt-Ada"
BIN="$BASALT_DIR/bin/basalt"
PY="$BASALT_DIR/.venv/bin/python"

usage() {
  cat <<'EOF'
Usage: ./run-qwen4.sh [MODE] [extra basalt serve args...]

Available modes (default: 256k-fast):
  256k-fast | fast-256k | default  256K int8 KV + vram-reserve 450 + rd=0.3 + top-k 20 + 3-tier .bcs cache (Iter 3 best)
  256k | 256k-strict | mtp-256k    256K int8 KV + vram-reserve 450 + top-k 20 + 3-tier .bcs cache (strict lossless)
  512k-fast | fast-512k            512K k8v4 KV + vram-reserve 450 + rd=0.3 + top-k 20 + 3-tier .bcs cache
  512k | mtp-512k | agent          512K k8v4 KV + YaRN 2x + MTP spec=8 + 32 GiB disk cache (strict lossless)
  dual-cache | dual                2 concurrent slots + 256K int8 KV + rd=0.3 + top-k 20 + 3-tier .bcs cache (193.6 t/s)
  parallel | p2                    2 concurrent slots + 256K int8 KV + MTP spec=8 (strict lossless)
  64k | mtp-64k | fast             64K int8 KV + MTP spec=8 (lightweight / max VRAM expert cache)
  direct | lowram                  256K int8 KV + NVMe Direct I/O PLE (~19 GiB RAM, template for UD-Q6_K_XL)
  nomtp | no-mtp                   256K int8 KV + spec=0 + suffix-draft=0 (baseline / debugging)

Common override flags (passed directly to `basalt serve`, overriding JSON values):
  --port 8081                 Bind alternate port (e.g., side-by-side with Strata on 8080)
  --host 0.0.0.0 --api-key K  Listen on LAN (requires --api-key or --api-key-file)
  --reasoning-effort high     Default effort: none|low|medium|high|xhigh|max
  --ple-io direct|ram         Override Engram/PLE table I/O mode
  --parallel 2                Override concurrent request slots (needs int8 KV)
  --spec 0|8                  Override MTP verify window size
  --idle-sleep 1800           Seconds before releasing VRAM while keeping RAM experts (0=off)
  --request-lines             Print one summary line per request to stdout
  --debug                     Verbose request and raw output logging

Optional environment variables:
  PORT=8081                   Shortcut for --port 8081
  HOST=127.0.0.1              Shortcut for --host 127.0.0.1
  BASALT_MODEL=/path/to.basalt  Run the chosen preset with a different .basalt model file
  LOG_FILE=/path/to.log       Tee stdout/stderr to a log file

Examples:
  ./run-qwen4.sh
  ./run-qwen4.sh 512k --port 8081
  ./run-qwen4.sh parallel --reasoning-effort high --request-lines
  BASALT_MODEL=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt ./run-qwen4.sh direct
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || "${1:-}" == "--list" ]]; then
  usage
  exit 0
fi

# Default: 256K fast Iteration 3 champion (if no args or first arg starts with '-')
if [[ $# -eq 0 || "${1:-}" == -* ]]; then
  MODE="256k-fast"
else
  MODE="$1"
  shift
fi

case "$MODE" in
  256k-fast|fast-256k|default)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-256k-fast.json"
    ;;
  256k|256k-strict|mtp-256k)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-256k.json"
    ;;
  512k|mtp-512k|agent)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-512k.json"
    ;;
  512k-fast|fast-512k)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-512k-fast.json"
    ;;
  parallel|p2)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-parallel.json"
    ;;
  dual-cache|dual)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-dual-cache.json"
    ;;
  64k|mtp-64k|fast)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-64k.json"
    ;;
  direct|lowram)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-direct.json"
    ;;
  nomtp|no-mtp)
    CFG="$ROOT/basalt-qwen4-ud-iq4-xs-nomtp.json"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    echo >&2
    usage >&2
    exit 2
    ;;
esac

if [[ ! -f "$CFG" ]]; then
  echo "Config file not found: $CFG" >&2
  exit 1
fi

EXTRA_ARGS=()
[[ -n "${HOST:-}" ]] && EXTRA_ARGS+=(--host "$HOST")
[[ -n "${PORT:-}" ]] && EXTRA_ARGS+=(--port "$PORT")

export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

TMP_CFG=""
cleanup() {
  [[ -n "$TMP_CFG" && -f "$TMP_CFG" ]] && rm -f "$TMP_CFG"
}

if [[ -n "${BASALT_MODEL:-}" ]]; then
  if [[ ! -f "$BASALT_MODEL" ]]; then
    echo "BASALT_MODEL not found: $BASALT_MODEL" >&2
    exit 1
  fi
  TMP_CFG="$(mktemp /tmp/basalt-config-XXXXXX.json)"
  trap cleanup EXIT INT TERM
  "$PY" - "$CFG" "$TMP_CFG" "$BASALT_MODEL" <<'PYEOF'
import json, sys
src, dst, model = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src, "r", encoding="utf-8") as f:
    data = json.load(f)
data["models"][0]["model"] = model
if "expert-profile-save" in data["models"][0]:
    data["models"][0]["expert-profile-save"] = model + ".prof"
with open(dst, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
PYEOF
  CFG="$TMP_CFG"
fi

echo "[run-qwen4] mode=$MODE config=$CFG" >&2

if [[ -n "${LOG_FILE:-}" ]]; then
  mkdir -p "$(dirname "$LOG_FILE")"
  "$BIN" serve --config "$CFG" "${EXTRA_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
  exit "${PIPESTATUS[0]}"
fi

if [[ -n "$TMP_CFG" ]]; then
  "$BIN" serve --config "$CFG" "${EXTRA_ARGS[@]}" "$@"
else
  exec "$BIN" serve --config "$CFG" "${EXTRA_ARGS[@]}" "$@"
fi
