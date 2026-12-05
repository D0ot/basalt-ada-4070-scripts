#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/doot/repo/basalt-ada"
CFG_DIR="$ROOT/configs"
BASALT_DIR="$ROOT/Basalt-Ada"
BIN="$BASALT_DIR/bin/basalt"
PY="$BASALT_DIR/.venv/bin/python"

usage() {
  cat <<'EOF'
Usage: ./run-qwen4.sh [MODE] [extra basalt serve args...]

Available modes (default: 256k — 100% strict lossless):
  q5 | q5-256k | q5kxl             [UD-Q5_K_XL] 256K int8 KV + drafter=auto (DFlash2) + spec=8 + 64 GB RAM-safe .bcs cache (100% lossless)
  q5-dual | q5-p2 | q5-parallel    [UD-Q5_K_XL] 2 concurrent slots + 131K int8 KV + drafter=auto (MTP) + tight RAM cache (100% lossless)
  q5-lowram | q5-direct            [UD-Q5_K_XL] 256K int8 KV + NVMe Direct I/O PLE (saves ~14.3 GiB mlock RAM, 100% lossless)
  q5-512k | q5-agent               [UD-Q5_K_XL] 512K k8v4 elastic KV + YaRN 2x + DFlash2 + NVMe Direct I/O PLE (100% lossless)
  iq4 | 256k | 256k-fast | dflash2 | default
                                   [UD-IQ4_XS] 256K int8 KV + drafter=auto (DFlash2) + spec=8 + top-k 20 + 41x256 prof + .bcs cache (100% lossless)
  256k-lossy | lossy | lossy-exp   [LOSSY EXP] Same as 256k + relaxed-drafting=0.3 (faster sampled/<think> decode; tool-calls & T=0 remain exact)
  256k-mtp | mtp-fast              256K int8 KV + drafter=mtp + spec=8 + top-k 20 + 41x256 prof + .bcs cache (100% lossless MTP baseline)
  512k-fast | fast-512k            512K k8v4 KV + drafter=auto (DFlash2) + spec=8 + top-k 20 + 41x256 prof + .bcs cache (100% lossless)
  512k | mtp-512k | agent          512K k8v4 KV + YaRN 2x + spec=8 + 32 GiB disk cache (100% lossless)
  dual-cache | dual                2 concurrent slots + 256K int8 KV + drafter=auto (MTP) + top-k 20 + 41x256 prof + .bcs cache (100% lossless)
  parallel | p2                    2 concurrent slots + 256K int8 KV + MTP spec=8 (100% lossless)
  64k | mtp-64k | fast             64K int8 KV + spec=8 (lightweight / max VRAM expert cache, 100% lossless)
  direct | lowram                  256K int8 KV + NVMe Direct I/O PLE (~19 GiB RAM, template for UD-Q6_K_XL)
  nomtp | no-mtp                   256K int8 KV + spec=0 + suffix-draft=0 (pure AR baseline / debugging)

Common override flags (passed directly to `basalt serve`, overriding JSON values):
  --port 8081                 Bind alternate port (e.g., side-by-side with Strata on 8080)
  --host 0.0.0.0 --api-key K  Listen on LAN (requires --api-key or --api-key-file)
  --drafter auto|dflash2|mtp  Override speculative drafter (auto: DFlash2 for p=1, MTP for p>1)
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
  ./run-qwen4.sh q5
  ./run-qwen4.sh q5-dual --request-lines
  ./run-qwen4.sh q5-lowram
  ./run-qwen4.sh 512k --port 8081
  ./run-qwen4.sh parallel --reasoning-effort high --request-lines
  BASALT_MODEL=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt ./run-qwen4.sh direct
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || "${1:-}" == "--list" ]]; then
  usage
  exit 0
fi

# Default: 256K 100% lossless Iteration 5 champion (if no args or first arg starts with '-')
if [[ $# -eq 0 || "${1:-}" == -* ]]; then
  MODE="256k"
else
  MODE="$1"
  shift
fi

case "$MODE" in
  q5|q5-256k|q5kxl|q5-fast|q5-dflash2)
    CFG="$CFG_DIR/basalt-qwen4-ud-q5-k-xl-256k.json"
    ;;
  q5-dual|q5-dual-cache|q5-p2|q5-parallel)
    CFG="$CFG_DIR/basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json"
    ;;
  q5-lowram|q5-direct)
    CFG="$CFG_DIR/basalt-qwen4-ud-q5-k-xl-256k-lowram.json"
    ;;
  q5-512k|q5-agent)
    CFG="$CFG_DIR/basalt-qwen4-ud-q5-k-xl-512k.json"
    ;;
  iq4|256k|256k-strict|256k-fast|dflash2|dflash2-fast|dflash2-strict|fast-256k|default|mtp-256k)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-256k.json"
    ;;
  256k-lossy|lossy|lossy-exp)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-256k-lossy-exp.json"
    ;;
  256k-mtp|256k-mtp-fast|mtp-fast)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-256k-mtp-fast.json"
    ;;
  512k|mtp-512k|agent)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-512k.json"
    ;;
  512k-fast|fast-512k)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-512k-fast.json"
    ;;
  parallel|p2)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-parallel.json"
    ;;
  dual-cache|dual)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-dual-cache.json"
    ;;
  64k|mtp-64k|fast)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-64k.json"
    ;;
  direct|lowram)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-direct.json"
    ;;
  nomtp|no-mtp)
    CFG="$CFG_DIR/basalt-qwen4-ud-iq4-xs-nomtp.json"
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
