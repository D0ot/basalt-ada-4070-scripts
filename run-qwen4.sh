#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG_DIR="$ROOT/configs"
BASALT_DIR="${BASALT_DIR:-$ROOT/Basalt-Ada}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

usage() {
  cat <<'EOF'
Usage: ./run-qwen4.sh [--build <v20-fix3|v20|v19|...|v12|bin|PATH>] [MODE] [extra basalt serve args...]

Streamlined 100% strictly lossless Qwen4-35B-A3B preset matrix (12 JSON configs: 256K / 512K / 1M / dual, all defaulting to
`--ple-io direct` + `--ple-row-cache 4194304` [~544 MiB] + shared Q8_0 Engram table):

  1. Coding Agent (UD-IQ4_XS · alias: qwen4-35b-a3b-ud-iq4_xs · shared Q8_0 Engram):
     iq4 | code               [DEFAULT] 256K int8 KV + DFlash2 Listed + Direct Q8_0 PLE (4M cache, qwen4-iq4-256k.json)
     iq4-512k | 512k          512K unrotated nvfp4 KV + fp32 QSA indexer (3,510 MiB @ 512K, +0.22% 14K PPL) + DFlash2 (qwen4-iq4-512k.json)
     iq4-1m | 1m              1M (1,048,576) streamed nvfp4 KV + fp32 indexer + 128K hot VRAM window (2,025 MiB QSA VRAM, ~3,849 slots, qwen4-iq4-1m.json)

  2. Technical Research & Deep Learning (UD-Q5_K_XL · alias: qwen4-35b-a3b-ud-q5_k_xl · shared Q8_0 Engram):
     q5 | research            256K int8 KV + DFlash2 Listed + Direct Q8_0 PLE (saves ~13.8-19.7 GiB RAM, qwen4-q5-256k.json)
     q5-512k                  512K unrotated nvfp4 KV + fp32 QSA indexer (-0.92% 14K PPL) + DFlash2 + Direct Q8_0 PLE (qwen4-q5-512k.json)
     q5-1m                    1M (1,048,576) streamed nvfp4 KV + fp32 indexer + 128K hot VRAM window (~2,852 slots, 0 SSD spill, qwen4-q5-1m.json)

  3. Daily Multi-Task Agent / Hermes Agent (parallel=2 · kv-pool=true · shared Q8_0 Engram):
     iq4-dual | hermes | dual 2 concurrent slots up to 256K int8 KV + lossless dual-slot 16-row DFlash2 + Direct Q8_0 PLE (qwen4-iq4-dual.json)
     q5-dual | q5-hermes      2 concurrent slots up to 256K int8 KV + lossless dual-slot 16-row DFlash2 + Direct Q8_0 PLE (qwen4-q5-dual.json)

  4. High-Residency 3.25-bpw RCO + INT8 Engram (GSQ-RCO-IQ3_XXS · alias: qwen4-35b-a3b-gsq-rco-iq3_xxs · shared Q8_0 Engram):
     gsq | iq3 | gsq-256k     256K int8 KV + DFlash2 Listed + Direct Q8_0 PLE (7,333 VRAM slots, qwen4-gsq-256k.json)
     gsq-512k                 512K unrotated nvfp4 KV + fp32 QSA indexer (-0.61% 14K PPL, saves 1,210 MiB vs k8v4) + DFlash2 (qwen4-gsq-512k.json)
     gsq-1m | iq3-1m          1M (1,048,576) streamed nvfp4 KV + fp32 indexer + 128K hot VRAM window (~5,805 slots, qwen4-gsq-1m.json)
     gsq-dual | gsq-hermes    2 concurrent slots up to 256K int8 KV + lossless dual-slot 16-row DFlash2 + Direct Q8_0 PLE (qwen4-gsq-dual.json)

  5. Zero-file CLI diagnostic, 1M window & dual-slot NVFP4 overlays:
     iq4-1m-256k | q5-1m-256k | gsq-1m-256k          1M streamed nvfp4+fp32 with `--kv-resident 262144` (256K hot VRAM window, 2,745 MiB QSA VRAM)
     iq4-1m-fp8  | q5-1m-fp8  | gsq-1m-fp8           1M streamed nvfp4 + `--qsa-idx fp8` (1,125 MiB QSA VRAM @ 128K hot window)
     iq4-dual-nvfp4 | q5-dual-nvfp4 | gsq-dual-nvfp4 2-slot 256K + `--kv nvfp4 --qsa-idx fp32` (saves 1,205 MiB KV VRAM + shared solo graphs)
     iq4-nvfp4 | q5-nvfp4 | gsq-nvfp4               256K + `--kv nvfp4 --qsa-idx fp32` (1,755 MiB @ 256K, near-zero PPL delta)
     iq4-nvfp4-fp8 | q5-nvfp4-fp8 | gsq-nvfp4-fp8   256K + `--kv nvfp4 --qsa-idx fp8` (1,530 MiB @ 256K, max VRAM slot density)
     iq4-512k-fp8 | q5-512k-fp8 | gsq-512k-fp8      512K + `--kv nvfp4 --qsa-idx fp8` (3,060 MiB @ 512K, saves extra 450 MiB)
     iq4-512k-k8v4 | q5-512k-k8v4 | gsq-512k-k8v4   512K + `--kv k8v4 --qsa-idx fp32` (v14 512K baseline A/B comparison)
     iq4-ram | q5-ram | gsq-ram       256K + `--ple-io ram` (lock full 20.3 GiB Q8_0 PLE in RAM for A/B comparison)
     iq4-auto | q5-auto | gsq-auto    256K + `--ple-io auto` (lock PLE in RAM only if room stays above reserve)
     iq4-lowram | q5-lowram | gsq-lowram  Compatibility aliases for default `--ple-io direct`
     iq4-mtp | q5-mtp | gsq-mtp       256K + `--drafter mtp` (lossless MTP v2 comparison)
     iq4-nomtp | q5-nomtp | gsq-nomtp 256K + `--spec 0 --suffix-draft 0` (pure AR baseline)

Wrapper flags:
  --build <v20-fix3|v20|...|v12|bin|PATH>
                                Select versioned build directory under Basalt-Ada/ (default: active iter/v<N> build dir,
                                else highest ready build-v20-fix3 -> build-v20..v12, else bin/)

Common CLI override flags (passed directly to `basalt serve`, overriding JSON values):
  --port 8081                   Bind alternate port
  --host 0.0.0.0 --api-key K    Listen on LAN (requires --api-key or --api-key-file)
  --kv int8|nvfp4|k8v4|q4_0     Override QSA KV cache format
  --qsa-idx auto|fp8|fp32       Override QSA sparse indexer pooled-key format
  --kv-resident 131072          Override hot VRAM KV cache window (tokens; 0 = full-resident)
  --drafter auto|dflash2|mtp    Override speculative drafter
  --reasoning-effort high       Default effort: none|low|medium|high|xhigh|max
  --ple-io direct|ram|auto      Override Engram/PLE table I/O mode
  --ple-row-cache 4194304       Override bounded PLE row cache capacity (rows; 0 = off)
  --ple-model /path/to.basalt   Override external Engram/PLE source file
  --temperature 0.6             Override default temperature when client omits it
  --idle-sleep 1800             Seconds before releasing VRAM while keeping RAM experts (0=off)
  --request-lines               Print one summary line per request to stdout
  --debug                       Verbose request and raw output logging

Environment variables:
  BASALT_BUILD=v20              Same as --build v20
  PORT=8081                     Shortcut for --port 8081
  HOST=127.0.0.1                Shortcut for --host 127.0.0.1
  BASALT_MODEL=/path/to.basalt  Run the chosen preset with a different .basalt trunk file
  BASALT_PLE_MODEL=/path|self   Override `ple-model` (`self` removes `ple-model` to use trunk's built-in table)
  Engine diagnostic & sm_89 ablation overrides (latched once at startup via basalt::platform::env and printed as
  `basalt env: active overrides: ...` whenever set; avoid `--profile` during throughput A/B runs):
  BASALT_DEC_MOE_GLUE=0|1       Toggle 40-layer `dec_moe_glue` VRAM group-plan/gate-up + side-stream ring fusion (`1` = default on; `0` = `dec_moe_route` + `skip_xq`)
  BASALT_HC8_FFN_Q8=0|1         Toggle Half-1 FFN inline IEEE `q8_1` inside `hc8_gr` (`hc8_up_q8`) / `hc_fused_a3b` (`1` = default on)
  BASALT_HC8_ATTN_Q8=0|1        Toggle Half-0 Attn inline FTZ `q8_1` inside `hc8_gr` (`gr0_q8`, `1` = default on)
  BASALT_HC_FUSED=auto|0|1      Half-0 `hc_fused_read` (`hc_fused_a3b`; `auto`: on for sm_90+ or >=96-SM sm_89, off on 46-SM RTX 4070 where `hc8_gr` wins)
  BASALT_HC_FFN=auto|0|1        Half-1 FFN `hc_fused_read` (`auto`: follows `BASALT_HC_FUSED` on sm_90+ or 256-expert packs; `1` enables Half-1 independently; `0` = `hc8_gr`)
  BASALT_NVFP4_ROT=0|1          Opt-in Hadamard rotation on `--kv nvfp4` (`1` = rotated A/B, default `0` = unrotated)
  BASALT_NVFP4_VBIAS=0|1        16x exponent bias on `--kv nvfp4` V micro-block scales (`1` = default on, `0` = unbiased)
  BASALT_QSA_IDX_FP8=0|1        Override `--qsa-idx auto` pooled-key storage (`1` = FP8 E4M3, `0` = FP32)
  BASALT_ASYNC_LOAN_RETURN=0|1  Toggle async TTFT loan return (`1` = default async, `0` = sync refill before decode)
  BASALT_QSA_PREFILL_FP32=MODE  FP32 QSA prefill scorer threshold (`auto`=256K/65536 blocks default, `1`=always 3xTF32, `0`=always BF16, `<blocks>`=custom)
  BASALT_QSA_DEC_TC=0|1         Opt-in sm_89 FP32-acc MMA on decode/verify QSA (`1` = enable, default `0` = bitwise CUDA-core)
  BASALT_BF16_MMA=0|1           Opt-in sm_89 2xBF16 FP32-acc MMA on BF16 projections (`1` = enable, default `0` = bitwise GEMV)
  LOG_FILE=/path/to.log         Tee stdout/stderr to a log file

Examples:
  ./run-qwen4.sh
  ./run-qwen4.sh q5
  ./run-qwen4.sh iq4-512k
  ./run-qwen4.sh gsq-1m
  ./run-qwen4.sh iq4-1m
  ./run-qwen4.sh gsq-nvfp4 --request-lines
  BASALT_PLE_MODEL=/path/to/ngram-Q8_0.gguf ./run-qwen4.sh iq4   # override external PLE table
  BASALT_PLE_MODEL=self ./run-qwen4.sh iq4                       # use trunk's built-in table (only for packs with embedded PLE)
  ./run-qwen4.sh hermes --port 8081
EOF
}

BUILD_SEL="${BASALT_BUILD:-}"
if [[ "${1:-}" == "--build" ]]; then
  BUILD_SEL="${2:?--build requires a version or directory (e.g. v20, v19, bin)}"
  shift 2
elif [[ "${1:-}" == --build=* ]]; then
  BUILD_SEL="${1#--build=}"
  shift
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || "${1:-}" == "--list" ]]; then
  usage
  exit 0
fi

resolve_bin_dir() {
  local sel="$1"
  if [[ -n "$sel" ]]; then
    sel="${sel#iter/}"
    if [[ "$sel" == /* ]]; then
      echo "$sel"
    elif [[ "$sel" == "bin" ]]; then
      echo "$BASALT_DIR/bin"
    elif [[ "$sel" == build-* ]]; then
      echo "$BASALT_DIR/$sel"
    elif [[ "$sel" =~ ^[0-9]+$ ]]; then
      echo "$BASALT_DIR/build-v$sel"
    elif [[ "$sel" == v* ]]; then
      echo "$BASALT_DIR/build-$sel"
    else
      echo "$BASALT_DIR/$sel"
    fi
    return
  fi
  local br
  br="$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
  if [[ "$br" =~ ^iter/(v[0-9A-Za-z._-]+)$ ]] && [[ -x "$BASALT_DIR/build-${BASH_REMATCH[1]}/basalt" ]]; then
    echo "$BASALT_DIR/build-${BASH_REMATCH[1]}"
  elif [[ -x "$BASALT_DIR/build-v20/basalt" ]]; then
    echo "$BASALT_DIR/build-v20"
  elif [[ -x "$BASALT_DIR/build-v20-fix3/basalt" ]]; then
    echo "$BASALT_DIR/build-v20-fix3"
  elif [[ -x "$BASALT_DIR/build-v20-fix2/basalt" ]]; then
    echo "$BASALT_DIR/build-v20-fix2"
  elif [[ -x "$BASALT_DIR/build-v20-fix1/basalt" ]]; then
    echo "$BASALT_DIR/build-v20-fix1"
  elif [[ -x "$BASALT_DIR/build-v19/basalt" ]]; then
    echo "$BASALT_DIR/build-v19"
  elif [[ -x "$BASALT_DIR/build-v18/basalt" ]]; then
    echo "$BASALT_DIR/build-v18"
  elif [[ -x "$BASALT_DIR/build-v17/basalt" ]]; then
    echo "$BASALT_DIR/build-v17"
  elif [[ -x "$BASALT_DIR/build-v16/basalt" ]]; then
    echo "$BASALT_DIR/build-v16"
  elif [[ -x "$BASALT_DIR/build-v15/basalt" ]]; then
    echo "$BASALT_DIR/build-v15"
  elif [[ -x "$BASALT_DIR/build-v14/basalt" ]]; then
    echo "$BASALT_DIR/build-v14"
  elif [[ -x "$BASALT_DIR/build-v13/basalt" ]]; then
    echo "$BASALT_DIR/build-v13"
  elif [[ -x "$BASALT_DIR/build-v12/basalt" ]]; then
    echo "$BASALT_DIR/build-v12"
  else
    echo "$BASALT_DIR/bin"
  fi
}

BIN_DIR="$(resolve_bin_dir "$BUILD_SEL")"
BIN="$BIN_DIR/basalt"
if [[ ! -x "$BIN" ]]; then
  echo "ERROR: Engine binary not found or not executable: $BIN" >&2
  echo "       Run './build-basalt.sh ${BUILD_SEL:-v20}' first or check './build-basalt.sh --list'." >&2
  exit 1
fi

if [[ $# -eq 0 || "${1:-}" == -* ]]; then
  MODE="iq4"
else
  MODE="$1"
  shift
fi

MODE_OVERRIDES=()
case "$MODE" in
  iq4|code|iq4-256k)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    ;;
  iq4-nvfp4|code-nvfp4)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32)
    ;;
  iq4-nvfp4-fp8|code-nvfp4-fp8)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8)
    ;;
  iq4-512k|512k)
    CFG="$CFG_DIR/qwen4-iq4-512k.json"
    ;;
  iq4-512k-fp8|512k-fp8)
    CFG="$CFG_DIR/qwen4-iq4-512k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8)
    ;;
  iq4-512k-k8v4|512k-k8v4)
    CFG="$CFG_DIR/qwen4-iq4-512k.json"
    MODE_OVERRIDES+=(--kv k8v4 --qsa-idx fp32)
    ;;
  iq4-1m|1m|code-1m)
    CFG="$CFG_DIR/qwen4-iq4-1m.json"
    ;;
  iq4-1m-256k|1m-256k)
    CFG="$CFG_DIR/qwen4-iq4-1m.json"
    MODE_OVERRIDES+=(--kv-resident 262144)
    ;;
  iq4-1m-fp8|1m-fp8)
    CFG="$CFG_DIR/qwen4-iq4-1m.json"
    MODE_OVERRIDES+=(--qsa-idx fp8)
    ;;
  iq4-dual|hermes|dual)
    CFG="$CFG_DIR/qwen4-iq4-dual.json"
    ;;
  iq4-dual-nvfp4|hermes-nvfp4|dual-nvfp4)
    CFG="$CFG_DIR/qwen4-iq4-dual.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32)
    ;;
  iq4-lowram|iq4-direct)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--ple-io direct)
    ;;
  iq4-ram)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--ple-io ram)
    ;;
  iq4-auto)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--ple-io auto)
    ;;
  iq4-mtp)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--drafter mtp)
    ;;
  iq4-nomtp)
    CFG="$CFG_DIR/qwen4-iq4-256k.json"
    MODE_OVERRIDES+=(--spec 0 --suffix-draft 0)
    ;;
  q5|research|q5-256k)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    ;;
  q5-nvfp4|research-nvfp4)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32)
    ;;
  q5-nvfp4-fp8|research-nvfp4-fp8)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8)
    ;;
  q5-lowram|q5-direct)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--ple-io direct)
    ;;
  q5-ram)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--ple-io ram)
    ;;
  q5-auto)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--ple-io auto)
    ;;
  q5-512k)
    CFG="$CFG_DIR/qwen4-q5-512k.json"
    ;;
  q5-512k-fp8)
    CFG="$CFG_DIR/qwen4-q5-512k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8)
    ;;
  q5-512k-k8v4)
    CFG="$CFG_DIR/qwen4-q5-512k.json"
    MODE_OVERRIDES+=(--kv k8v4 --qsa-idx fp32)
    ;;
  q5-1m|research-1m)
    CFG="$CFG_DIR/qwen4-q5-1m.json"
    ;;
  q5-1m-256k)
    CFG="$CFG_DIR/qwen4-q5-1m.json"
    MODE_OVERRIDES+=(--kv-resident 262144)
    ;;
  q5-1m-fp8)
    CFG="$CFG_DIR/qwen4-q5-1m.json"
    MODE_OVERRIDES+=(--qsa-idx fp8)
    ;;
  q5-dual|q5-hermes)
    CFG="$CFG_DIR/qwen4-q5-dual.json"
    ;;
  q5-dual-nvfp4|q5-hermes-nvfp4)
    CFG="$CFG_DIR/qwen4-q5-dual.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32)
    ;;
  q5-mtp)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--drafter mtp)
    ;;
  q5-nomtp)
    CFG="$CFG_DIR/qwen4-q5-256k.json"
    MODE_OVERRIDES+=(--spec 0 --suffix-draft 0)
    ;;
  gsq|iq3|gsq-256k)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    ;;
  gsq-nvfp4|iq3-nvfp4)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32)
    ;;
  gsq-nvfp4-fp8|iq3-nvfp4-fp8)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8)
    ;;
  gsq-lowram|gsq-direct|iq3-lowram)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--ple-io direct)
    ;;
  gsq-ram|iq3-ram)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--ple-io ram)
    ;;
  gsq-auto|iq3-auto)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--ple-io auto)
    ;;
  gsq-512k|iq3-512k)
    CFG="$CFG_DIR/qwen4-gsq-512k.json"
    ;;
  gsq-512k-fp8|iq3-512k-fp8)
    CFG="$CFG_DIR/qwen4-gsq-512k.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp8)
    ;;
  gsq-512k-k8v4|iq3-512k-k8v4)
    CFG="$CFG_DIR/qwen4-gsq-512k.json"
    MODE_OVERRIDES+=(--kv k8v4 --qsa-idx fp32)
    ;;
  gsq-1m|iq3-1m)
    CFG="$CFG_DIR/qwen4-gsq-1m.json"
    ;;
  gsq-1m-256k|iq3-1m-256k)
    CFG="$CFG_DIR/qwen4-gsq-1m.json"
    MODE_OVERRIDES+=(--kv-resident 262144)
    ;;
  gsq-1m-fp8|iq3-1m-fp8)
    CFG="$CFG_DIR/qwen4-gsq-1m.json"
    MODE_OVERRIDES+=(--qsa-idx fp8)
    ;;
  gsq-dual|gsq-hermes|iq3-dual)
    CFG="$CFG_DIR/qwen4-gsq-dual.json"
    ;;
  gsq-dual-nvfp4|gsq-hermes-nvfp4|iq3-dual-nvfp4)
    CFG="$CFG_DIR/qwen4-gsq-dual.json"
    MODE_OVERRIDES+=(--kv nvfp4 --qsa-idx fp32)
    ;;
  gsq-mtp)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--drafter mtp)
    ;;
  gsq-nomtp)
    CFG="$CFG_DIR/qwen4-gsq-256k.json"
    MODE_OVERRIDES+=(--spec 0 --suffix-draft 0)
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    echo >&2
    usage >&2
    exit 2
    ;;
esac

EXTRA_ARGS=("${MODE_OVERRIDES[@]}")
[[ -n "${HOST:-}" ]] && EXTRA_ARGS+=(--host "$HOST")
[[ -n "${PORT:-}" ]] && EXTRA_ARGS+=(--port "$PORT")

detect_cuda_root() {
  local env_root="${CUDA_ROOT:-${CUDA_HOME:-}}"
  if [[ -n "$env_root" ]]; then
    echo "${env_root%/}"
    return 0
  fi
  local arch cand nvcc_bin
  arch="$(uname -m 2>/dev/null || echo x86_64)"
  for cand in /opt/cuda /usr/local/cuda; do
    if [[ -d "$cand/lib64" || -d "$cand/targets/${arch}-linux/lib" || -x "$cand/bin/nvcc" ]]; then
      echo "$cand"
      return 0
    fi
  done
  nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
  if [[ -n "$nvcc_bin" ]]; then
    nvcc_bin="$(readlink -f "$nvcc_bin" 2>/dev/null || echo "$nvcc_bin")"
    dirname "$(dirname "$nvcc_bin")"
    return 0
  fi
  echo "/opt/cuda"
}

detect_cuda_libdir() {
  local root="$1"
  local arch cand
  arch="$(uname -m 2>/dev/null || echo x86_64)"
  for cand in "$root/lib64" "$root/targets/${arch}-linux/lib" "$root/lib/${arch}-linux-gnu" "$root/lib"; do
    if [[ -d "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  echo ""
}

CUDA_ROOT="$(detect_cuda_root)"
CUDA_LIBDIR="$(detect_cuda_libdir "$CUDA_ROOT")"
if [[ -n "$CUDA_LIBDIR" ]]; then
  export LD_LIBRARY_PATH="$CUDA_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

TMP_CFG=""
CHILD_PID=""
TEE_PID=""
STOPPING=0
CLEANED_UP=0

cleanup() {
  local rc=$?
  set +e
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    exit "$rc"
  fi
  CLEANED_UP=1
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  if [[ -n "$TMP_CFG" ]]; then
    rm -f "$TMP_CFG" "${TMP_CFG%.json}.totals.json"
  fi
  if [[ -n "$TEE_PID" ]]; then
    exec >&- 2>&-
    local i=0 stat_line="" st=""
    while [[ "$i" -lt 40 ]] && kill -0 "$TEE_PID" 2>/dev/null; do
      if [[ -r "/proc/$TEE_PID/stat" ]]; then
        IFS= read -r stat_line < "/proc/$TEE_PID/stat" || stat_line=""
        st="${stat_line##*) }"
        st="${st%% *}"
        [[ "$st" == "Z" ]] && break
      else
        break
      fi
      sleep 0.05
      i=$((i + 1))
    done
    if [[ "$st" != "Z" ]] && kill -0 "$TEE_PID" 2>/dev/null; then
      kill -KILL "$TEE_PID" 2>/dev/null || true
    fi
    wait "$TEE_PID" 2>/dev/null || true
  fi
  exit "$rc"
}

on_signal() {
  local sig="$1"
  local code=143
  [[ "$sig" == "INT" ]] && code=130
  [[ "$sig" == "HUP" ]] && code=129
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    if [[ "$STOPPING" -eq 0 ]]; then
      STOPPING=1
      # serve/server.py maps SIGTERM to graceful KeyboardInterrupt (sending QUIT to engine);
      # background children started with `&` ignore SIGINT in POSIX shells, so forward as TERM first.
      kill -TERM "$CHILD_PID" 2>/dev/null || true
    elif [[ "$sig" == "INT" ]]; then
      kill -KILL "$CHILD_PID" 2>/dev/null || true
    fi
  elif [[ "$STOPPING" -eq 0 ]]; then
    exit "$code"
  fi
}

RAW_ARGS=("$@")
FILTERED_ARGS=()
idx=0
while (( idx < ${#RAW_ARGS[@]} )); do
  case "${RAW_ARGS[$idx]}" in
    --config)
      if (( idx + 1 >= ${#RAW_ARGS[@]} )); then
        echo "--config requires a file path" >&2
        exit 2
      fi
      CFG="${RAW_ARGS[$((idx + 1))]}"
      idx=$((idx + 2))
      ;;
    --config=*)
      CFG="${RAW_ARGS[$idx]#--config=}"
      idx=$((idx + 1))
      ;;
    *)
      FILTERED_ARGS+=("${RAW_ARGS[$idx]}")
      idx=$((idx + 1))
      ;;
  esac
done
set -- ${FILTERED_ARGS[@]+"${FILTERED_ARGS[@]}"}

if [[ ! -f "$CFG" ]]; then
  echo "Config file not found: $CFG" >&2
  exit 1
fi

if [[ -n "${BASALT_MODEL:-}" || -n "${BASALT_PLE_MODEL:-}" || -n "${LOG_FILE:-}" ]]; then
  trap cleanup EXIT
  trap 'on_signal INT' INT
  trap 'on_signal TERM' TERM
  trap 'on_signal HUP' HUP
fi

if [[ -n "${BASALT_MODEL:-}" || -n "${BASALT_PLE_MODEL:-}" ]]; then
  if [[ -n "${BASALT_MODEL:-}" && ! -f "$BASALT_MODEL" ]]; then
    echo "BASALT_MODEL not found: $BASALT_MODEL" >&2
    exit 1
  fi
  if [[ -n "${BASALT_PLE_MODEL:-}" && "${BASALT_PLE_MODEL}" != "self" && ! -f "$BASALT_PLE_MODEL" ]]; then
    echo "BASALT_PLE_MODEL not found: $BASALT_PLE_MODEL" >&2
    exit 1
  fi
  TMP_CFG="$(mktemp /tmp/basalt-config-XXXXXX.json)"
  "$PY" - "$CFG" "$TMP_CFG" "${BASALT_MODEL:-}" "${BASALT_PLE_MODEL:-}" "$BASALT_DIR" <<'PYEOF'
import json, os, pathlib, sys
src, dst, model, ple_model, basalt_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
sys.path.insert(0, basalt_dir)
base_paths = {
    "api-key-file", "tls-cert", "tls-key", "totals-file",
    "model", "mmproj", "draft-model", "ple-model",
    "expert-profile", "expert-profile-save", "conversation-cache-dir", "control-vector",
}
try:
    from serve.config import CONFIG_PATHS, ENGINE_CONFIG_PATHS
    path_keys = base_paths | set(CONFIG_PATHS) | set(ENGINE_CONFIG_PATHS)
except Exception:
    path_keys = base_paths
src_dir = os.path.dirname(os.path.abspath(src))

def norm_one(v: str) -> str:
    if not v:
        return v
    exp = os.path.expanduser(v)
    if os.path.isabs(exp):
        return exp
    return os.path.normpath(os.path.join(src_dir, exp))

def norm_scaled(item):
    if not isinstance(item, str) or not item:
        return item
    p, sep, scale = item.rpartition(":")
    if sep and p:
        return f"{norm_one(p)}:{scale}"
    return item

def norm_section(sec):
    if not isinstance(sec, dict):
        return
    for raw_k, val in list(sec.items()):
        if not isinstance(raw_k, str):
            continue
        canon = raw_k.strip().lower().replace("_", "-").removeprefix("--")
        if canon == "totals-file" and isinstance(val, str) and val.strip().lower() in ("none", "off"):
            continue
        if canon == "control-vector":
            if isinstance(val, str) and val:
                sec[raw_k] = norm_one(val)
            elif isinstance(val, list):
                sec[raw_k] = [norm_one(x) if isinstance(x, str) and x else x for x in val]
        elif canon == "control-vector-scaled":
            if isinstance(val, str) and val:
                sec[raw_k] = norm_scaled(val)
            elif isinstance(val, list):
                sec[raw_k] = [norm_scaled(x) for x in val]
        elif canon in path_keys:
            if isinstance(val, str) and val:
                sec[raw_k] = norm_one(val)
            elif isinstance(val, list):
                sec[raw_k] = [norm_one(x) if isinstance(x, str) and x else x for x in val]

with open(src, "r", encoding="utf-8") as f:
    data = json.load(f)
norm_section(data)
norm_section(data.get("server"))
norm_section(data.get("engine"))
for entry in (data.get("models") or []):
    norm_section(entry)

if isinstance(data.get("models"), list) and data["models"] and isinstance(data["models"][0], dict):
    m = data["models"][0]
elif isinstance(data.get("engine"), dict):
    m = data["engine"]
else:
    m = data

def find_key(sec, target_canon):
    if not isinstance(sec, dict):
        return None
    for k in list(sec.keys()):
        if isinstance(k, str) and k.strip().lower().replace("_", "-").removeprefix("--") == target_canon:
            return k
    return None

# Keep default totals-file anchored to the original preset config path instead of creating /tmp/basalt-config-*.totals.json.
srv_sec = data.get("server") if isinstance(data.get("server"), dict) else None
if find_key(data, "totals-file") is None and find_key(srv_sec, "totals-file") is None:
    src_totals = str(pathlib.Path(src).resolve().with_suffix(".totals.json"))
    if srv_sec is not None:
        srv_sec["totals-file"] = src_totals
    elif isinstance(data, dict) and data.get("version") == 2:
        data["server"] = {"totals-file": src_totals}

if model:
    mk = find_key(m, "model") or "model"
    m[mk] = os.path.abspath(model)
    eps_k = find_key(m, "expert-profile-save")
    if eps_k is not None:
        m[eps_k] = m[mk] + ".prof"
    ple_k = find_key(m, "ple-model")
    if not ple_model and ple_k is not None and isinstance(m.get(ple_k), str) and not os.path.isfile(m[ple_k]):
        sib = pathlib.Path(m[mk]).parent / os.path.basename(m[ple_k])
        if sib.is_file():
            m[ple_k] = str(sib)
        else:
            m.pop(ple_k, None)
ple_k = find_key(m, "ple-model")
if ple_model == "self":
    for sec in (m, data.get("engine"), data):
        k_pop = find_key(sec, "ple-model")
        if k_pop is not None:
            sec.pop(k_pop, None)
elif ple_model:
    m[ple_k or "ple-model"] = os.path.abspath(ple_model)
with open(dst, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
PYEOF
  CFG="$TMP_CFG"
fi

echo "[run-qwen4] mode=$MODE build=$(basename "$BIN_DIR") bin=$BIN config=$CFG ${MODE_OVERRIDES[*]:+overrides=(${MODE_OVERRIDES[*]})}" >&2

if [[ -z "$TMP_CFG" && -z "${LOG_FILE:-}" ]]; then
  exec "$BIN" serve --config "$CFG" "${EXTRA_ARGS[@]}" "$@"
fi

if [[ -n "${LOG_FILE:-}" ]]; then
  mkdir -p "$(dirname "$LOG_FILE")"
  exec > >(trap '' TERM; exec tee -i -a "$LOG_FILE") 2>&1
  TEE_PID=$!
fi

"$BIN" serve --config "$CFG" "${EXTRA_ARGS[@]}" "$@" &
CHILD_PID=$!

while true; do
  CHILD_RC=0
  wait "$CHILD_PID" || CHILD_RC=$?
  if ! kill -0 "$CHILD_PID" 2>/dev/null; then
    break
  fi
done
CHILD_PID=""
exit "$CHILD_RC"
