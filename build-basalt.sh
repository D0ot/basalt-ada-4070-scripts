#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_DIR="$ROOT/Basalt-Ada"
BIN_DIR="$BASALT_DIR/bin"
SHIPPED_EXES=(basalt basalt-bench basalt-probe basalt-vision)

usage() {
  cat <<'EOF'
Usage:
  ./build-basalt.sh [v<N>] [options]
  ./build-basalt.sh --snapshot-bin <v<N>> [--from-build <dir>]
  ./build-basalt.sh --use <v<N>>
  ./build-basalt.sh --list

Builds Basalt-Ada into an isolated versioned CMake directory (Basalt-Ada/build-v<N>)
WITHOUT modifying Basalt-Ada's CMake files. After linking, shipped executables
(basalt, basalt-bench, basalt-probe, basalt-vision) are archived directly inside
Basalt-Ada/build-v<N>/ alongside basalt-device and Qwen4 unit/CUDA parity test
binaries so multiple iterations can be verified and benchmarked side-by-side:
  - Basalt-Ada/build-v<N>/basalt        (install_root() still resolves to Basalt-Ada/)
  - Basalt-Ada/build-v<N>/basalt-bench  (default_engine() auto-picks sibling basalt)
  - Basalt-Ada/build-v<N>/basalt-probe  (default_engine() auto-picks sibling basalt)
  - Basalt-Ada/build-v<N>/basalt-vision (modelfile.py auto-picks sibling basalt-vision)

Options:
  --testing               Configure with -DBUILD_TESTING=ON (default: ON; builds the curated parity & unit-test suite)
  --no-testing            Configure with -DBUILD_TESTING=OFF (fast engine-only build)
  --no-activate           Keep current Basalt-Ada/bin/* untouched after archiving build-v<N>
  --allow-mismatch        Allow building even if scripts repo & Basalt-Ada branches differ
  --models "<list>"       Override BASALT_MODELS (default: "qwen4exp;inkling2")
  --basalt-version <ver>  Override CMake -DBASALT_VERSION stamped into --version (or set BASALT_BUILD_VERSION)
  --cuda-root <dir>       Override CUDA toolkit root (default: CUDA_ROOT/CUDA_HOME, /opt/cuda, /usr/local/cuda, or PATH nvcc)
  --cuda-arch <arch>      Override CMAKE_CUDA_ARCHITECTURES (default: 89)
  --gcc-version <N>       Override GCC/G++ major version (default: auto-detect highest nvcc-supported gcc-N/g++-N)
  -j, --jobs <N>          Parallel build jobs (default: nproc or 32)
  --snapshot-bin <v<N>>   Copy existing Basalt-Ada/bin/* into Basalt-Ada/build-v<N>/ without rebuilding
  --from-build <dir>      Source build dir for basalt-device during --snapshot-bin (default: build-ada)
  --use <v<N>>            Activate an already-built Basalt-Ada/build-v<N>/ into Basalt-Ada/bin/
                          (NOTE: only bin/ consumers read this -- the engine-repo standalone tools
                          and `run-qwen4.sh --build bin`. run-qwen4.sh's default auto-detect still
                          prefers the branch-matched build-v<N>/; pass `--build v<N>` there.)
  --list                  List all versioned Basalt-Ada/build-* directories and active bin/
  -h, --help              Show this help
EOF
}

normalize_ver() {
  local raw="$1"
  raw="${raw#iter/}"
  raw="${raw#build-}"
  if [[ "$raw" =~ ^[0-9]+$ ]]; then
    echo "v${raw}"
  else
    echo "$raw"
  fi
}

detect_branch_ver() {
  local repo="$1"
  local br
  br="$(git -C "$repo" symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
  if [[ "$br" =~ ^iter/(v[0-9A-Za-z._-]+)$ ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo ""
  fi
}

list_builds() {
  echo "=== Versioned Build Directories in $BASALT_DIR ==="
  shopt -s nullglob
  for d in "$BASALT_DIR"/build-*; do
    [[ -d "$d" ]] || continue
    local name
    name="$(basename "$d")"
    local state="missing-basalt"
    [[ -x "$d/basalt" ]] && state="ready"
    local info=""
    if [[ -f "$d/BUILD_INFO.txt" ]]; then
      info="$(tr '\n' ' ' < "$d/BUILD_INFO.txt")"
    fi
    printf "  %-14s [%-13s] %s\n" "$name" "$state" "$info"
  done
  if [[ -x "$BIN_DIR/basalt" ]]; then
    echo "=== Active $BIN_DIR ==="
    if [[ -f "$BIN_DIR/BUILD_INFO.txt" ]]; then
      sed 's/^/  /' "$BIN_DIR/BUILD_INFO.txt"
    else
      ls -lh "$BIN_DIR/basalt"
    fi
  fi
}

detect_cuda_root() {
  local env_root="${CUDA_ROOT:-${CUDA_HOME:-}}"
  if [[ -n "$env_root" ]]; then
    echo "${env_root%/}"
    return 0
  fi
  local cand nvcc_bin
  for cand in /opt/cuda /usr/local/cuda; do
    if [[ -x "$cand/bin/nvcc" ]]; then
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

cuda_max_gcc_major() {
  local root="$1"
  local arch hdr="" cand max_v=""
  arch="$(uname -m 2>/dev/null || echo x86_64)"
  for cand in "$root/include/crt/host_config.h" "$root/targets/${arch}-linux/include/crt/host_config.h"; do
    if [[ -f "$cand" ]]; then
      hdr="$cand"
      break
    fi
  done
  if [[ -n "$hdr" ]]; then
    max_v="$(sed -nE 's/^[[:space:]]*#[[:space:]]*if[[:space:]]+__GNUC__[[:space:]]*>[[:space:]]*([0-9]+).*/\1/p' "$hdr" | head -n 1)"
  fi
  echo "${max_v:-15}"
}

detect_gcc_pair() {
  local max_v="$1"
  local c_bin g_bin v sys_v
  if [[ -n "${GCC_VERSION:-}" ]]; then
    c_bin="$(command -v "gcc-$GCC_VERSION" 2>/dev/null || echo "/usr/bin/gcc-$GCC_VERSION")"
    g_bin="$(command -v "g++-$GCC_VERSION" 2>/dev/null || echo "/usr/bin/g++-$GCC_VERSION")"
    echo "$c_bin;$g_bin"
    return 0
  fi
  if [[ -n "${CC:-}" && -n "${CXX:-}" ]]; then
    echo "$CC;$CXX"
    return 0
  fi
  for ((v = max_v; v >= 11; v--)); do
    c_bin="$(command -v "gcc-$v" 2>/dev/null || true)"
    g_bin="$(command -v "g++-$v" 2>/dev/null || true)"
    if [[ -n "$c_bin" && -n "$g_bin" ]]; then
      echo "$c_bin;$g_bin"
      return 0
    fi
  done
  c_bin="$(command -v gcc 2>/dev/null || true)"
  g_bin="$(command -v g++ 2>/dev/null || true)"
  if [[ -n "$c_bin" && -n "$g_bin" ]]; then
    sys_v="$("$c_bin" -dumpversion 2>/dev/null | cut -d. -f1 || true)"
    if [[ "$sys_v" =~ ^[0-9]+$ && "$sys_v" -le "$max_v" ]]; then
      echo "$c_bin;$g_bin"
      return 0
    fi
  fi
  echo "/usr/bin/gcc-${max_v};/usr/bin/g++-${max_v}"
}

VER=""
ACTION="build"
TESTING_MODE="${BASALT_TESTING:-ON}"
ACTIVATE=1
ALLOW_MISMATCH=0
MODELS="${BASALT_MODELS:-qwen4exp;inkling2}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 32)}"
FROM_BUILD="build-ada"
CUDA_ROOT="${CUDA_ROOT:-}"
CUDA_ARCH="${CUDA_ARCH:-89}"
GCC_VERSION="${GCC_VERSION:-}"
BASALT_BUILD_VERSION="${BASALT_BUILD_VERSION:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --list)
      list_builds
      exit 0
      ;;
    --use)
      ACTION="use"
      VER="$(normalize_ver "${2:?--use requires a version like v20 or v19}")"
      shift 2
      ;;
    --snapshot-bin)
      ACTION="snapshot"
      VER="$(normalize_ver "${2:?--snapshot-bin requires a version like v20}")"
      shift 2
      ;;
    --from-build)
      FROM_BUILD="${2:?--from-build requires a dir name}"
      shift 2
      ;;
    --testing)
      TESTING_MODE="ON"
      shift
      ;;
    --no-testing)
      TESTING_MODE="OFF"
      shift
      ;;
    --no-activate)
      ACTIVATE=0
      shift
      ;;
    --allow-mismatch)
      ALLOW_MISMATCH=1
      shift
      ;;
    --models)
      MODELS="${2:?--models requires a semicolon-separated model list}"
      shift 2
      ;;
    --basalt-version)
      BASALT_BUILD_VERSION="${2:?--basalt-version requires a version string (e.g. 0.5.7-v20)}"
      shift 2
      ;;
    --cuda-root)
      CUDA_ROOT="${2:?--cuda-root requires a directory path}"
      shift 2
      ;;
    --cuda-arch)
      CUDA_ARCH="${2:?--cuda-arch requires a CUDA SM architecture (e.g. 89)}"
      shift 2
      ;;
    --gcc-version)
      GCC_VERSION="${2:?--gcc-version requires a GCC major version (e.g. 13 or 15)}"
      shift 2
      ;;
    -j|--jobs)
      JOBS="${2:?--jobs requires a number}"
      shift 2
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "$VER" ]]; then
        VER="$(normalize_ver "$1")"
        shift
      else
        echo "Unexpected positional argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [[ ! -d "$BASALT_DIR/.git" ]]; then
  echo "ERROR: Inner repository not found at $BASALT_DIR" >&2
  exit 1
fi

if [[ "$ACTION" == "use" ]]; then
  TARGET_DIR="$BASALT_DIR/build-$VER"
  if [[ ! -x "$TARGET_DIR/basalt" ]]; then
    echo "ERROR: $TARGET_DIR/basalt does not exist or is not executable" >&2
    exit 1
  fi
  mkdir -p "$BIN_DIR"
  for exe in "${SHIPPED_EXES[@]}"; do
    if [[ -f "$TARGET_DIR/$exe" ]]; then
      cp -fp "$TARGET_DIR/$exe" "$BIN_DIR/$exe"
    fi
  done
  [[ -f "$TARGET_DIR/BUILD_INFO.txt" ]] && cp -fp "$TARGET_DIR/BUILD_INFO.txt" "$BIN_DIR/BUILD_INFO.txt"
  echo "[build-basalt] Activated build-$VER -> $BIN_DIR"
  exit 0
fi

if [[ "$ACTION" == "snapshot" ]]; then
  TARGET_DIR="$BASALT_DIR/build-$VER"
  if [[ ! -x "$BIN_DIR/basalt" ]]; then
    echo "ERROR: No existing $BIN_DIR/basalt to snapshot" >&2
    exit 1
  fi
  mkdir -p "$TARGET_DIR"
  for exe in "${SHIPPED_EXES[@]}"; do
    if [[ -f "$BIN_DIR/$exe" ]]; then
      cp -fp "$BIN_DIR/$exe" "$TARGET_DIR/$exe"
    fi
  done
  if [[ -x "$BASALT_DIR/$FROM_BUILD/basalt-device" && ! -x "$TARGET_DIR/basalt-device" ]]; then
    cp -fp "$BASALT_DIR/$FROM_BUILD/basalt-device" "$TARGET_DIR/basalt-device"
  fi
  _snap_src_info=""
  if [[ -f "$BIN_DIR/BUILD_INFO.txt" ]]; then
    _snap_src_info="$BIN_DIR/BUILD_INFO.txt"
  elif [[ -f "$BASALT_DIR/$FROM_BUILD/BUILD_INFO.txt" ]]; then
    _snap_src_info="$BASALT_DIR/$FROM_BUILD/BUILD_INFO.txt"
  fi
  _snap_eng_sha=""
  _snap_eng_br=""
  if [[ -n "$_snap_src_info" ]]; then
    _snap_eng_sha="$(sed -n 's/^engine_commit=//p' "$_snap_src_info" | head -n 1)"
    _snap_eng_br="$(sed -n 's/^engine_branch=//p' "$_snap_src_info" | head -n 1)"
  fi
  cat > "$TARGET_DIR/BUILD_INFO.txt" <<EOF
version=$VER
source=snapshot-from-bin
${_snap_eng_br:+engine_branch=$_snap_eng_br
}${_snap_eng_sha:+engine_commit=$_snap_eng_sha
}timestamp=$(date -Is)
EOF
  echo "[build-basalt] Snapshotted existing $BIN_DIR/* into $TARGET_DIR/"
  exit 0
fi

ENGINE_VER="$(detect_branch_ver "$BASALT_DIR")"
ENGINE_BR="$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || git -C "$BASALT_DIR" rev-parse --short HEAD)"
SCRIPTS_BR="$(git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || git -C "$ROOT" rev-parse --short HEAD)"
ENGINE_SHA="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD)"
SCRIPTS_SHA="$(git -C "$ROOT" rev-parse --short=12 HEAD)"

if [[ -z "$VER" ]]; then
  if [[ -n "$ENGINE_VER" ]]; then
    VER="$ENGINE_VER"
  else
    echo "ERROR: Basalt-Ada is on '$ENGINE_BR' (not iter/v<N>); pass explicit version (e.g. ./build-basalt.sh v20 --allow-mismatch)" >&2
    exit 2
  fi
fi

if [[ "$ALLOW_MISMATCH" -eq 0 ]]; then
  if [[ "$ENGINE_BR" != "iter/$VER" ]]; then
    echo "ERROR: Version mismatch: building '$VER' requires Basalt-Ada on branch 'iter/$VER' (currently '$ENGINE_BR')." >&2
    echo "       Checkout 'iter/$VER' or pass --allow-mismatch to override." >&2
    exit 1
  fi
  if [[ "$SCRIPTS_BR" != "iter/$VER" && "$SCRIPTS_BR" != "main" ]]; then
    echo "ERROR: Dual-repo branch mismatch: scripts repo is on '$SCRIPTS_BR' while Basalt-Ada is on '$ENGINE_BR'." >&2
    echo "       Checkout 'iter/$VER' in both repos (or pass --allow-mismatch)." >&2
    exit 1
  fi
fi

BUILD_DIR="$BASALT_DIR/build-$VER"
if [[ "$TESTING_MODE" == "OFF" || "$TESTING_MODE" == "0" ]]; then
  TESTING_FLAG="OFF"
else
  TESTING_FLAG="ON"
fi

CUDA_ROOT="$(detect_cuda_root)"
CUDA_COMPILER="$CUDA_ROOT/bin/nvcc"
if [[ ! -x "$CUDA_COMPILER" ]]; then
  echo "ERROR: nvcc not found at $CUDA_COMPILER (set CUDA_ROOT/CUDA_HOME or --cuda-root)" >&2
  exit 1
fi
CUDA_MAX_GCC="$(cuda_max_gcc_major "$CUDA_ROOT")"
IFS=';' read -r C_COMPILER CXX_COMPILER <<< "$(detect_gcc_pair "$CUDA_MAX_GCC")"
if [[ ! -x "$C_COMPILER" || ! -x "$CXX_COMPILER" ]]; then
  echo "ERROR: Compatible GCC/G++ not found (tried CC=$C_COMPILER, CXX=$CXX_COMPILER; CUDA at $CUDA_ROOT supports GCC <= $CUDA_MAX_GCC)." >&2
  echo "       Set GCC_VERSION=<N> / --gcc-version <N> or CC/CXX explicitly." >&2
  exit 1
fi

BACKUP_DIR=""
restore_bin_on_error() {
  local rc=$?
  if [[ -n "$BACKUP_DIR" && -d "$BACKUP_DIR" ]]; then
    mkdir -p "$BIN_DIR"
    cp -fp "$BACKUP_DIR"/* "$BIN_DIR"/ 2>/dev/null || true
    rm -rf "$BACKUP_DIR"
  fi
  exit "$rc"
}
trap restore_bin_on_error EXIT INT TERM

if [[ -d "$BIN_DIR" ]]; then
  BACKUP_DIR="$(mktemp -d "$BASALT_DIR/.bin-backup-XXXXXX")"
  for exe in "${SHIPPED_EXES[@]}" BUILD_INFO.txt; do
    [[ -f "$BIN_DIR/$exe" ]] && cp -fp "$BIN_DIR/$exe" "$BACKUP_DIR/$exe"
  done
  if [[ -d "$BUILD_DIR" ]]; then
    for exe in "${SHIPPED_EXES[@]}"; do
      [[ -f "$BUILD_DIR/$exe" ]] && cp -fp "$BUILD_DIR/$exe" "$BIN_DIR/$exe"
    done
  fi
fi

echo "[build-basalt] Configuring build-$VER (Basalt-Ada=$ENGINE_BR@$ENGINE_SHA, scripts=$SCRIPTS_BR@$SCRIPTS_SHA, testing=$TESTING_FLAG, cuda=$CUDA_ROOT, arch=$CUDA_ARCH, cxx=$CXX_COMPILER)"
CMAKE_EXTRA_VER=()
if [[ -n "$BASALT_BUILD_VERSION" ]]; then
  CMAKE_EXTRA_VER+=("-DBASALT_VERSION=${BASALT_BUILD_VERSION}")
fi
cmake -S "$BASALT_DIR" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_COMPILER" \
  -DCMAKE_C_COMPILER="$C_COMPILER" \
  -DCMAKE_CXX_COMPILER="$CXX_COMPILER" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX_COMPILER" \
  -DWERROR=OFF \
  -DBUILD_TESTING="$TESTING_FLAG" \
  "${CMAKE_EXTRA_VER[@]}" \
  "-DBASALT_MODELS=${MODELS}"

# Build shipped binaries + the complete Qwen4-35B-A3B / Flash-Next unit, CPU SIMD, PLE/Direct-IO,
# NVFP4/FP8-Indexer, BF16-MMA, Fused-IQ/MoE, and sm_89 CUDA prefill/decode/head parity suite
# (patch/0052 fixes model_qwen4exp_engine linkage across mid_chain_parity/prefill_fused_moe_test/etc.
# and enforces maximum_single <= 288 B kernel stack at build time).
BUILD_TARGETS=(basalt basalt-bench basalt-probe basalt-vision basalt-device)
if [[ "$TESTING_FLAG" == "ON" ]]; then
  BUILD_TARGETS+=(
    model_file_test conversation_cache_test conversation_memory_test conv_cache_test shipped_profiles_test conversation_store_test
    conversation_validation_test
    reply_rows_test conversation_transfer_test loan_moves_test
    conversation_snapshot_test prompt_split_state_test
    nvfp4_idx_fp8_host_test
    qwen4exp_ple_io_test qwen4exp_pin_plan_test qwen4exp_kv_batch_test qwen4exp_tier_rank_test
    expert_cache_seg_start_test expert_cache_segmented_test
    prefill_layout_test prefill_fused_iq_test prefill_fused_moe_test
    sampler_parity logprobs_parity elementwise_parity dequant_f16_parity quantize_act_parity iq_parity iq_multi_parity
    grammar_guard_test iq_avx2_test iq1_avx2_test iq_avx512_test kq_cpu_rows_test
    draft_policy_test platform_system_test platform_env_test tokenizer_test
    ple_reader_test ple_reader_ram_test ple_q5_1_parity ple_bf16_parity ple_win_parity ple_key_rows_parity
    prefill_mmq_kq_test prefill_mmq_iq1s_test
    qsa_parity qsa_scores_parity dual_dflash2_plan_test v20_fix1_host_test qsa_topk_parity kv_q8_parity kv_hybrid_parity kv_q4_parity
    kv_stream_parity qsa_dec_fused_parity qsa_prompt_attn_parity qsa_seg_parity qsa_mid_parity
    gdn_seg_split_parity dense_ops_parity dense_tc_parity bf16_gemv_parity gqa_attn_parity shared_expert_parity
    rope_parity route_window_parity dec_gdn_parity gr_parity hc8_parity hc_fused_parity
    mid_chain_parity mid_chain_hold cvec_parity s2_expert_grouped_parity
    q5k_head_parity q6k_head_parity q6k_vhead_parity q80_vhead_parity
    native_grouped_parity qsa_dec_attn_parity dec_moe_parity
  )
fi

echo "[build-basalt] Compiling targets (${#BUILD_TARGETS[@]}) in $BUILD_DIR (-j $JOBS)"
cmake --build "$BUILD_DIR" --target "${BUILD_TARGETS[@]}" -j "$JOBS"

for exe in "${SHIPPED_EXES[@]}"; do
  if [[ ! -f "$BIN_DIR/$exe" ]]; then
    echo "ERROR: Expected linked output $BIN_DIR/$exe not found" >&2
    exit 1
  fi
  cp -fp "$BIN_DIR/$exe" "$BUILD_DIR/$exe"
done

cat > "$BUILD_DIR/BUILD_INFO.txt" <<EOF
version=$VER
basalt_version=${BASALT_BUILD_VERSION:-default}
engine_branch=$ENGINE_BR
engine_commit=$ENGINE_SHA
scripts_branch=$SCRIPTS_BR
scripts_commit=$SCRIPTS_SHA
build_testing=$TESTING_FLAG
cuda_root=$CUDA_ROOT
cuda_arch=$CUDA_ARCH
cxx_compiler=$CXX_COMPILER
timestamp=$(date -Is)
EOF

if [[ "$ACTIVATE" -eq 1 ]]; then
  cp -fp "$BUILD_DIR/BUILD_INFO.txt" "$BIN_DIR/BUILD_INFO.txt"
  echo "[build-basalt] Archived to $BUILD_DIR/ and activated in $BIN_DIR/"
else
  rm -f "${SHIPPED_EXES[@]/#/$BIN_DIR/}" "$BIN_DIR/BUILD_INFO.txt"
  if [[ -n "$BACKUP_DIR" && -d "$BACKUP_DIR" ]]; then
    cp -fp "$BACKUP_DIR"/* "$BIN_DIR"/ 2>/dev/null || true
  fi
  echo "[build-basalt] Archived to $BUILD_DIR/ (kept previous $BIN_DIR/ untouched)"
fi

if [[ -n "$BACKUP_DIR" && -d "$BACKUP_DIR" ]]; then
  rm -rf "$BACKUP_DIR"
  BACKUP_DIR=""
fi
trap - EXIT INT TERM

if [[ -x "$BUILD_DIR/basalt-device" ]]; then
  CUDA_LIBDIR="$(detect_cuda_libdir "$CUDA_ROOT")"
  if [[ -n "$CUDA_LIBDIR" ]]; then
    export LD_LIBRARY_PATH="$CUDA_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  "$BUILD_DIR/basalt-device" --selftest
fi

echo "[build-basalt] Ready: $BUILD_DIR/{basalt,basalt-bench,basalt-probe,basalt-vision,basalt-device} (targets=${#BUILD_TARGETS[@]}, testing=$TESTING_FLAG)"
