#!/usr/bin/env bash
# Self-contained, deterministic Iteration 8 verification & A/B benchmark runner.
# Produces identical results whether invoked manually by the user or by a local agent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_DIR="$ROOT/Basalt-Ada"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

IQ4_PACK="${IQ4_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
Q5_PACK="${Q5_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt}"
IQ4_GGUF="${IQ4_GGUF:-/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
Q5_GGUF="${Q5_GGUF:-/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf}"

REPS=2
SEED=42
TEST_PORT="${TEST_PORT:-18089}"
ONLY_MODEL="all"      # all | iq4 | q5
SKIP_V7=0
SKIP_PARITY=0
SKIP_BENCH=0
SKIP_HTTP=0
QUICK=0
OUT_MD="$ROOT/docs/basalt_ada_test_results_iteration8.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter8-results-$STAMP"

usage() {
  cat <<'EOF'
Usage: ./test-iter8.sh [options]

Self-contained Iteration 8 test & A/B benchmark suite (human- & agent-agnostic).
Runs deterministic unit/CUDA parity gates, seeded basalt-bench (-o json --seed 42),
and real ~11K-context HTTP <think>+C++20 benchmarks across build-v7 and build-v8,
then writes a complete Markdown report to docs/basalt_ada_test_results_iteration8.md.

Options:
  --quick             Fast pass (-r 1 for basalt-bench, T=0.6 only for HTTP test)
  -r, --reps <N>      basalt-bench repetitions per run (default: 2; 1st=cold, 2nd=warm)
  --only <iq4|q5>     Benchmark only UD-IQ4_XS or only UD-Q5_K_XL (default: both)
  --skip-v7           Run only build-v8 (skip build-v7 baseline runs)
  --skip-parity       Skip Stage 1 unit & CUDA parity gates
  --skip-bench        Skip Stage 2 basalt-bench suite
  --skip-http         Skip Stage 3 live HTTP <think>+C++20 suite
  --port <PORT>       Temporary local port for Stage 3 HTTP server (default: 18089)
  --out <FILE.md>     Output Markdown report path (default: docs/basalt_ada_test_results_iteration8.md)
  -h, --help          Show this help

Examples:
  ./test-iter8.sh                    # Full v7 vs v8 suite + Markdown report
  ./test-iter8.sh --quick            # Quick end-to-end check (~8-10 min)
  ./test-iter8.sh --only iq4         # Only UD-IQ4_XS v7 vs v8 (Whole & Listed)
  ./test-iter8.sh --skip-v7 --quick  # Only verify build-v8 quickly
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --quick) QUICK=1; REPS=1; shift ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --only) ONLY_MODEL="${2:?--only requires iq4 or q5}"; shift 2 ;;
    --skip-v7) SKIP_V7=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-http) SKIP_HTTP=1; shift ;;
    --port) TEST_PORT="${2:?--port requires a port number}"; shift 2 ;;
    --out) OUT_MD="${2:?--out requires a path}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$WORK_DIR" "$(dirname "$OUT_MD")"

ACTIVE_SRV_PID=""
cleanup() {
  if [[ -n "$ACTIVE_SRV_PID" ]] && kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
    echo "[test-iter8] Stopping temporary server (PID $ACTIVE_SRV_PID)..." >&2
    pkill -TERM -P "$ACTIVE_SRV_PID" 2>/dev/null || true
    kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

wait_vram_free() {
  local min_free="${1:-11000}"
  for _ in {1..30}; do
    local free_mib
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
    if [[ "${free_mib:-0}" -ge "$min_free" ]]; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR: GPU free VRAM is below ${min_free} MiB ($(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader))." >&2
  echo "       Please stop any running LLM server (basalt/strata) first; refusing to kill external processes." >&2
  exit 1
}

echo "=================================================================="
echo " Basalt-Ada Iteration 8 Deterministic Test Suite"
echo " Workdir : $WORK_DIR"
echo " Report  : $OUT_MD"
echo " Mode    : model=$ONLY_MODEL reps=$REPS quick=$QUICK skip_v7=$SKIP_V7"
echo "=================================================================="

# ------------------------------------------------------------------------------
# Stage 0: Pre-flight checks & environment snapshot
# ------------------------------------------------------------------------------
wait_vram_free 11000

V8_DIR="$BASALT_DIR/build-v8"
V7_DIR="$BASALT_DIR/build-v7"

if [[ ! -x "$V8_DIR/basalt" || ! -x "$V8_DIR/basalt-bench" ]]; then
  echo "ERROR: $V8_DIR/{basalt,basalt-bench} not found. Run './build-basalt.sh v8 --testing' first." >&2
  exit 1
fi
if [[ "$SKIP_V7" -eq 0 && ( ! -x "$V7_DIR/basalt" || ! -x "$V7_DIR/basalt-bench" ) ]]; then
  echo "ERROR: $V7_DIR/{basalt,basalt-bench} not found." >&2
  echo "       Snapshot or build v7 first ('./build-basalt.sh --snapshot-bin v7' or checkout iter/v7 & build)," >&2
  echo "       or pass '--skip-v7' to run v8 only." >&2
  exit 1
fi

{
  echo "timestamp=$(date -Is)"
  echo "uname=$(uname -srm)"
  echo "ulimit_l=$(ulimit -l)"
  echo "scripts_head=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
  echo "scripts_branch=$(git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)"
  echo "engine_head=$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
  echo "engine_branch=$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)"
  echo "gpu_csv=$(nvidia-smi --query-gpu=name,driver_version,clocks.max.mem,power.limit,memory.total,memory.free --format=csv,noheader | head -n1)"
  echo "mem_avail_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  zramctl --output NAME,ALGORITHM,DISKSIZE,DATA,COMPR 2>/dev/null | sed 's/^/zram: /' || true
} > "$WORK_DIR/env_info.txt"

[[ -f "$V7_DIR/BUILD_INFO.txt" ]] && cp "$V7_DIR/BUILD_INFO.txt" "$WORK_DIR/build_v7_info.txt"
[[ -f "$V8_DIR/BUILD_INFO.txt" ]] && cp "$V8_DIR/BUILD_INFO.txt" "$WORK_DIR/build_v8_info.txt"

# Offline config validation
"$PY" - "$BASALT_DIR" "$V8_DIR/basalt" "$ROOT/configs" > "$WORK_DIR/config_check.txt" 2>&1 <<'PYEOF'
import glob, os, sys
basalt_dir, bin_path, cfg_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, basalt_dir)
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
known = engine_flags_of(bin_path)
paths = [x for x in sorted(glob.glob(os.path.join(cfg_dir, "basalt-qwen4-*.json"))) if not x.endswith(".totals.json")]
for p in paths:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ["--config", p])[0]
    check_engine_flags(file_eng, known, p)
    print(f"OK {os.path.basename(p)} alias={a.alias} parallel={a.parallel} flags={len(file_eng)}")
PYEOF
echo "[Stage 0] Environment & $(wc -l < "$WORK_DIR/config_check.txt") JSON configs verified."

# ------------------------------------------------------------------------------
# Stage 1: Unit & CUDA Parity Gates (build-v8)
# ------------------------------------------------------------------------------
PARITY_TSV="$WORK_DIR/parity_results.tsv"
: > "$PARITY_TSV"

run_gate() {
  local name="$1"
  shift
  local log="$WORK_DIR/parity_${name//[^A-Za-z0-9_.-]/_}.log"
  printf "[Stage 1] Running %-30s ... " "$name"
  local t0 t1 rc=0
  t0="$(date +%s.%N)"
  if "$@" > "$log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  t1="$(date +%s.%N)"
  local dur
  dur="$(awk -v a="$t0" -v b="$t1" 'BEGIN {printf "%.2fs", b-a}')"
  local tail_line
  tail_line="$(grep -v '^[[:space:]]*$' "$log" | tail -n 1 | tr '\t' ' ' | cut -c1-120 || true)"
  printf "%s\t%d\t%s\t%s\n" "$name" "$rc" "$dur" "$tail_line" >> "$PARITY_TSV"
  if [[ "$rc" -eq 0 ]]; then
    echo "PASS ($dur)"
  else
    echo "FAIL (rc=$rc, see $log)" >&2
    cat "$log" >&2
    exit 1
  fi
}

if [[ "$SKIP_PARITY" -eq 0 ]]; then
  run_gate "basalt-device --selftest" "$V8_DIR/basalt-device" --selftest
  [[ -x "$V8_DIR/draft_policy_test" ]]     && run_gate "draft_policy_test" "$V8_DIR/draft_policy_test"
  [[ -x "$V8_DIR/platform_system_test" ]]  && run_gate "platform_system_test" "$V8_DIR/platform_system_test"
  [[ -x "$V8_DIR/tokenizer_test" ]]        && run_gate "tokenizer_test" "$V8_DIR/tokenizer_test"
  [[ -x "$V8_DIR/prefill_mmq_kq_test" ]]   && run_gate "prefill_mmq_kq_test" "$V8_DIR/prefill_mmq_kq_test"
  run_gate "route_window_parity" "$V8_DIR/route_window_parity"
  run_gate "q6k_head_parity" "$V8_DIR/q6k_head_parity"
  [[ -x "$V8_DIR/q80_vhead_parity" ]]      && run_gate "q80_vhead_parity" "$V8_DIR/q80_vhead_parity"
  [[ -x "$V8_DIR/native_grouped_parity" ]] && run_gate "native_grouped_parity" "$V8_DIR/native_grouped_parity" --glue
  [[ -x "$V8_DIR/qsa_dec_attn_parity" ]]   && run_gate "qsa_dec_attn_parity" "$V8_DIR/qsa_dec_attn_parity" 5
  [[ -x "$V8_DIR/ple_q5_1_parity" ]]       && run_gate "ple_q5_1_parity" "$V8_DIR/ple_q5_1_parity"
  if [[ -x "$V8_DIR/dec_moe_parity" && -f "$IQ4_GGUF" ]]; then
    run_gate "dec_moe_parity_iq4" "$V8_DIR/dec_moe_parity" "$IQ4_GGUF" 0,1 --bench
  fi
  if [[ -x "$V8_DIR/dec_moe_parity" && -f "$Q5_GGUF" ]]; then
    run_gate "dec_moe_parity_q5" "$V8_DIR/dec_moe_parity" "$Q5_GGUF" 0,1 --bench
  fi
fi

# ------------------------------------------------------------------------------
# Stage 2: Seeded basalt-bench (-o json --seed 42, 100% lossless)
# ------------------------------------------------------------------------------
BENCH_LIST="$WORK_DIR/bench_runs.tsv"
: > "$BENCH_LIST"

run_bench() {
  local tag="$1"
  local label="$2"
  local bin_dir="$3"
  local pack="$4"
  local head_env="$5"

  if [[ ! -f "$pack" ]]; then
    echo "[Stage 2] Skipping $tag (model pack not found: $pack)"
    return 0
  fi
  wait_vram_free 11000
  local log_sub="$WORK_DIR/bench_logs_$tag"
  local out_json="$WORK_DIR/bench_${tag}.json"
  local stderr_log="$WORK_DIR/bench_${tag}.stderr.log"
  mkdir -p "$log_sub"

  echo "[Stage 2] Running basalt-bench [$label] (reps=$REPS, seed=$SEED)..."
  local env_prefix=()
  if [[ -n "$head_env" ]]; then
    env_prefix=(env "BASALT_DFLASH2_HEAD=$head_env")
  fi

  "${env_prefix[@]}" "$bin_dir/basalt-bench" \
    --model "$pack" \
    -o json \
    --seed "$SEED" \
    -p 2048,16384 \
    -t conv,struct,prose \
    -r "$REPS" \
    --logs "$log_sub" \
    -- --kv int8 --max-context 262144 --drafter dflash2 --spec 8 \
       --resident-experts --ple-io ram --prefill-cpu-share 0.5 \
       --vram-reserve-mib 450 --ram-reserve-mib 6144 \
    > "$out_json" 2> "$stderr_log"

  printf "%s\t%s\t%s\t%s\n" "$tag" "$label" "$out_json" "$log_sub" >> "$BENCH_LIST"
}

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  if [[ "$ONLY_MODEL" == "all" || "$ONLY_MODEL" == "iq4" ]]; then
    [[ "$SKIP_V7" -eq 0 ]] && run_bench "iq4_v7" "UD-IQ4_XS · v7 基线 (Whole)" "$V7_DIR" "$IQ4_PACK" ""
    run_bench "iq4_v8_whole"  "UD-IQ4_XS · v8 P1+P2 (Whole)"  "$V8_DIR" "$IQ4_PACK" "whole"
    run_bench "iq4_v8_listed" "UD-IQ4_XS · v8 默认 (Listed)"  "$V8_DIR" "$IQ4_PACK" ""
  fi
  if [[ "$ONLY_MODEL" == "all" || "$ONLY_MODEL" == "q5" ]]; then
    [[ "$SKIP_V7" -eq 0 ]] && run_bench "q5_v7" "UD-Q5_K_XL · v7 基线 (Listed)" "$V7_DIR" "$Q5_PACK" ""
    run_bench "q5_v8" "UD-Q5_K_XL · v8 默认 (Listed)" "$V8_DIR" "$Q5_PACK" ""
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Real ~11K English <think> + C++20 HTTP Server Suite (T=0.6 & T=1.0)
# ------------------------------------------------------------------------------
HTTP_JSONL="$WORK_DIR/http_results.jsonl"
: > "$HTTP_JSONL"

run_http_suite_for_server() {
  local build_ver="$1"
  local mode="$2"
  local label_prefix="$3"
  local srv_log="$WORK_DIR/http_srv_${mode}_${build_ver}.log"

  wait_vram_free 11000
  echo "[Stage 3] Starting server: build=$build_ver mode=$mode port=$TEST_PORT..."
  "$ROOT/run-qwen4.sh" --build "$build_ver" "$mode" --port "$TEST_PORT" --idle-sleep 0 > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!

  local ready=0
  for _ in {1..240}; do
    if ! kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
      echo "ERROR: Server exited prematurely. Last 40 lines of $srv_log:" >&2
      tail -n 40 "$srv_log" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${TEST_PORT}/v1/models" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: Server timed out waiting for readiness ($srv_log)" >&2
    tail -n 40 "$srv_log" >&2
    exit 1
  fi

  local temps=("0.6")
  [[ "$QUICK" -eq 0 ]] && temps+=("1.0")

  for temp in "${temps[@]}"; do
    echo "[Stage 3] Sending ~11K <think>+C++20 request ($label_prefix, temp=$temp, seed=$SEED)..."
    "$PY" - "$TEST_PORT" "$temp" "$SEED" "$srv_log" "$label_prefix" "$build_ver" "$mode" >> "$HTTP_JSONL" <<'PYEOF'
import json, re, subprocess, sys, time, urllib.request

port, temp, seed, srv_log, label, build_ver, mode = (
    int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]),
    sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
)

with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

# Deterministic ~10.5K-token synthetic C++20 engine codebase context including rare identifiers
blocks = []
for idx in range(42):
    blocks.append(f"""
namespace basalt::sm89::module_{idx:02d} {{
struct BasaltSm89VerifyRouterWindowState_{idx:02d} {{
    static constexpr int kHiddenDim = 2048;
    static constexpr int kNumExperts = 256;
    static constexpr int kTopK = 8;
    alignas(64) float partial_logits[8][4];
    uint64_t async_commit_epoch{{0}};
    int32_t accepted_window_tokens[16]{{}};
    double calibrate_window_slope(int width_t, double base_ms, double per_tok_ms) const noexcept {{
        double acc = base_ms + (width_t - 1) * per_tok_ms;
        for (int r = 0; r < kTopK; ++r) {{
            acc += 1e-6 * static_cast<double>((idx_seed(r) ^ static_cast<uint32_t>(width_t)) & 0xffu);
        }}
        return acc;
    }}
    static constexpr uint32_t idx_seed(int r) noexcept {{
        return static_cast<uint32_t>({idx * 2654435761 % 4294967296}u) ^ static_cast<uint32_t>(r * 0x9e3779b9u);
    }}
}};
}} // namespace basalt::sm89::module_{idx:02d}
""")
code_ctx = "\n".join(blocks)
prompt = (
    "Below is an excerpt from a C++20 CUDA speculative decoding engine (`BasaltSm89VerifyRouterWindowState` "
    "and `AsyncCommitStreamOrderFence`).\n\n```cpp\n" + code_ctx + "\n```\n\n"
    "Design and implement a production-grade, lock-free C++20 work-stealing coroutine task scheduler "
    "`AsyncCommitStreamOrderFence` that coordinates CUDA stream event callbacks, per-slot KV arena reservations, "
    "and `BasaltSm89VerifyRouterWindowState` telemetry aggregation across 2 concurrent slots without heap "
    "allocations on the hot path. Think step by step in English first, then provide complete C++20 code."
)

log_before = 0
try:
    with open(srv_log, "rb") as lf:
        lf.seek(0, 2)
        log_before = lf.tell()
except OSError:
    pass

payload = json.dumps({
    "model": model_id,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": temp,
    "top_p": 0.95,
    "seed": seed,
    "max_tokens": 1536,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"enable_thinking": True},
}).encode("utf-8")

req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=payload,
    headers={"Content-Type": "application/json"},
)

t_start = time.perf_counter()
t_first = None
reasoning_chars = 0
content_chars = 0
usage = {}
sampled_rare_hit = False

with urllib.request.urlopen(req, timeout=600) as resp:
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        data_str = line[6:]
        if data_str == "[DONE]":
            break
        obj = json.loads(data_str)
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            cc = delta.get("content") or ""
            if (rc or cc) and t_first is None:
                t_first = time.perf_counter()
            reasoning_chars += len(rc)
            content_chars += len(cc)
            if "BasaltSm89VerifyRouterWindowState" in rc or "BasaltSm89VerifyRouterWindowState" in cc:
                sampled_rare_hit = True

t_end = time.perf_counter()
time.sleep(0.4)

new_log = ""
full_head = ""
try:
    with open(srv_log, "r", encoding="utf-8", errors="replace") as lf:
        full_head = lf.read(32768)
        lf.seek(log_before)
        new_log = lf.read()
except OSError:
    pass

# Parse engine native metrics from server log
# Example: prompt 12538 tokens = 11203 reused + 1335 read in 454 ms (2938.5 tok/s), 2936 generated in 16983 ms (172.9 tok/s), drafts accepted 1853 of 3005
m_srv = re.findall(
    r"prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*"
    r"(\d+)\s+generated\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*drafts\s+accepted\s+(\d+)\s+of\s+(\d+)",
    new_log
)
m_hit = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", new_log)
m_head = re.search(r"basalt dflash2: draft head:\s*(.+)", full_head)
m_slots = re.search(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", full_head)

eng = {}
if m_srv:
    p_tot, p_reuse, p_read, p_ms, p_tps, gen_tok, dec_ms, dec_tps, acc, off = m_srv[-1]
    gen_i, acc_i, off_i = int(gen_tok), int(acc), int(off)
    wins = max(gen_i - acc_i, 1)
    eng = {
        "prompt_tokens": int(p_tot),
        "reused_tokens": int(p_reuse),
        "prefill_ms": int(p_ms),
        "prefill_tps": float(p_tps),
        "gen_tokens": gen_i,
        "decode_ms": int(dec_ms),
        "engine_tps": float(dec_tps),
        "accepted": acc_i,
        "offered": off_i,
        "accept_pct": round(100.0 * acc_i / off_i, 1) if off_i > 0 else 0.0,
        "draft_len": round(off_i / wins, 2),
    }

mem_avail_gib = 0.0
try:
    with open("/proc/meminfo") as mf:
        for ml in mf:
            if ml.startswith("MemAvailable:"):
                mem_avail_gib = round(int(ml.split()[1]) / (1024 * 1024), 2)
except OSError:
    pass

comp_toks = usage.get("completion_tokens") or eng.get("gen_tokens") or 0
wall_dec_s = (t_end - t_first) if (t_first and t_end > t_first) else max(t_end - t_start, 1e-6)

rec = {
    "label": label,
    "build": build_ver,
    "mode": mode,
    "temperature": temp,
    "ttft_s": round((t_first - t_start) if t_first else (t_end - t_start), 2),
    "wall_tps": round(comp_toks / wall_dec_s, 1) if comp_toks else 0.0,
    "reasoning_chars": reasoning_chars,
    "content_chars": content_chars,
    "rare_ident_echoed": sampled_rare_hit,
    "hit_pct": float(m_hit[-1]) if m_hit else None,
    "draft_head": m_head.group(1).strip() if m_head else "",
    "vram_slots": f"{m_slots.group(1)} ({m_slots.group(2)})" if m_slots else "",
    "mem_avail_gib": mem_avail_gib,
    **eng,
}
print(json.dumps(rec, ensure_ascii=False))
PYEOF
  done

  pkill -TERM -P "$ACTIVE_SRV_PID" 2>/dev/null || true
  kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
  wait "$ACTIVE_SRV_PID" 2>/dev/null || true
  ACTIVE_SRV_PID=""
  sleep 2
}

if [[ "$SKIP_HTTP" -eq 0 ]]; then
  if [[ "$ONLY_MODEL" == "all" || "$ONLY_MODEL" == "iq4" ]]; then
    if [[ -f "$IQ4_PACK" ]]; then
      [[ "$SKIP_V7" -eq 0 ]] && run_http_suite_for_server "v7" "iq4" "UD-IQ4_XS · v7"
      run_http_suite_for_server "v8" "iq4" "UD-IQ4_XS · v8"
    fi
  fi
  if [[ "$ONLY_MODEL" == "all" || "$ONLY_MODEL" == "q5" ]]; then
    if [[ -f "$Q5_PACK" ]]; then
      [[ "$SKIP_V7" -eq 0 ]] && run_http_suite_for_server "v7" "q5" "UD-Q5_K_XL · v7"
      run_http_suite_for_server "v8" "q5" "UD-Q5_K_XL · v8"
    fi
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: Synthesize Markdown Report
# ------------------------------------------------------------------------------
"$PY" - "$WORK_DIR" "$OUT_MD" <<'PYEOF'
import json, os, re, sys
from pathlib import Path

work = Path(sys.argv[1])
out_md = Path(sys.argv[2])

env = {}
if (work / "env_info.txt").exists():
    for line in (work / "env_info.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("zram:"):
            k, v = line.split("=", 1)
            env[k] = v

lines = []
lines.append("# Basalt-Ada Iteration 8 自动化测试与 A/B 对标结果报告")
lines.append("")
lines.append(f"- **生成时间**：`{env.get('timestamp', '')}`")
lines.append(f"- **执行方式**：`./test-iter8.sh`（确定性种子 `seed=42`，人工与 Agent 执行结果完全一致，全程 `relaxed-drafting = 0.0` 严格无损）")
lines.append(f"- **双仓分支与提交**：scripts `{env.get('scripts_branch', '')}@{env.get('scripts_head', '')}` | Basalt-Ada `{env.get('engine_branch', '')}@{env.get('engine_head', '')}`")
lines.append(f"- **GPU / 系统基线**：`{env.get('gpu_csv', '')}` | `{env.get('uname', '')}` | `ulimit -l = {env.get('ulimit_l', '')}`")
lines.append(f"- **原始日志与 JSON 归档目录**：`{work}`")
lines.append("")

# 1. Parity section
parity_tsv = work / "parity_results.tsv"
if parity_tsv.exists() and parity_tsv.stat().st_size > 0:
    lines.append("## 1. 单元测试与 CUDA 算子 Parity 门禁（`build-v8`）")
    lines.append("")
    lines.append("| 测试目标 | 退出码 | 耗时 | 末尾输出摘要 |")
    lines.append("| :--- | :---: | ---: | :--- |")
    for row in parity_tsv.read_text(encoding="utf-8").splitlines():
        name, rc, dur, summary = (row.split("\t") + ["", "", "", ""])[:4]
        status = "**PASS (`0`)**" if rc == "0" else f"**FAIL (`{rc}`)**"
        lines.append(f"| `{name}` | {status} | {dur} | `{summary}` |")
    lines.append("")

    rw_log = work / "parity_route_window_parity.log"
    if rw_log.exists():
        rw_txt = rw_log.read_text(encoding="utf-8", errors="replace")
        benches = re.findall(
            r"cold-40L bench T=(\d+): fused_router ([\d.]+) ms/40L \(([\d.]+) us/L\) \| mmvf\+top8 ([\d.]+) ms/40L \(([\d.]+) us/L\)",
            rw_txt
        )
        if benches:
            lines.append("### `route_window_parity` 40 层冷 L2 微基准（`40 x 1 MiB > 32 MiB L2`）")
            lines.append("")
            lines.append("| 窗口宽度 `T` | 新版 256-CTA `fused_router` (ms / 40L) | 单层耗时 (us / L) | 参考 `mmvf + top8` (ms / 40L) |")
            lines.append("| :---: | ---: | ---: | ---: |")
            for t, ms_f, us_f, ms_m, _ in benches:
                lines.append(f"| `T={t}` | **{ms_f} ms** | {us_f} us | {ms_m} ms |")
            lines.append("")

# 2. basalt-bench section
bench_tsv = work / "bench_runs.tsv"
bench_rows = []
window_tables = []
if bench_tsv.exists() and bench_tsv.stat().st_size > 0:
    lines.append("## 2. 标准 `basalt-bench` 严格无损 A/B 对标（`seed=42, rd=0.0`）")
    lines.append("")
    lines.append("| 实验组 | `DFlash2` 草稿头与槽位 | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) | Lossy 标志 |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :---: |")

    for row in bench_tsv.read_text(encoding="utf-8").splitlines():
        tag, label, jpath, ldir = row.split("\t")
        data = json.loads(Path(jpath).read_text(encoding="utf-8"))
        lossy = data.get("lossy") or []
        lossy_str = "`none`" if not lossy else f"`{','.join(lossy)}`"

        # Check engine log in ldir for draft head & slots
        head_info = "—"
        for lg in sorted(Path(ldir).glob("*")):
            if lg.is_file():
                txt = lg.read_text(encoding="utf-8", errors="replace")
                mh = re.search(r"basalt dflash2: draft head:\s*(\w+)", txt)
                ms = re.search(r"expert cache\s+(\d+)\s+slots", txt)
                if mh or ms:
                    head_info = f"`{mh.group(1) if mh else '?'}` / `{ms.group(1) if ms else '?'} slots`"
                    break

        s_map = {item["test"]: item for item in data.get("summary", [])}
        # Warm (last repetition) lookup
        warm_map = {}
        for r in data.get("results", []):
            warm_map[r["test"]] = r

        def fmt_pp(k):
            it = s_map.get(k)
            if not it:
                return "—"
            w = warm_map.get(k, {}).get("engine_tok_s")
            mean_v = it.get("tok_s_mean", 0)
            if w and data.get("repetitions", 1) > 1:
                return f"**{mean_v:.0f}** (热 `{w:.0f}`)"
            return f"**{mean_v:.0f}**"

        def fmt_tg(k):
            it = s_map.get(k)
            if not it:
                return "—"
            w = warm_map.get(k, {}).get("tok_s")
            mean_v = it.get("tok_s_mean", 0)
            acc = it.get("accept_pct_mean", 0)
            dl = it.get("draft_len_mean", 0)
            if w and data.get("repetitions", 1) > 1:
                return f"**{mean_v:.1f}** (热 `{w:.1f}`) · {acc:.1f}% · {dl:.2f}"
            return f"**{mean_v:.1f}** · {acc:.1f}% · {dl:.2f}"

        lines.append(
            f"| **{label}** | {head_info} | {fmt_pp('pp2048')} | {fmt_pp('pp16384')} | "
            f"{fmt_tg('tg conv')} | {fmt_tg('tg struct')} | {fmt_tg('tg prose')} | {lossy_str} |"
        )

        # Collect per-T verify_ms from warm tg conv & tg struct
        for tname in ("tg conv", "tg struct"):
            wr = warm_map.get(tname, {})
            vbt = wr.get("verify_ms_by_t") or {}
            if vbt:
                window_tables.append((label, tname, wr.get("ms_per_window"), vbt))

    lines.append("")

    if window_tables:
        lines.append("### 单窗验证耗时按窗口宽度 `T` 分解（`verify_ms_by_t` 热态中位数）")
        lines.append("")
        lines.append("| 实验组 | 场景 | 总均 `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, tname, mspw, vbt in window_tables:
            def g(k):
                val = vbt.get(str(k))
                return f"{val:.2f}" if val is not None else "—"
            mspw_s = f"{mspw:.2f} ms" if mspw else "—"
            lines.append(f"| **{label}** | `{tname}` | {mspw_s} | {g(1)} | {g(2)} | {g(3)} | {g(4)} | {g(6)} | {g(8)} |")
        lines.append("")

# 3. HTTP real ~11K <think>+C++20 section
http_jsonl = work / "http_results.jsonl"
if http_jsonl.exists() and http_jsonl.stat().st_size > 0:
    lines.append("## 3. 真实 ~11K 上下文英文 `<think>` + C++20 服务态 A/B 实测（`max_tokens=1536, seed=42`）")
    lines.append("")
    lines.append("| 实验组 | 温度 `T` | 槽位与草稿头 | Prompt / 预填充 | 引擎解码 `tok/s` (端到端) | `acc%` · `dl` · `hit%` | 罕见标识符命中 | 宿主机余量 `MemAvailable` |")
    lines.append("| :--- | :---: | :--- | :--- | ---: | :--- | :---: | ---: |")
    for raw in http_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        head_short = "listed" if "listed" in r.get("draft_head", "") else ("whole" if r.get("draft_head") else "—")
        slot_s = f"`{r.get('vram_slots', '—')}` (`{head_short}`)"
        pp_s = f"`{r.get('prompt_tokens', '?')}` tok (`{r.get('prefill_tps', 0):.0f}` tok/s, TTFT `{r.get('ttft_s', 0):.2f}s`)"
        tps_s = f"**{r.get('engine_tps', 0):.1f} tok/s** (`{r.get('wall_tps', 0):.1f}`)"
        adh_s = f"{r.get('accept_pct', 0):.1f}% · {r.get('draft_len', 0):.2f} · {r.get('hit_pct') or 0:.1f}%"
        rare_s = "YES" if r.get("rare_ident_echoed") else "—"
        lines.append(
            f"| **{r['label']}** | `{r['temperature']:.1f}` | {slot_s} | {pp_s} | {tps_s} | {adh_s} | {rare_s} | `{r.get('mem_avail_gib', 0):.2f} GiB` |"
        )
    lines.append("")

out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n" + "=" * 72)
print(f"[Stage 4] Markdown report written to: {out_md}")
print("=" * 72 + "\n")
print("\n".join(lines))
PYEOF
