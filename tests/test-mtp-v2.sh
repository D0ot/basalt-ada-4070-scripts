#!/usr/bin/env bash
# End-to-end automated Qwen4-35B-A3B MTP v2 BF16 download, pre-graft MTP v1 baseline,
# atomic in-place .basalt grafting (mtp/dense + mtp/dense.index + mtp/experts + hc8 + meta),
# and post-graft MTP v2 + dual-slot (parallel=2) A/B evaluation workflow.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASALT_DIR="${BASALT_DIR:-$ROOT/Basalt-Ada}"
BUILD_VER="${BUILD_VER:-v20}"
BUILD_DIR="${BUILD_DIR:-$BASALT_DIR/build-${BUILD_VER#iter/}}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

GSQ_PACK="${GSQ_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
IQ4_PACK="${IQ4_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
Q5_PACK="${Q5_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt}"
PLE_Q8_GGUF="${PLE_Q8_GGUF:-/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf}"
PLE_IO="${PLE_IO:-direct}"
MTP_V2_GGUF="${MTP_V2_GGUF:-/mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16-v2.gguf}"
UNDO_BASE="${UNDO_BASE:-/mnt/storage/doot/models/basalt}"

HF_REPO="unsloth/Qwen4-35B-A3B-GGUF"
HF_FILE="MTP/mtp-Qwen4-35B-A3B-BF16.gguf"

REPS=2
SEED=42
MIN_FREE_MIB=11000
TEST_PORT="${TEST_PORT:-18096}"
RUNNER="${RUNNER:-agent}"
DRY_RUN_ONLY=0
SKIP_BENCH=0
SKIP_DUAL=0
WITH_IQ4_BENCH=0
SCRIPTS_SHA_DEF="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
ENGINE_SHA_DEF="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
OUT_MD="$ROOT/docs/reports/basalt_ada_mtp_v2_eval_report_${SCRIPTS_SHA_DEF}_${ENGINE_SHA_DEF}.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-mtp-v2-$STAMP"
ACTIVE_SRV_PID=""

usage() {
  cat <<'EOF'
Usage: ./tests/test-mtp-v2.sh [options]

Automated Qwen4-35B-A3B MTP v2 in-place .basalt upgrade & strict A/B evaluation suite:
  Stage 0: Offline `scripts/graft-mtp-v2.py --selftest` + process lock / VRAM check
  Stage 1: Resumable download & GGUF header validation of `unsloth/Qwen4-35B-A3B-GGUF`
           `MTP/mtp-Qwen4-35B-A3B-BF16.gguf` (3.76 GB)
  Stage 2: Pre-graft MTP v1 baseline (`basalt-bench --drafter mtp --spec 8 --seed 42`
           + `gsq-dual` parallel=2 concurrent HTTP throughput & dl baseline)
  Stage 3: Dry-run slot check + atomic in-place graft across all present `.basalt` packs
           (`GSQ-RCO`, `UD-IQ4_XS`, `UD-Q5_K_XL`) with `--undo-dir` bit-exact rollback backups
  Stage 4: Post-graft MTP v2 A/B benchmark (`--drafter mtp`, `--drafter dflash2` invariance
           check, and `gsq-dual` parallel=2 concurrent HTTP throughput)
  Stage 5: Writes auditable Markdown report `docs/reports/basalt_ada_mtp_v2_eval_report_<scripts12>_<engine12>.md`

Options:
  --mtp-gguf <FILE.gguf>    Path to MTP v2 BF16 GGUF (default: /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16-v2.gguf)
  --build-ver <VER>         Engine build directory suffix (default: v20)
  --dry-run                 Run Stage 0 + Stage 1 + Stage 3 `--dry-run` without modifying any .basalt file
  --skip-bench              Graft packs only (skip Stage 2/4 basalt-bench & HTTP evaluations)
  --skip-dual               Skip parallel=2 dual-slot HTTP evaluation
  --with-iq4-bench          Also run MTP v1 vs v2 A/B benchmarks on UD-IQ4_XS (in addition to GSQ-RCO)
  -r, --reps <N>            basalt-bench repetitions (default: 2)
  --runner <manual|agent>   Record execution actor in report (default: agent)
  --port <PORT>             Temporary local port for dual-slot HTTP tests (default: 18096)
  --workdir <DIR>           Working directory for logs/JSONs
  --out <FILE.md>           Markdown report output (default: docs/reports/basalt_ada_mtp_v2_eval_report_<scripts12>_<engine12>.md)
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --mtp-gguf) MTP_V2_GGUF="${2:?--mtp-gguf requires path}"; shift 2 ;;
    --build-ver) BUILD_VER="${2:?--build-ver requires version}"; BUILD_DIR="$BASALT_DIR/build-${BUILD_VER#iter/}"; shift 2 ;;
    --dry-run) DRY_RUN_ONLY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-dual) SKIP_DUAL=1; shift ;;
    --with-iq4-bench) WITH_IQ4_BENCH=1; shift ;;
    -r|--reps) REPS="${2:?--reps requires integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual|agent}"; shift 2 ;;
    --port) TEST_PORT="${2:?--port requires port}"; shift 2 ;;
    --workdir) WORK_DIR="${2:?--workdir requires dir}"; shift 2 ;;
    --out) OUT_MD="${2:?--out requires path}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$WORK_DIR" "$(dirname "$OUT_MD")"

stop_active_server() {
  if [[ -n "$ACTIVE_SRV_PID" ]]; then
    kill -TERM -- "-$ACTIVE_SRV_PID" 2>/dev/null || kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
    ACTIVE_SRV_PID=""
    sleep 1
  fi
}
trap stop_active_server EXIT INT TERM

wait_vram_free() {
  local want="${1:-11000}"
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  for _ in $(seq 1 30); do
    local free_mib
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
    if [[ -n "$free_mib" && "$free_mib" -ge "$want" ]]; then
      echo "$free_mib"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: GPU free VRAM below ${want} MiB; stop active GPU processes first." >&2
  exit 1
}

wait_http_ready() {
  local port="$1"
  local log_f="$2"
  for _ in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1 \
       && grep -q "weights  loaded" "$log_f" 2>/dev/null; then
      return 0
    fi
    if [[ -n "$ACTIVE_SRV_PID" ]] && ! kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
      echo "ERROR: basalt serve exited prematurely; tail of $log_f:" >&2
      tail -n 40 "$log_f" >&2 || true
      exit 1
    fi
    sleep 1
  done
  echo "ERROR: server on port $port did not finish loading weights within 180s" >&2
  tail -n 40 "$log_f" >&2 || true
  exit 1
}

# ------------------------------------------------------------------------------
# Stage 0: Offline Grafter Self-Test & Active Process Safety Check
# ------------------------------------------------------------------------------
echo "[Stage 0] Running scripts/graft-mtp-v2.py --selftest ..."
"$PY" "$ROOT/scripts/graft-mtp-v2.py" --basalt-dir "$BASALT_DIR" --selftest

if pgrep -f "basalt.*serve" >/dev/null 2>&1; then
  echo "ERROR: An active 'basalt serve' process is running and may hold .basalt files open. Stop it before grafting." >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# Stage 1: Download & Verify Unsloth MTP v2 BF16 GGUF (3.76 GB)
# ------------------------------------------------------------------------------
mkdir -p "$(dirname "$MTP_V2_GGUF")"
if [[ ! -s "$MTP_V2_GGUF" ]]; then
  echo "[Stage 1] Downloading $HF_REPO :: $HF_FILE -> $MTP_V2_GGUF ..."
  DL_TMP="$(dirname "$MTP_V2_GGUF")/.mtp_v2_dl_tmp"
  mkdir -p "$DL_TMP"
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_REPO" "$HF_FILE" --local-dir "$DL_TMP"
    mv "$DL_TMP/$HF_FILE" "$MTP_V2_GGUF"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$HF_REPO" "$HF_FILE" --local-dir "$DL_TMP"
    mv "$DL_TMP/$HF_FILE" "$MTP_V2_GGUF"
  else
    HF_EP="${HF_ENDPOINT:-https://huggingface.co}"
    curl -fL --retry 5 --retry-delay 3 -C - \
      "${HF_EP%/}/${HF_REPO}/resolve/main/${HF_FILE}" \
      -o "${MTP_V2_GGUF}.part"
    mv "${MTP_V2_GGUF}.part" "$MTP_V2_GGUF"
  fi
  rm -rf "$DL_TMP"
fi

echo "[Stage 1] Auditing MTP v2 GGUF header & SHA-256 ($MTP_V2_GGUF) ..."
"$PY" - "$BASALT_DIR" "$MTP_V2_GGUF" > "$WORK_DIR/mtp_v2_header.json" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "tools"))
sys.path.insert(0, str(Path(sys.argv[1]) / "tools" / "convert"))
import model_sections as S

mtp = S.MtpFromGguf(sys.argv[2])
info = {
    "path": sys.argv[2],
    "size_bytes": Path(sys.argv[2]).stat().st_size,
    "sha256": mtp.source_sha256(),
    "layer": mtp.layer,
    "h": mtp.h,
    "ff": mtp.ff,
    "ne": mtp.ne,
    "tensor_count": len(mtp.tensors),
}
assert (mtp.h, mtp.ff, mtp.ne) == (2048, 512, 256), f"Unexpected MTP geometry: {info}"
print(json.dumps(info, indent=2))
PYEOF
cat "$WORK_DIR/mtp_v2_header.json"

# ------------------------------------------------------------------------------
# Helpers for Stage 2 & Stage 4 Benchmarks
# ------------------------------------------------------------------------------
BENCH_TSV="$WORK_DIR/bench_runs.tsv"
DUAL_JSONL="$WORK_DIR/dual_runs.jsonl"
GRAFT_JSONL="$WORK_DIR/graft_manifests.jsonl"
: > "$BENCH_TSV"
: > "$DUAL_JSONL"
: > "$GRAFT_JSONL"

pack_has_ple() {
  local pack="$1"
  [[ -f "$pack" ]] || return 1
  "$PY" - "$BASALT_DIR" "$pack" <<'PYEOF'
import json, sys
sys.path.insert(0, sys.argv[1] + "/tools")
from model_file import ModelFile
meta = json.loads(ModelFile(sys.argv[2]).read("meta"))
sys.exit(0 if "per_layer_token_embd.weight" in (meta.get("tensors") or {}) else 1)
PYEOF
}

resolve_ple_for_pack() {
  local pack="$1"
  if [[ -f "$PLE_Q8_GGUF" ]]; then
    echo "$PLE_Q8_GGUF"
  elif pack_has_ple "$pack"; then
    echo ""
  elif [[ -f "$GSQ_PACK" ]] && pack_has_ple "$GSQ_PACK"; then
    echo "$GSQ_PACK"
  else
    echo ""
  fi
}

run_drafter_bench() {
  local tag="$1"
  local label="$2"
  local pack="$3"
  local drafter="$4"
  [[ -f "$pack" && -x "$BUILD_DIR/basalt-bench" ]] || return 0
  local out_json="$WORK_DIR/${tag}.json"
  local stderr_log="$WORK_DIR/${tag}.stderr.log"
  local log_sub="$WORK_DIR/logs_${tag}"
  local ple_src
  ple_src="$(resolve_ple_for_pack "$pack")"
  local ple_args=(--ple-io "$PLE_IO")
  if [[ "$PLE_IO" == "direct" ]]; then
    ple_args+=(--ple-row-cache 4194304)
  fi
  if [[ -n "$ple_src" ]]; then
    ple_args+=(--ple-model "$ple_src")
  elif ! pack_has_ple "$pack"; then
    echo "ERROR: $pack has no embedded PLE and PLE_Q8_GGUF not found at $PLE_Q8_GGUF" >&2
    exit 1
  fi
  mkdir -p "$log_sub"
  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Bench] $label (drafter=$drafter, spec=8, seed=$SEED, reps=$REPS, ple=${ple_src:-embedded}) ..."
  "$BUILD_DIR/basalt-bench" \
    --model "$pack" \
    -o json \
    --seed "$SEED" \
    -p 2048 \
    -t conv,struct,prose \
    -r "$REPS" \
    --logs "$log_sub" \
    -- --kv int8 --max-context 262144 --drafter "$drafter" --spec 8 \
       --resident-experts "${ple_args[@]}" --prefill-cpu-share 0.5 \
       --vram-reserve-mib 450 --ram-reserve-mib 6144 \
    > "$out_json" 2> "$stderr_log"
  printf "%s\t%s\t%s\t%s\n" "$tag" "$label" "$drafter" "$out_json" >> "$BENCH_TSV"
}

run_dual_probe() {
  local phase="$1"
  local mode="$2"
  local pack="$3"
  [[ "$SKIP_DUAL" -eq 0 && -f "$pack" && -x "$BUILD_DIR/basalt" ]] || return 0
  local srv_log="$WORK_DIR/dual_${phase}_${mode}.log"
  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Dual] $phase parallel=2 probe ($mode, port=$TEST_PORT) ..."
  setsid env BASALT_MODEL="$pack" "$ROOT/run-qwen4.sh" --build "$BUILD_VER" "$mode" \
    --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 \
    > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  "$PY" - "$TEST_PORT" "$SEED" "$phase" "$mode" "$srv_log" >> "$DUAL_JSONL" <<'PYEOF'
import concurrent.futures, json, os, re, sys, time, urllib.request

port, seed, phase, mode, srv_log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

# Record engine.log byte offset before sending requests so historical runs are never mixed in.
eng_path = None
eng_off = 0
if os.path.exists(srv_log):
    txt0 = open(srv_log, "r", encoding="utf-8", errors="replace").read()
    m_el = re.search(r"\[server\] engine log:\s*(\S+)", txt0)
    if m_el and os.path.exists(m_el.group(1)):
        eng_path = m_el.group(1)
        eng_off = os.path.getsize(eng_path)

prompts = [
    "Implement a C++20 lock-free MPSC intrusive queue with ABA-safe tagged pointers and explain memory orderings.",
    "Derive the roofline arithmetic intensity crossover for 4-bit MoE grouped GEMV on a 571.2 GB/s Ada GPU.",
]

def one_call(idx: int):
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompts[idx]}],
        "temperature": 0.6,
        "seed": seed + idx,
        "max_tokens": 512,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        obj = json.loads(r.read().decode("utf-8"))
    dt = max(1e-6, time.perf_counter() - t0)
    ntok = int((obj.get("usage") or {}).get("completion_tokens") or 0)
    return ntok, ntok / dt

t_all = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    futs = [ex.submit(one_call, 0), ex.submit(one_call, 1)]
    (n0, tps0), (n1, tps1) = [f.result() for f in futs]
dt_all = max(1e-6, time.perf_counter() - t_all)
time.sleep(0.5)

srv_txt = open(srv_log, "r", encoding="utf-8", errors="replace").read() if os.path.exists(srv_log) else ""
eng_delta = ""
if eng_path and os.path.exists(eng_path):
    with open(eng_path, "rb") as ef:
        ef.seek(eng_off)
        eng_delta = ef.read().decode("utf-8", errors="replace")

acc_pct = None
mean_dl = None
batch_tps = None
draft_ms_win = None
windows = None

m_bs = re.findall(
    r"basalt batch spec:\s*([\d.]+)\s+tokens/window/slot\s*\(([\d.]+)\s+slots/window.*?drafts\s+(\d+)\s+accepted\s+of\s+(\d+),\s*draft\s+([\d.]+)\s+ms/window.*?,\s*([\d.]+)\s+tokens/s",
    eng_delta,
)
m_bw = re.findall(r"basalt batch:\s*(\d+)\s+windows,.*?over\s+(\d+)\s+ms\s+of\s+wall\s+time", eng_delta)
if m_bs:
    if len(m_bw) == len(m_bs):
        w_list = [int(x[0]) for x in m_bw]
        ms_list = [int(x[1]) for x in m_bw]
        tot_w = sum(w_list)
        tot_ms = sum(ms_list)
        acc_tot = sum(int(x[2]) for x in m_bs)
        off_tot = sum(int(x[3]) for x in m_bs)
        sw_num = sum(float(b[0]) * float(b[1]) * w for b, w in zip(m_bs, w_list))
        sw_den = sum(float(b[1]) * w for b, w in zip(m_bs, w_list))
        mean_dl = round(sw_num / max(sw_den, 1e-6), 2)
        acc_pct = round(100.0 * acc_tot / max(off_tot, 1), 1)
        draft_ms_win = round(sum(float(b[4]) * w for b, w in zip(m_bs, w_list)) / max(tot_w, 1), 2)
        batch_tps = round(sum(float(b[5]) * ms for b, ms in zip(m_bs, ms_list)) / max(tot_ms, 1), 1)
        windows = tot_w
    else:
        tpw_s, _, acc_s, off_s, dms_s, btps_s = m_bs[-1]
        mean_dl = round(float(tpw_s), 2)
        acc_pct = round(100.0 * int(acc_s) / max(int(off_s), 1), 1)
        draft_ms_win = round(float(dms_s), 2)
        batch_tps = round(float(btps_s), 1)
        if m_bw:
            windows = sum(int(x[0]) for x in m_bw)
else:
    m_done = re.findall(r"\[server\]\s+s\d+\s+done.*?acc=(\d+)%\s+dl=([\d.]+)", srv_txt)
    if m_done:
        acc_pct = round(sum(float(x[0]) for x in m_done) / len(m_done), 1)
        mean_dl = round(sum(float(x[1]) for x in m_done) / len(m_done), 2)

print(json.dumps({
    "phase": phase,
    "mode": mode,
    "wall_s": round(dt_all, 3),
    "total_tokens": n0 + n1,
    "agg_tps": round((n0 + n1) / dt_all, 1),
    "batch_tps": batch_tps,
    "slot0_tps": round(tps0, 1),
    "slot1_tps": round(tps1, 1),
    "accept_pct": acc_pct,
    "mean_dl": mean_dl,
    "draft_ms_win": draft_ms_win,
    "windows": windows,
}))
PYEOF
  stop_active_server
}

# Check whether GSQ_PACK is not yet grafted so Stage 2 captures authentic MTP v1 baseline
NEED_PRE_BENCH=1
if [[ -f "$GSQ_PACK" ]]; then
  ALREADY_V2="$("$PY" - "$BASALT_DIR" "$GSQ_PACK" "$WORK_DIR/mtp_v2_header.json" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "tools"))
import model_file as MF
meta = json.loads(MF.ModelFile(sys.argv[2]).read("meta"))
v2_sha = json.loads(Path(sys.argv[3]).read_text())["sha256"]
print("1" if (meta.get("mtp") or {}).get("source_sha256") == v2_sha else "0")
PYEOF
)"
  [[ "$ALREADY_V2" == "1" ]] && NEED_PRE_BENCH=0
fi

# ------------------------------------------------------------------------------
# Stage 2: Pre-Graft MTP v1 Baseline
# ------------------------------------------------------------------------------
if [[ "$DRY_RUN_ONLY" -eq 0 && "$SKIP_BENCH" -eq 0 && "$NEED_PRE_BENCH" -eq 1 ]]; then
  echo "[Stage 2] Measuring pre-graft MTP v1 baselines ..."
  run_drafter_bench "gsq_mtp_v1" "GSQ-RCO (MTP v1 · solo --drafter mtp)" "$GSQ_PACK" "mtp"
  run_dual_probe "MTP_v1" "gsq-dual" "$GSQ_PACK"
  if [[ "$WITH_IQ4_BENCH" -eq 1 && -f "$IQ4_PACK" ]]; then
    run_drafter_bench "iq4_mtp_v1" "UD-IQ4_XS (MTP v1 · solo --drafter mtp)" "$IQ4_PACK" "mtp"
    run_dual_probe "MTP_v1" "iq4-dual" "$IQ4_PACK"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Dry-Run & Atomic In-Place MTP v2 Grafting Across All 3 Packs
# ------------------------------------------------------------------------------
for item in "gsq:$GSQ_PACK" "iq4:$IQ4_PACK" "q5:$Q5_PACK"; do
  tag="${item%%:*}"
  pack="${item#*:}"
  [[ -f "$pack" ]] || continue
  mf_json="$WORK_DIR/graft_${tag}.json"
  echo "[Stage 3] Dry-run slot check on $pack ..."
  "$PY" "$ROOT/scripts/graft-mtp-v2.py" \
    --basalt-dir "$BASALT_DIR" \
    --mtp-gguf "$MTP_V2_GGUF" \
    --into "$pack" \
    --dry-run \
    --manifest "$mf_json"

  if [[ "$DRY_RUN_ONLY" -eq 0 ]]; then
    undo_dir="${UNDO_BASE}/undo_mtp_v2_${tag}"
    echo "[Stage 3] Live atomic MTP v2 graft on $pack (undo_dir=$undo_dir) ..."
    "$PY" "$ROOT/scripts/graft-mtp-v2.py" \
      --basalt-dir "$BASALT_DIR" \
      --mtp-gguf "$MTP_V2_GGUF" \
      --into "$pack" \
      --undo-dir "$undo_dir" \
      --manifest "$mf_json" \
      --workers 16
  fi
  cat "$mf_json" | tr '\n' ' ' >> "$GRAFT_JSONL"
  echo "" >> "$GRAFT_JSONL"
done

if [[ "$DRY_RUN_ONLY" -eq 1 ]]; then
  echo "[Done] Dry-run completed cleanly; no .basalt files were modified."
  exit 0
fi

# ------------------------------------------------------------------------------
# Stage 4: Post-Graft MTP v2 Benchmarks & DFlash2 Invariance Gate
# ------------------------------------------------------------------------------
if [[ "$SKIP_BENCH" -eq 0 ]]; then
  echo "[Stage 4] Measuring post-graft MTP v2 & DFlash2 invariance ..."
  run_drafter_bench "gsq_mtp_v2"     "GSQ-RCO (MTP v2 · solo --drafter mtp)"      "$GSQ_PACK" "mtp"
  run_drafter_bench "gsq_dflash2_v2" "GSQ-RCO (DFlash2 Listed · post-graft check)" "$GSQ_PACK" "dflash2"
  run_dual_probe "MTP_v2" "gsq-dual" "$GSQ_PACK"
  if [[ "$WITH_IQ4_BENCH" -eq 1 && -f "$IQ4_PACK" ]]; then
    run_drafter_bench "iq4_mtp_v2" "UD-IQ4_XS (MTP v2 · solo --drafter mtp)" "$IQ4_PACK" "mtp"
    run_dual_probe "MTP_v2" "iq4-dual" "$IQ4_PACK"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 5: Synthesize Markdown Report
# ------------------------------------------------------------------------------
"$PY" - "$WORK_DIR" "$OUT_MD" "$RUNNER" <<'PYEOF'
import datetime, json, pathlib, sys

wdir = pathlib.Path(sys.argv[1])
out_md = pathlib.Path(sys.argv[2])
runner = sys.argv[3]

mtp_hdr = json.loads((wdir / "mtp_v2_header.json").read_text(encoding="utf-8"))
lines = [
    "# Basalt-Ada Qwen4-35B-A3B MTP v2 原位嫁接与 A/B 对照实测报告",
    "",
    f"- **生成时间**：`{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}`（执行者：`{runner}`）",
    f"- **MTP v2 源权重**：`{mtp_hdr['path']}`（`{mtp_hdr['size_bytes'] / (1 << 30):.3f} GiB`, `SHA-256: {mtp_hdr['sha256']}`）",
    "- **严格无损约束**：`relaxed-drafting = 0.0` · `\"vision\": \"off\"` · `--seed 42`",
    "",
    "## 1. `.basalt` 原位原子嫁接账本（`mtp/*` + `hc8` + `meta`）",
    "",
    "| 模型包 | 状态 | 旧 `mtp.source_sha256` | 新 `mtp.source_sha256` | 更新 `mtp.* hc8` 矩阵 | 保留主干 `hc8` 矩阵 | 回滚目录 |",
    "| :--- | :---: | :--- | :--- | :---: | :---: | :--- |",
]

for raw in (wdir / "graft_manifests.jsonl").read_text(encoding="utf-8").splitlines():
    if not raw.strip():
        continue
    obj = json.loads(raw)
    pname = pathlib.Path(obj["pack"]).name
    st = obj.get("status", "")
    old_s = (obj.get("old_mtp_source_sha256") or "none")[:16]
    new_s = (obj.get("new_mtp_source_sha256") or obj.get("source_sha256") or "")[:16]
    m_hc = obj.get("mtp_hc8_matrices_updated", "—")
    t_hc = obj.get("trunk_hc8_matrices_preserved", "—")
    undo = obj.get("undo_dir", "—")
    lines.append(f"| `{pname}` | **{st}** | `{old_s}...` | `{new_s}...` | `{m_hc}` | `{t_hc}` | `{undo}` |")
lines.append("")

bench_tsv = wdir / "bench_runs.tsv"
if bench_tsv.exists() and bench_tsv.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 2. 单流 `basalt-bench` 对照（`MTP v1` vs `MTP v2` vs `DFlash2`, `--seed 42`）",
        "",
        "| 实验组 | Drafter | `pp2048` (`tok/s`) | `tg conv` (`warm tok/s · acc · dl`) | `tg struct` (`warm tok/s · acc · dl`) | `tg prose` (`warm tok/s · acc · dl`) | Lossy |",
        "| :--- | :---: | ---: | :--- | :--- | :--- | :---: |",
    ])
    for raw in bench_tsv.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        tag, label, drafter, jpath = raw.split("\t")
        jp = pathlib.Path(jpath)
        if not jp.exists() or jp.stat().st_size == 0:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        s_map = {it["test"]: it for it in data.get("summary", [])}
        by_test = {}
        for it in data.get("results", []):
            by_test.setdefault(it["test"], []).append(it)

        def fmt_tg(k: str) -> str:
            it = s_map.get(k)
            if not it:
                return "—"
            reps = by_test.get(k, [])
            warm = (reps[-1].get("engine_tok_s") or reps[-1].get("tok_s")) if reps else it.get("tok_s_mean", 0.0)
            acc = it.get("accept_pct_mean", 0.0)
            dl = it.get("draft_len_mean", 0.0)
            return f"**{warm:.1f}** · `{acc:.1f}%` · `dl={dl:.2f}`"

        pp = s_map.get("pp2048", {}).get("tok_s_mean", 0.0)
        lossy = "`none`" if not data.get("lossy") else f"`{','.join(data['lossy'])}`"
        lines.append(
            f"| {label} | `{drafter}` | {pp:,.0f} | {fmt_tg('tg conv')} | {fmt_tg('tg struct')} | {fmt_tg('tg prose')} | {lossy} |"
        )
    lines.append("")

dual_f = wdir / "dual_runs.jsonl"
if dual_f.exists() and dual_f.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 3. 双并发 `parallel=2` (`*-dual`) HTTP 实测对照（MTP v1 vs MTP v2）",
        "",
        "| 阶段 | 配置预设 | 引擎 Batch (`tok/s`) | 客户端聚合 (`agg tok/s`) | Slot 0 / Slot 1 (`tok/s`) | 接受率 (`acc%`) | 每槽窗口 (`tok/win/slot`) | 草稿耗时 (`ms/win`) | 窗口数 | 总 Tokens |",
        "| :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for raw in dual_f.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        d = json.loads(raw)
        btps_s = f"**{d['batch_tps']:.1f}**" if d.get("batch_tps") is not None else "—"
        acc_s = f"{d['accept_pct']:.1f}%" if d.get("accept_pct") is not None else "—"
        dl_s = f"{d['mean_dl']:.2f}" if d.get("mean_dl") is not None else "—"
        dms_s = f"{d['draft_ms_win']:.2f}" if d.get("draft_ms_win") is not None else "—"
        win_s = str(d["windows"]) if d.get("windows") is not None else "—"
        lines.append(
            f"| **{d['phase']}** | `{d['mode']}` | {btps_s} | **{d['agg_tps']:.1f}** | {d['slot0_tps']:.1f} / {d['slot1_tps']:.1f} | `{acc_s}` | `{dl_s}` | `{dms_s}` | `{win_s}` | {d['total_tokens']} |"
        )
    lines.append("")

out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[Stage 5] Report written to {out_md}")
PYEOF
