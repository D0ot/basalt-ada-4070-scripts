#!/usr/bin/env bash
# Self-contained, deterministic Iteration 9-GSQ (iter/v9-gsq) verification & benchmark runner.
# Verifies all 27 GSQ-RCO (TG, TD) expert format pairs bitwise on DEC_MOE + dec_moe_glue,
# checks zero regression on K-quant / NVFP4 parity gates, and optionally benchmarks a real
# ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO GGUF / .basalt pack with fixed seed=42 and rd=0.0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" == "tests" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  ROOT="$SCRIPT_DIR"
fi
BASALT_DIR="$ROOT/Basalt-Ada"
BUILD_DIR="${BUILD_DIR:-$BASALT_DIR/build-v9-gsq}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

GSQ_GGUF="${GSQ_GGUF:-}"
GSQ_PACK="${GSQ_PACK:-}"
REPS=2
SEED=42
MIN_FREE_MIB=11000
RUNNER="${RUNNER:-manual}"
SKIP_REGRESSION=0
SKIP_BENCH=0
BUILD_IF_MISSING=0
REPARSE_DIR=""
OUT_MD="$ROOT/docs/basalt_ada_test_results_iteration9_gsq.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter9-gsq-results-$STAMP"

usage() {
  cat <<'EOF'
Usage: ./tests/test-iter9-gsq.sh [options]

Self-contained Iteration 9-GSQ (iter/v9-gsq) DEC_MOE parity & benchmark suite.
1. Checks free VRAM (>= 11,000 MiB) before touching the GPU.
2. Runs dec_moe_parity --gsq across all 27 Qwen4-35B-A3B GSQ-RCO (TG, TD) pairs
   (2048 x 512, 256 experts top-8: peer math, peer math gu2, route, split route,
   tail, combine, dec_moe_glue, staged split/tail/glue, further peers, fused VRAM,
   and VRAM kind 2/3 — all strictly bitwise equal to native_expert_grouped).
3. Runs representative cold-L2 & glue microbenchmarks (dec_moe_parity --gsq 0,13,23 --bench).
4. Runs regression gates (dec_moe_parity --kq, --nvfp4, native_grouped_parity --glue).
5. If --gguf / --pack (or GSQ_GGUF / GSQ_PACK) are supplied, runs real-weight
   dec_moe_parity <gguf> --bench and lossless basalt-bench (-m <pack> --seed 42, rd=0.0).

Options:
  --build             Run ./build-basalt.sh v9-gsq --testing automatically if binaries are missing
  --gguf <FILE.gguf>  Optional real GSQ-RCO shard-1 GGUF for real-weight dec_moe_parity --bench
  --pack <FILE.basalt> Optional converted GSQ-RCO .basalt pack for DEC_MOE log & basalt-bench check
  -r, --reps <N>      basalt-bench repetitions when --pack is provided (default: 2)
  --runner <WHO>      Record who invoked this single run: manual (default) or agent
  --min-vram <MiB>    Minimum free GPU memory required before running (default: 11000)
  --skip-regression   Skip --kq / --nvfp4 / native_grouped_parity regression gates
  --skip-bench        Skip Stage 2 real-pack basalt-bench even if --pack is set
  --reparse <DIR>     Re-generate Markdown report from an existing /tmp/basalt-iter9-gsq-results-* dir
  --out <FILE.md>     Output Markdown report path (default: docs/basalt_ada_test_results_iteration9_gsq.md)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --build) BUILD_IF_MISSING=1; shift ;;
    --gguf) GSQ_GGUF="${2:?--gguf requires a file path}"; shift 2 ;;
    --pack) GSQ_PACK="${2:?--pack requires a file path}"; shift 2 ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --min-vram) MIN_FREE_MIB="${2:?--min-vram requires MiB}"; shift 2 ;;
    --skip-regression) SKIP_REGRESSION=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --reparse) REPARSE_DIR="${2:?--reparse requires an existing workdir}"; shift 2 ;;
    --out) OUT_MD="${2:?--out requires a path}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$(dirname "$OUT_MD")"

synthesize_report() {
  local src_dir="$1"
  local dst_md="$2"
  local runner_tag="$3"
  "$PY" - "$src_dir" "$dst_md" "$runner_tag" <<'PYEOF'
import json, re, sys
from pathlib import Path

work = Path(sys.argv[1])
out_md = Path(sys.argv[2])
runner_override = sys.argv[3]

env = {}
if (work / "env_info.txt").exists():
    for line in (work / "env_info.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v

runner = env.get("runner") or runner_override or "manual"

lines = []
lines.append("# Basalt-Ada Iteration 9-GSQ (`iter/v9-gsq`) DEC_MOE 验证与基准报告")
lines.append("")
lines.append(f"- **生成时间**：`{env.get('timestamp', '')}`")
lines.append(f"- **本次运行记录**：单次实测（触发主体：`{runner}`，固定随机种子 `seed={env.get('seed', '42')}`，全程 `relaxed-drafting = 0.0` 严格无损）")
lines.append(f"- **双仓分支与提交**：scripts `{env.get('scripts_branch', '')}@{env.get('scripts_head', '')}` | Basalt-Ada `{env.get('engine_branch', '')}@{env.get('engine_head', '')}`")
lines.append(f"- **GPU / 系统基线**：`{env.get('gpu_csv', '')}` | 空闲显存 `{env.get('free_mib', '')} MiB` | `{env.get('uname', '')}`")
lines.append(f"- **原始日志目录**：`{work}`")
lines.append("")

gates_tsv = work / "gates.tsv"
if gates_tsv.exists():
    lines.append("## 1. 算子逐比特等价门禁（Bitwise Parity Gates）")
    lines.append("")
    lines.append("| 门禁项 | 命令 | 退出码 | 结果摘要 |")
    lines.append("| :--- | :--- | :---: | :--- |")
    for row in gates_tsv.read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        name, cmd, rc, summary = row.split("\t", 3)
        badge = "PASS" if rc == "0" else f"FAIL ({rc})"
        lines.append(f"| `{name}` | `{cmd}` | `{badge}` | {summary} |")
    lines.append("")

gsq_bench = work / "dec_moe_gsq_bench.log"
if gsq_bench.exists():
    b_lines = [ln.strip() for ln in gsq_bench.read_text(encoding="utf-8").splitlines() if "bench:" in ln or ln.startswith("layer ")]
    if b_lines:
        lines.append("## 2. GSQ-RCO 代表性层微基准（`2048 x 512, NE=256, K=8`）")
        lines.append("")
        lines.append("```text")
        lines.extend(b_lines)
        lines.append("```")
        lines.append("")

gguf_log = work / "dec_moe_real_gguf.log"
if gguf_log.exists():
    g_lines = [ln.strip() for ln in gguf_log.read_text(encoding="utf-8").splitlines() if "bench:" in ln or ln.startswith("layer ") or ln.startswith("dec_moe_parity:")]
    if g_lines:
        lines.append("## 3. 真实 GSQ-RCO GGUF 权重逐比特门禁与带宽实测")
        lines.append("")
        lines.append("```text")
        lines.extend(g_lines)
        lines.append("```")
        lines.append("")

bench_json = work / "basalt_bench.json"
if bench_json.exists():
    try:
        data = json.loads(bench_json.read_text(encoding="utf-8"))
        lines.append("## 4. `basalt-bench` 端到端无损吞吐实测（`seed=42, rd=0.0`）")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(data, indent=2, ensure_ascii=False)[:4000])
        lines.append("```")
        lines.append("")
    except Exception as exc:
        lines.append(f"- `basalt-bench` JSON 解析提示：`{exc}`")
        lines.append("")

out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[test-iter9-gsq] Wrote report -> {out_md}")
PYEOF
}

if [[ -n "$REPARSE_DIR" ]]; then
  synthesize_report "$REPARSE_DIR" "$OUT_MD" "$RUNNER"
  exit 0
fi

if [[ ! -x "$BUILD_DIR/dec_moe_parity" ]]; then
  if [[ "$BUILD_IF_MISSING" -eq 1 ]]; then
    "$ROOT/build-basalt.sh" v9-gsq --testing
  else
    echo "ERROR: $BUILD_DIR/dec_moe_parity not found. Run './build-basalt.sh v9-gsq --testing' first (or pass --build)." >&2
    exit 1
  fi
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not available on this host." >&2
  exit 1
fi

FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
GPU_CSV="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n1)"
if [[ -z "$FREE_MIB" || "$FREE_MIB" -lt "$MIN_FREE_MIB" ]]; then
  echo "ERROR: Free GPU VRAM is ${FREE_MIB:-0} MiB (< ${MIN_FREE_MIB} MiB required). Stop active GPU workloads first." >&2
  exit 1
fi

mkdir -p "$WORK_DIR"
cat > "$WORK_DIR/env_info.txt" <<EOF
timestamp=$(date -Is)
runner=$RUNNER
seed=$SEED
scripts_branch=$(git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || git -C "$ROOT" rev-parse --short HEAD)
scripts_head=$(git -C "$ROOT" rev-parse --short=12 HEAD)
engine_branch=$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || git -C "$BASALT_DIR" rev-parse --short HEAD)
engine_head=$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD)
gpu_csv=$GPU_CSV
free_mib=$FREE_MIB
uname=$(uname -sr)
EOF

FAIL=0
run_gate() {
  local name="$1"
  local log_file="$2"
  shift 2
  local cmd_str="$*"
  echo "[test-iter9-gsq] Running $name: $cmd_str"
  set +e
  "$@" > "$log_file" 2>&1
  local rc=$?
  set -e
  local summary
  summary="$(tail -n 2 "$log_file" | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g; s/\t/ /g')"
  printf "%s\t%s\t%d\t%s\n" "$name" "$cmd_str" "$rc" "$summary" >> "$WORK_DIR/gates.tsv"
  if [[ "$rc" -ne 0 ]]; then
    echo "  -> FAILED (rc=$rc), see $log_file" >&2
    FAIL=1
  else
    echo "  -> PASS: $summary"
  fi
}

# Stage 1: Full 27-pair GSQ-RCO synthetic parity + representative microbench
run_gate "dec_moe_parity_gsq_27pairs" "$WORK_DIR/dec_moe_gsq_all.log" \
  "$BUILD_DIR/dec_moe_parity" --gsq

run_gate "dec_moe_parity_gsq_bench" "$WORK_DIR/dec_moe_gsq_bench.log" \
  "$BUILD_DIR/dec_moe_parity" --gsq 0,13,23 --bench

if [[ "$SKIP_REGRESSION" -eq 0 ]]; then
  run_gate "dec_moe_parity_kq" "$WORK_DIR/dec_moe_kq.log" \
    "$BUILD_DIR/dec_moe_parity" --kq
  run_gate "dec_moe_parity_nvfp4" "$WORK_DIR/dec_moe_nvfp4.log" \
    "$BUILD_DIR/dec_moe_parity" --nvfp4
  if [[ -x "$BUILD_DIR/native_grouped_parity" ]]; then
    run_gate "native_grouped_glue" "$WORK_DIR/native_grouped_glue.log" \
      "$BUILD_DIR/native_grouped_parity" --glue
  fi
fi

# Stage 2: Optional real GSQ-RCO GGUF & .basalt pack checks
if [[ -n "$GSQ_GGUF" ]]; then
  if [[ ! -f "$GSQ_GGUF" ]]; then
    echo "ERROR: --gguf file not found: $GSQ_GGUF" >&2
    exit 1
  fi
  run_gate "dec_moe_parity_real_gguf" "$WORK_DIR/dec_moe_real_gguf.log" \
    "$BUILD_DIR/dec_moe_parity" "$GSQ_GGUF" --bench
fi

if [[ -n "$GSQ_PACK" && "$SKIP_BENCH" -eq 0 ]]; then
  if [[ ! -f "$GSQ_PACK" ]]; then
    echo "ERROR: --pack file not found: $GSQ_PACK" >&2
    exit 1
  fi
  echo "[test-iter9-gsq] Running basalt-bench on $GSQ_PACK (--seed $SEED, -r $REPS, rd=0.0)"
  set +e
  "$BUILD_DIR/basalt-bench" -m "$GSQ_PACK" -r "$REPS" --seed "$SEED" -o json \
    > "$WORK_DIR/basalt_bench.json" 2> "$WORK_DIR/basalt_bench.stderr.log"
  rc=$?
  set -e
  if grep -q "the device-planned MoE tail is off" "$WORK_DIR/basalt_bench.stderr.log"; then
    rc=99
  fi
  tail_note="$(grep -E "the MoE tail planned on the device|the device-planned MoE tail is off" "$WORK_DIR/basalt_bench.stderr.log" | head -n1 || echo "see stderr log")"
  printf "%s\t%s\t%d\t%s\n" "basalt_bench_gsq_pack" "basalt-bench -m $(basename "$GSQ_PACK") -r $REPS --seed $SEED" "$rc" "$tail_note" >> "$WORK_DIR/gates.tsv"
  [[ "$rc" -ne 0 ]] && FAIL=1
fi

synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
exit "$FAIL"
