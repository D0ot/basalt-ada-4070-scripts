#!/usr/bin/env bash
# Self-contained, deterministic Iteration 9 verification & A/B benchmark runner.
# Uses fixed seeds (--seed 42) and fixed prompts so manual or agent runs execute the exact same workload.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" == "tests" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  ROOT="$SCRIPT_DIR"
fi
BASALT_DIR="$ROOT/Basalt-Ada"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

IQ4_PACK="${IQ4_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
Q5_PACK="${Q5_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt}"
IQ4_GGUF="${IQ4_GGUF:-/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
Q5_GGUF="${Q5_GGUF:-/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf}"

REPS=2
SEED=42
RUNNER="${RUNNER:-manual}"
TEST_PORT="${TEST_PORT:-18089}"
ONLY_MODEL="all"      # all | iq4 | q5
SKIP_V8=0
SKIP_PARITY=0
SKIP_BENCH=0
SKIP_HTTP=0
QUICK=0
REPARSE_DIR=""
SCRIPTS_SHA_DEF="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
ENGINE_SHA_DEF="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
OUT_MD="$ROOT/docs/reports/basalt_ada_test_results_iteration9_${SCRIPTS_SHA_DEF}_${ENGINE_SHA_DEF}.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter9-results-$STAMP"

usage() {
  cat <<'EOF'
Usage: ./tests/test-iter9.sh [options]

Self-contained Iteration 9 test & A/B benchmark suite.
Validates the 6 streamlined v2 JSON configs, runs 15 deterministic unit/MMQ/CUDA parity gates
(including dec_gdn_parity --bench and hc8_parity --bench), runs seeded basalt-bench (-o json --seed 42),
and runs real ~11K-context HTTP <think>+C++20 benchmarks across build-v8 and build-v9,
writing a complete Markdown report to docs/basalt_ada_test_results_iteration9.md.

Options:
  --quick             Fast pass (-r 1 for basalt-bench, T=0.6 only for HTTP test)
  -r, --reps <N>      basalt-bench repetitions per run (default: 2; 1st=cold, 2nd=warm)
  --runner <WHO>      Record who invoked this single run: manual (default) or agent
  --only <iq4|q5>     Benchmark only UD-IQ4_XS or only UD-Q5_K_XL (default: both)
  --skip-v8           Run only build-v9 (skip build-v8 baseline runs)
  --skip-parity       Skip Stage 1 unit & CUDA parity gates
  --skip-bench        Skip Stage 2 basalt-bench suite
  --skip-http         Skip Stage 3 live HTTP <think>+C++20 suite
  --reparse <DIR>     Re-generate Markdown report from an existing /tmp/basalt-iter9-results-* dir
  --port <PORT>       Temporary local port for Stage 3 HTTP server (default: 18089)
  --out <FILE.md>     Output Markdown report path (default: docs/basalt_ada_test_results_iteration9.md)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --quick) QUICK=1; REPS=1; shift ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --only) ONLY_MODEL="${2:?--only requires iq4 or q5}"; shift 2 ;;
    --skip-v8) SKIP_V8=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-http) SKIP_HTTP=1; shift ;;
    --reparse) REPARSE_DIR="${2:?--reparse requires an existing workdir}"; shift 2 ;;
    --port) TEST_PORT="${2:?--port requires a port number}"; shift 2 ;;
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
        if "=" in line and not line.startswith("zram:"):
            k, v = line.split("=", 1)
            env[k] = v

runner = env.get("runner") or runner_override or "manual"

lines = []
lines.append("# Basalt-Ada Iteration 9 自动化测试与 A/B 对标结果报告")
lines.append("")
lines.append(f"- **生成时间**：`{env.get('timestamp', '')}`")
lines.append(f"- **本次运行记录**：单次实测（触发主体：`{runner}`，固定随机种子 `seed=42`，全程 `relaxed-drafting = 0.0` 严格无损）")
lines.append(f"- **双仓分支与提交**：scripts `{env.get('scripts_branch', '')}@{env.get('scripts_head', '')}` | Basalt-Ada `{env.get('engine_branch', '')}@{env.get('engine_head', '')}`")
lines.append(f"- **GPU / 系统基线**：`{env.get('gpu_csv', '')}` | `{env.get('uname', '')}` | `ulimit -l = {env.get('ulimit_l', '')}`")
lines.append(f"- **原始日志与 JSON 归档目录**：`{work}`")
lines.append("")

cfg_txt = work / "config_check.txt"
if cfg_txt.exists() and cfg_txt.stat().st_size > 0:
    lines.append("## 0. 精简后 6 套正交 v2 JSON 配置离线强校验")
    lines.append("")
    lines.append("| 配置文件 | API 模型别名 (`alias`) | `parallel` | `kv-pool` | 默认采样 (`temp/top_p/top_k`) | 引擎参数项数 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | ---: |")
    for row in cfg_txt.read_text(encoding="utf-8").splitlines():
        if not row.startswith("OK\t"):
            continue
        _, fn, al, par, kvp, smp, nfl = row.split("\t")
        lines.append(f"| `{fn}` | `{al}` | `{par}` | `{kvp}` | `{smp}` | `{nfl}` |")
    lines.append("")

# 1. Parity section
parity_tsv = work / "parity_results.tsv"
if parity_tsv.exists() and parity_tsv.stat().st_size > 0:
    lines.append("## 1. 单元测试与 CUDA 算子 Parity 门禁（`build-v9`，共 15 项）")
    lines.append("")
    lines.append("| 测试目标 | 退出码 | 耗时 | 末尾输出摘要 |")
    lines.append("| :--- | :---: | ---: | :--- |")
    for row in parity_tsv.read_text(encoding="utf-8").splitlines():
        name, rc, dur, summary = (row.split("\t") + ["", "", "", ""])[:4]
        status = "**PASS (`0`)**" if rc == "0" else f"**FAIL (`{rc}`)**"
        lines.append(f"| `{name}` | {status} | {dur} | `{summary}` |")
    lines.append("")

    gdn_log = work / "parity_dec_gdn_parity.log"
    if gdn_log.exists():
        gdn_txt = gdn_log.read_text(encoding="utf-8", errors="replace")
        m_sec = re.search(r"bench \[N=2048 HV=32\]:.*?(?=bench \[N=2560|$)", gdn_txt, re.S)
        if m_sec:
            gdn_rows = re.findall(
                r"T=(\d+)\s+whole\s+ref\s+([\d.]+)\s+us\s*\(\s*(\d+)\s+GB/s\)\s+gdnf1\s+[\d.]+\s+gdnf2\s+([\d.]+)\s+gdnf3\s+([\d.]+)\s+us\s*\(\s*(\d+)\s+GB/s\)",
                m_sec.group(0)
            )
            if gdn_rows:
                lines.append("### `dec_gdn_parity --bench` 单层 GDN 全链路微基准（`N=2048, HK=16, HV=32`，CUDA Graph）")
                lines.append("")
                lines.append("| 窗口宽度 `T` | 旧路径 `ref` (`gdnf=0`, us/L) | `gdnf=2` 融合 (us/L) | 默认 `gdnf=3` 融合+侧流 `z` (us/L) | 30 层累计节省 |")
                lines.append("| :---: | ---: | ---: | ---: | ---: |")
                for t, u_ref, bw_r, u_g2, u_g3, bw_3 in gdn_rows:
                    save_ms = (float(u_ref) - float(u_g3)) * 30.0 / 1000.0
                    lines.append(f"| `T={t}` | {u_ref} us (`{bw_r} GB/s`) | {u_g2} us | **{u_g3} us** (`{bw_3} GB/s`) | `{save_ms:+.2f} ms` |")
                lines.append("")

    hc8_log = work / "parity_hc8_parity.log"
    if hc8_log.exists():
        hc8_txt = hc8_log.read_text(encoding="utf-8", errors="replace")
        hc8_base = re.findall(
            r"read T (\d+) \(cold L2\): 8-bit ([\d.]+) us \(([\d.]+) GB/s of ([\d.]+) MB\) \| bf16 fused_gr ([\d.]+) us \(([\d.]+) GB/s of ([\d.]+) MB\)",
            hc8_txt
        )
        if hc8_base:
            lines.append("### `hc8_parity --bench` 超连接冷 L2 读取基线（`N=2560, HC=4, LR=320`）")
            lines.append("")
            lines.append("| 窗口宽度 `T` | `hc8` 8-bit 读取 (us) | `hc8` 有效带宽 | `bf16 fused_gr` 分块读取 (us) | `bf16` 有效带宽 |")
            lines.append("| :---: | ---: | ---: | ---: | ---: |")
            for t, u8, bw8, mb8, u16, bw16, mb16 in hc8_base:
                lines.append(f"| `T={t}` | **{u8} us** | `{bw8} GB/s` (`{mb8} MB`) | {u16} us | `{bw16} GB/s` (`{mb16} MB`) |")
            lines.append("")

# 2. basalt-bench section
bench_tsv = work / "bench_runs.tsv"
window_tables = []
if bench_tsv.exists() and bench_tsv.stat().st_size > 0:
    lines.append("## 2. 标准 `basalt-bench` 严格无损 A/B 对标（`build-v8` vs `build-v9`, `seed=42, rd=0.0`）")
    lines.append("")
    lines.append("| 实验组 | `DFlash2` 草稿头与槽位 | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) | Lossy 标志 |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :---: |")

    for row in bench_tsv.read_text(encoding="utf-8").splitlines():
        tag, label, jpath, ldir = row.split("\t")
        data = json.loads(Path(jpath).read_text(encoding="utf-8"))
        lossy = data.get("lossy") or []
        lossy_str = "`none`" if not lossy else f"`{','.join(lossy)}`"

        head_info = "—"
        for lg in sorted(Path(ldir).glob("*")):
            if lg.is_file():
                txt = lg.read_text(encoding="utf-8", errors="replace")
                mh = re.search(r"basalt dflash2: draft head:\s*(\w+)", txt)
                mdf = re.search(r"basalt (?:dflash2|verify):", txt)
                ms = re.search(r"expert cache\s+(\d+)\s+slots", txt)
                if mh or mdf or ms:
                    hmode = mh.group(1) if mh else ("whole" if mdf else "—")
                    head_info = f"`{hmode}` / `{ms.group(1) if ms else '?'} slots`"
                    break

        s_map = {item["test"]: item for item in data.get("summary", [])}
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

        for tname in ("tg conv", "tg struct", "tg prose"):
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
    lines.append("| 实验组 | 模型 `alias` | 温度 `T` | 槽位与草稿头 | Prompt / TTFT | 解码吞吐 (引擎 / SSE端到端) | `acc%` · `dl` · `hit%` | 罕见标识符命中 | 宿主机余量 `MemAvailable` |")
    lines.append("| :--- | :--- | :---: | :--- | :--- | ---: | :--- | :---: | ---: |")
    for raw in http_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        dh = r.get("draft_head", "")
        head_short = "listed" if "listed" in dh else ("whole" if dh else "—")
        vslots = r.get("vram_slots") or "—"
        slot_s = f"`{vslots}` (`{head_short}`)" if vslots != "—" else "—"
        ptok = r.get("prompt_tokens")
        ptps = r.get("prefill_tps")
        if ptok and ptps:
            pp_s = f"`{ptok}` tok (`{ptps:.0f}` tok/s, TTFT `{r.get('ttft_s', 0):.2f}s`)"
        elif ptok:
            pp_s = f"`{ptok}` tok (TTFT `{r.get('ttft_s', 0):.2f}s`)"
        else:
            pp_s = f"TTFT `{r.get('ttft_s', 0):.2f}s`"
        etps = r.get("engine_tps") or 0.0
        wtps = r.get("wall_tps") or 0.0
        tps_s = f"**{etps:.1f}** / `{wtps:.1f} tok/s`" if etps > 0 else f"**{wtps:.1f} tok/s** (SSE)"
        if r.get("offered"):
            adh_s = f"{r.get('accept_pct', 0):.1f}% · {r.get('draft_len', 0):.2f} · {r.get('hit_pct') or 0:.1f}%"
        else:
            adh_s = "—"
        rare_s = "YES" if r.get("rare_ident_echoed") else "—"
        lines.append(
            f"| **{r['label']}** | `{r.get('model_id', '')}` | `{r['temperature']:.1f}` | {slot_s} | {pp_s} | {tps_s} | {adh_s} | {rare_s} | `{r.get('mem_avail_gib', 0):.2f} GiB` |"
        )
    lines.append("")

out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n" + "=" * 72)
print(f"[Report] Markdown report written to: {out_md}")
print("=" * 72 + "\n")
print("\n".join(lines))
PYEOF
}

if [[ -n "$REPARSE_DIR" ]]; then
  if [[ ! -d "$REPARSE_DIR" ]]; then
    echo "ERROR: --reparse directory does not exist: $REPARSE_DIR" >&2
    exit 1
  fi
  synthesize_report "$REPARSE_DIR" "$OUT_MD" "$RUNNER"
  exit 0
fi

mkdir -p "$WORK_DIR"

ACTIVE_SRV_PID=""
cleanup() {
  if [[ -n "$ACTIVE_SRV_PID" ]] && kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
    echo "[test-iter9] Stopping temporary server (PID $ACTIVE_SRV_PID)..." >&2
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
echo " Basalt-Ada Iteration 9 Deterministic Test Suite"
echo " Workdir : $WORK_DIR"
echo " Report  : $OUT_MD"
echo " Mode    : runner=$RUNNER model=$ONLY_MODEL reps=$REPS quick=$QUICK skip_v8=$SKIP_V8"
echo "=================================================================="

# ------------------------------------------------------------------------------
# Stage 0: Pre-flight checks & 6 JSON configs validation
# ------------------------------------------------------------------------------
wait_vram_free 11000

V9_DIR="$BASALT_DIR/build-v9"
V8_DIR="$BASALT_DIR/build-v8"

if [[ ! -x "$V9_DIR/basalt" || ! -x "$V9_DIR/basalt-bench" ]]; then
  echo "ERROR: $V9_DIR/{basalt,basalt-bench} not found. Run './build-basalt.sh v9 --testing' first." >&2
  exit 1
fi
if [[ "$SKIP_V8" -eq 0 && ( ! -x "$V8_DIR/basalt" || ! -x "$V8_DIR/basalt-bench" ) ]]; then
  echo "ERROR: $V8_DIR/{basalt,basalt-bench} not found." >&2
  echo "       Keep Basalt-Ada/build-v8/ or pass '--skip-v8' to run v9 only." >&2
  exit 1
fi

{
  echo "timestamp=$(date -Is)"
  echo "runner=$RUNNER"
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

[[ -f "$V8_DIR/BUILD_INFO.txt" ]] && cp "$V8_DIR/BUILD_INFO.txt" "$WORK_DIR/build_v8_info.txt"
[[ -f "$V9_DIR/BUILD_INFO.txt" ]] && cp "$V9_DIR/BUILD_INFO.txt" "$WORK_DIR/build_v9_info.txt"

"$PY" - "$BASALT_DIR" "$V9_DIR/basalt" "$ROOT/configs" > "$WORK_DIR/config_check.txt" <<'PYEOF'
import glob, os, sys
basalt_dir, bin_path, cfg_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, basalt_dir)
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
known = engine_flags_of(bin_path)
paths = [x for x in sorted(glob.glob(os.path.join(cfg_dir, "*.json"))) if not x.endswith(".totals.json")]
if len(paths) != 6:
    raise SystemExit(f"Expected exactly 6 streamlined JSON configs in {cfg_dir}, found {len(paths)}")
for p in paths:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ["--config", p])[0]
    check_engine_flags(file_eng, known, p)
    if "--relaxed-drafting" in file_eng or "--relaxed-drafting" in cli_eng:
        raise SystemExit(f"Lossy --relaxed-drafting detected in {p}")
    smp = f"{a.temperature}/{a.top_p}/{a.top_k}"
    print(f"OK\t{os.path.basename(p)}\t{a.alias}\t{a.parallel}\t{a.kv_pool}\t{smp}\t{len(file_eng)}")
PYEOF
echo "[Stage 0] Environment & $(wc -l < "$WORK_DIR/config_check.txt") streamlined JSON configs verified."

# ------------------------------------------------------------------------------
# Stage 1: Unit & CUDA Parity Gates (build-v9, 15 targets)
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
  run_gate "basalt-device --selftest" "$V9_DIR/basalt-device" --selftest
  [[ -x "$V9_DIR/draft_policy_test" ]]     && run_gate "draft_policy_test" "$V9_DIR/draft_policy_test"
  [[ -x "$V9_DIR/platform_system_test" ]]  && run_gate "platform_system_test" "$V9_DIR/platform_system_test"
  [[ -x "$V9_DIR/tokenizer_test" ]]        && run_gate "tokenizer_test" "$V9_DIR/tokenizer_test"
  [[ -x "$V9_DIR/prefill_mmq_kq_test" ]]   && run_gate "prefill_mmq_kq_test" "$V9_DIR/prefill_mmq_kq_test"
  run_gate "dec_gdn_parity" "$V9_DIR/dec_gdn_parity" --bench
  run_gate "hc8_parity" "$V9_DIR/hc8_parity" --bench
  run_gate "route_window_parity" "$V9_DIR/route_window_parity"
  run_gate "q6k_head_parity" "$V9_DIR/q6k_head_parity"
  [[ -x "$V9_DIR/q80_vhead_parity" ]]      && run_gate "q80_vhead_parity" "$V9_DIR/q80_vhead_parity"
  [[ -x "$V9_DIR/native_grouped_parity" ]] && run_gate "native_grouped_parity" "$V9_DIR/native_grouped_parity" --glue
  [[ -x "$V9_DIR/qsa_dec_attn_parity" ]]   && run_gate "qsa_dec_attn_parity" "$V9_DIR/qsa_dec_attn_parity" 5
  [[ -x "$V9_DIR/ple_q5_1_parity" ]]       && run_gate "ple_q5_1_parity" "$V9_DIR/ple_q5_1_parity"
  if [[ -x "$V9_DIR/dec_moe_parity" && -f "$IQ4_GGUF" ]]; then
    run_gate "dec_moe_parity_iq4" "$V9_DIR/dec_moe_parity" "$IQ4_GGUF" 0,1 --bench
  fi
  if [[ -x "$V9_DIR/dec_moe_parity" && -f "$Q5_GGUF" ]]; then
    run_gate "dec_moe_parity_q5" "$V9_DIR/dec_moe_parity" "$Q5_GGUF" 0,1 --bench
  fi
fi

# ------------------------------------------------------------------------------
# Stage 2: Seeded basalt-bench (-o json --seed 42, 100% lossless, v8 vs v9)
# ------------------------------------------------------------------------------
BENCH_LIST="$WORK_DIR/bench_runs.tsv"
: > "$BENCH_LIST"

run_bench() {
  local tag="$1"
  local label="$2"
  local bin_dir="$3"
  local pack="$4"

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
  "$bin_dir/basalt-bench" \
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
    [[ "$SKIP_V8" -eq 0 ]] && run_bench "iq4_v8" "UD-IQ4_XS · v8 基线 (Listed)" "$V8_DIR" "$IQ4_PACK"
    run_bench "iq4_v9" "UD-IQ4_XS · v9 优化栈 (Listed)" "$V9_DIR" "$IQ4_PACK"
  fi
  if [[ "$ONLY_MODEL" == "all" || "$ONLY_MODEL" == "q5" ]]; then
    [[ "$SKIP_V8" -eq 0 ]] && run_bench "q5_v8" "UD-Q5_K_XL · v8 基线 (Listed)" "$V8_DIR" "$Q5_PACK"
    run_bench "q5_v9" "UD-Q5_K_XL · v9 优化栈 (Listed)" "$V9_DIR" "$Q5_PACK"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Real ~11K English <think> + C++20 HTTP Server Suite (v8 vs v9)
# ------------------------------------------------------------------------------
HTTP_JSONL="$WORK_DIR/http_results.jsonl"
: > "$HTTP_JSONL"

run_http_suite_for_server() {
  local build_ver="$1"
  local mode="$2"
  local label_prefix="$3"
  local expected_alias="$4"
  local srv_log="$WORK_DIR/http_srv_${mode}_${build_ver}.log"

  wait_vram_free 11000
  echo "[Stage 3] Starting server: build=$build_ver mode=$mode port=$TEST_PORT..."
  "$ROOT/run-qwen4.sh" --build "$build_ver" "$mode" --port "$TEST_PORT" --request-lines --idle-sleep 0 > "$srv_log" 2>&1 &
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
    "$PY" - "$TEST_PORT" "$temp" "$SEED" "$srv_log" "$label_prefix" "$build_ver" "$mode" "$expected_alias" >> "$HTTP_JSONL" <<'PYEOF'
import json, os, re, sys, time, urllib.request

port, temp, seed, srv_log, label, build_ver, mode, expected_alias = (
    int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]),
    sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8]
)

with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
if expected_alias and model_id != expected_alias:
    raise SystemExit(f"Alias mismatch on /v1/models: got {model_id!r}, expected {expected_alias!r}")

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

eng_log_path = ""
srv_before = 0
eng_before = 0
try:
    with open(srv_log, "r", encoding="utf-8", errors="replace") as sf:
        stxt = sf.read()
        srv_before = len(stxt.encode("utf-8"))
        m_el = re.search(r"\[server\] engine log:\s*(\S+)", stxt)
        if m_el and os.path.exists(m_el.group(1)):
            eng_log_path = m_el.group(1)
            eng_before = os.path.getsize(eng_log_path)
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
full_reasoning = []
full_content = []
usage = {}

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
            if rc:
                full_reasoning.append(rc)
            if cc:
                full_content.append(cc)

t_end = time.perf_counter()
time.sleep(0.5)

reasoning_str = "".join(full_reasoning)
content_str = "".join(full_content)
sampled_rare_hit = ("BasaltSm89VerifyRouterWindowState" in reasoning_str) or ("BasaltSm89VerifyRouterWindowState" in content_str)

if not eng_log_path:
    try:
        with open(srv_log, "r", encoding="utf-8", errors="replace") as sf:
            m_el = re.search(r"\[server\] engine log:\s*(\S+)", sf.read())
            if m_el and os.path.exists(m_el.group(1)):
                eng_log_path = m_el.group(1)
    except OSError:
        pass

new_log = ""
full_head = ""
for lpath, off in ((eng_log_path, eng_before), (srv_log, srv_before)):
    if not lpath or not os.path.exists(lpath):
        continue
    try:
        with open(lpath, "rb") as lf:
            full_head += lf.read(max(off, 524288)).decode("utf-8", errors="replace") + "\n"
            lf.seek(off)
            new_log += lf.read().decode("utf-8", errors="replace") + "\n"
    except OSError:
        pass

m_srv = re.findall(
    r"prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*"
    r"(\d+)\s+generated\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*drafts\s+accepted\s+(\d+)\s+of\s+(\d+)",
    new_log
)
m_hit = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", new_log)
m_head = re.search(r"basalt dflash2: draft head:\s*(.+)", full_head)
m_df = re.search(r"basalt (?:dflash2|verify):", full_head)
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
elif usage.get("prompt_tokens"):
    eng = {"prompt_tokens": int(usage["prompt_tokens"])}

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
    "model_id": model_id,
    "temperature": temp,
    "ttft_s": round((t_first - t_start) if t_first else (t_end - t_start), 2),
    "wall_tps": round(comp_toks / wall_dec_s, 1) if comp_toks else 0.0,
    "reasoning_chars": len(reasoning_str),
    "content_chars": len(content_str),
    "rare_ident_echoed": sampled_rare_hit,
    "hit_pct": float(m_hit[-1]) if m_hit else None,
    "draft_head": m_head.group(1).strip() if m_head else ("whole" if m_df else ""),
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
      [[ "$SKIP_V8" -eq 0 ]] && run_http_suite_for_server "v8" "iq4" "UD-IQ4_XS · v8" "qwen4-35b-a3b-ud-iq4_xs"
      run_http_suite_for_server "v9" "iq4" "UD-IQ4_XS · v9" "qwen4-35b-a3b-ud-iq4_xs"
    fi
  fi
  if [[ "$ONLY_MODEL" == "all" || "$ONLY_MODEL" == "q5" ]]; then
    if [[ -f "$Q5_PACK" ]]; then
      [[ "$SKIP_V8" -eq 0 ]] && run_http_suite_for_server "v8" "q5" "UD-Q5_K_XL · v8" "qwen4-35b-a3b-ud-q5_k_xl"
      run_http_suite_for_server "v9" "q5" "UD-Q5_K_XL · v9" "qwen4-35b-a3b-ud-q5_k_xl"
    fi
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: Synthesize Markdown Report
# ------------------------------------------------------------------------------
synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
