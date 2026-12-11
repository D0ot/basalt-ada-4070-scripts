#!/usr/bin/env bash
# Self-contained, deterministic Iteration 11 (iter/v11) verification, Commit-4 ablation & ultra-long-context runner.
# Covers:
#   Stage 0: 9-config v2 JSON validation + converter/serve unit tests + bench-longctx.py --self-test
#   Phase 0: Upfront baseline (build-v10-gsq) ultra-long-context pre-test (64K->224K int8 & 128K->480K k8v4, IQ4 vs GSQ)
#   Stage 1: 27+ unit/AVX-512/MMQ/QSA/KV/sm_89 CUDA parity gates + hc8_parity inline-q8 micro-bench + IQ1_M gu2 check
#   Stage 2: Seeded basalt-bench (--seed 42, rd=0.0): UD-IQ4_XS (BASALT_HC8_ATTN_Q8=1 vs 0) + GSQ-RCO (RAM & Direct) + optional Q5
#   Stage 3: Live ~13.8K <think>+C++20 HTTP streaming + parallel=2 dual-slot concurrency comparison (iq4-dual vs gsq-dual)
#   Stage 4: iter/v11 (build-v11) ultra-long-context 64K->480K crossover & 3-needle verification (IQ4 vs GSQ)
#   Stage 5: Synthesizes docs/basalt_ada_test_results_iteration11.md
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" == "tests" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  ROOT="$SCRIPT_DIR"
fi
BASALT_DIR="$ROOT/Basalt-Ada"
BUILD_DIR="${BUILD_DIR:-$BASALT_DIR/build-v11}"
BASELINE_VER="${BASELINE_VER:-v10-gsq}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

IQ4_PACK="${IQ4_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
GSQ_PACK="${GSQ_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
Q5_PACK="${Q5_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt}"
GSQ_GGUF="${GSQ_GGUF:-/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"

REPS=2
SEED=42
MIN_FREE_MIB=11000
RUNNER="${RUNNER:-manual}"
TEST_PORT="${TEST_PORT:-18093}"
QUICK=0
PHASE0_ONLY=0
SKIP_PHASE0=0
SKIP_PARITY=0
SKIP_BENCH=0
SKIP_HTTP=0
SKIP_LONGCTX=0
SKIP_DIRECT=0
WITH_Q5=0
TEST_DUAL=1
BUILD_IF_MISSING=0
REPARSE_DIR=""
DEPTHS_256K="${DEPTHS_256K:-65536,131072,229376}"
DEPTHS_512K="${DEPTHS_512K:-131072,262144,393216,491520}"
LONGCTX_MAX_TOKENS="${LONGCTX_MAX_TOKENS:-512}"
SCRIPTS_SHA_DEF="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
ENGINE_SHA_DEF="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
OUT_MD="$ROOT/docs/reports/basalt_ada_test_results_iteration11_${SCRIPTS_SHA_DEF}_${ENGINE_SHA_DEF}.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter11-results-$STAMP"

usage() {
  cat <<'EOF'
Usage: ./tests/test-iter11.sh [options]

Self-contained Iteration 11 (iter/v11) parity, Commit-4 ablation, and 64K-480K ultra-long-context benchmark suite.
All benchmarks strictly enforce `relaxed-drafting = 0.0` and `--seed 42`.

Options:
  --build                   Run `./build-basalt.sh v11 --testing` automatically if build-v11 is missing
  --phase0-only             Run ONLY Phase 0 upfront ultra-long-context baseline pre-test on --baseline-build (default: v10-gsq)
  --skip-phase0             Skip Phase 0 baseline pre-test (use when Phase 0 was already run via --phase0-only)
  --baseline-build <VER>    Baseline build version for Phase 0 pre-test (default: v10-gsq)
  --workdir <DIR>           Reuse/append into a specific work directory (e.g. to combine --phase0-only and --skip-phase0)
  --gguf <FILE.gguf>        Raw GSQ-RCO shard-1 GGUF for 40-layer real-weight `dec_moe_parity` & IQ1_M gu2 micro-bench
  --with-q5                 Also benchmark UD-Q5_K_XL in Stage 2 basalt-bench
  --depths-256k <LIST>      Comma-separated token depths for 256K int8 runs (default: 65536,131072,229376)
  --depths-512k <LIST>      Comma-separated token depths for 512K k8v4 runs (default: 131072,262144,393216,491520)
  --quick                   Fast pass (-r 1, T=0.6 only, 256K depths 64K/192K, 512K depths 128K/256K/384K)
  -r, --reps <N>            basalt-bench repetitions per run (default: 2; 1st=cold, 2nd=warm)
  --runner <WHO>            Record execution actor: manual (default) or agent
  --min-vram <MiB>          Minimum free GPU VRAM required before touching GPU (default: 11000)
  --skip-direct             Skip `--ple-io direct` redundant short-context run in Stage 2/3
  --skip-parity             Skip Stage 1 unit & CUDA parity gates
  --skip-bench              Skip Stage 2 basalt-bench suite
  --skip-http               Skip Stage 3 live ~13.8K HTTP + dual-slot suite
  --skip-longctx            Skip Stage 4 build-v11 ultra-long-context suite
  --no-dual                 Skip parallel=2 dual-slot concurrency comparison in Stage 3
  --port <PORT>             Temporary local port for HTTP benchmarks (default: 18093)
  --reparse <DIR>           Re-generate Markdown report from an existing /tmp/basalt-iter11-results-* dir
  --out <FILE.md>           Output Markdown report path (default: docs/basalt_ada_test_results_iteration11.md)
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --build) BUILD_IF_MISSING=1; shift ;;
    --phase0-only) PHASE0_ONLY=1; shift ;;
    --skip-phase0) SKIP_PHASE0=1; shift ;;
    --baseline-build) BASELINE_VER="${2:?--baseline-build requires a version}"; shift 2 ;;
    --workdir) WORK_DIR="${2:?--workdir requires a directory path}"; shift 2 ;;
    --gguf) GSQ_GGUF="${2:?--gguf requires a file path}"; shift 2 ;;
    --with-q5) WITH_Q5=1; shift ;;
    --depths-256k) DEPTHS_256K="${2:?--depths-256k requires comma-separated depths}"; shift 2 ;;
    --depths-512k) DEPTHS_512K="${2:?--depths-512k requires comma-separated depths}"; shift 2 ;;
    --quick)
      QUICK=1; REPS=1; SKIP_DIRECT=1
      DEPTHS_256K="65536,196608"
      DEPTHS_512K="131072,262144,393216"
      LONGCTX_MAX_TOKENS=384
      shift ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --min-vram) MIN_FREE_MIB="${2:?--min-vram requires MiB}"; shift 2 ;;
    --skip-direct) SKIP_DIRECT=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-http) SKIP_HTTP=1; shift ;;
    --skip-longctx) SKIP_LONGCTX=1; shift ;;
    --no-dual) TEST_DUAL=0; shift ;;
    --port) TEST_PORT="${2:?--port requires a port number}"; shift 2 ;;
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
lines.append("# Basalt-Ada Iteration 11 (`iter/v11`) 验证、算子消融与超长上下文实测报告")
lines.append("")
lines.append(f"- **生成时间**：`{env.get('timestamp', '')}`")
lines.append(f"- **触发主体 (`runner`)**：`{runner}` | **随机种子**：`seed={env.get('seed', '42')}` | **无损约束**：`relaxed-drafting = 0.0`")
lines.append(f"- **双仓分支与提交**：scripts `{env.get('scripts_branch', '')}@{env.get('scripts_head', '')}` | Basalt-Ada `{env.get('engine_branch', '')}@{env.get('engine_head', '')}`")
lines.append(f"- **GPU / 系统基线**：`{env.get('gpu_csv', '')}` | 空闲显存 `{env.get('free_mib', '')} MiB` | `{env.get('uname', '')}` | `ulimit -l = {env.get('ulimit_l', '')}`")
lines.append(f"- **原始日志目录**：`{work}`")
lines.append("")

if (work / "config_check.tsv").exists() and (work / "config_check.tsv").stat().st_size > 0:
    lines.append("## 1. 9 套正交 v2 JSON 配置与离线单元测试门禁（Stage 0）")
    lines.append("")
    lines.append("| 配置文件 | API 模型别名 (`alias`) | `parallel` | `kv-pool` | 引擎参数项数 |")
    lines.append("| :--- | :--- | :---: | :---: | ---: |")
    for row in (work / "config_check.tsv").read_text(encoding="utf-8").splitlines():
        if not row.startswith("OK\t"):
            continue
        _, fn, al, par, kvp, nfl = row.split("\t")
        lines.append(f"| `{fn}` | `{al}` | `{par}` | `{kvp}` | `{nfl}` |")
    lines.append("")
    if (work / "stage0_units.txt").exists():
        lines.append("- **离线单元测试套件**：`" + "`, `".join((work / "stage0_units.txt").read_text(encoding="utf-8").splitlines()) + "`")
        lines.append("")

if (work / "parity_results.tsv").exists() and (work / "parity_results.tsv").stat().st_size > 0:
    rows_raw = (work / "parity_results.tsv").read_text(encoding="utf-8").splitlines()
    lines.append(f"## 2. 算子逐比特等价与微基准门禁（Stage 1，共 {len(rows_raw)} 项）")
    lines.append("")
    lines.append("| 测试目标 | 退出码 | 耗时 | 摘要 |")
    lines.append("| :--- | :---: | ---: | :--- |")
    for row in rows_raw:
        name, rc, dur, summary = (row.split("\t") + ["", "", "", ""])[:4]
        st = "**PASS (`0`)**" if rc == "0" else f"**FAIL (`{rc}`)**"
        lines.append(f"| `{name}` | {st} | {dur} | `{summary}` |")
    lines.append("")

    hc8_log = next(work.glob("gate_hc8_parity*"), None)
    if hc8_log and hc8_log.exists():
        htxt = hc8_log.read_text(encoding="utf-8", errors="replace")
        m_hc8 = re.findall(
            r"read 2048x256 T (\d+): cold ([\d.]+) us.*?warm ([\d.]+) us \| "
            r"cold\+q8 sep ([\d.]+) vs fused ([\d.]+) \(([+-]?[\d.]+) us\) \| "
            r"warm\+q8 sep ([\d.]+) vs fused ([\d.]+) \(([+-]?[\d.]+) us\)",
            htxt,
        )
        if m_hc8:
            lines.append("### Commit 4 (`hc8_up_q8_kernel`) `2048×256` 独立 vs 内联 `q8_1` 微基准")
            lines.append("")
            lines.append("| 窗口 `T` | `hc8_gr` 冷 L2 (us) | `hc8_gr` 热 L2 (us) | 冷 L2 `sep (gr+q8)` vs `fused` (us) | 冷态净收益 | 热 L2 `sep (gr+q8)` vs `fused` (us) | 热态净收益 |")
            lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for t, c_gr, w_gr, c_sep, c_fus, c_d, w_sep, w_fus, w_d in m_hc8:
                lines.append(f"| `T={t}` | {c_gr} | {w_gr} | {c_sep} vs **{c_fus}** | `{c_d} us` | {w_sep} vs **{w_fus}** | `{w_d} us` |")
            lines.append("")

    gguf_bench_log = next(work.glob("gate_dec_moe_parity__GSQ_GGUF__*bench*"), None)
    if gguf_bench_log and gguf_bench_log.exists():
        gtxt = gguf_bench_log.read_text(encoding="utf-8", errors="replace")
        m_l1_sec = re.search(r"(layer\s+1:\s+gate/up type 29,.*?)(?=\nlayer\s+2:|\Z)", gtxt, re.S)
        if m_l1_sec:
            sec = m_l1_sec.group(1)
            m_t3 = re.search(r"bench:\s+T=3 route \+ grouped.*", sec)
            m_t8 = re.search(r"bench:\s+T=8 route \+ grouped.*", sec)
            lines.append("### Commit 3 (`gu2::Fmt2<29>`) `GSQ-RCO` Layer 1 (`IQ1_M / IQ2_XXS`, `type 29 / 16`) 实测微基准")
            lines.append("")
            if m_t3:
                lines.append(f"- **T=3 实测**：`{m_t3.group(0).strip()}`")
            if m_t8:
                lines.append(f"- **T=8 实测**：`{m_t8.group(0).strip()}`（对比 `iter/v10-gsq` `dm_glue_gu1_kernel<29>` 基线：`route+grouped = 166.48 us, glue = 172.15 us, 157 GB/s`）")
            lines.append("")

if (work / "bench_list.tsv").exists() and (work / "bench_list.tsv").stat().st_size > 0:
    lines.append("## 3. `basalt-bench` 严格无损吞吐与 Commit-4 零重编消融对比（Stage 2，`seed=42, rd=0.0`）")
    lines.append("")
    lines.append("| 组别 | 显存热专家槽位 | 热缓存命中率 | `pp2048` (均 / 热) | `pp16384` (均 / 热) | `tg conv` (冷 / 热 · acc% · dl) | `tg struct` (冷 / 热 · acc% · dl) | `tg prose` (冷 / 热 · acc% · dl) | Lossy |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :---: |")
    window_tables = []
    for row in (work / "bench_list.tsv").read_text(encoding="utf-8").splitlines():
        tag, label, jpath, ldir = row.split("\t")
        jp = Path(jpath)
        if not jp.exists() or jp.stat().st_size == 0:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        lossy = data.get("lossy") or []
        lossy_str = "`none`" if not lossy else f"`{','.join(lossy)}`"
        s_map = {item["test"]: item for item in data.get("summary", [])}
        res_by_test = {}
        for r in data.get("results", []):
            res_by_test.setdefault(r["test"], []).append(r)

        def fmt_pp(key):
            it = s_map.get(key)
            if not it:
                return "—"
            reps = res_by_test.get(key, [])
            mean_v = it.get("tok_s_mean", 0.0)
            warm_v = reps[-1].get("engine_tok_s") or reps[-1].get("tok_s") if reps else None
            if warm_v and len(reps) > 1:
                return f"**{mean_v:.0f}** / `{warm_v:.0f}`"
            return f"**{mean_v:.0f}**"

        def fmt_tg(key):
            it = s_map.get(key)
            if not it:
                return "—"
            reps = res_by_test.get(key, [])
            acc = it.get("accept_pct_mean", 0.0)
            dl = it.get("draft_len_mean", 0.0)
            if len(reps) > 1:
                c0 = reps[0].get("tok_s", 0.0)
                w1 = reps[-1].get("tok_s", 0.0)
                return f"{c0:.1f} / **{w1:.1f}** · {acc:.1f}% · {dl:.2f}"
            mean_v = it.get("tok_s_mean", 0.0)
            return f"**{mean_v:.1f}** · {acc:.1f}% · {dl:.2f}"

        log_blob = ""
        lp = Path(ldir)
        if lp.is_dir():
            for lf in sorted(lp.glob("*")):
                if lf.is_file():
                    log_blob += lf.read_text(encoding="utf-8", errors="replace") + "\n"
        sl_p = work / f"{tag}.stderr.log"
        if sl_p.exists():
            log_blob += sl_p.read_text(encoding="utf-8", errors="replace")

        m_slots = re.search(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", log_blob)
        m_hits = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", log_blob)
        slots_s = f"`{m_slots.group(1)}` ({m_slots.group(2)})" if m_slots else "—"
        hit_s = f"{float(m_hits[-1]):.1f}%" if m_hits else "—"

        lines.append(
            f"| {label} | {slots_s} | {hit_s} | {fmt_pp('pp2048')} | {fmt_pp('pp16384')} | "
            f"{fmt_tg('tg conv')} | {fmt_tg('tg struct')} | {fmt_tg('tg prose')} | {lossy_str} |"
        )
        for tname in ("tg conv", "tg struct", "tg prose"):
            reps = res_by_test.get(tname, [])
            wr = reps[-1] if reps else {}
            vbt = wr.get("verify_ms_by_t") or {}
            if vbt:
                window_tables.append((label, tname, wr.get("ms_per_window"), vbt))
    lines.append("")
    if window_tables:
        lines.append("### 单窗验证耗时按窗口宽度 `T` 分解（`verify_ms_by_t` 热态中位数）")
        lines.append("")
        lines.append("| 组别 | 场景 | 总均 `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, tname, mspw, vbt in window_tables:
            def g(k):
                val = vbt.get(str(k))
                return f"{val:.2f}" if val is not None else "—"
            mspw_s = f"{mspw:.2f} ms" if mspw else "—"
            lines.append(f"| {label} | `{tname}` | {mspw_s} | {g(1)} | {g(2)} | {g(3)} | {g(4)} | {g(6)} | {g(8)} |")
        lines.append("")

if (work / "http_results.jsonl").exists() and (work / "http_results.jsonl").stat().st_size > 0:
    lines.append("## 4. ~13.8K 上下文 `<think>` + C++20 真实 HTTP 流式与双并发基准（Stage 3）")
    lines.append("")
    lines.append("| 场景 | 温度 | 草稿头 | 显存槽位 | TTFT (s) | Prefill (tok/s) | 引擎 Decode (tok/s) | 客户端 SSE (tok/s) | 接受率 / 窗口 | 热命中率 | 空闲 RAM (GiB) | 稀有标识符保真 |")
    lines.append("| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |")
    for raw in (work / "http_results.jsonl").read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        acc_w = f"{r.get('accept_pct', '-')}% / {r.get('draft_len', '-')}" if "accept_pct" in r else "-"
        hit_v = f"{r['hit_pct']:.1f}%" if r.get("hit_pct") is not None else "-"
        if r.get("reused_tokens", 0) > 0 and r.get("prompt_read_tokens", 0) <= 16:
            pp_s = f"cached ({r.get('prefill_ms', 0)} ms)"
        else:
            pp_s = str(r.get("prefill_tps", "-"))
        ttft_s = r.get("srv_ttft_s") if r.get("srv_ttft_s") is not None else r.get("ttft_s", "-")
        lines.append(
            f"| {r['label']} | `{r['temperature']}` | `{r.get('draft_head', '')}` | `{r.get('vram_slots', '')}` | "
            f"{ttft_s} | {pp_s} | **{r.get('engine_tps', '-')}** | "
            f"{r.get('wall_tps', '-')} | {acc_w} | {hit_v} | {r.get('mem_avail_gib', '-')} | "
            f"`{'PASS' if r.get('rare_ident_echoed') else 'CHECK'}` |"
        )
    lines.append("")

if (work / "dual_results.jsonl").exists() and (work / "dual_results.jsonl").stat().st_size > 0:
    lines.append("### `parallel=2` 双并发槽位（共享 256K KV 池）`iq4-dual` vs `gsq-dual` 对比")
    lines.append("")
    lines.append("| 模式 | 初始显存槽位 | 总墙钟耗时 (s) | 聚合客户端吞吐 (tok/s) | Slot A / Slot B 生成数 | 热命中率 | 空闲 RAM (GiB) | 状态 |")
    lines.append("| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: |")
    for raw in (work / "dual_results.jsonl").read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        dc = json.loads(raw)
        tot_tok = dc.get("tok_a", 0) + dc.get("tok_b", 0)
        agg_tps = round(tot_tok / max(dc.get("wall_s", 1e-6), 1e-6), 1)
        hit_s = f"{dc['hit_pct']:.1f}%" if dc.get("hit_pct") is not None else "—"
        lines.append(
            f"| `{dc.get('mode')}` ({dc.get('label')}) | `{dc.get('init_slots', '—')}` | "
            f"{dc.get('wall_s')} | **{agg_tps}** | `{dc.get('tok_a')}` / `{dc.get('tok_b')}` | "
            f"{hit_s} | {dc.get('mem_avail_gib')} | **{'PASS' if dc.get('passed') else 'FAIL'}** |"
        )
    lines.append("")

if (work / "longctx_results.jsonl").exists() and (work / "longctx_results.jsonl").stat().st_size > 0:
    lines.append("## 5. 超长上下文（`64K -> 480K`）弹性专家收缩、解码吞吐交叉点与 3-Needle 大海捞针实测（Phase 0 & Stage 4）")
    lines.append("")
    lines.append("| 构建阶段 (`phase`) | 模型 / 预设 (`mode`) | 实际 Prompt Tokens | 复用 / 新读 Tokens | 弹性收缩后显存槽位 (`init -> live`) | Prefill (tok/s) | TTFT (s) | 引擎 Decode (tok/s) | 接受率 / 窗口 | 专家热命中率 | 自适应换入 (`swaps`) | 3-Needle 召回 | 空闲 RAM (GiB) |")
    lines.append("| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |")
    for raw in (work / "longctx_results.jsonl").read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        init_s = r.get("init_slots")
        live_s = r.get("live_slots")
        slot_str = f"`{init_s} -> {live_s}`" if (init_s and live_s) else f"`{live_s or init_s or '—'}`"
        reused = r.get("reused_tokens", 0)
        pread = r.get("prompt_read_tokens", r.get("actual_prompt_tokens", 0))
        hit_s = f"{r['hit_pct']:.1f}%" if r.get("hit_pct") is not None else "—"
        acc_s = f"{r.get('accept_pct', '-')}% / {r.get('draft_len', '-')}" if "accept_pct" in r else "—"
        nd_s = f"**{r.get('needles_hit', 0)}/{r.get('needles_total', 3)}**"
        ttft_s = r.get("srv_ttft_s") if r.get("srv_ttft_s") is not None else r.get("ttft_s", "-")
        lines.append(
            f"| `{r.get('phase')}` | {r.get('label')} (`{r.get('mode')}`) | `{r.get('actual_prompt_tokens')}` | "
            f"`{reused}` / `{pread}` | {slot_str} | {r.get('prefill_tps', '—')} | {ttft_s} | "
            f"**{r.get('engine_tps', r.get('wall_tps', '—'))}** | {acc_s} | {hit_s} | "
            f"`{r.get('adaptive_swaps', 0)}` | {nd_s} | {r.get('mem_avail_gib', '—')} |"
        )
    lines.append("")

out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[Report] Wrote {out_md}")
PYEOF
}

if [[ -n "$REPARSE_DIR" ]]; then
  synthesize_report "$REPARSE_DIR" "$OUT_MD" "$RUNNER"
  exit 0
fi

mkdir -p "$WORK_DIR"
ACTIVE_SRV_PID=""
cleanup_srv() {
  if [[ -n "$ACTIVE_SRV_PID" ]]; then
    pkill -TERM -P "$ACTIVE_SRV_PID" 2>/dev/null || true
    kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup_srv EXIT INT TERM

stop_active_srv() {
  if [[ -n "$ACTIVE_SRV_PID" ]]; then
    pkill -TERM -P "$ACTIVE_SRV_PID" 2>/dev/null || true
    kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
    ACTIVE_SRV_PID=""
    sleep 2
  fi
}

wait_vram_free() {
  local need_mib="$1"
  local free_mib
  for _ in {1..15}; do
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    if [[ "$free_mib" -ge "$need_mib" ]]; then
      echo "$free_mib"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: Free GPU VRAM is ${free_mib} MiB (< ${need_mib} MiB required). Refusing to disturb active GPU processes." >&2
  nvidia-smi >&2
  exit 1
}

wait_http_ready() {
  local port="$1"
  local srv_log="$2"
  local ready=0
  for _ in {1..240}; do
    if ! kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
      echo "ERROR: Server exited prematurely. Last 40 lines of $srv_log:" >&2
      tail -n 40 "$srv_log" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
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
}

run_longctx_suite() {
  local build_ver="$1"
  local phase_tag="$2"
  local jsonl_out="$WORK_DIR/longctx_results.jsonl"
  local bin_check="$BASALT_DIR/build-${build_ver#build-}/basalt"
  if [[ ! -x "$bin_check" ]]; then
    echo "[LongCtx] Skipping $phase_tag: $bin_check not found." >&2
    return 0
  fi

  local entries=()
  [[ -f "$IQ4_PACK" ]] && entries+=("iq4|UD-IQ4_XS (256K int8)|qwen4-35b-a3b-ud-iq4_xs|$DEPTHS_256K|$IQ4_PACK")
  [[ -f "$GSQ_PACK" ]] && entries+=("gsq-lowram|GSQ-RCO-IQ3_XXS (256K int8 Direct PLE)|qwen4-35b-a3b-gsq-rco-iq3_xxs|$DEPTHS_256K|$GSQ_PACK")
  [[ -f "$IQ4_PACK" ]] && entries+=("iq4-512k|UD-IQ4_XS (512K k8v4 YaRN 2x)|qwen4-35b-a3b-ud-iq4_xs|$DEPTHS_512K|$IQ4_PACK")
  [[ -f "$GSQ_PACK" ]] && entries+=("gsq-512k|GSQ-RCO-IQ3_XXS (512K k8v4 YaRN 2x Direct PLE)|qwen4-35b-a3b-gsq-rco-iq3_xxs|$DEPTHS_512K|$GSQ_PACK")

  for spec in "${entries[@]}"; do
    IFS='|' read -r mode label alias depths pack <<< "$spec"
    local srv_log="$WORK_DIR/longctx_${phase_tag}_${mode}.log"
    wait_vram_free "$MIN_FREE_MIB" >/dev/null
    echo "[LongCtx][$phase_tag] Starting server: build=$build_ver mode=$mode depths=$depths..."
    BASALT_MODEL="$pack" "$ROOT/run-qwen4.sh" --build "$build_ver" "$mode" --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 > "$srv_log" 2>&1 &
    ACTIVE_SRV_PID=$!
    wait_http_ready "$TEST_PORT" "$srv_log"

    "$PY" "$ROOT/tests/bench-longctx.py" \
      --port "$TEST_PORT" \
      --srv-log "$srv_log" \
      --phase "$phase_tag" \
      --label "$label" \
      --mode "$mode" \
      --expected-alias "$alias" \
      --depths "$depths" \
      --max-tokens "$LONGCTX_MAX_TOKENS" \
      --temperature 0.6 \
      --seed "$SEED" \
      --out-jsonl "$jsonl_out"

    stop_active_srv
  done
}

FREE_MIB="$(wait_vram_free "$MIN_FREE_MIB")"
GPU_CSV="$(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.mem,power.limit --format=csv,noheader | head -n 1)"
cat > "$WORK_DIR/env_info.txt" <<EOF
timestamp=$(date -Iseconds)
runner=$RUNNER
seed=$SEED
scripts_branch=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
scripts_head=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
engine_branch=$(git -C "$BASALT_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
engine_head=$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
gpu_csv=$GPU_CSV
free_mib=$FREE_MIB
uname=$(uname -sr)
ulimit_l=$(ulimit -l)
EOF

# ------------------------------------------------------------------------------
# Phase 0: Upfront Baseline (build-v10-gsq) Ultra-Long-Context Pre-Test
# ------------------------------------------------------------------------------
if [[ "$SKIP_PHASE0" -eq 0 ]]; then
  echo "[Phase 0] Running upfront ultra-long-context baseline pre-test on build-${BASELINE_VER}..."
  run_longctx_suite "$BASELINE_VER" "phase0-${BASELINE_VER}"
fi

if [[ "$PHASE0_ONLY" -eq 1 ]]; then
  synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
  echo "[Phase 0] Completed (--phase0-only). Workdir preserved at: $WORK_DIR"
  exit 0
fi

if [[ ! -x "$BUILD_DIR/basalt" ]]; then
  if [[ "$BUILD_IF_MISSING" -eq 1 ]]; then
    "$ROOT/build-basalt.sh" v11 --testing
  else
    echo "ERROR: $BUILD_DIR/basalt not found. Run './build-basalt.sh v11 --testing' or pass --build." >&2
    exit 1
  fi
fi

# ------------------------------------------------------------------------------
# Stage 0: Offline Config Validation + Converter / Serve / LongCtx Unit Tests
# ------------------------------------------------------------------------------
echo "[Stage 0] Validating all 9 v2 JSON configs & offline Python test suites..."
"$PY" - "$BASALT_DIR" "$BUILD_DIR/basalt" "$ROOT/configs" > "$WORK_DIR/config_check.tsv" <<'PYEOF'
import glob, os, sys
sys.path.insert(0, sys.argv[1])
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings

known = engine_flags_of(sys.argv[2])
for p in sorted(glob.glob(os.path.join(sys.argv[3], "*.json"))):
    if p.endswith(".totals.json"):
        continue
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ["--config", p])[0]
    check_engine_flags(file_eng, known, p)
    if "--relaxed-drafting" in file_eng or "--relaxed-drafting" in extra:
        raise SystemExit(f"Lossless mandate violated in {p}: found --relaxed-drafting")
    print(f"OK\t{os.path.basename(p)}\t{a.alias}\t{a.parallel}\t{a.kv_pool}\t{len(file_eng)}")
PYEOF

(cd "$BASALT_DIR" && "$PY" -m unittest \
  tools.convert.test_convert \
  serve.tests.test_call_in_thinking \
  serve.tests.test_responses \
  serve.tests.test_content_fences \
  serve.tests.test_quoted_think_end) > "$WORK_DIR/stage0_py_unit.log" 2>&1
"$PY" "$ROOT/tests/bench-longctx.py" --self-test > "$WORK_DIR/stage0_longctx_selftest.log" 2>&1
cat > "$WORK_DIR/stage0_units.txt" <<EOF
tools.convert.test_convert: PASS
serve.tests.test_call_in_thinking (#1391): PASS
serve.tests.test_responses (Codex additional_tools): PASS
tests/bench-longctx.py --self-test: PASS
EOF

# ------------------------------------------------------------------------------
# Stage 1: Deterministic Unit, AVX-512, MMQ, QSA/KV & sm_89 CUDA Parity Gates
# ------------------------------------------------------------------------------
PARITY_TSV="$WORK_DIR/parity_results.tsv"
: > "$PARITY_TSV"

run_gate() {
  local label="$1"
  shift
  local log_f="$WORK_DIR/gate_$(echo "$label" | tr ' /:<>()' '_______').log"
  local t0 t1 rc summary
  t0="$(date +%s)"
  set +e
  "$@" > "$log_f" 2>&1
  rc=$?
  set -e
  t1="$(date +%s)"
  summary="$(grep -v '^$' "$log_f" | tail -n 1 | tr '\t' ' ' | cut -c1-120)"
  printf "%s\t%d\t%ds\t%s\n" "$label" "$rc" "$((t1 - t0))" "$summary" | tee -a "$PARITY_TSV"
  if [[ "$rc" -ne 0 ]]; then
    echo "ERROR: Gate '$label' failed (rc=$rc). Log: $log_f" >&2
    tail -n 30 "$log_f" >&2
    exit "$rc"
  fi
}

find_test_bin() {
  local name="$1"
  find "$BUILD_DIR" -maxdepth 4 -type f -executable -name "$name" | head -n 1 || true
}

if [[ "$SKIP_PARITY" -eq 0 ]]; then
  echo "[Stage 1] Running 27+ sm_89 CUDA, QSA/KV, GSQ-RCO & hc8_up_q8 bitwise parity gates..."
  wait_vram_free "$MIN_FREE_MIB" >/dev/null

  DEC_MOE_BIN="$(find_test_bin dec_moe_parity)"
  if [[ -z "$DEC_MOE_BIN" ]]; then
    echo "ERROR: dec_moe_parity not found in $BUILD_DIR (rebuild with ./build-basalt.sh v11 --testing)" >&2
    exit 1
  fi

  run_gate "dec_moe_parity --gsq (27 pairs)" "$DEC_MOE_BIN" --gsq
  run_gate "dec_moe_parity --gsq 0,13,23 --bench" "$DEC_MOE_BIN" --gsq 0,13,23 --bench
  run_gate "dec_moe_parity --kq" "$DEC_MOE_BIN" --kq
  run_gate "dec_moe_parity --nvfp4" "$DEC_MOE_BIN" --nvfp4

  if [[ -n "$GSQ_GGUF" && -f "$GSQ_GGUF" ]]; then
    run_gate "dec_moe_parity <GSQ_GGUF> 0..39 (all 40 trunk layers)" "$DEC_MOE_BIN" "$GSQ_GGUF" "$(seq -s, 0 39)"
    run_gate "dec_moe_parity <GSQ_GGUF> --bench (14 unique pairs incl. IQ1_M gu2)" "$DEC_MOE_BIN" "$GSQ_GGUF" --bench
  fi

  for pair in \
    "hc8_parity:--bench" \
    "qsa_parity:--selftest" \
    "qsa_scores_parity:20" \
    "kv_q8_parity:" \
    "kv_hybrid_parity:" \
    "gdn_seg_split_parity:" \
    "dense_ops_parity:" \
    "dec_gdn_parity:--bench" \
    "route_window_parity:" \
    "q6k_head_parity:" \
    "q80_vhead_parity:" \
    "native_grouped_parity:--glue" \
    "qsa_dec_attn_parity:" \
    "ple_q5_1_parity:" \
    "iq_avx512_test:" \
    "iq1_avx2_test:" \
    "prefill_mmq_kq_test:" \
    "prefill_mmq_iq1s_test:" \
    "conversation_cache_test:" \
    "qwen4exp_ple_io_test:" \
    "qwen4exp_pin_plan_test:"; do
    tname="${pair%%:*}"
    targ="${pair#*:}"
    tbin="$(find_test_bin "$tname")"
    if [[ -z "$tbin" ]]; then
      echo "ERROR: Required test binary '$tname' not found in $BUILD_DIR (rebuild with ./build-basalt.sh v11 --testing)" >&2
      exit 1
    fi
    if [[ -n "$targ" ]]; then
      run_gate "$tname $targ" "$tbin" "$targ"
    else
      run_gate "$tname" "$tbin"
    fi
  done
fi

# ------------------------------------------------------------------------------
# Stage 2: Seeded Lossless basalt-bench Suite + Commit-4 BASALT_HC8_ATTN_Q8=0/1 Gate
# ------------------------------------------------------------------------------
BENCH_LIST="$WORK_DIR/bench_list.tsv"
: > "$BENCH_LIST"

run_bench() {
  local tag="$1"
  local label="$2"
  local pack="$3"
  local ple_mode="$4"
  local hc8_q8_env="$5"
  local out_json="$WORK_DIR/${tag}.json"
  local stderr_log="$WORK_DIR/${tag}.stderr.log"
  local log_sub="$WORK_DIR/logs_${tag}"
  mkdir -p "$log_sub"

  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 2] Running basalt-bench: $label (ple-io=$ple_mode, BASALT_HC8_ATTN_Q8=$hc8_q8_env, reps=$REPS, seed=$SEED)..."
  BASALT_HC8_ATTN_Q8="$hc8_q8_env" "$BUILD_DIR/basalt-bench" \
    --model "$pack" \
    -o json \
    --seed "$SEED" \
    -p 2048,16384 \
    -t conv,struct,prose \
    -r "$REPS" \
    --logs "$log_sub" \
    -- --kv int8 --max-context 262144 --drafter dflash2 --spec 8 \
       --resident-experts --ple-io "$ple_mode" --prefill-cpu-share 0.5 \
       --vram-reserve-mib 450 --ram-reserve-mib 6144 \
    > "$out_json" 2> "$stderr_log"

  printf "%s\t%s\t%s\t%s\n" "$tag" "$label" "$out_json" "$log_sub" >> "$BENCH_LIST"
}

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  if [[ -f "$IQ4_PACK" ]]; then
    run_bench "iq4_v11_q8on"  "UD-IQ4_XS (v11 · HC8_ATTN_Q8=1 默认)" "$IQ4_PACK" "ram" "1"
    run_bench "iq4_v11_q8off" "UD-IQ4_XS (v11 · HC8_ATTN_Q8=0 消融基线)" "$IQ4_PACK" "ram" "0"
  fi
  if [[ -f "$GSQ_PACK" ]]; then
    run_bench "gsq_v11_ram" "GSQ-RCO-IQ3_XXS + Q8_0 (v11 · PLE RAM)" "$GSQ_PACK" "ram" "1"
    if [[ "$SKIP_DIRECT" -eq 0 ]]; then
      run_bench "gsq_v11_direct" "GSQ-RCO-IQ3_XXS + Q8_0 (v11 · PLE Direct NVMe)" "$GSQ_PACK" "direct" "1"
    fi
  fi
  if [[ "$WITH_Q5" -eq 1 && -f "$Q5_PACK" ]]; then
    run_bench "q5_v11_ram" "UD-Q5_K_XL (v11 · PLE RAM)" "$Q5_PACK" "ram" "1"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Live ~13.8K <think> + C++20 HTTP Streaming & Dual-Slot Comparison
# ------------------------------------------------------------------------------
HTTP_JSONL="$WORK_DIR/http_results.jsonl"
DUAL_JSONL="$WORK_DIR/dual_results.jsonl"
: > "$HTTP_JSONL"
: > "$DUAL_JSONL"

run_http_mode() {
  local mode="$1"
  local label_prefix="$2"
  local expected_alias="$3"
  local pack="$4"
  local srv_log="$WORK_DIR/http_srv_${mode}.log"

  [[ -f "$pack" ]] || return 0
  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 3] Starting server: build=v11 mode=$mode port=$TEST_PORT..."
  BASALT_MODEL="$pack" "$ROOT/run-qwen4.sh" --build v11 "$mode" --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  local temps=("0.6")
  [[ "$QUICK" -eq 0 ]] && temps+=("1.0")

  for temp in "${temps[@]}"; do
    echo "[Stage 3] Sending ~13.8K <think>+C++20 request ($label_prefix, temp=$temp, seed=$SEED)..."
    "$PY" - "$TEST_PORT" "$temp" "$SEED" "$srv_log" "$label_prefix" "$mode" "$expected_alias" >> "$HTTP_JSONL" <<'PYEOF'
import json, os, re, sys, time, urllib.request

port, temp, seed, srv_log, label, mode, expected_alias = (
    int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]),
    sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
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
m_done = re.findall(
    r"\[server\]\s+s\d+\s+done\s+pp=(\d+)/(\d+)c(?:\s+([\d.]+)s(?:\s+([\d.]+)t/s)?)?\s+"
    r"tg=(\d+)(?:\s+([\d.]+)t/s)?(?:\s+acc=(\d+)%)?(?:\s+dl=([\d.]+))?(?:\s+ttft=([\d.]+)s)?.*?\bend=(\S+)",
    new_log
)
m_hit = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", new_log)
m_head = re.search(r"basalt dflash2: draft head:\s*(.+)", full_head)
m_slots = re.search(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", full_head)

eng = {}
if m_srv:
    p_tot, p_reuse, p_read, p_ms, p_tps = m_srv[0][:5]
    gen_sum = sum(int(x[5]) for x in m_srv)
    dec_ms_sum = sum(int(x[6]) for x in m_srv)
    acc_sum = sum(int(x[8]) for x in m_srv)
    off_sum = sum(int(x[9]) for x in m_srv)
    wins_sum = max(gen_sum - acc_sum, 1)
    dec_tps_agg = round(1000.0 * gen_sum / dec_ms_sum, 1) if dec_ms_sum > 0 else float(m_srv[-1][7])
    eng = {
        "prompt_tokens": int(p_tot),
        "reused_tokens": int(p_reuse),
        "prompt_read_tokens": int(p_read),
        "prefill_ms": int(p_ms),
        "prefill_tps": float(p_tps),
        "gen_tokens": gen_sum,
        "decode_ms": dec_ms_sum,
        "engine_tps": dec_tps_agg,
        "accepted": acc_sum,
        "offered": off_sum,
        "accept_pct": round(100.0 * acc_sum / off_sum, 1) if off_sum > 0 else 0.0,
        "draft_len": round(gen_sum / wins_sum, 2),
    }

srv_end = None
srv_ttft_s = None
if m_done:
    d_pp, d_ppc, d_pps, d_pptps, d_tg, d_tgtps, d_acc, d_dl, d_ttft, d_end = m_done[-1]
    srv_end = d_end
    if d_ttft:
        srv_ttft_s = round(float(d_ttft), 2)
    if d_tgtps and not eng.get("engine_tps"):
        eng["engine_tps"] = float(d_tgtps)

mem_avail_gib = 0.0
try:
    with open("/proc/meminfo") as mf:
        for ml in mf:
            if ml.startswith("MemAvailable:"):
                mem_avail_gib = round(int(ml.split()[1]) / (1024 * 1024), 2)
except OSError:
    pass

comp_toks = usage.get("completion_tokens") or eng.get("gen_tokens") or 0
if comp_toks <= 0 or not m_srv or srv_end == "error":
    raise SystemExit(
        f"Stage 3 HTTP failure for {label} (T={temp}): comp_toks={comp_toks}, "
        f"m_srv={len(m_srv)}, srv_end={srv_end!r}. Check {srv_log} and {eng_log_path}"
    )
wall_dec_s = (t_end - t_first) if (t_first and t_end > t_first) else max(t_end - t_start, 1e-6)

rec = {
    "label": label,
    "mode": mode,
    "model_id": model_id,
    "temperature": temp,
    "ttft_s": round((t_first - t_start) if t_first else (t_end - t_start), 2),
    "srv_ttft_s": srv_ttft_s,
    "wall_tps": round(comp_toks / wall_dec_s, 1) if comp_toks else 0.0,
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

  stop_active_srv
}

run_dual_mode() {
  local mode="$1"
  local label="$2"
  local pack="$3"
  local srv_log="$WORK_DIR/http_srv_${mode}.log"
  [[ -f "$pack" ]] || return 0

  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 3] Starting $mode ($label, parallel=2) concurrency check..."
  BASALT_MODEL="$pack" "$ROOT/run-qwen4.sh" --build v11 "$mode" --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  "$PY" - "$TEST_PORT" "$SEED" "$mode" "$label" "$srv_log" >> "$DUAL_JSONL" <<'PYEOF'
import concurrent.futures, json, os, re, sys, time, urllib.request

port, seed, mode, label, srv_log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model_id = json.loads(r.read().decode())["data"][0]["id"]

def ask(p_text):
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": p_text}],
        "temperature": 0.6,
        "seed": seed,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": True},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    return data["usage"]["completion_tokens"]

t0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    fa = ex.submit(ask, "Write a 30-line C++20 constexpr CRC32c lookup table and ring buffer index helper with static_assert tests.")
    fb = ex.submit(ask, "Analyze the VRAM vs PCIe 4.0 bandwidth crossover between 3-bit and 4-bit MoE experts under 256K-512K KV cache expansion on a 12 GiB GPU.")
    ta, tb = fa.result(), fb.result()
wall = round(time.perf_counter() - t0, 2)
time.sleep(0.5)

blob = ""
try:
    stxt = open(srv_log, "r", encoding="utf-8", errors="replace").read()
    blob += stxt + "\n"
    m_el = re.search(r"\[server\] engine log:\s*(\S+)", stxt)
    if m_el and os.path.exists(m_el.group(1)):
        blob += open(m_el.group(1), "r", encoding="utf-8", errors="replace").read()
except OSError:
    pass

m_slots = re.search(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", blob)
m_hit = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", blob)

mem_avail = 0.0
with open("/proc/meminfo") as mf:
    for ml in mf:
        if ml.startswith("MemAvailable:"):
            mem_avail = round(int(ml.split()[1]) / (1024 * 1024), 2)

rec = {
    "mode": mode,
    "label": label,
    "passed": ta > 32 and tb > 32,
    "wall_s": wall,
    "tok_a": ta,
    "tok_b": tb,
    "init_slots": f"{m_slots.group(1)} ({m_slots.group(2)})" if m_slots else "",
    "hit_pct": float(m_hit[-1]) if m_hit else None,
    "mem_avail_gib": mem_avail,
}
print(json.dumps(rec, ensure_ascii=False))
if not rec["passed"]:
    raise SystemExit(f"Stage 3 {mode} check FAILED: tok_a={ta}, tok_b={tb}")
PYEOF

  stop_active_srv
}

if [[ "$SKIP_HTTP" -eq 0 ]]; then
  run_http_mode "iq4" "UD-IQ4_XS (v11 · RAM PLE)" "qwen4-35b-a3b-ud-iq4_xs" "$IQ4_PACK"
  run_http_mode "gsq" "GSQ-RCO-IQ3_XXS + Q8_0 (v11 · RAM PLE)" "qwen4-35b-a3b-gsq-rco-iq3_xxs" "$GSQ_PACK"
  if [[ "$SKIP_DIRECT" -eq 0 ]]; then
    run_http_mode "gsq-lowram" "GSQ-RCO-IQ3_XXS + Q8_0 (v11 · Direct NVMe)" "qwen4-35b-a3b-gsq-rco-iq3_xxs" "$GSQ_PACK"
  fi
  if [[ "$TEST_DUAL" -eq 1 && "$QUICK" -eq 0 ]]; then
    run_dual_mode "iq4-dual" "UD-IQ4_XS" "$IQ4_PACK"
    run_dual_mode "gsq-dual" "GSQ-RCO-IQ3_XXS Direct Q8_0 PLE" "$GSQ_PACK"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: iter/v11 Ultra-Long-Context (64K -> 480K) Verification & Crossover
# ------------------------------------------------------------------------------
if [[ "$SKIP_LONGCTX" -eq 0 ]]; then
  echo "[Stage 4] Running iter/v11 ultra-long-context suite on build-v11..."
  run_longctx_suite "v11" "v11"
fi

# ------------------------------------------------------------------------------
# Stage 5: Synthesize Markdown Report
# ------------------------------------------------------------------------------
synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
