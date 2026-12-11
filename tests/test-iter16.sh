#!/usr/bin/env bash
# Self-contained, deterministic Iteration 16 (iter/v16) verification, ABBA ablation & 3-tier (GSQ / IQ4 / Q5 5-bit) suite.
# Covers:
#   Stage 0: 9-config v2 JSON validation (vision="off", rd=0.0, no-YaRN<=512K, ple-io="direct"+4M cache, 512k kv="nvfp4"+qsa-idx="fp32")
#            + 25-topic patch audit (0001..0025, 0 .tgz) + Python/C++20 offline self-tests
#   Stage 1: 40+ host/AVX-512/MMQ/QSA/NVFP4-KV/FP8-Indexer/snapshot/sm_89 CUDA parity gates
#            (nvfp4_idx_fp8_host_test, reply_rows_test, kv_q4_parity, qsa_scores_parity, qsa_dec_attn_parity,
#             qsa_dec_fused_parity [nvfp4+fp8/split/rot], qsa_prompt_attn_parity, kv_stream_parity,
#             conversation_validation_test, conversation_transfer_test, conversation_snapshot_test,
#             prompt_split_state_test, dense_tc_parity, shared_expert_parity, dec_moe_parity)
#   Stage 2: Seeded basalt-bench (--seed 42, rd=0.0) across GSQ-RCO (3.25-bit), UD-IQ4_XS (4.25-bit), and UD-Q5_K_XL (5-bit)
#            comparing v15 baseline, BASALT_HC_FUSED=0/1 ablation, hc_fused_a3b + loan_moves + Bundle A1, and --kv nvfp4 --qsa-idx fp32
#   Stage 3: Live ~13.8K <think>+C++20 HTTP streaming across GSQ / IQ4 / Q5 (int8 & nvfp4+fp32) + parallel=2 dual-slot checks
#   Stage 4: Optional --with-rd-eval and --with-longctx (64K->192K 3-needle check on gsq-512k [nvfp4+fp32] vs gsq-512k-k8v4)
#   Stage 5: Synthesizes docs/basalt_ada_test_results_iteration16.md
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" == "tests" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  ROOT="$SCRIPT_DIR"
fi
BASALT_DIR="$ROOT/Basalt-Ada"
BUILD_DIR="${BUILD_DIR:-$BASALT_DIR/build-v16}"
BASELINE_VER="${BASELINE_VER:-v15}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

IQ4_PACK="${IQ4_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
GSQ_PACK="${GSQ_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
Q5_PACK="${Q5_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt}"
PLE_Q8_GGUF="${PLE_Q8_GGUF:-/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf}"
GSQ_GGUF="${GSQ_GGUF:-/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"

REPS=2
SEED=42
MIN_FREE_MIB=11000
RUNNER="${RUNNER:-manual}"
TEST_PORT="${TEST_PORT:-18096}"
QUICK=0
SKIP_PARITY=0
SKIP_BENCH=0
SKIP_HTTP=0
SKIP_ABLATION=0
WITH_Q5=1
WITH_RD_EVAL=0
WITH_LONGCTX=0
TEST_DUAL=1
BUILD_IF_MISSING=0
REPARSE_DIR=""
SCRIPTS_SHA_DEF="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
ENGINE_SHA_DEF="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
OUT_MD="$ROOT/docs/reports/basalt_ada_test_results_iteration16_${SCRIPTS_SHA_DEF}_${ENGINE_SHA_DEF}.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter16-results-$STAMP"

usage() {
  cat <<'EOF'
Usage: ./tests/test-iter16.sh [options]

Self-contained Iteration 16 (iter/v16) bitwise parity, ABBA ablation (patch/0022 sm_89 hc_fused_a3b
+ 40-layer dec_moe_glue, patch/0023 unrotated NVFP4 multi-slot batch, patch/0024 async loan_moves + Bundle A1),
and 3-tier (GSQ-RCO / UD-IQ4_XS / 5-bit UD-Q5_K_XL) benchmark suite.
All standard stages strictly enforce `relaxed-drafting = 0.0`, `"vision": "off"`, and `--seed 42`.

Options:
  --build                   Run `./build-basalt.sh v16 --testing` automatically if build-v16 is missing
  --baseline-build <VER>    Baseline build version for side-by-side comparison (default: v15)
  --workdir <DIR>           Reuse/write into a specific work directory
  --gguf <FILE.gguf>        Raw GSQ-RCO shard-1 GGUF for 40-layer real-weight `dec_moe_parity`
  --with-q5                 Include 5-bit UD-Q5_K_XL across Stage 2 & Stage 3 (enabled by default)
  --no-q5                   Skip 5-bit UD-Q5_K_XL runs
  --with-rd-eval            Run Stage 4 `tests/eval-relaxed-drafting.py` (uses --quick when --quick is set)
  --with-longctx            Run Stage 4 64K->192K long-context 3-needle check (`gsq-512k` nvfp4+fp32 vs `gsq-512k-k8v4`)
  --quick                   Fast pass (-r 1, T=0.6 only, skips secondary PLE/FP8/rotation ablations)
  -r, --reps <N>            basalt-bench repetitions per run (default: 2; 1st=cold, 2nd=warm)
  --runner <WHO>            Record execution actor: manual (default) or agent
  --min-vram <MiB>          Minimum free GPU VRAM required before touching GPU (default: 11000)
  --skip-ablation           Skip secondary PLE (`ram`/self) and NVFP4 (`qsa-idx=fp8` / `nvfp4_rot=1`) ablations
  --skip-parity             Skip Stage 1 unit & CUDA parity gates
  --skip-bench              Skip Stage 2 basalt-bench suite
  --skip-http               Skip Stage 3 live ~13.8K HTTP + dual-slot suite
  --no-dual                 Skip parallel=2 dual-slot concurrency checks in Stage 3
  --port <PORT>             Temporary local port for HTTP benchmarks (default: 18096)
  --reparse <DIR>           Re-generate Markdown report from an existing /tmp/basalt-iter16-results-* dir
  --out <FILE.md>           Output Markdown report path (default: docs/basalt_ada_test_results_iteration16.md)
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --build) BUILD_IF_MISSING=1; shift ;;
    --baseline-build) BASELINE_VER="${2:?--baseline-build requires a version}"; shift 2 ;;
    --workdir) WORK_DIR="${2:?--workdir requires a directory path}"; shift 2 ;;
    --gguf) GSQ_GGUF="${2:?--gguf requires a file path}"; shift 2 ;;
    --with-q5) WITH_Q5=1; shift ;;
    --no-q5) WITH_Q5=0; shift ;;
    --with-rd-eval) WITH_RD_EVAL=1; shift ;;
    --with-longctx) WITH_LONGCTX=1; shift ;;
    --quick) QUICK=1; REPS=1; SKIP_ABLATION=1; shift ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --min-vram) MIN_FREE_MIB="${2:?--min-vram requires MiB}"; shift 2 ;;
    --skip-ablation|--skip-direct) SKIP_ABLATION=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-http) SKIP_HTTP=1; shift ;;
    --no-dual) TEST_DUAL=0; shift ;;
    --port) TEST_PORT="${2:?--port requires a port number}"; shift 2 ;;
    --reparse) REPARSE_DIR="${2:?--reparse requires an existing workdir}"; shift 2 ;;
    --out) OUT_MD="${2:?--out requires a path}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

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
mkdir -p "$(dirname "$OUT_MD")"

synthesize_report() {
  local src_dir="$1"
  local dst_md="$2"
  local runner_tag="$3"
  "$PY" - "$src_dir" "$dst_md" "$runner_tag" <<'PYEOF'
import json
import pathlib
import re
import sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
runner = sys.argv[3]

meta = {}
if (src / "meta.json").exists():
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))

lines = [
    "# Basalt-Ada Iteration 16 (`iter/v16`) `hc_fused_a3b` (40-Layer `dec_moe_glue`), Async TTFT Loan Return, Bundle A1 & Dual-Slot `NVFP4` Report",
    "",
    f"- **Timestamp**: `{meta.get('timestamp', 'unknown')}` · **Runner**: `{runner}` · **Seed**: `{meta.get('seed', 42)}`",
    f"- **Basalt-Ada**: `{meta.get('engine_branch', '?')}@{meta.get('engine_sha', '?')}` · **Scripts**: `{meta.get('scripts_branch', '?')}@{meta.get('scripts_sha', '?')}`",
    f"- **GPU / System**: `{meta.get('gpu_csv', 'unknown')}` · Free VRAM `{meta.get('free_mib', '?')} MiB` · `{meta.get('uname', '')}` · `ulimit -l = {meta.get('ulimit_l', '?')}`",
    f"- **Build Dir**: `{meta.get('build_dir', 'build-v16')}` · **Work Dir**: `{src}` · **Production Defaults**: `relaxed-drafting = 0.0` (strictly lossless), `vision = \"off\"`",
    "",
]

# Stage 0 & Stage 1 Gates
gates_tsv = src / "gates.tsv"
if gates_tsv.exists():
    rows = [r.split("\t") for r in gates_tsv.read_text(encoding="utf-8").splitlines() if r.strip()]
    passed = sum(1 for r in rows if len(r) >= 2 and r[1] == "PASS")
    lines.extend([
        f"## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`{passed}/{len(rows)}` PASS)",
        "",
        "| Gate | Status | Duration (s) | Notes |",
        "| :--- | :---: | :---: | :--- |",
    ])
    for r in rows:
        name, st, dur, note = (r + ["", "", "", ""])[:4]
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
        log_f = next((p for p in (src / f"gate_{safe}.log", src / f"gate_{safe}_.log", src / f"gate_{safe.strip('_')}.log") if p.exists()), src / f"gate_{safe}.log")
        if st == "PASS" and log_f.exists():
            tail_lines = [ln.strip() for ln in log_f.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if tail_lines:
                note = tail_lines[-1][:120].replace("|", "/")
        lines.append(f"| `{name}` | **{st}** | {dur} | `{note}` |")
    lines.append("")

# Stage 2 basalt-bench
bench_tsv = src / "bench_list.tsv"
if bench_tsv.exists() and bench_tsv.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 2. Stage 2 Seeded `basalt-bench` (`v15` Baseline vs `v16` `hc_fused_a3b` / `loan_moves` / Bundle A1 / `nvfp4+fp32`, `seed=42, rd=0.0`)",
        "",
        "| Run Label | VRAM Slots | Hit Rate | KV / Indexer | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) | Draft `ms/win` |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- | ---: |",
    ])
    window_tables = []
    for raw in bench_tsv.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        tag, label, jpath = parts[:3]
        ldir = parts[3] if len(parts) > 3 else ""
        kv_desc = parts[4] if len(parts) > 4 else "—"
        jp = pathlib.Path(jpath)
        if not jp.exists() or jp.stat().st_size == 0:
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        s_map = {item["test"]: item for item in data.get("summary", [])}
        res_by_test = {}
        for item in data.get("results", []):
            res_by_test.setdefault(item["test"], []).append(item)

        def fmt_pp(key: str) -> str:
            it = s_map.get(key)
            if not it:
                return "—"
            reps = res_by_test.get(key, [])
            mean_v = it.get("tok_s_mean", 0.0)
            warm_v = reps[-1].get("engine_tok_s") or reps[-1].get("tok_s") if reps else None
            if warm_v and len(reps) > 1:
                return f"**{mean_v:,.0f}** / `{warm_v:,.0f}`"
            return f"**{mean_v:,.0f}**"

        def fmt_tg(key: str) -> str:
            it = s_map.get(key)
            if not it:
                return "—"
            reps = res_by_test.get(key, [])
            acc = it.get("accept_pct_mean", 0.0)
            dl = it.get("draft_len_mean", 0.0)
            if len(reps) > 1:
                c0 = reps[0].get("tok_s", 0.0)
                w1 = reps[-1].get("tok_s", 0.0)
                return f"{c0:.1f} / **{w1:.1f}** · {acc:.1f}% · dl={dl:.2f}"
            mean_v = it.get("tok_s_mean", 0.0)
            return f"**{mean_v:.1f}** · {acc:.1f}% · dl={dl:.2f}"

        log_blob = ""
        if ldir:
            lp = pathlib.Path(ldir)
            if lp.is_dir():
                for lf in sorted(lp.glob("*")):
                    if lf.is_file():
                        log_blob += lf.read_text(encoding="utf-8", errors="replace") + "\n"
        sl_p = src / f"{tag}.stderr.log"
        if sl_p.exists():
            log_blob += sl_p.read_text(encoding="utf-8", errors="replace")

        m_slots = re.search(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", log_blob)
        m_hits = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", log_blob)
        m_dr_ms = re.findall(r"dflash2:\s+\d+\s+rounds.*?([\d.]+)\s*ms/round", log_blob)
        drms_s = f"`{float(m_dr_ms[-1]):.2f} ms`" if m_dr_ms else "—"
        if drms_s == "—":
            reps = res_by_test.get("tg conv", [])
            if reps and reps[-1].get("ms_per_window") and reps[-1].get("mix_verify_ms"):
                drms_s = f"`{reps[-1]['ms_per_window'] - reps[-1]['mix_verify_ms']:.2f} ms`"
        slots_s = f"`{m_slots.group(1)}` ({m_slots.group(2)})" if m_slots else "—"
        hit_s = f"{float(m_hits[-1]):.1f}%" if m_hits else "—"

        lines.append(
            f"| {label} | {slots_s} | {hit_s} | `{kv_desc}` | {fmt_pp('pp2048')} | {fmt_pp('pp16384')} | "
            f"{fmt_tg('tg conv')} | {fmt_tg('tg struct')} | {fmt_tg('tg prose')} | {drms_s} |"
        )
        for tname in ("tg conv", "tg struct", "tg prose"):
            reps = res_by_test.get(tname, [])
            wr = reps[-1] if reps else {}
            vbt = wr.get("verify_ms_by_t") or {}
            if vbt:
                window_tables.append((label, tname, wr.get("ms_per_window"), vbt))
    lines.append("")
    if window_tables:
        lines.extend([
            "### Stage 2 Per-Width Verify Latency Breakdown (`verify_ms_by_t`, warm run)",
            "",
            "| Run Label | Test | Mean `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for label, tname, mspw, vbt in window_tables:
            def gv(k: int) -> str:
                val = vbt.get(str(k))
                return f"{val:.2f}" if val is not None else "—"
            mspw_s = f"{mspw:.2f} ms" if mspw else "—"
            lines.append(f"| {label} | `{tname}` | {mspw_s} | {gv(1)} | {gv(2)} | {gv(3)} | {gv(4)} | {gv(6)} | {gv(8)} |")
        lines.append("")

# Stage 3 HTTP ~13.8K <think> + C++20
http_jl = src / "http_results.jsonl"
if http_jl.exists() and http_jl.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 3. Stage 3 Open-Ended `~13.8K <think> + C++20` HTTP Streaming (`GSQ / IQ4 / Q5`, `int8` vs `nvfp4+fp32`)",
        "",
        "| Configuration | VRAM Slots | Temp | Prompt / Out | TTFT (s) | Prefill | Engine `tok/s` | Client `tok/s` | `acc% / dl` | `ms/win` | Norm `@ dl=2.5` | Hit% | Rare ID |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ])
    for raw in http_jl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        tps = r.get("server_decode_tps") or r.get("client_decode_tps") or 0.0
        ctps = r.get("client_decode_tps") or 0.0
        dl = r.get("server_dl") or 0.0
        ms_win = (1000.0 * dl / tps) if (tps > 0 and dl > 0) else 0.0
        norm25 = (2500.0 / ms_win) if ms_win > 0 else 0.0
        acc_s = f"{r['accept_pct']:.1f}%" if r.get("accept_pct") is not None else "—"
        dl_s = f"{dl:.2f}" if dl > 0 else "—"
        hit_s = f"{r['hit_pct']:.1f}%" if r.get("hit_pct") is not None else "—"
        pp_s = r.get("prefill_str") or "—"
        slots_s = f"`{r['vram_slots']}`" if r.get("vram_slots") else "—"
        rare_s = "`PASS`" if r.get("rare_ident_echoed") else "`CHECK`"
        lines.append(
            f"| {r['label']} | {slots_s} | `{r['temp']}` | `{r['prompt_tokens']} / {r['completion_tokens']}` | "
            f"{r['ttft_s']:.2f} | {pp_s} | **{tps:.1f}** | {ctps:.1f} | {acc_s} / {dl_s} | "
            f"{f'{ms_win:.2f}' if ms_win > 0 else '—'} | "
            f"{f'**{norm25:.1f}**' if norm25 > 0 else '—'} | {hit_s} | {rare_s} |"
        )
    lines.append("")

# Dual-slot results
dual_jl = src / "dual_results.jsonl"
if dual_jl.exists() and dual_jl.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 4. Dual-Slot (`parallel=2`, Shared `Q8_0` Direct Engram) Concurrency Evaluation (`GSQ / IQ4 / Q5`)",
        "",
        "| Mode | `DUAL_MTP_TH` | KV Pool | Init Slots | Wall (s) | Aggregate `tok/s` | Slot-0 / Slot-1 `tok/s` | `acc%` (`acc/off`) | `tpw/slot` (`windows`) | Hit% | Isolation |",
        "| :--- | :---: | :---: | :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: |",
    ])
    for raw in dual_jl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        hit_s = f"{r['hit_pct']:.1f}%" if r.get("hit_pct") is not None else "—"
        if r.get("acc_pct") is not None:
            acc_s = f"{r['acc_pct']:.1f}% (`{r.get('acc_tot', 0)}/{r.get('off_tot', 0)}`)"
        elif r.get("srv_acc_pcts"):
            acc_s = " / ".join(f"{x}%" for x in r["srv_acc_pcts"])
        else:
            acc_s = "—"
        if r.get("tpw_slot"):
            tpw_s = f"{r['tpw_slot']:.2f} (`{r.get('win_tot', 0)}`)"
        elif r.get("srv_dls"):
            tpw_s = " / ".join(f"{x:.1f}" for x in r["srv_dls"])
        else:
            tpw_s = "—"
        kv_s = f"`{r.get('kv_pool', '—')}`"
        iso_s = "`PASS`" if r.get("isolation_ok", True) else "`CHECK`"
        lines.append(
            f"| `{r['mode']}` | `{r.get('dual_th', 'auto')}` | {kv_s} | `{r.get('init_slots', '—')}` | {r.get('wall_s', 0.0):.2f} | "
            f"**{r['agg_tps']:.1f}** | {r['slot0_tps']:.1f} / {r['slot1_tps']:.1f} | {acc_s} | {tpw_s} | {hit_s} | {iso_s} |"
        )
    lines.append("")

# Long-context smoke check results
longctx_jl = src / "longctx_v16.jsonl"
if longctx_jl.exists() and longctx_jl.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 5. Long-Context (`64K -> 192K`) 3-Needle Regression Check (`gsq-512k` `nvfp4+fp32` vs `gsq-512k-k8v4`)",
        "",
        "| Mode | Prompt Tokens | Reused / Read | Live Slots (`init -> live`) | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM (GiB) |",
        "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |",
    ])
    for raw in longctx_jl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        acc_w = f"{r.get('accept_pct', '-')}% / {r.get('draft_len', '-')}" if "accept_pct" in r else "—"
        hit_s = f"{r['hit_pct']:.1f}%" if r.get("hit_pct") is not None else "—"
        needles = f"{r.get('needles_hit', r.get('needles_found', 0))}/{r.get('needles_total', 3)}"
        slots_s = f"`{r.get('init_slots', '?')} -> {r.get('live_slots', '?')}`"
        lines.append(
            f"| `{r.get('mode', 'gsq-512k')}` | `{r.get('prompt_tokens', 0)}` | `{r.get('reused_tokens', 0)} / {r.get('prompt_read_tokens', 0)}` | "
            f"{slots_s} | {r.get('prefill_tps', '-')} | {r.get('srv_ttft_s', r.get('ttft_s', '-'))} | "
            f"**{r.get('engine_tps', '-')}** | {acc_w} | {hit_s} | **{needles}** | {r.get('mem_avail_gib', '-')} |"
        )
    lines.append("")

dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[Stage 5] Synthesized report -> {dst}")
PYEOF
}

if [[ -n "$REPARSE_DIR" ]]; then
  synthesize_report "$REPARSE_DIR" "$OUT_MD" "$RUNNER"
  exit 0
fi

mkdir -p "$WORK_DIR"
GATES_TSV="$WORK_DIR/gates.tsv"
: > "$GATES_TSV"

ACTIVE_SRV_PID=""
cleanup() {
  if [[ -n "$ACTIVE_SRV_PID" ]] && kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
    kill -TERM -- "-$ACTIVE_SRV_PID" 2>/dev/null || kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ ! -x "$BUILD_DIR/basalt" ]]; then
  if [[ "$BUILD_IF_MISSING" -eq 1 ]]; then
    "$ROOT/build-basalt.sh" v16 --testing
  else
    echo "ERROR: $BUILD_DIR/basalt not found. Run './build-basalt.sh v16 --testing' or pass --build." >&2
    exit 1
  fi
fi

ENGINE_BR="$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)"
ENGINE_SHA="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
SCRIPTS_BR="$(git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)"
SCRIPTS_SHA="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"

GPU_CSV="$(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.memory,power.limit --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
FREE_MIB_INIT="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo unknown)"
UNAME_S="$(uname -srm 2>/dev/null || echo unknown)"
ULIMIT_L="$(ulimit -l 2>/dev/null || echo unknown)"

cat > "$WORK_DIR/meta.json" <<EOF
{
  "timestamp": "$(date -Is)",
  "runner": "$RUNNER",
  "seed": $SEED,
  "engine_branch": "$ENGINE_BR",
  "engine_sha": "$ENGINE_SHA",
  "scripts_branch": "$SCRIPTS_BR",
  "scripts_sha": "$SCRIPTS_SHA",
  "build_dir": "$BUILD_DIR",
  "gpu_csv": "$GPU_CSV",
  "free_mib": "$FREE_MIB_INIT",
  "uname": "$UNAME_S",
  "ulimit_l": "$ULIMIT_L"
}
EOF

run_gate() {
  local name="$1"
  shift
  local safe_name
  safe_name="$(echo "$name" | tr -cs 'A-Za-z0-9._-' '_')"
  local log_f="$WORK_DIR/gate_${safe_name}.log"
  local t0 t1 dur
  t0="$(date +%s.%N)"
  echo "[Gate] $name ..."
  if "$@" > "$log_f" 2>&1; then
    t1="$(date +%s.%N)"
    dur="$("$PY" -c "print(f'{float($t1)-float($t0):.2f}')")"
    printf "%s\tPASS\t%s\tOK\n" "$name" "$dur" >> "$GATES_TSV"
  else
    local rc=$?
    t1="$(date +%s.%N)"
    dur="$("$PY" -c "print(f'{float($t1)-float($t0):.2f}')")"
    printf "%s\tFAIL(rc=%d)\t%s\tSee %s\n" "$name" "$rc" "$dur" "$log_f" >> "$GATES_TSV"
    echo "ERROR: Gate '$name' failed (rc=$rc). Tail of $log_f:" >&2
    tail -n 40 "$log_f" >&2 || true
    exit 1
  fi
}

wait_vram_free() {
  local need_mib="$1"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  local free_mib
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if [[ -n "$free_mib" && "$free_mib" -lt "$need_mib" ]]; then
    echo "ERROR: GPU free VRAM is ${free_mib} MiB (< required ${need_mib} MiB). Refusing to run while GPU is busy." >&2
    exit 1
  fi
  echo "$free_mib"
}

wait_http_ready() {
  local port="$1"
  local log_f="$2"
  local deadline=$((SECONDS + 180))
  while (( SECONDS < deadline )); do
    if [[ -n "$ACTIVE_SRV_PID" ]] && ! kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
      echo "ERROR: Server exited early. Tail of $log_f:" >&2
      tail -n 50 "$log_f" >&2 || true
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR: Server on port $port timed out after 180s." >&2
  tail -n 50 "$log_f" >&2 || true
  exit 1
}

stop_active_server() {
  if [[ -n "$ACTIVE_SRV_PID" ]] && kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
    kill -TERM -- "-$ACTIVE_SRV_PID" 2>/dev/null || kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
  fi
  ACTIVE_SRV_PID=""
  sleep 2
}

# ------------------------------------------------------------------------------
# Stage 0: Offline Config, 25-Patch Hygiene, Python Unit Tests & Self-Tests
# ------------------------------------------------------------------------------
echo "[Stage 0] Validating 9 configs (vision=off, rd=0.0, direct+4M PLE, 512k nvfp4+fp32), 25-patch archive, and offline self-tests..."

run_gate "9-config serve.config + vision=off + rd=0.0 + nvfp4/fp32 + 25-patch audit" "$PY" - "$ROOT" "$BASALT_DIR" "$BUILD_DIR/basalt" <<'PYEOF'
import glob, json, pathlib, sys
root, basalt_dir, bin_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(basalt_dir))
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings

known = engine_flags_of(bin_path)
assert "--ple-model" in known, "Engine binary missing --ple-model"
assert "--qsa-idx" in known, "Engine binary missing --qsa-idx"
cfgs = [p for p in sorted(glob.glob(str(root / "configs" / "*.json"))) if not p.endswith(".totals.json")]
assert len(cfgs) == 9, f"Expected 9 configs, found {len(cfgs)}"
for p in cfgs:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ["--config", p])[0]
    check_engine_flags(file_eng, known, p)
    assert getattr(a, "vision", None) == "off", f"{p}: vision must be off, got {getattr(a, 'vision', None)!r}"
    assert "--relaxed-drafting" not in file_eng and "--relaxed-drafting" not in extra, f"{p}: relaxed-drafting must remain unset/0.0"
    assert "--rope-scaling" not in file_eng and "--rope-scale" not in file_eng, f"{p}: Qwen4-35B-A3B is native 1M; configs <=512K must not enable YaRN/rope-scaling"
    raw_m = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["models"][0]
    assert raw_m.get("ple-io") == "direct", f"{p}: expected ple-io=direct, got {raw_m.get('ple-io')!r}"
    assert raw_m.get("ple-row-cache") == 4194304, f"{p}: expected ple-row-cache=4194304, got {raw_m.get('ple-row-cache')!r}"
    if "-512k.json" in p:
        assert raw_m.get("kv") == "nvfp4", f"{p}: expected kv=nvfp4, got {raw_m.get('kv')!r}"
        assert raw_m.get("qsa-idx") == "fp32", f"{p}: expected qsa-idx=fp32, got {raw_m.get('qsa-idx')!r}"
    ple_m = raw_m.get("ple-model", "")
    assert "Qwen4-35B-A3B-ngram-Q8_0.gguf" in ple_m or "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt" in ple_m, (
        f"{p}: expected shared Q8_0 ple-model, got {ple_m!r}"
    )
    print("OK:", pathlib.Path(p).name, "alias=", a.alias, "kv=", raw_m.get("kv"), "qsa-idx=", raw_m.get("qsa-idx", "auto"))

patches = sorted(glob.glob(str(root / "patch" / "*.patch")))
tgzs = glob.glob(str(root / "patch" / "*.tgz"))
assert len(patches) == 25, f"Expected 25 orthogonal topic patches (0001..0025) in patch/, found {len(patches)}"
assert not tgzs, f"Unexpected .tgz archives in patch/: {tgzs}"
print("OK: 25 orthogonal topic patches (0001..0025) verified, 0 .tgz tarballs.")
PYEOF

run_gate "tools/convert & serve Python unit tests" env PYTHONPATH="$BASALT_DIR:$BASALT_DIR/tools/convert" "$PY" -m unittest tools.convert.test_convert serve.tests.test_call_in_thinking serve.tests.test_responses serve.tests.test_content_fences serve.tests.test_quoted_think_end serve.tests.test_trim
run_gate "bench-longctx.py --self-test" "$PY" "$ROOT/tests/bench-longctx.py" --self-test
run_gate "eval-relaxed-drafting.py --self-test (8x g++ C++20 harnesses)" "$PY" "$ROOT/tests/eval-relaxed-drafting.py" --self-test
run_gate "test-capability-guard.py --self-test" "$PY" "$ROOT/tests/test-capability-guard.py" --self-test

# ------------------------------------------------------------------------------
# Stage 1: 40+ Host / AVX-512 / MMQ / NVFP4 KV / FP8 Indexer / sm_89 CUDA Parity Gates
# ------------------------------------------------------------------------------
find_test_bin() {
  local name="$1"
  find "$BUILD_DIR" -maxdepth 4 -type f -executable -name "$name" | head -n 1 || true
}

if [[ "$SKIP_PARITY" -eq 0 ]]; then
  echo "[Stage 1] Running 40+ host, snapshot, NVFP4 KV, FP8 QSA Indexer, dense_tc & MoE parity gates..."
  wait_vram_free "$MIN_FREE_MIB" >/dev/null

  DEC_MOE_BIN="$(find_test_bin dec_moe_parity)"
  if [[ -z "$DEC_MOE_BIN" ]]; then
    echo "ERROR: dec_moe_parity not found in $BUILD_DIR (rebuild with ./build-basalt.sh v16 --testing)" >&2
    exit 1
  fi

  # Phase 2 (patch/0018) NVFP4 KV + FP8 QSA Indexer + Snapshot gates first
  NVFP4_HOST_BIN="$(find_test_bin nvfp4_idx_fp8_host_test)"
  if [[ -z "$NVFP4_HOST_BIN" ]]; then
    echo "ERROR: nvfp4_idx_fp8_host_test not found in $BUILD_DIR (rebuild with ./build-basalt.sh v16 --testing)" >&2
    exit 1
  fi
  run_gate "nvfp4_idx_fp8_host_test (E2M1*E4M3 0-ULP + QAT SNR + 128K Top-512 recall)" "$NVFP4_HOST_BIN"

  QSA_FUSED_BIN="$(find_test_bin qsa_dec_fused_parity)"
  if [[ -z "$QSA_FUSED_BIN" ]]; then
    echo "ERROR: qsa_dec_fused_parity not found in $BUILD_DIR (rebuild with ./build-basalt.sh v16 --testing)" >&2
    exit 1
  fi
  run_gate "qsa_dec_fused_parity (int8 + fp32 idx)" "$QSA_FUSED_BIN" 20
  run_gate "qsa_dec_fused_parity (rotated q4_0)" "$QSA_FUSED_BIN" 20 0 1
  run_gate "qsa_dec_fused_parity (unrotated nvfp4 + fp8 idx)" "$QSA_FUSED_BIN" 20 0 2 1
  run_gate "qsa_dec_fused_parity (unrotated nvfp4 split + fp8 idx)" "$QSA_FUSED_BIN" 20 1 2 1
  run_gate "qsa_dec_fused_parity (rotated nvfp4 + fp32 idx)" "$QSA_FUSED_BIN" 20 0 3 0

  QSA_PROMPT_BIN="$(find_test_bin qsa_prompt_attn_parity)"
  if [[ -z "$QSA_PROMPT_BIN" ]]; then
    echo "ERROR: qsa_prompt_attn_parity not found in $BUILD_DIR (rebuild with ./build-basalt.sh v16 --testing)" >&2
    exit 1
  fi
  run_gate "qsa_prompt_attn_parity (fp16/int8/q4_0/nvfp4 warp Tensor-Core)" "$QSA_PROMPT_BIN" 8192 256 1

  for conv_bin_name in "reply_rows_test" "loan_moves_test" "qwen4exp_tier_rank_test" "qwen4exp_kv_batch_test" "conversation_validation_test" "conversation_transfer_test"; do
    cbin="$(find_test_bin "$conv_bin_name")"
    if [[ -z "$cbin" ]]; then
      echo "ERROR: $conv_bin_name not found in $BUILD_DIR (rebuild with ./build-basalt.sh v16 --testing)" >&2
      exit 1
    fi
    run_gate "$conv_bin_name (CUDA_VISIBLE_DEVICES=-1)" env CUDA_VISIBLE_DEVICES=-1 "$cbin"
  done

  run_gate "dec_moe_parity --gsq (27 pairs, gu2 KC=64 + sub8 KC=16/32)" "$DEC_MOE_BIN" --gsq
  run_gate "dec_moe_parity --gsq 0,13,23 --bench" "$DEC_MOE_BIN" --gsq 0,13,23 --bench
  run_gate "dec_moe_parity --kq --35b (Qwen4-35B-A3B 2048x512 top-8 K-quant pairs)" "$DEC_MOE_BIN" --kq --35b
  run_gate "dec_moe_parity --nvfp4 --35b (Qwen4-35B-A3B 2048x512 top-8 NVFP4)" "$DEC_MOE_BIN" --nvfp4 --35b
  run_gate "dec_moe_parity --kq (122B 2560x640 top-10 K-quant pairs)" "$DEC_MOE_BIN" --kq
  run_gate "dec_moe_parity --nvfp4 (122B 2560x640 top-10 NVFP4)" "$DEC_MOE_BIN" --nvfp4

  if [[ -n "$GSQ_GGUF" && -f "$GSQ_GGUF" ]]; then
    run_gate "dec_moe_parity <GSQ_GGUF> 0..39 (all 40 trunk layers)" "$DEC_MOE_BIN" "$GSQ_GGUF" "$(seq -s, 0 39)"
    run_gate "dec_moe_parity <GSQ_GGUF> --bench (gu2/sub8 preload + SUB8_GY=8)" "$DEC_MOE_BIN" "$GSQ_GGUF" --bench
  fi

  DTC_BIN="$(find_test_bin dense_tc_parity)"
  if [[ -n "$DTC_BIN" ]]; then
    run_gate "dense_tc_parity (BASALT_DTC_TILE=1 sm_89 cp.async whole-tile)" env BASALT_DTC_TILE=1 "$DTC_BIN"
  fi

  for pair in \
    "kv_q4_parity:" \
    "kv_stream_parity:" \
    "qsa_scores_parity:20" \
    "qsa_dec_attn_parity:20" \
    "qsa_seg_parity:20" \
    "conversation_snapshot_test:" \
    "prompt_split_state_test:" \
    "dense_tc_parity:" \
    "shared_expert_parity:--selftest" \
    "hc8_parity:--bench" \
    "hc_fused_parity:20 1 8 --check-only --stress 100" \
    "hc_fused_parity:20 1 8 --a3b" \
    "route_window_parity:" \
    "native_grouped_parity:--glue" \
    "qsa_parity:--selftest" \
    "kv_q8_parity:" \
    "kv_hybrid_parity:" \
    "gdn_seg_split_parity:" \
    "dense_ops_parity:" \
    "dec_gdn_parity:--bench" \
    "q6k_head_parity:" \
    "q80_vhead_parity:" \
    "ple_reader_test:--selftest" \
    "ple_q5_1_parity:" \
    "ple_bf16_parity:" \
    "iq_avx512_test:" \
    "iq_avx2_test:" \
    "iq1_avx2_test:" \
    "kq_cpu_rows_test:" \
    "expert_cache_seg_start_test:" \
    "prefill_mmq_kq_test:" \
    "prefill_mmq_iq1s_test:" \
    "model_file_test:" \
    "conversation_cache_test:" \
    "conversation_store_test:" \
    "qwen4exp_ple_io_test:" \
    "qwen4exp_pin_plan_test:"; do
    tname="${pair%%:*}"
    targ="${pair#*:}"
    tbin="$(find_test_bin "$tname")"
    if [[ -z "$tbin" ]]; then
      echo "ERROR: Required test binary '$tname' not found in $BUILD_DIR (rebuild with ./build-basalt.sh v16 --testing)" >&2
      exit 1
    fi
    if [[ -n "$targ" ]]; then
      read -r -a targ_arr <<< "$targ"
      run_gate "$tname $targ" "$tbin" "${targ_arr[@]}"
    else
      run_gate "$tname" "$tbin"
    fi
  done
fi

# ------------------------------------------------------------------------------
# Stage 2: Seeded Lossless basalt-bench Suite (v15 vs v16 ABBA)
# ------------------------------------------------------------------------------
BENCH_LIST="$WORK_DIR/bench_list.tsv"
: > "$BENCH_LIST"

run_bench() {
  local tag="$1"
  local label="$2"
  local bench_bin="$3"
  local pack="$4"
  local kv_fmt="$5"
  local kv_desc="$6"
  local ple_mode="$7"
  local ple_src="$8"
  local row_cache="$9"
  shift 9
  local extra_flags=("$@")
  local out_json="$WORK_DIR/${tag}.json"
  local stderr_log="$WORK_DIR/${tag}.stderr.log"
  local log_sub="$WORK_DIR/logs_${tag}"
  mkdir -p "$log_sub"

  local extra_ple=()
  [[ -n "$ple_src" ]] && extra_ple+=(--ple-model "$ple_src")
  [[ -n "$row_cache" ]] && extra_ple+=(--ple-row-cache "$row_cache")

  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 2] basalt-bench: $label (kv=$kv_fmt [$kv_desc], ple=$ple_mode, reps=$REPS)..."

  "$bench_bin" \
    --model "$pack" \
    -o json \
    --seed "$SEED" \
    -p 2048,16384 \
    -t conv,struct,prose \
    -r "$REPS" \
    --logs "$log_sub" \
    -- --kv "$kv_fmt" --max-context 262144 --drafter dflash2 --spec 8 \
       --resident-experts --ple-io "$ple_mode" "${extra_ple[@]}" "${extra_flags[@]}" --prefill-cpu-share 0.5 \
       --vram-reserve-mib 450 --ram-reserve-mib 6144 \
    > "$out_json" 2> "$stderr_log"

  printf "%s\t%s\t%s\t%s\t%s\n" "$tag" "$label" "$out_json" "$log_sub" "$kv_desc" >> "$BENCH_LIST"
}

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

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  BASE_BENCH_BIN="$BASALT_DIR/build-${BASELINE_VER#iter/}/basalt-bench"

  if [[ -f "$GSQ_PACK" ]]; then
    PLE_GSQ="$(resolve_ple_for_pack "$GSQ_PACK")"
    if [[ -x "$BASE_BENCH_BIN" ]] && { [[ -n "$PLE_GSQ" ]] || pack_has_ple "$GSQ_PACK"; }; then
      run_bench "gsq_base_v15"       "GSQ-RCO (${BASELINE_VER} 基线 · int8 + 共享 Q8_0 Direct 4M)"     "$BASE_BENCH_BIN"         "$GSQ_PACK" "int8"  "int8+fp32"        "direct" "$PLE_GSQ" "4194304"
    fi
    if [[ "$SKIP_ABLATION" -eq 0 ]]; then
      BASALT_HC_FUSED=1 run_bench "gsq_v16_hcf1" "GSQ-RCO (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b)" "$BUILD_DIR/basalt-bench" "$GSQ_PACK" "int8" "int8+hcf_on"      "direct" "$PLE_GSQ" "4194304"
    fi
    run_bench "gsq_v16_int8"         "GSQ-RCO (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8)" "$BUILD_DIR/basalt-bench" "$GSQ_PACK" "int8"  "int8+fp32"        "direct" "$PLE_GSQ" "4194304"
    run_bench "gsq_v16_nvfp4_fp32"   "GSQ-RCO (v16 默认 · 原生未旋转 nvfp4 + fp32 idx)"                   "$BUILD_DIR/basalt-bench" "$GSQ_PACK" "nvfp4" "nvfp4+fp32"       "direct" "$PLE_GSQ" "4194304" --qsa-idx fp32
  fi

  if [[ -f "$IQ4_PACK" ]]; then
    PLE_IQ4="$(resolve_ple_for_pack "$IQ4_PACK")"
    if [[ -x "$BASE_BENCH_BIN" ]] && { [[ -n "$PLE_IQ4" ]] || pack_has_ple "$IQ4_PACK"; }; then
      run_bench "iq4_base_v15"       "UD-IQ4_XS (${BASELINE_VER} 基线 · int8 + 共享 Q8_0 Direct 4M)"   "$BASE_BENCH_BIN"         "$IQ4_PACK" "int8"  "int8+fp32"        "direct" "$PLE_IQ4" "4194304"
    fi
    if [[ "$SKIP_ABLATION" -eq 0 ]]; then
      BASALT_HC_FUSED=1 run_bench "iq4_v16_hcf1" "UD-IQ4_XS (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b)" "$BUILD_DIR/basalt-bench" "$IQ4_PACK" "int8" "int8+hcf_on"    "direct" "$PLE_IQ4" "4194304"
    fi
    run_bench "iq4_v16_int8"         "UD-IQ4_XS (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8)" "$BUILD_DIR/basalt-bench" "$IQ4_PACK" "int8"  "int8+fp32"        "direct" "$PLE_IQ4" "4194304"
    run_bench "iq4_v16_nvfp4_fp32"   "UD-IQ4_XS (v16 默认 · 原生未旋转 nvfp4 + fp32 idx)"                 "$BUILD_DIR/basalt-bench" "$IQ4_PACK" "nvfp4" "nvfp4+fp32"       "direct" "$PLE_IQ4" "4194304" --qsa-idx fp32
  fi

  if [[ "$WITH_Q5" -eq 1 && -f "$Q5_PACK" ]]; then
    PLE_Q5="$(resolve_ple_for_pack "$Q5_PACK")"
    if [[ -x "$BASE_BENCH_BIN" ]] && { [[ -n "$PLE_Q5" ]] || pack_has_ple "$Q5_PACK"; }; then
      run_bench "q5_base_v15"        "UD-Q5_K_XL 5-bit (${BASELINE_VER} 基线 · int8 + 共享 Q8_0)"      "$BASE_BENCH_BIN"         "$Q5_PACK"  "int8"  "int8+fp32"        "direct" "$PLE_Q5"  "4194304"
    fi
    run_bench "q5_v16_int8"          "UD-Q5_K_XL 5-bit (v16 默认 · Q5_K DM_PAIRS + loan_moves + A1 · int8)" "$BUILD_DIR/basalt-bench" "$Q5_PACK"  "int8"  "int8+fp32"        "direct" "$PLE_Q5"  "4194304"
    run_bench "q5_v16_nvfp4_fp32"    "UD-Q5_K_XL 5-bit (v16 默认 · 原生未旋转 nvfp4 + fp32 idx)"          "$BUILD_DIR/basalt-bench" "$Q5_PACK"  "nvfp4" "nvfp4+fp32"       "direct" "$PLE_Q5"  "4194304" --qsa-idx fp32
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Live ~13.8K <think> + C++20 HTTP Streaming + Dual-Slot (GSQ/IQ4/Q5)
# ------------------------------------------------------------------------------
HTTP_JSONL="$WORK_DIR/http_results.jsonl"
DUAL_JSONL="$WORK_DIR/dual_results.jsonl"
: > "$HTTP_JSONL"
: > "$DUAL_JSONL"

run_http_mode() {
  local build_ver="$1"
  local mode="$2"
  local label_prefix="$3"
  local expected_alias="$4"
  local pack="$5"
  local safe_tag
  safe_tag="$(echo "${build_ver}_${mode}_${label_prefix}" | tr -cs 'A-Za-z0-9._-' '_')"
  local srv_log="$WORK_DIR/http_srv_${safe_tag}.log"

  [[ -f "$pack" ]] || return 0
  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 3] Starting server: build=$build_ver mode=$mode port=$TEST_PORT..."
  setsid env BASALT_MODEL="$pack" \
    "$ROOT/run-qwen4.sh" --build "$build_ver" "$mode" \
    --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 \
    > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  "$PY" - "$TEST_PORT" "$expected_alias" <<'PYEOF'
import json, sys, time, urllib.request
port, expected_alias = int(sys.argv[1]), sys.argv[2]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
if expected_alias and model_id != expected_alias:
    raise SystemExit(f"Alias mismatch on /v1/models: got {model_id!r}, expected {expected_alias!r}")
warm_req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "Say OK."}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(warm_req, timeout=180) as wr:
    _ = wr.read()
time.sleep(0.5)
PYEOF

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
    srv_before = os.path.getsize(srv_log)
    with open(srv_log, "r", encoding="utf-8", errors="replace") as sf:
        stxt = sf.read()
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

t0 = time.perf_counter()
t_first = None
usage = {}
full_reasoning = []
full_content = []
with urllib.request.urlopen(req, timeout=600) as resp:
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        dstr = line[6:]
        if dstr == "[DONE]":
            break
        obj = json.loads(dstr)
        if obj.get("usage"):
            usage = obj["usage"]
        ch = obj.get("choices") or []
        if ch:
            delta = ch[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            cc = delta.get("content") or ""
            if (rc or cc) and t_first is None:
                t_first = time.perf_counter()
            if rc:
                full_reasoning.append(rc)
            if cc:
                full_content.append(cc)
t1 = time.perf_counter()
time.sleep(0.5)

rare_echo = ("BasaltSm89VerifyRouterWindowState" in "".join(full_reasoning)) or ("BasaltSm89VerifyRouterWindowState" in "".join(full_content))

if not eng_log_path and os.path.exists(srv_log):
    try:
        with open(srv_log, "r", encoding="utf-8", errors="replace") as sf:
            m_el = re.search(r"\[server\] engine log:\s*(\S+)", sf.read())
            if m_el and os.path.exists(m_el.group(1)):
                eng_log_path = m_el.group(1)
    except OSError:
        pass

new_log = ""
full_tail = ""
for lpath, off in ((eng_log_path, eng_before), (srv_log, srv_before)):
    if not lpath or not os.path.exists(lpath):
        continue
    try:
        with open(lpath, "rb") as lf:
            win_start = max(0, off - 524288)
            lf.seek(win_start)
            full_tail += lf.read(max(0, off - win_start)).decode("utf-8", errors="replace") + "\n"
            lf.seek(off)
            new_log += lf.read().decode("utf-8", errors="replace") + "\n"
    except OSError:
        pass

srv_tps = 0.0
srv_dl = 0.0
acc_pct = None
hit_pct = None
prefill_str = "—"
vram_slots = ""
draft_head = ""

m_slots = re.findall(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", full_tail)
if m_slots:
    vram_slots = f"{m_slots[-1][0]} ({m_slots[-1][1]})"
m_head = re.findall(r"basalt dflash2: draft head:\s*(.+)", full_tail)
if m_head:
    draft_head = m_head[-1].strip()

m_srv = re.findall(
    r"prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*"
    r"(\d+)\s+generated\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*drafts\s+accepted\s+(\d+)\s+of\s+(\d+)",
    new_log,
)
if m_srv:
    p_tot, p_reuse, p_read, p_ms, p_tps = m_srv[0][:5]
    gen_sum = sum(int(x[5]) for x in m_srv)
    dec_ms_sum = sum(int(x[6]) for x in m_srv)
    acc_sum = sum(int(x[8]) for x in m_srv)
    off_sum = sum(int(x[9]) for x in m_srv)
    wins_sum = max(gen_sum - acc_sum, 1)
    srv_tps = round(1000.0 * gen_sum / dec_ms_sum, 1) if dec_ms_sum > 0 else float(m_srv[-1][7])
    srv_dl = round(gen_sum / wins_sum, 2)
    acc_pct = round(100.0 * acc_sum / off_sum, 1) if off_sum > 0 else 0.0
    if int(p_reuse) > 0 and int(p_read) <= 16:
        prefill_str = f"cached ({p_ms} ms)"
    else:
        prefill_str = f"{float(p_tps):,.1f}"

m_done = re.findall(
    r"\[server\]\s+s\d+\s+done\s+pp=(\d+)/(\d+)c(?:\s+([\d.]+)s(?:\s+([\d.]+)t/s)?)?\s+"
    r"tg=(\d+)(?:\s+([\d.]+)t/s)?(?:\s+acc=(\d+)%)?(?:\s+dl=([\d.]+))?(?:\s+ttft=([\d.]+)s)?.*?(?:hit=([\d.]+)%)?",
    new_log,
)
if m_done:
    d_last = m_done[-1]
    if srv_tps == 0.0 and d_last[5]:
        srv_tps = float(d_last[5])
    if acc_pct is None and d_last[6]:
        acc_pct = float(d_last[6])
    if srv_dl == 0.0 and d_last[7]:
        srv_dl = float(d_last[7])
    if d_last[9]:
        hit_pct = float(d_last[9])

m_hit = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", new_log)
if m_hit:
    hit_pct = float(m_hit[-1])

comp_n = int(usage.get("completion_tokens") or 0)
prompt_n = int(usage.get("prompt_tokens") or 0)
dec_s = max(1e-6, t1 - (t_first if t_first is not None else t0))
client_tps = max(0, comp_n - 1) / dec_s if comp_n > 1 else 0.0

print(json.dumps({
    "label": label,
    "mode": mode,
    "temp": temp,
    "prompt_tokens": prompt_n,
    "completion_tokens": comp_n,
    "ttft_s": (t_first - t0) if t_first is not None else (t1 - t0),
    "prefill_str": prefill_str,
    "client_decode_tps": client_tps,
    "server_decode_tps": srv_tps,
    "server_dl": srv_dl,
    "accept_pct": acc_pct,
    "hit_pct": hit_pct,
    "vram_slots": vram_slots,
    "draft_head": draft_head,
    "rare_ident_echoed": rare_echo,
}))
PYEOF
  done

  # Smoke-check POST /v1/trim (patch/0024) before shutting down server
  trim_resp="$(curl -fsS -X POST -H "Content-Type: application/json" -d '{}' "http://127.0.0.1:${TEST_PORT}/v1/trim")"
  "$PY" - "$trim_resp" <<'PYEOF'
import json, sys
obj = json.loads(sys.argv[1])
assert obj.get("status") == "ok" and isinstance(obj.get("after_mib"), (int, float)), f"Unexpected /v1/trim reply: {obj}"
PYEOF

  stop_active_server
}

run_dual_mode() {
  local mode="$1"
  local pack="$2"
  local dual_th="$3"
  local safe_th="${dual_th//[^A-Za-z0-9._-]/_}"
  local srv_log="$WORK_DIR/http_dual_${mode}_${safe_th}.log"
  [[ -f "$pack" ]] || return 0
  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 3] Dual-slot concurrency check: mode=$mode BASALT_DUAL_MTP_TH=$dual_th port=$TEST_PORT..."
  setsid env BASALT_MODEL="$pack" BASALT_DUAL_MTP_TH="$dual_th" "$ROOT/run-qwen4.sh" --build v16 "$mode" \
    --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 \
    > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  "$PY" - "$TEST_PORT" "$SEED" "$mode" "$dual_th" "$srv_log" >> "$DUAL_JSONL" <<'PYEOF'
import concurrent.futures, json, os, re, sys, time, urllib.request

port, seed, mode, dual_th, srv_log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

warm_req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "Say OK."}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(warm_req, timeout=180) as wr:
    _ = wr.read()
time.sleep(0.5)
srv_off = os.path.getsize(srv_log) if os.path.exists(srv_log) else 0
eng_log_path = ""
eng_off = 0
if os.path.exists(srv_log):
    with open(srv_log, "r", encoding="utf-8", errors="replace") as sf:
        m_el = re.search(r"\[server\] engine log:\s*(\S+)", sf.read())
        if m_el and os.path.exists(m_el.group(1)):
            eng_log_path = m_el.group(1)
            eng_off = os.path.getsize(eng_log_path)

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
    msg = ((obj.get("choices") or [{}])[0].get("message") or {})
    text = ((msg.get("reasoning_content") or msg.get("reasoning") or "") + "\n" + (msg.get("content") or "")).lower()
    return ntok, ntok / dt, text

t_all = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    futs = [ex.submit(one_call, 0), ex.submit(one_call, 1)]
    (n0, tps0, txt0), (n1, tps1, txt1) = [f.result() for f in futs]
dt_all = max(1e-6, time.perf_counter() - t_all)
time.sleep(0.5)

iso0 = any(k in txt0 for k in ("queue", "mpsc", "atomic", "aba", "pointer", "memory_order")) and ("roofline" not in txt0)
iso1 = any(k in txt1 for k in ("roofline", "arithmetic", "intensity", "gemv", "bandwidth", "571.2")) and ("intrusive queue" not in txt1)
isolation_ok = bool(n0 > 32 and n1 > 32 and iso0 and iso1)

eng_tail = ""
delta_eng = ""
delta_srv = ""
kv_pool = "—"
if os.path.exists(srv_log):
    with open(srv_log, "rb") as sf:
        raw_srv = sf.read()
    txt = raw_srv.decode("utf-8", errors="replace")
    delta_srv = raw_srv[srv_off:].decode("utf-8", errors="replace")
    m_kv = re.findall(r"\[server\]\s+kv\s+([^\n]+)", txt)
    if m_kv:
        kv_pool = m_kv[-1].strip()
    if not eng_log_path:
        m_el = re.search(r"\[server\] engine log:\s*(\S+)", txt)
        if m_el and os.path.exists(m_el.group(1)):
            eng_log_path = m_el.group(1)
if eng_log_path and os.path.exists(eng_log_path):
    with open(eng_log_path, "rb") as ef:
        win_start = max(0, eng_off - 524288)
        ef.seek(win_start)
        eng_tail = ef.read(max(0, eng_off - win_start)).decode("utf-8", errors="replace")
        ef.seek(eng_off)
        delta_eng = ef.read().decode("utf-8", errors="replace")
m_slots = re.findall(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", eng_tail)
m_hits = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", delta_eng)
m_bdone = re.findall(r"BDONE\s+\d+\s+(\d+)\s+\S+\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)", delta_eng)
m_sdone = re.findall(
    r"\[server\]\s+s\d+\s+done\s+pp=\d+/\d+c\s+[\d.]+s\s+tg=(\d+)\s+([\d.]+)t/s\s+acc=(\d+)%\s+dl=([\d.]+)(?:.*?hit=([\d.]+)%)?",
    delta_srv,
)
init_slots = f"{m_slots[-1][0]} ({m_slots[-1][1]})" if m_slots else "—"
sdone_hits = [float(x[4]) for x in m_sdone if x[4]]
hit_pct = sdone_hits[-1] if sdone_hits else (float(m_hits[-1]) if m_hits else None)

acc_tot = sum(int(x[2]) for x in m_bdone)
off_tot = sum(int(x[3]) for x in m_bdone)
win_tot = sum(int(x[4]) for x in m_bdone)
prod_tot = sum(int(x[0]) for x in m_bdone)
acc_pct = round(100.0 * acc_tot / off_tot, 1) if off_tot > 0 else None
tpw_slot = round(prod_tot / win_tot, 2) if win_tot > 0 else None

print(json.dumps({
    "mode": mode,
    "dual_th": dual_th,
    "kv_pool": kv_pool,
    "init_slots": init_slots,
    "wall_s": dt_all,
    "total_tokens": n0 + n1,
    "agg_tps": (n0 + n1) / dt_all,
    "slot0_tps": tps0,
    "slot1_tps": tps1,
    "acc_pct": acc_pct,
    "acc_tot": acc_tot,
    "off_tot": off_tot,
    "win_tot": win_tot,
    "tpw_slot": tpw_slot,
    "srv_acc_pcts": [int(x[2]) for x in m_sdone],
    "srv_dls": [float(x[3]) for x in m_sdone],
    "hit_pct": hit_pct,
    "isolation_ok": isolation_ok,
}))
PYEOF

  stop_active_server
}

if [[ "$SKIP_HTTP" -eq 0 ]]; then
  if [[ -f "$GSQ_PACK" ]]; then
    run_http_mode "v16" "gsq"       "GSQ-RCO (v16 · 256K int8 + loan_moves + Bundle A1)"       "qwen4-35b-a3b-gsq-rco-iq3_xxs" "$GSQ_PACK"
    run_http_mode "v16" "gsq-512k"  "GSQ-RCO (v16 · 512K nvfp4+fp32 + loan_moves + Bundle A1)" "qwen4-35b-a3b-gsq-rco-iq3_xxs" "$GSQ_PACK"
  fi

  if [[ -f "$IQ4_PACK" ]]; then
    run_http_mode "v16" "iq4"       "UD-IQ4_XS (v16 · 256K int8 + loan_moves + Bundle A1)"     "qwen4-35b-a3b-ud-iq4_xs"       "$IQ4_PACK"
    run_http_mode "v16" "iq4-512k"  "UD-IQ4_XS (v16 · 512K nvfp4+fp32 + loan_moves + Bundle A1)" "qwen4-35b-a3b-ud-iq4_xs"     "$IQ4_PACK"
  fi

  if [[ "$WITH_Q5" -eq 1 && -f "$Q5_PACK" ]]; then
    run_http_mode "v16" "q5"        "UD-Q5_K_XL 5-bit (v16 · 256K int8 + Q5_K DM + loan_moves)" "qwen4-35b-a3b-ud-q5_k_xl"    "$Q5_PACK"
    run_http_mode "v16" "q5-512k"   "UD-Q5_K_XL 5-bit (v16 · 512K nvfp4+fp32 + loan_moves)"     "qwen4-35b-a3b-ud-q5_k_xl"    "$Q5_PACK"
  fi

  if [[ "$TEST_DUAL" -eq 1 ]]; then
    if [[ -f "$GSQ_PACK" ]]; then
      run_dual_mode "gsq-dual"       "$GSQ_PACK" "auto"
      run_dual_mode "gsq-dual-nvfp4" "$GSQ_PACK" "auto"
    fi
    if [[ -f "$IQ4_PACK" ]]; then
      run_dual_mode "iq4-dual"       "$IQ4_PACK" "auto"
      run_dual_mode "iq4-dual-nvfp4" "$IQ4_PACK" "auto"
    fi
    if [[ "$WITH_Q5" -eq 1 && -f "$Q5_PACK" ]]; then
      run_dual_mode "q5-dual"        "$Q5_PACK"  "auto"
      run_dual_mode "q5-dual-nvfp4"  "$Q5_PACK"  "auto"
    fi
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: Optional relaxed-drafting Accuracy Eval & Long-Context 512K Smoke Check
# ------------------------------------------------------------------------------
if [[ "$WITH_RD_EVAL" -eq 1 ]]; then
  echo "[Stage 4] Running eval-relaxed-drafting.py accuracy vs throughput evaluation..."
  RD_ARGS=(--mode gsq --build v16 --port "$TEST_PORT")
  [[ "$QUICK" -eq 1 ]] && RD_ARGS+=(--quick)
  "$PY" "$ROOT/tests/eval-relaxed-drafting.py" "${RD_ARGS[@]}"
fi

if [[ "$WITH_LONGCTX" -eq 1 && -f "$GSQ_PACK" ]]; then
  for lc_mode in "gsq-512k" "gsq-512k-k8v4"; do
    [[ "$SKIP_ABLATION" -eq 1 && "$lc_mode" == "gsq-512k-k8v4" ]] && continue
    echo "[Stage 4] Running 64K->192K long-context 3-needle check on build-v16 ($lc_mode)..."
    lc_log="$WORK_DIR/longctx_${lc_mode}.log"
    setsid env BASALT_MODEL="$GSQ_PACK" "$ROOT/run-qwen4.sh" --build v16 "$lc_mode" \
      --port "$TEST_PORT" --request-lines --idle-sleep 0 --conversation-cache-disk-mib 0 \
      > "$lc_log" 2>&1 &
    ACTIVE_SRV_PID=$!
    wait_http_ready "$TEST_PORT" "$lc_log"
    "$PY" "$ROOT/tests/bench-longctx.py" \
      --port "$TEST_PORT" \
      --srv-log "$lc_log" \
      --phase "v16" \
      --mode "$lc_mode" \
      --label "GSQ-RCO-IQ3_XXS (v16 $lc_mode)" \
      --expected-alias "qwen4-35b-a3b-gsq-rco-iq3_xxs" \
      --depths "65536,196608" \
      --seed "$SEED" \
      --max-tokens 384 \
      --out-jsonl "$WORK_DIR/longctx_v16.jsonl"
    stop_active_server
  done
fi

# ------------------------------------------------------------------------------
# Stage 5: Synthesize Markdown Results Report
# ------------------------------------------------------------------------------
synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
echo "[Done] Iteration 16 verification complete. Workdir: $WORK_DIR | Report: $OUT_MD"
