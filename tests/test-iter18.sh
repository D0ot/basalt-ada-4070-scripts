#!/usr/bin/env bash
# Self-contained, deterministic Iteration 18 (iter/v18) Full-Depth Prefill Tensor-Core Pipeline verification suite.
# Single Theme: Single-Pass BF16 MMA Prompt Indexer Scorer + Reach-Sized Select Window + All-Depth Partitioned Radix Top-K
#               + 2048x512 v2 All-Format Fused IQ2/IQ3 MoE Prefill + In-Place Pointer-Table MMQ.
# Covers:
#   Stage 0: 12-config v2 JSON validation (256K / 512K / 1M / dual unchanged; 1M keeps --kv-resident 131072,
#            kv="nvfp4", qsa-idx="fp32", vision="off", rd=0.0, ple-io="direct"+4M cache)
#            + 31-topic patch audit (0001..0031, 0 .tgz) + Python/C++20 offline self-tests
#   Stage 1: Host & sm_89 CUDA parity & microbenchmark gates:
#            - patch/0028: qsa_scores_parity (BF16 MMA prompt scorer + idx_fp8 guard),
#              qsa_topk_parity (--selftest 9K..4.3M + 512K & 1M partitioned radix microbench),
#              prefill_layout_test (nvfp4 / mixed / kquant / q2 symmetric qsa_attn_bytes & sel_batch)
#            - patch/0029: prefill_fused_iq_test (2560x640 + 2048x512 Qwen4-35B-A3B v1 & v2 fused IQ vs FP64 & MMQ + timing),
#              kv_stream_parity, sampler_parity, dec_moe_parity, and cuobjdump <= 384 B + 0 B new-kernel stack audit
#   Stage 2: Seeded basalt-bench (--seed 42, rd=0.0) across GSQ-RCO (3.25-bit), UD-IQ4_XS (4.25-bit), and UD-Q5_K_XL (5-bit)
#            comparing v17 baseline (512K & 1M) vs v18 (512K & 1M + qsa_select_3x=1 MoE-only ablation)
#   Stage 3: Live 1M HTTP server lifecycle & memory-tier invariants across gsq-1m, iq4-1m, and q5-1m + 512K->1M .bcs check
#   Stage 4: Progressive 1M multi-needle & follow-up TTFT benchmark via bench-longctx.py --followup-turn
#            (Full: 64K -> 256K -> 512K -> 768K -> 1,013,760; --quick: 64K -> 192K -> 320K crossing 128K kv-resident)
#   Stage 5: Synthesizes docs/basalt_ada_test_results_iteration18.md
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" == "tests" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  ROOT="$SCRIPT_DIR"
fi
BASALT_DIR="$ROOT/Basalt-Ada"
BUILD_DIR="${BUILD_DIR:-$BASALT_DIR/build-v18}"
BASELINE_VER="${BASELINE_VER:-v17}"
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
TEST_PORT="${TEST_PORT:-18098}"
QUICK=0
SKIP_PARITY=0
SKIP_BENCH=0
SKIP_HTTP=0
SKIP_LONGCTX=0
WITH_Q5=1
ALL_1M_LONGCTX=0
CUSTOM_DEPTHS=""
LONGCTX_MODES=""
BUILD_IF_MISSING=0
REPARSE_DIR=""
SCRIPTS_SHA_DEF="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
ENGINE_SHA_DEF="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
OUT_MD="$ROOT/docs/reports/basalt_ada_test_results_iteration18_${SCRIPTS_SHA_DEF}_${ENGINE_SHA_DEF}.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter18-results-$STAMP"

usage() {
  cat <<'EOF'
Usage: ./tests/test-iter18.sh [options]

Self-contained Iteration 18 (iter/v18) Full-Depth Prefill Tensor-Core Pipeline verification suite:
  - patch/0028: Single-pass BF16 MMA QSA prompt block scorer + reach-sized L2 select window + all-depth partitioned radix Top-K
  - patch/0029: 2048x512 Qwen4-35B-A3B v2 IQ2/IQ3 fused MoE prefill (39/40 GSQ-RCO layers) + in-place pointer-table MMQ + 64K cvec grid

Options:
  --build                   Run `./build-basalt.sh v18 --testing` automatically if build-v18 is missing
  --baseline-build <VER>    Baseline build version for side-by-side comparison (default: v17)
  --workdir <DIR>           Reuse/write into a specific work directory
  --gguf <FILE.gguf>        Raw GSQ-RCO shard-1 GGUF for 40-layer real-weight `dec_moe_parity`
  --quick                   Fast end-to-end pass (-r 1, Stage 4 runs 64K->192K->320K + follow-up on gsq-1m)
  --depths <CSV>            Override Stage 4 target depths (default full: 65536,262144,524288,786432,1013760)
  --longctx-modes <CSV>     Override Stage 4 1M preset modes (default full: gsq-1m,iq4-1m; --quick: gsq-1m)
  --all-1m-longctx          Run Stage 4 1M ladder across all 3 tiers (gsq-1m,iq4-1m,q5-1m)
  --with-q5 / --no-q5       Include or skip 5-bit UD-Q5_K_XL in Stage 2 & Stage 3 (default: enabled)
  -r, --reps <N>            basalt-bench repetitions per run (default: 2; 1st=cold, 2nd=warm)
  --runner <WHO>            Record execution actor: manual (default) or agent
  --min-vram <MiB>          Minimum free GPU VRAM required before touching GPU (default: 11000)
  --skip-parity             Skip Stage 1 unit & CUDA parity gates
  --skip-bench              Skip Stage 2 basalt-bench suite
  --skip-http               Skip Stage 3 live 1M HTTP lifecycle (slots / trim / vram / sleep-wake / .bcs)
  --skip-longctx            Skip Stage 4 progressive 1M multi-needle & follow-up TTFT suite
  --port <PORT>             Temporary local port for HTTP benchmarks (default: 18098)
  --reparse <DIR>           Re-generate Markdown report from an existing /tmp/basalt-iter18-results-* dir
  --out <FILE.md>           Output Markdown report path (default: docs/basalt_ada_test_results_iteration18.md)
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
    --quick) QUICK=1; REPS=1; shift ;;
    --depths) CUSTOM_DEPTHS="${2:?--depths requires comma-separated integers}"; shift 2 ;;
    --longctx-modes) LONGCTX_MODES="${2:?--longctx-modes requires comma-separated modes}"; shift 2 ;;
    --all-1m-longctx) ALL_1M_LONGCTX=1; shift ;;
    --with-q5) WITH_Q5=1; shift ;;
    --no-q5) WITH_Q5=0; shift ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --min-vram) MIN_FREE_MIB="${2:?--min-vram requires MiB}"; shift 2 ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-http) SKIP_HTTP=1; shift ;;
    --skip-longctx) SKIP_LONGCTX=1; shift ;;
    --port) TEST_PORT="${2:?--port requires a port number}"; shift 2 ;;
    --reparse) REPARSE_DIR="${2:?--reparse requires a results directory}"; shift 2 ;;
    --out) OUT_MD="${2:?--out requires a markdown path}"; shift 2 ;;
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
    "# Basalt-Ada Iteration 18 (`iter/v18`) Full-Depth Prefill Tensor-Core Pipeline Verification Report",
    "",
    f"- **Timestamp**: `{meta.get('timestamp', 'unknown')}` · **Runner**: `{runner}` · **Seed**: `{meta.get('seed', 42)}`",
    f"- **Basalt-Ada**: `{meta.get('engine_branch', '?')}@{meta.get('engine_sha', '?')}` · **Scripts**: `{meta.get('scripts_branch', '?')}@{meta.get('scripts_sha', '?')}`",
    f"- **GPU / System**: `{meta.get('gpu_csv', 'unknown')}` · Free VRAM `{meta.get('free_mib', '?')} MiB` · `{meta.get('uname', '')}` · `ulimit -l = {meta.get('ulimit_l', '?')}`",
    f"- **Build Dir**: `{meta.get('build_dir', 'build-v18')}` · **Work Dir**: `{src}` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = \"off\"`, `max-context = 1048576`, `kv = \"nvfp4\"`, `qsa-idx = \"fp32\"`, `kv-resident = 131072`",
    "",
]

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

topk_logs = sorted(src.glob("gate_qsa_topk_parity_*1048576*.log"))
fused_logs = sorted(src.glob("gate_prefill_fused_iq_test_*--35b*.log"))
if topk_logs or fused_logs:
    lines.extend([
        "### 1.1 `iter/v18` Kernel Microbenchmarks (`qsa_topk_parity` @ `512K/1M` & `prefill_fused_iq_test --35b`)",
        "",
    ])
    for tl in topk_logs:
        txt = tl.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            lines.append(f"- **`{tl.stem}`**:")
            for ln in txt.splitlines()[-6:]:
                if ln.strip():
                    lines.append(f"  - `{ln.strip()}`")
    for fl in fused_logs:
        txt = fl.read_text(encoding="utf-8", errors="replace")
        hits = [ln.strip() for ln in txt.splitlines() if "timing part:" in ln or "v2: median" in ln]
        if hits:
            lines.append(f"- **`prefill_fused_iq_test --35b` (`2048x512`, `256` experts, `top-8`)**:")
            for ln in hits:
                lines.append(f"  - `{ln}`")
    lines.append("")

bench_tsv = src / "bench_list.tsv"
if bench_tsv.exists() and bench_tsv.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 2. Stage 2 Seeded `basalt-bench` (`v17` Baseline vs `v18` Full-Depth Prefill Tensor-Core Pipeline @ `512K` & `1M`, `seed=42, rd=0.0`)",
        "",
        "| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |",
    ])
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
        slots_s = f"`{m_slots.group(1)}` ({m_slots.group(2)})" if m_slots else "—"
        hit_s = f"{float(m_hits[-1]):.1f}%" if m_hits else "—"

        lines.append(
            f"| {label} | {slots_s} | {hit_s} | `{kv_desc}` | {fmt_pp('pp2048')} | {fmt_pp('pp16384')} | "
            f"{fmt_tg('tg conv')} | {fmt_tg('tg struct')} | {fmt_tg('tg prose')} |"
        )
    lines.append("")

life_jsonl = src / "lifecycle_1m.jsonl"
if life_jsonl.exists() and life_jsonl.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 3. Stage 3 Live `1M` Server Lifecycle (`gsq-1m` / `iq4-1m` / `q5-1m`: Slots, `0 MB` SSD Spill, `TRIM`, `VRAM`, `SLEEP`/`WAKE`, `.bcs`)",
        "",
        "| Preset | VRAM Slots | Free RAM (`MemAvailable`) | SSD Spill (`file_read_mb`) | `/v1/trim` | `/v1/vram` Resize | `SLEEP` → `WAKE` | Notes |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |",
    ])
    for raw in life_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        lines.append(
            f"| `{r.get('mode')}` ({r.get('label')}) | `{r.get('init_slots', '—')}` ({r.get('init_gib', '')}) | "
            f"`{r.get('mem_avail_gib', '—')} GiB` | `{r.get('file_read_mb', 0.0)} MB` | "
            f"**{r.get('trim_status', '—')}** | **{r.get('vram_status', '—')}** | "
            f"**{r.get('sleep_wake_status', '—')}** | {r.get('notes', '')} |"
        )
    lines.append("")

lctx_jsonl = src / "longctx_1m.jsonl"
if lctx_jsonl.exists() and lctx_jsonl.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 4. Stage 4 Progressive `1M` Multi-Needle & Multi-Turn Follow-Up TTFT Ledger",
        "",
        "| Preset | Step Kind | Target Depth | Prompt (`reused + read`) | TTFT (s) | Prefill (`tok/s`) | Decode (`tok/s` · acc · dl) | Needles | Live Slots | KV Stream Hit % | Δ PCIe RAM MiB | Free RAM |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :--- | :---: | ---: | ---: | ---: | ---: |",
    ])
    for raw in lctx_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        kind = r.get("kind", "depth")
        p_tot = r.get("actual_prompt_tokens", r.get("target_depth", 0))
        p_reu = r.get("reused_tokens", 0)
        p_rd = r.get("prompt_read_tokens", p_tot)
        pp_s = f"`{r['prefill_tps']:,.0f}`" if r.get("prefill_tps") else "—"
        tg_v = r.get("engine_tps") or r.get("wall_tps") or 0.0
        acc_v = r.get("accept_pct", 0.0)
        dl_v = r.get("draft_len", 0.0)
        kvs_hit = f"{r['kv_stream_hit_pct']:.2f}%" if r.get("kv_stream_hit_pct") is not None else "—"
        d_mib = f"`{r['delta_kv_stream_ram_mib']:.1f} MiB`" if r.get("delta_kv_stream_ram_mib") is not None else "—"
        ovf = " (OVERFLOW!)" if r.get("kv_stream_overflow") else ""
        lines.append(
            f"| `{r.get('mode')}` | `{kind}` | `{r.get('target_depth'):,}` | `{p_tot:,}` (`{p_reu:,}+{p_rd:,}`) | "
            f"**{r.get('ttft_s', 0.0):.2f}s** | {pp_s} | **{tg_v:.1f}** · {acc_v:.1f}% · dl={dl_v:.2f} | "
            f"**{r.get('needles_hit', 0)}/{r.get('needles_total', 3)}** | `{r.get('live_slots') or r.get('init_slots') or '—'}` | "
            f"{kvs_hit}{ovf} | {d_mib} | `{r.get('mem_avail_gib', '—')} GiB` |"
        )
    lines.append("")

dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Synthesized report: {dst}")
PYEOF
}

if [[ -n "$REPARSE_DIR" ]]; then
  if [[ ! -d "$REPARSE_DIR" ]]; then
    echo "ERROR: --reparse directory not found: $REPARSE_DIR" >&2
    exit 1
  fi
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
    "$ROOT/build-basalt.sh" v18 --testing
  else
    echo "ERROR: $BUILD_DIR/basalt not found. Run './build-basalt.sh v17 --testing' or pass --build." >&2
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

find_test_bin() {
  local name="$1"
  find "$BUILD_DIR" -maxdepth 4 -type f -executable -name "$name" | head -n 1 || true
}

# ------------------------------------------------------------------------------
# Stage 0: Offline 12-Config Validation, 31-Patch Audit & Python Self-Tests
# ------------------------------------------------------------------------------
echo "[Stage 0] Validating 12 configs (256K/512K/1M/dual, 128K kv-resident preserved), 31 plain-text patches, and offline self-tests..."

run_gate "12-config serve.config + 1M nvfp4/fp32/kv-resident=131072 + 31-patch audit" "$PY" - "$ROOT" "$BASALT_DIR" "$BUILD_DIR/basalt" <<'PYEOF'
import glob, json, pathlib, sys
root, basalt_dir, bin_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(basalt_dir))
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings

known = engine_flags_of(bin_path)
for req_flag in ("--ple-model", "--qsa-idx", "--kv-resident", "--max-context"):
    assert req_flag in known, f"Engine binary missing {req_flag}"

cfgs = [p for p in sorted(glob.glob(str(root / "configs" / "*.json"))) if not p.endswith(".totals.json")]
assert len(cfgs) == 12, f"Expected 12 configs (9 existing + 3 new 1M), found {len(cfgs)}"
count_1m = 0
for p in cfgs:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ["--config", p])[0]
    check_engine_flags(file_eng, known, p)
    assert getattr(a, "vision", None) == "off", f"{p}: vision must be off, got {getattr(a, 'vision', None)!r}"
    assert "--relaxed-drafting" not in file_eng and "--relaxed-drafting" not in extra, f"{p}: relaxed-drafting must remain unset/0.0"
    assert "--rope-scaling" not in file_eng and "--rope-scale" not in file_eng, f"{p}: native 1M RoPE <=1M must not enable YaRN/rope-scaling"
    raw_m = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["models"][0]
    assert raw_m.get("ple-io") == "direct", f"{p}: expected ple-io=direct, got {raw_m.get('ple-io')!r}"
    assert raw_m.get("ple-row-cache") == 4194304, f"{p}: expected ple-row-cache=4194304, got {raw_m.get('ple-row-cache')!r}"
    if "-512k.json" in p:
        assert raw_m.get("max-context") == 524288
        assert raw_m.get("kv") == "nvfp4" and raw_m.get("qsa-idx") == "fp32"
        assert "kv-resident" not in raw_m, f"{p}: 512k preset must remain full-resident"
    if "-1m.json" in p:
        count_1m += 1
        assert raw_m.get("max-context") == 1048576, f"{p}: expected max-context=1048576"
        assert raw_m.get("kv") == "nvfp4", f"{p}: expected kv=nvfp4"
        assert raw_m.get("qsa-idx") == "fp32", f"{p}: expected qsa-idx=fp32"
        assert raw_m.get("kv-resident") == 131072, f"{p}: expected kv-resident=131072"
        assert file_eng[file_eng.index("--kv-resident") + 1] == "131072"
    print("OK:", pathlib.Path(p).name, "ctx=", raw_m.get("max-context"), "kv=", raw_m.get("kv"), "kv-res=", raw_m.get("kv-resident", 0))
assert count_1m == 3, f"Expected 3 *-1m.json presets, got {count_1m}"

patches = sorted(glob.glob(str(root / "patch" / "*.patch")))
tgzs = glob.glob(str(root / "patch" / "*.tgz"))
assert len(patches) == 31, f"Expected 31 orthogonal topic patches (0001..0031) in patch/, found {len(patches)}"
assert not tgzs, f"Unexpected .tgz archives in patch/: {tgzs}"
print("OK: 12 JSON configs & 31 orthogonal topic patches (0001..0031) verified, 0 .tgz tarballs.")
PYEOF

run_gate "bench-longctx.py --self-test (KV streaming + followup parser)" "$PY" "$ROOT/tests/bench-longctx.py" --self-test
run_gate "test-capability-guard.py --self-test" "$PY" "$ROOT/tests/test-capability-guard.py" --self-test
run_gate "tools/convert & serve Python unit tests" env PYTHONPATH="$BASALT_DIR:$BASALT_DIR/tools/convert" "$PY" -m unittest tools.convert.test_convert serve.tests.test_call_in_thinking serve.tests.test_responses serve.tests.test_content_fences serve.tests.test_quoted_think_end serve.tests.test_trim serve.tests.test_sleep

# ------------------------------------------------------------------------------
# Stage 1: Host & sm_89 CUDA Parity Gates (patch/0028 + patch/0029 + v17 regression)
# ------------------------------------------------------------------------------
if [[ "$SKIP_PARITY" -eq 0 ]]; then
  echo "[Stage 1] Running patch/0028 & patch/0029 CUDA parity, microbenchmarks, layout symmetry & stack-frame gates..."
  wait_vram_free "$MIN_FREE_MIB" >/dev/null

  # Ensure newly added v18 test executables are linked in $BUILD_DIR even if built with an older build-basalt.sh target list
  if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    MISSING_V18_BINS=()
    for req_t in qsa_scores_parity qsa_topk_parity prefill_fused_iq_test prefill_layout_test sampler_parity expert_cache_segmented_test quantize_act_parity iq_parity iq_multi_parity; do
      [[ -n "$(find_test_bin "$req_t")" ]] || MISSING_V18_BINS+=("$req_t")
    done
    if [[ "${#MISSING_V18_BINS[@]}" -gt 0 ]]; then
      echo "[Stage 1] Incrementally building v18 test targets in $BUILD_DIR: ${MISSING_V18_BINS[*]}..."
      cmake --build "$BUILD_DIR" --target "${MISSING_V18_BINS[@]}" -j "$(nproc 2>/dev/null || echo 16)"
    fi
  fi

  # 1. patch/0028 single-pass BF16 MMA QSA prompt block scorer + all-depth partitioned radix Top-K parity & microbenchmarks
  QSC_BIN="$(find_test_bin qsa_scores_parity)"
  [[ -n "$QSC_BIN" ]] || { echo "ERROR: qsa_scores_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)" "$QSC_BIN" 20

  QTK_BIN="$(find_test_bin qsa_topk_parity)"
  [[ -n "$QTK_BIN" ]] || { echo "ERROR: qsa_topk_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "qsa_topk_parity --selftest (9K..4.3M all-depth partitioned radix Top-K)" "$QTK_BIN" --selftest
  run_gate "qsa_topk_parity 524288 256 5 1048576 1 (512K partitioned select bench)" "$QTK_BIN" 524288 256 5 1048576 1
  run_gate "qsa_topk_parity 1048576 256 5 1048576 1 (1M partitioned select bench)" "$QTK_BIN" 1048576 256 5 1048576 1

  # 2. patch/0029 2048x512 & 2560x640 v2 IQ2/IQ3 fused MoE prefill parity & 35B layer timing
  PFIQ_BIN="$(find_test_bin prefill_fused_iq_test)"
  [[ -n "$PFIQ_BIN" ]] || { echo "ERROR: prefill_fused_iq_test missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "prefill_fused_iq_test --no-timing (2560x640 + 2048x512 v1 & v2 vs FP64 & MMQ)" "$PFIQ_BIN" --no-timing
  run_gate "prefill_fused_iq_test --35b --no-ref --chunks=2048,8192 (35B GSQ-RCO v2 fused timing)" "$PFIQ_BIN" --35b --no-ref --chunks=2048,8192

  # 3. patch/0027 streamed prefill bitwise parity (G=8 & G=12, INT8/FP16/Q4_0/NVFP4, T > kv_resident)
  KVS_BIN="$(find_test_bin kv_stream_parity)"
  [[ -n "$KVS_BIN" ]] || { echo "ERROR: kv_stream_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "kv_stream_parity (decode + streamed prefill G=8 & G=12, INT8/FP16/Q4_0/NVFP4)" "$KVS_BIN"

  # 2. patch/0027 zero-m.stage prefill layout symmetry across all 4 layouts
  PLAY_BIN="$(find_test_bin prefill_layout_test)"
  [[ -n "$PLAY_BIN" ]] || PLAY_BIN="$(find_test_bin qwen4exp_prefill_layout_test)"
  [[ -n "$PLAY_BIN" ]] || { echo "ERROR: prefill_layout_test missing in $BUILD_DIR" >&2; exit 1; }
  for lmode in nvfp4 mixed kquant q2; do
    run_gate "prefill_layout_test ($lmode · kv_mode=0 & kv_mode=1 zero-stage)" "$PLAY_BIN" "$lmode"
  done

  # 3. patch/0026 sampler barrier.sync + wide drawn speculative draft verification + Q5_0 sumu fix
  SAMP_BIN="$(find_test_bin sampler_parity)"
  if [[ -n "$SAMP_BIN" ]]; then
    run_gate "sampler_parity --selftest" "$SAMP_BIN" --selftest
    run_gate "sampler_parity --split" "$SAMP_BIN" --split
    run_gate "sampler_parity --drawn (wide speculative drawn drafts)" "$SAMP_BIN" --drawn
  fi
  QACT_BIN="$(find_test_bin quantize_act_parity)"
  [[ -n "$QACT_BIN" ]] && run_gate "quantize_act_parity --selftest" "$QACT_BIN" --selftest
  IQM_BIN="$(find_test_bin iq_multi_parity)"
  [[ -n "$IQM_BIN" ]] && run_gate "iq_multi_parity" "$IQM_BIN"
  IQP_BIN="$(find_test_bin iq_parity)"
  if [[ -n "$IQP_BIN" && -f "$BASALT_DIR/tools/iq_fixture.py" ]]; then
    IQ_FIX_DIR="$WORK_DIR/iq_fixture"
    if "$PY" "$BASALT_DIR/tools/iq_fixture.py" --out "$IQ_FIX_DIR" >/dev/null 2>&1; then
      run_gate "iq_parity (Q5_0 sumu + IQ kernels vs gguf-py fixture)" "$IQP_BIN" "$IQ_FIX_DIR"
    fi
  fi

  # 4. patch/0026 segmented VMM ExpertCache & snapshot compatibility
  for seg_name in \
    "expert_cache_segmented_test" \
    "expert_cache_seg_start_test" \
    "nvfp4_idx_fp8_host_test" \
    "conversation_snapshot_test" \
    "conversation_validation_test" \
    "prompt_split_state_test" \
    "reply_rows_test" \
    "loan_moves_test" \
    "qwen4exp_kv_batch_test"; do
    sbin="$(find_test_bin "$seg_name")"
    [[ -n "$sbin" ]] && run_gate "$seg_name" "$sbin"
  done

  # 5. QSA attention & MoE / dense_tc regression gates
  QSA_PROMPT_BIN="$(find_test_bin qsa_prompt_attn_parity)"
  [[ -n "$QSA_PROMPT_BIN" ]] && run_gate "qsa_prompt_attn_parity (fp16/int8/q4_0/nvfp4)" "$QSA_PROMPT_BIN" 8192 256 1

  QSA_FUSED_BIN="$(find_test_bin qsa_dec_fused_parity)"
  if [[ -n "$QSA_FUSED_BIN" ]]; then
    run_gate "qsa_dec_fused_parity (unrotated nvfp4 + fp32 idx)" "$QSA_FUSED_BIN" 20 0 2 0
    run_gate "qsa_dec_fused_parity (unrotated nvfp4 + fp8 idx)" "$QSA_FUSED_BIN" 20 0 2 1
  fi

  for pair in \
    "qsa_seg_parity:20" \
    "kv_q4_parity:" \
    "dense_tc_parity:" \
    "shared_expert_parity:--selftest" \
    "hc8_parity:--bench" \
    "hc_fused_parity:20 1 8 --a3b" \
    "native_grouped_parity:--glue"; do
    tname="${pair%%:*}"
    targ="${pair#*:}"
    tbin="$(find_test_bin "$tname")"
    if [[ -n "$tbin" ]]; then
      if [[ -n "$targ" ]]; then
        read -r -a targ_arr <<< "$targ"
        run_gate "$tname $targ" "$tbin" "${targ_arr[@]}"
      else
        run_gate "$tname" "$tbin"
      fi
    fi
  done

  DEC_MOE_BIN="$(find_test_bin dec_moe_parity)"
  if [[ -n "$DEC_MOE_BIN" ]]; then
    run_gate "dec_moe_parity --kq --35b (Q5_0 sumu + K-quant 35B parity)" "$DEC_MOE_BIN" --kq --35b
    if [[ -f "$GSQ_GGUF" ]]; then
      run_gate "dec_moe_parity (40-layer GSQ-RCO real-weight glue)" "$DEC_MOE_BIN" "$GSQ_GGUF"
    fi
  fi

  # 6. CUDA stack-frame audit (qwen4exp single-GPU sm_89 kernels <= 384 B; new v17+v18 kernels == 0 B; v2_kernel <= 384 B)
  if [[ -x "$CUDA_ROOT/bin/cuobjdump" ]]; then
    run_gate "cuobjdump sm_89 qwen4exp single-GPU stack-frame <= 384 B + 0 B v18 kernel audit (basalt)" "$PY" - "$CUDA_ROOT/bin/cuobjdump" "$BUILD_DIR/basalt" <<'PYEOF'
import re, subprocess, sys
cuobjdump, exe = sys.argv[1], sys.argv[2]
out = subprocess.check_output([cuobjdump, "-res-usage", exe], text=True, errors="replace")
cur_fn = "unknown"
max_single = 0
max_fn = ""
max_v2 = 0
v2_count = 0
bad = []
zero_Req = (
    "claim_append_kernel",
    "thin_kernel",
    "block_scores_bf16_kernel",
    "partition_kernel",
    "merge_kernel",
    "point_group_kernel",
)
new_stacks = {}
for ln in out.splitlines():
    m_fn = re.search(r"Function\s+([^\s:]+)", ln)
    if m_fn:
        cur_fn = m_fn.group(1)
    m_st = re.search(r"STACK:\s*(\d+)", ln)
    if m_st:
        st = int(m_st.group(1))
        if any(tag in cur_fn for tag in zero_Req):
            new_stacks[cur_fn] = st
            if st != 0:
                bad.append((cur_fn, st))
        if "v2_kernel" in cur_fn:
            v2_count += 1
            if st > max_v2:
                max_v2 = st
        if "dm_peer_kernel" in cur_fn or "8inkling2" in cur_fn:
            continue
        if st > max_single:
            max_single, max_fn = st, cur_fn
        if st > 384:
            bad.append((cur_fn, st))
for tag in zero_Req:
    assert any(tag in k for k in new_stacks), f"Required 0-B kernel '{tag}' missing from {exe}"
assert v2_count >= 12, f"Expected >= 12 v2_kernel instantiations (GU=true & GU=false) in {exe}, found {v2_count}"
assert not bad, f"qwen4exp single-GPU kernels exceeding 384 B (or non-0B v18 kernels): {bad[:5]}"
print(
    f"OK: max qwen4exp sm_89 stack = {max_single} B, v2_kernel ({v2_count} inst) max = {max_v2} B <= 384 B, "
    f"new v17+v18 kernels (0 B) = {len(new_stacks)}"
)
PYEOF
  fi
fi

# ------------------------------------------------------------------------------
# Stage 2: Seeded basalt-bench Suite (v16 512K vs v17 512K thin_kernel vs v17 1M Streamed)
# ------------------------------------------------------------------------------
BENCH_LIST="$WORK_DIR/bench_list.tsv"
: > "$BENCH_LIST"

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

run_bench() {
  local tag="$1"
  local label="$2"
  local bench_bin="$3"
  local pack="$4"
  local max_ctx="$5"
  local kv_desc="$6"
  local ple_src="$7"
  shift 7
  local extra_flags=("$@")
  local out_json="$WORK_DIR/${tag}.json"
  local stderr_log="$WORK_DIR/${tag}.stderr.log"
  local log_sub="$WORK_DIR/logs_${tag}"
  mkdir -p "$log_sub"

  local extra_ple=()
  [[ -n "$ple_src" ]] && extra_ple+=(--ple-model "$ple_src")

  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 2] basalt-bench: $label (ctx=$max_ctx [$kv_desc], reps=$REPS)..."

  "$bench_bin" \
    --model "$pack" \
    -o json \
    --seed "$SEED" \
    -p 2048,16384 \
    -t conv,struct,prose \
    -r "$REPS" \
    --logs "$log_sub" \
    -- --kv nvfp4 --qsa-idx fp32 --max-context "$max_ctx" --drafter dflash2 --spec 8 \
       --resident-experts --ple-io direct --ple-row-cache 4194304 "${extra_ple[@]}" "${extra_flags[@]}" \
       --prefill-cpu-share 0.5 --vram-reserve-mib 450 --ram-reserve-mib 6144 \
    > "$out_json" 2> "$stderr_log"

  printf "%s\t%s\t%s\t%s\t%s\n" "$tag" "$label" "$out_json" "$log_sub" "$kv_desc" >> "$BENCH_LIST"
}

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  BASE_BENCH_BIN="$BASALT_DIR/build-${BASELINE_VER#iter/}/basalt-bench"

  if [[ -f "$GSQ_PACK" ]]; then
    PLE_GSQ="$(resolve_ple_for_pack "$GSQ_PACK")"
    if [[ -x "$BASE_BENCH_BIN" ]]; then
      run_bench "gsq_base_512k" "GSQ-RCO (${BASELINE_VER} 512K 基线 · nvfp4+fp32)" "$BASE_BENCH_BIN" "$GSQ_PACK" 524288 "512k-res" "$PLE_GSQ"
      run_bench "gsq_base_1m"   "GSQ-RCO (${BASELINE_VER} 1M 双层流式基线 · kv-resident=128K)" "$BASE_BENCH_BIN" "$GSQ_PACK" 1048576 "1M-stream-128k" "$PLE_GSQ" --kv-resident 131072
    fi
    run_bench "gsq_v18_512k"    "GSQ-RCO (v18 512K · BF16-MMA + Part-TopK + 39L v2 Fused-IQ)" "$BUILD_DIR/basalt-bench" "$GSQ_PACK" 524288 "512k-res" "$PLE_GSQ"
    if [[ "$QUICK" -eq 0 ]]; then
      run_bench "gsq_v18_1m_moe" "GSQ-RCO (v18 1M 消融 · 仅 39L v2 Fused-IQ + point_group, qsa_select_3x=1)" "$BUILD_DIR/basalt-bench" "$GSQ_PACK" 1048576 "1M-moe-only" "$PLE_GSQ" --kv-resident 131072 --exp qsa_select_3x=1
    fi
    run_bench "gsq_v18_1m"      "GSQ-RCO (v18 1M 全开 · BF16-MMA + Part-TopK + 39L v2 Fused-IQ)" "$BUILD_DIR/basalt-bench" "$GSQ_PACK" 1048576 "1M-stream-128k" "$PLE_GSQ" --kv-resident 131072
  fi

  if [[ -f "$IQ4_PACK" ]]; then
    PLE_IQ4="$(resolve_ple_for_pack "$IQ4_PACK")"
    if [[ -x "$BASE_BENCH_BIN" ]]; then
      run_bench "iq4_base_512k" "UD-IQ4_XS (${BASELINE_VER} 512K 基线 · nvfp4+fp32)" "$BASE_BENCH_BIN" "$IQ4_PACK" 524288 "512k-res" "$PLE_IQ4"
      run_bench "iq4_base_1m"   "UD-IQ4_XS (${BASELINE_VER} 1M 双层流式基线 · kv-resident=128K)" "$BASE_BENCH_BIN" "$IQ4_PACK" 1048576 "1M-stream-128k" "$PLE_IQ4" --kv-resident 131072
    fi
    run_bench "iq4_v18_512k"    "UD-IQ4_XS (v18 512K · BF16-MMA + Part-TopK + point_group MMQ)" "$BUILD_DIR/basalt-bench" "$IQ4_PACK" 524288 "512k-res" "$PLE_IQ4"
    run_bench "iq4_v18_1m"      "UD-IQ4_XS (v18 1M 全开 · BF16-MMA + Part-TopK + point_group MMQ)" "$BUILD_DIR/basalt-bench" "$IQ4_PACK" 1048576 "1M-stream-128k" "$PLE_IQ4" --kv-resident 131072
  fi

  if [[ "$WITH_Q5" -eq 1 && -f "$Q5_PACK" ]]; then
    PLE_Q5="$(resolve_ple_for_pack "$Q5_PACK")"
    if [[ -x "$BASE_BENCH_BIN" && "$QUICK" -eq 0 ]]; then
      run_bench "q5_base_1m"    "UD-Q5_K_XL 5-bit (${BASELINE_VER} 1M 双层流式基线 · kv-resident=128K)" "$BASE_BENCH_BIN" "$Q5_PACK" 1048576 "1M-stream-128k" "$PLE_Q5" --kv-resident 131072
    fi
    run_bench "q5_v18_512k"     "UD-Q5_K_XL 5-bit (v18 512K · BF16-MMA + Part-TopK + point_group MMQ)" "$BUILD_DIR/basalt-bench" "$Q5_PACK" 524288 "512k-res" "$PLE_Q5"
    run_bench "q5_v18_1m"       "UD-Q5_K_XL 5-bit (v18 1M 全开 · BF16-MMA + Part-TopK + point_group MMQ)" "$BUILD_DIR/basalt-bench" "$Q5_PACK" 1048576 "1M-stream-128k" "$PLE_Q5" --kv-resident 131072
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Live 1M HTTP Lifecycle (Slots, 0 SSD Spill, TRIM, VRAM Resize, SLEEP/WAKE, .bcs)
# ------------------------------------------------------------------------------
LIFE_JSONL="$WORK_DIR/lifecycle_1m.jsonl"
: > "$LIFE_JSONL"

run_1m_lifecycle() {
  local mode="$1"
  local label="$2"
  local expected_alias="$3"
  local pack="$4"
  local min_slots="$5"
  local test_sleep="$6"
  local srv_log="$WORK_DIR/life_srv_${mode}.log"
  local cache_dir="$WORK_DIR/conv_cache_${mode}"
  mkdir -p "$cache_dir"

  [[ -f "$pack" ]] || return 0
  wait_vram_free "$MIN_FREE_MIB" >/dev/null

  local sleep_sec=0
  [[ "$test_sleep" -eq 1 ]] && sleep_sec=4

  echo "[Stage 3] Starting 1M server lifecycle probe: mode=$mode idle_sleep=${sleep_sec}s port=$TEST_PORT..."
  setsid env BASALT_MODEL="$pack" \
    "$ROOT/run-qwen4.sh" --build v18 "$mode" \
    --port "$TEST_PORT" --request-lines --idle-sleep "$sleep_sec" \
    --conversation-cache-dir "$cache_dir" --conversation-cache-disk-mib 8192 \
    > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  "$PY" - "$TEST_PORT" "$mode" "$label" "$expected_alias" "$min_slots" "$test_sleep" "$srv_log" "$cache_dir" >> "$LIFE_JSONL" <<'PYEOF'
import json, os, pathlib, re, sys, time, urllib.error, urllib.request

port = int(sys.argv[1])
mode, label, expected_alias = sys.argv[2], sys.argv[3], sys.argv[4]
min_slots, test_sleep = int(sys.argv[5]), int(sys.argv[6])
srv_log, cache_dir = sys.argv[7], sys.argv[8]
base = f"http://127.0.0.1:{port}"

def get_json(path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def post_json(path: str, body: dict, timeout: int = 180) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code} on POST {path} body={body}: {err_body}") from None

props0 = get_json("/props")
n_ctx = props0.get("default_generation_settings", {}).get("n_ctx")
assert n_ctx == 1048576, f"Expected n_ctx=1048576 on /props, got {n_ctx}"

models = get_json("/v1/models")
model_id = models["data"][0]["id"]
assert model_id == expected_alias, f"Alias mismatch: {model_id} != {expected_alias}"

# 1. Warm chat request to exercise 1M streamed prefill + decode + conversation cache write
st_chat, r_chat = post_json("/v1/chat/completions", {
    "model": model_id,
    "messages": [{"role": "user", "content": "In our C++ build config, PROJECT_CODENAME is set to BasaltAdaSeventeen. Acknowledge with OK."}],
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 32,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
})
assert st_chat == 200
reply1 = r_chat["choices"][0]["message"]["content"]

# 2. Live VMM segmented ExpertCache resize check (enabled on --kv-resident > 0 by patch/0026!)
st_v1, r_v1 = post_json("/v1/vram", {"reserve_mib": 1024})
st_v2, r_v2 = post_json("/v1/vram", {"reserve_mib": None})
vram_status = "PASS" if (st_v1 in (200, 202) and st_v2 in (200, 202)) else f"FAIL({st_v1}/{st_v2})"
if vram_status != "PASS":
    raise SystemExit(f"/v1/vram failed on 1M streamed session: {r_v1} / {r_v2}")

# 3. POST /v1/trim (flushes conversation snapshot .bcs to disk & trims RAM)
st_tr, r_tr = post_json("/v1/trim", {})
trim_status = "PASS" if st_tr == 200 else f"FAIL({st_tr})"
if trim_status != "PASS":
    raise SystemExit(f"/v1/trim failed: {r_tr}")

# 4. Optional SLEEP -> WAKE check (--idle-sleep 4)
sleep_wake_status = "SKIP"
notes = [f"n_ctx={n_ctx}"]
if test_sleep == 1:
    slept = False
    for _ in range(24):
        time.sleep(0.5)
        pr = get_json("/props")
        st_s = get_json("/v1/status")
        if pr.get("is_sleeping") is True and st_s.get("asleep") is True:
            slept = True
            break
    if not slept:
        raise SystemExit(f"Engine did not enter SLEEP within 12s under --idle-sleep 4 (check segmented ExpertCache in {srv_log})")
    t_w0 = time.perf_counter()
    st_w, r_w = post_json("/v1/chat/completions", {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "In our C++ build config, PROJECT_CODENAME is set to BasaltAdaSeventeen. Acknowledge with OK."},
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": "What is PROJECT_CODENAME set to in our C++ build config above? Reply with the codename only."},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 48,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    wake_s = time.perf_counter() - t_w0
    reply2 = r_w["choices"][0]["message"]["content"]
    assert st_w == 200 and "BasaltAdaSeventeen" in reply2, f"Post-WAKE reply missed codename: {reply2!r}"
    pr_after = get_json("/props")
    st_after = get_json("/v1/status")
    assert pr_after.get("is_sleeping") is False and st_after.get("asleep") is False
    sleep_wake_status = f"PASS (wake={wake_s:.2f}s)"
    notes.append("SLEEP->WAKE verified")

time.sleep(0.5)
log_blob = pathlib.Path(srv_log).read_text(encoding="utf-8", errors="replace")
m_el = re.search(r"\[server\] engine log:\s*(\S+)", log_blob)
if m_el and os.path.exists(m_el.group(1)):
    eng_txt = pathlib.Path(m_el.group(1)).read_text(encoding="utf-8", errors="replace")
    # engine.log is append-only across runs; isolate only the current server boot
    last_boot = eng_txt.rfind("basalt: system:")
    if last_boot >= 0:
        eng_txt = eng_txt[last_boot:]
    log_blob += "\n" + eng_txt

m_inits = list(re.finditer(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", log_blob))
init_slots = int(m_inits[-1].group(1)) if m_inits else 0
init_gib = m_inits[-1].group(2) if m_inits else ""
assert init_slots >= min_slots, f"{mode}: expected >= {min_slots} VRAM expert slots at 1M, got {init_slots}"

m_live = list(re.finditer(r"experts live in VRAM.*?file \(SSD\)\s+([\d.]+)\s+GiB\s+\((\d+)%\)", log_blob))
ssd_gib = float(m_live[-1].group(1)) if m_live else -1.0
ssd_pct = int(m_live[-1].group(2)) if m_live else -1
assert ssd_gib == 0.0 and ssd_pct == 0, f"{mode}: experts spilled to SSD at load ({ssd_gib} GiB, {ssd_pct}%)!"

m_tiers = list(re.finditer(r"expert tiers:.*?files\s+(\d+)\s+blobs\s+([\d.]+)\s+MB read", log_blob))
file_blobs = int(m_tiers[-1].group(1)) if m_tiers else 0
file_mb = float(m_tiers[-1].group(2)) if m_tiers else 0.0
# Startup cache_fill.cpp verifies VRAM slot 0 against the file once after complement_ready_ (1 blob, ~1-2 MB);
# during actual inference requests, runtime SSD spill must remain strictly 0 (delta == 0, total <= 1).
delta_file_blobs = (int(m_tiers[-1].group(1)) - int(m_tiers[0].group(1))) if len(m_tiers) >= 2 else 0
assert file_blobs <= 1 and delta_file_blobs == 0, (
    f"{mode}: unexpected runtime SSD expert spill (total={file_blobs} blobs / {file_mb} MB, delta={delta_file_blobs})!"
)
runtime_file_mb = 0.0 if file_blobs <= 1 else file_mb

mem_avail_gib = 0.0
with open("/proc/meminfo", "r", encoding="utf-8") as mf:
    for ln in mf:
        if ln.startswith("MemAvailable:"):
            mem_avail_gib = round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
            break

bcs_cnt = len(list(pathlib.Path(cache_dir).glob("*.bcs")))
notes.append(f"bcs_files={bcs_cnt}")

print(json.dumps({
    "mode": mode,
    "label": label,
    "init_slots": init_slots,
    "init_gib": init_gib,
    "mem_avail_gib": mem_avail_gib,
    "file_read_mb": runtime_file_mb,
    "trim_status": trim_status,
    "vram_status": vram_status,
    "sleep_wake_status": sleep_wake_status,
    "notes": ", ".join(notes),
}, ensure_ascii=False))
PYEOF

  stop_active_server
}

if [[ "$SKIP_HTTP" -eq 0 ]]; then
  run_1m_lifecycle "gsq-1m" "GSQ-RCO 3.25-bit" "qwen4-35b-a3b-gsq-rco-iq3_xxs" "$GSQ_PACK" 5200 1
  run_1m_lifecycle "iq4-1m" "UD-IQ4_XS 4.25-bit" "qwen4-35b-a3b-ud-iq4_xs" "$IQ4_PACK" 3400 0
  if [[ "$WITH_Q5" -eq 1 ]]; then
    run_1m_lifecycle "q5-1m" "UD-Q5_K_XL 5-bit" "qwen4-35b-a3b-ud-q5_k_xl" "$Q5_PACK" 2400 0
  fi

  # Verify 512K <-> 1M .bcs conversation snapshot binary compatibility on GSQ or IQ4
  BCS_PACK=""
  BCS_512_MODE=""
  BCS_1M_MODE=""
  BCS_ALIAS=""
  if [[ -f "$GSQ_PACK" ]]; then
    BCS_PACK="$GSQ_PACK"; BCS_512_MODE="gsq-512k"; BCS_1M_MODE="gsq-1m"; BCS_ALIAS="qwen4-35b-a3b-gsq-rco-iq3_xxs"
  elif [[ -f "$IQ4_PACK" ]]; then
    BCS_PACK="$IQ4_PACK"; BCS_512_MODE="iq4-512k"; BCS_1M_MODE="iq4-1m"; BCS_ALIAS="qwen4-35b-a3b-ud-iq4_xs"
  fi
  if [[ -n "$BCS_PACK" ]]; then
    SHARED_BCS_DIR="$WORK_DIR/shared_bcs_512k_to_1m"
    mkdir -p "$SHARED_BCS_DIR"
    BCS_PROMPT="$(python3 -c 'print("/* .bcs 512K->1M snapshot header */\n" + "\n".join(f"constexpr int kVal_{i:04d} = {i * 17 + 3};" for i in range(600)) + "\nRemember the exact secret sentinel token BSLT17_BCS_CROSS_777 and reply OK.")')"

    wait_vram_free "$MIN_FREE_MIB" >/dev/null
    echo "[Stage 3] Saving .bcs snapshot under $BCS_512_MODE..."
    setsid env BASALT_MODEL="$BCS_PACK" \
      "$ROOT/run-qwen4.sh" --build v18 "$BCS_512_MODE" \
      --port "$TEST_PORT" --request-lines --idle-sleep 0 \
      --conversation-cache-dir "$SHARED_BCS_DIR" --conversation-cache-disk-mib 8192 \
      > "$WORK_DIR/bcs_512k.log" 2>&1 &
    ACTIVE_SRV_PID=$!
    wait_http_ready "$TEST_PORT" "$WORK_DIR/bcs_512k.log"
    "$PY" - "$TEST_PORT" "$BCS_ALIAS" "$BCS_PROMPT" <<'PYEOF'
import json, sys, urllib.request
port, alias, prompt = int(sys.argv[1]), sys.argv[2], sys.argv[3]
for path, body in (
    ("/v1/chat/completions", {"model": alias, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": 42, "max_tokens": 24, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}),
    ("/v1/trim", {}),
):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 200
PYEOF
    stop_active_server

    wait_vram_free "$MIN_FREE_MIB" >/dev/null
    echo "[Stage 3] Reloading 512K .bcs snapshot inside $BCS_1M_MODE (1M streamed)..."
    setsid env BASALT_MODEL="$BCS_PACK" \
      "$ROOT/run-qwen4.sh" --build v18 "$BCS_1M_MODE" \
      --port "$TEST_PORT" --request-lines --idle-sleep 0 \
      --conversation-cache-dir "$SHARED_BCS_DIR" --conversation-cache-disk-mib 8192 \
      > "$WORK_DIR/bcs_1m.log" 2>&1 &
    ACTIVE_SRV_PID=$!
    wait_http_ready "$TEST_PORT" "$WORK_DIR/bcs_1m.log"
    run_gate "512K -> 1M .bcs snapshot cross-load reuse ($BCS_512_MODE -> $BCS_1M_MODE)" "$PY" - "$TEST_PORT" "$BCS_ALIAS" "$BCS_PROMPT" "$WORK_DIR/bcs_1m.log" <<'PYEOF'
import json, os, pathlib, re, sys, time, urllib.error, urllib.request
port, alias, prompt, srv_log = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
body = {
    "model": alias,
    "messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Reply with ONLY the exact BSLT17_BCS_CROSS_* secret sentinel token from above, nothing else."},
    ],
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 32,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    resp = json.loads(r.read().decode())
txt = resp["choices"][0]["message"]["content"]
assert "BSLT17_BCS_CROSS_777" in txt, f"Expected BSLT17_BCS_CROSS_777 in reply, got {txt!r}"
time.sleep(0.5)
blob = pathlib.Path(srv_log).read_text(encoding="utf-8", errors="replace")
m_el = re.search(r"\[server\] engine log:\s*(\S+)", blob)
if m_el and os.path.exists(m_el.group(1)):
    eng_txt = pathlib.Path(m_el.group(1)).read_text(encoding="utf-8", errors="replace")
    last_boot = eng_txt.rfind("basalt: system:")
    if last_boot >= 0:
        eng_txt = eng_txt[last_boot:]
    blob += "\n" + eng_txt
m_reused = re.findall(r"prompt\s+\d+\s+tokens\s*=\s*(\d+)\s+reused", blob)
reused = int(m_reused[-1]) if m_reused else 0
assert reused > 1000, f"Expected >1000 reused tokens from 512K .bcs snapshot inside 1M session, got reused={reused}"
print(f"OK: 512K .bcs snapshot loaded cleanly in 1M streamed session (reused={reused} tokens, reply={txt.strip()!r})")
PYEOF
    stop_active_server
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: Progressive 1M Multi-Needle & Multi-Turn Follow-Up TTFT Suite
# ------------------------------------------------------------------------------
LCTX_JSONL="$WORK_DIR/longctx_1m.jsonl"
: > "$LCTX_JSONL"

if [[ "$SKIP_LONGCTX" -eq 0 ]]; then
  if [[ -n "$CUSTOM_DEPTHS" ]]; then
    DEPTHS_CSV="$CUSTOM_DEPTHS"
  elif [[ "$QUICK" -eq 1 ]]; then
    # Crosses the 128K (131,072) kv-resident boundary up to 320K + follow-up turn
    DEPTHS_CSV="65536,196608,327680"
  else
    # Full 1M progressive multi-needle ladder up to ~990K + follow-up turn
    DEPTHS_CSV="65536,262144,524288,786432,1013760"
  fi

  if [[ -n "$LONGCTX_MODES" ]]; then
    IFS=',' read -r -a MODES_ARR <<< "$LONGCTX_MODES"
  elif [[ "$ALL_1M_LONGCTX" -eq 1 ]]; then
    MODES_ARR=("gsq-1m" "iq4-1m" "q5-1m")
  elif [[ "$QUICK" -eq 1 ]]; then
    MODES_ARR=("gsq-1m")
  else
    MODES_ARR=("gsq-1m" "iq4-1m")
  fi

  for lmode in "${MODES_ARR[@]}"; do
    case "$lmode" in
      gsq-1m*) lpack="$GSQ_PACK"; lalias="qwen4-35b-a3b-gsq-rco-iq3_xxs"; llabel="GSQ-RCO 1M" ;;
      iq4-1m*) lpack="$IQ4_PACK"; lalias="qwen4-35b-a3b-ud-iq4_xs";       llabel="UD-IQ4_XS 1M" ;;
      q5-1m*)  lpack="$Q5_PACK";  lalias="qwen4-35b-a3b-ud-q5_k_xl";     llabel="UD-Q5_K_XL 1M" ;;
      *) echo "Unknown 1M longctx mode: $lmode" >&2; exit 2 ;;
    esac
    [[ -f "$lpack" ]] || continue

    wait_vram_free "$MIN_FREE_MIB" >/dev/null
    L_SRV_LOG="$WORK_DIR/longctx_srv_${lmode}.log"
    echo "[Stage 4] Starting 1M progressive long-context benchmark: mode=$lmode depths=$DEPTHS_CSV..."
    setsid env BASALT_MODEL="$lpack" \
      "$ROOT/run-qwen4.sh" --build v18 "$lmode" \
      --port "$TEST_PORT" --request-lines --idle-sleep 0 \
      --conversation-cache-disk-mib 0 \
      > "$L_SRV_LOG" 2>&1 &
    ACTIVE_SRV_PID=$!
    wait_http_ready "$TEST_PORT" "$L_SRV_LOG"

    "$PY" "$ROOT/tests/bench-longctx.py" \
      --port "$TEST_PORT" \
      --srv-log "$L_SRV_LOG" \
      --label "$llabel" \
      --phase "v18-1m" \
      --mode "$lmode" \
      --expected-alias "$lalias" \
      --depths "$DEPTHS_CSV" \
      --max-tokens 512 \
      --temperature 0.6 \
      --seed "$SEED" \
      --timeout 3600 \
      --followup-turn \
      --out-jsonl "$LCTX_JSONL"

    stop_active_server
  done
fi

synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
echo "=== Iteration 18 verification complete! Report written to $OUT_MD (raw logs in $WORK_DIR) ==="
