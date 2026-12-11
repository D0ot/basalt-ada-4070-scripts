#!/usr/bin/env bash
# Self-contained, deterministic Iteration 20 (iter/v20) Native Single-Beat 16-Row sm_89 Verify Kernels verification suite.
# Single Theme: Upgrade dense_tc / dense_tc_pair, q6k_vhead / q6k_head_mmvq, hc8_gr_read_multi / fused_gr_read_multi,
#               and bf16_gemv_fp32_mmvf_multi from 2-beat [0,8)+[8,R) host slicing to native single-beat 1..16-row
#               sm_89 kernels (eliminating +6.90 ms/win duplicate weight reads & ~467 duplicate launches when R > 8).
#
# CLI style matches tests/test-iter18.sh (no ad-hoc environment variables required):
#   Stage 0: 12-config v2 JSON validation (256K / 512K / 1M / dual untouched; vision="off", rd=0.0, ple-io="direct"+4M)
#            + 51-topic plain-text patch audit (0001..0051, 0 .tgz) + Python & C++20 offline self-tests
#   Stage 1: Host & sm_89 CUDA parity & stack-frame gates:
#            - dual_dflash2_plan_test, dense_tc_parity, q6k_vhead_parity, q6k_head_parity, hc8_parity --bench, gr_parity --selftest
#            - qsa_scores_parity 20, qsa_seg_parity, nvfp4_idx_fp8_host_test, kv_stream_parity, sampler_parity, iq_multi_parity, dec_moe_parity
#            - cuobjdump -res-usage sm_89 qwen4exp single-GPU stack-frame <= 288 B + 0 B native 16-row v20 kernel audit
#   Stage 2: Pinned-slot greedy batch invariance & concurrent speedup via Basalt-Ada/tools/batch_identity.py --slots 2
#            (batch=1 == batch=2 alone == batch=2 together at temp=0 across int8+fp32 & nvfp4+fp32, v19 vs v20)
#            + Seeded basalt-bench solo 512K non-regression check (v19 baseline vs v20 solo kVerifyMaxT=8)
#   Stage 3: Live HTTP *-dual concurrent workload matrix via run-qwen4.sh (parallel=2, 256K int8 KV, Direct Q8_0 PLE):
#            - Dual structured code (code + code), dual conversation (conv + conv), asymmetric mixed (code + prose)
#            - ov_active overlapped background ~12K-token prefill while partner slot decodes (deferred DFlash2 commit test)
#            - /v1/vram dynamic resize, /v1/trim .bcs flush, and --idle-sleep 4 SLEEP -> WAKE lifecycle
#   Stage 4: Synthesizes docs/basalt_ada_test_results_iteration20.md
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" == "tests" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  ROOT="$SCRIPT_DIR"
fi

if [[ -z "${BASALT_DIR:-}" ]]; then
  if [[ -e "$ROOT/Basalt-Ada/.git" ]]; then
    BASALT_DIR="$ROOT/Basalt-Ada"
  elif [[ -e "$ROOT/../Basalt-Ada/.git" ]]; then
    BASALT_DIR="$(cd "$ROOT/../Basalt-Ada" && pwd)"
  elif [[ -e "$ROOT/../repo_test/Basalt-Ada/.git" ]]; then
    BASALT_DIR="$(cd "$ROOT/../repo_test/Basalt-Ada" && pwd)"
  else
    BASALT_DIR="$ROOT/Basalt-Ada"
  fi
fi

DETECTED_VER="v20"
_det_br="$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
if [[ "$_det_br" =~ ^iter/(v20[0-9A-Za-z._-]*)$ ]]; then
  DETECTED_VER="${BASH_REMATCH[1]}"
fi
USER_BUILD_DIR="${BUILD_DIR:-}"
BASELINE_VER="${BASELINE_VER:-v19}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

IQ4_PACK="${IQ4_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
GSQ_PACK="${GSQ_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
Q5_PACK="${Q5_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt}"
PLE_Q8_GGUF="${PLE_Q8_GGUF:-/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf}"
GSQ_GGUF="${GSQ_GGUF:-/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"

REPS=2
SEED=42
BATCH_TOKENS=256
MIN_FREE_MIB=11000
RUNNER="${RUNNER:-manual}"
TEST_PORT="${TEST_PORT:-18099}"
QUICK=0
WITH_Q5=1
SKIP_PARITY=0
SKIP_BENCH=0
SKIP_SOLO=0
SKIP_HTTP=0
STAGE0_ONLY=0
BUILD_IF_MISSING=0
REPARSE_DIR=""
OUT_MD="$ROOT/docs/basalt_ada_test_results_iteration20.md"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="/tmp/basalt-iter20-results-$STAMP"

# Optional STAGE=0|1|2|3|all compatibility
if [[ "${STAGE:-}" == "0" || "${STAGE:-}" == "stage0" ]]; then
  STAGE0_ONLY=1
elif [[ "${STAGE:-}" == "1" || "${STAGE:-}" == "stage1" ]]; then
  SKIP_BENCH=1
  SKIP_HTTP=1
elif [[ "${STAGE:-}" == "2" || "${STAGE:-}" == "stage2" ]]; then
  SKIP_PARITY=1
  SKIP_HTTP=1
elif [[ "${STAGE:-}" == "3" || "${STAGE:-}" == "stage3" ]]; then
  SKIP_PARITY=1
  SKIP_BENCH=1
fi

usage() {
  cat <<'EOF'
Usage: ./tests/test-iter20.sh [options]

Self-contained Iteration 20 (iter/v20) Native Single-Beat 16-Row sm_89 Verify Kernels verification suite:
  - patch/0037: Native single-beat 1..16-col sm_89 MMA kernels for dense_tc & dense_tc_pair across all 9 quant types
  - patch/0038: Native single-beat 1..16-col q6k_vhead, q6k_head_mmvq & q6k_head_mmvq_rows_multi (+0 B solo arena delta)
  - patch/0039: Native single-beat 1..16-row hc8_gr_read_multi (inline FTZ/IEEE q8_1), fused_gr_read_multi & bf16_mmvf_multi
  - patch/0040: Fix gr_parity linkage, eliminate sm_89 stack spills (353/353 0 B), and optimize 16-row hc8_gr/bf16_mmvf/dense_tc
  - patch/0041..0044: Fix folded admit_draft, /v1/trim synchronous dual spill, QSA 1M L2/FP32 select plan, persistent DraftPolicy cost inheritance, wide sampler tail clamp, and sm_89/gcc-15 zero-warning build
  - patch/0045..0051: Fix ConversationCache value eviction & multi-slot protection, think_open/thinking-loop soft-stop & v2 config paths, DFlash2/MTP slot safety & q4_0/k8v4 alignment guards, 1M 4-part pure-FP32 RoPE + NVFP4 V-bias, dm_down_item KC preload + 16-row router, and opt-in sm_89 TC QSA/BF16 projections

Options:
  --build                   Run `./build-basalt.sh <detected-ver> --testing` if missing or engine commit changed
  --baseline-build <VER>    Baseline build version for side-by-side comparison (default: v19)
  --workdir <DIR>           Reuse/write into a specific work directory
  --gguf <FILE.gguf>        Raw GSQ-RCO shard-1 GGUF for 40-layer real-weight `dec_moe_parity`
  --quick                   Fast end-to-end pass (-r 1, 192 batch_identity tokens, GSQ-RCO primary matrix)
  --with-q5 / --no-q5       Include or skip 5-bit UD-Q5_K_XL in Stage 2 & Stage 3 (default: enabled in full mode)
  --batch-tokens <N>        Tokens decoded per slot in tools/batch_identity.py (default: 256; --quick: 192)
  -r, --reps <N>            basalt-bench repetitions per run (default: 2; 1st=cold, 2nd=warm)
  --runner <WHO>            Record execution actor: manual (default) or agent
  --min-vram <MiB>          Minimum free GPU VRAM required before touching GPU (default: 11000)
  --stage0-only             Run offline Stage 0 config/patch/unit checks only and exit
  --skip-parity             Skip Stage 1 unit, CUDA parity & cuobjdump stack-frame gates
  --skip-bench              Skip Stage 2 batch_identity & solo basalt-bench suite
  --skip-solo               Skip only the solo 512K basalt-bench arm inside Stage 2
  --skip-http               Skip Stage 3 live HTTP *-dual concurrent matrix, ov_active & lifecycle suite
  --port <PORT>             Temporary local port for HTTP benchmarks (default: 18099)
  --reparse <DIR>           Re-generate Markdown report from an existing /tmp/basalt-iter20-results-* dir
  --out <FILE.md>           Output Markdown report path (default: docs/basalt_ada_test_results_iteration20.md)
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
    --quick) QUICK=1; REPS=1; BATCH_TOKENS=192; WITH_Q5=0; shift ;;
    --with-q5) WITH_Q5=1; shift ;;
    --no-q5) WITH_Q5=0; shift ;;
    --batch-tokens) BATCH_TOKENS="${2:?--batch-tokens requires an integer}"; shift 2 ;;
    -r|--reps) REPS="${2:?--reps requires an integer}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --min-vram) MIN_FREE_MIB="${2:?--min-vram requires MiB}"; shift 2 ;;
    --stage0-only) STAGE0_ONLY=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --skip-solo) SKIP_SOLO=1; shift ;;
    --skip-http) SKIP_HTTP=1; shift ;;
    --port) TEST_PORT="${2:?--port requires a port number}"; shift 2 ;;
    --reparse) REPARSE_DIR="${2:?--reparse requires a results directory}"; shift 2 ;;
    --out) OUT_MD="${2:?--out requires a markdown path}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$USER_BUILD_DIR" ]]; then
  BUILD_DIR="$USER_BUILD_DIR"
elif [[ "$BUILD_IF_MISSING" -eq 1 || -x "$BASALT_DIR/build-${DETECTED_VER}/basalt" || "$DETECTED_VER" == "v20" ]]; then
  BUILD_DIR="$BASALT_DIR/build-${DETECTED_VER}"
elif [[ -x "$BASALT_DIR/build-v20/basalt" ]]; then
  BUILD_DIR="$BASALT_DIR/build-v20"
else
  BUILD_DIR="$BASALT_DIR/build-${DETECTED_VER}"
fi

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

find_test_bin() {
  local name="$1"
  local cand
  for cand in "$BUILD_DIR/$name" "$BUILD_DIR/tests/$name" "$BUILD_DIR/bin/$name"; do
    if [[ -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  if [[ -d "$BUILD_DIR" ]]; then
    find "$BUILD_DIR" -maxdepth 4 -type f -executable -name "$name" 2>/dev/null | head -n 1 || true
  fi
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
    "# Basalt-Ada Iteration 20 (`iter/v20` / `iter/v20-fix2`) Native Single-Beat 16-Row `sm_89` Verify Kernels, 1M Precision & Opt-In `sm_89` Tensor Core Verification Report",
    "",
    f"- **Timestamp**: `{meta.get('timestamp', 'unknown')}` · **Runner**: `{runner}` · **Seed**: `{meta.get('seed', 42)}`",
    f"- **Basalt-Ada**: `{meta.get('engine_branch', '?')}@{meta.get('engine_sha', '?')}` · **Scripts**: `{meta.get('scripts_branch', '?')}@{meta.get('scripts_sha', '?')}`",
    f"- **GPU / System**: `{meta.get('gpu_csv', 'unknown')}` · Free VRAM `{meta.get('free_mib', '?')} MiB` · `{meta.get('uname', '')}` · `ulimit -l = {meta.get('ulimit_l', '?')}`",
    f"- **Build Dir**: `{meta.get('build_dir', 'build-v20')}` · **Work Dir**: `{src}` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = \"off\"`, `kVerifyMaxT = 8` (solo) / `kBatchVerifyMaxT = 16` (`batch == 2`), `ple-io = \"direct\"` (`4M` cache)",
    "",
]

gates_tsv = src / "gates.tsv"
if gates_tsv.exists():
    rows = [r.split("\t") for r in gates_tsv.read_text(encoding="utf-8").splitlines() if r.strip()]
    passed = sum(1 for r in rows if len(r) >= 2 and r[1] == "PASS")
    lines.extend([
        f"## 1. Stage 0 & Stage 1 Correctness / Stack-Frame / Parity Gates (`{passed}/{len(rows)}` PASS)",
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

batch_tsv = src / "batch_identity_list.tsv"
if batch_tsv.exists() and batch_tsv.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 2. Stage 2A Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup (`tools/batch_identity.py --slots 2`)",
        "",
        "| Run Label | Pinned Slots | KV + Indexer | Drafter | Greedy Verdict (`batch=1 == alone == together`) | Concurrent Aggregate `tok/s` | Total Tokens / Wall (s) | RAM Experts |",
        "| :--- | ---: | :---: | :---: | :---: | ---: | :---: | ---: |",
    ])
    for raw in batch_tsv.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        tag, label, pinned, kv_desc, drafter, verdict, jpath = (raw.split("\t") + [""] * 7)[:7]
        jp = pathlib.Path(jpath)
        tok_s_str, wall_str, ram_str = "—", "—", "—"
        if jp.exists() and jp.stat().st_size > 0:
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
                s2 = (d.get("slots") or {}).get("2") or {}
                if s2:
                    tok_s_str = f"**{float(s2.get('tok_s', 0.0)):.1f} tok/s**"
                    wall_str = f"`{s2.get('tokens', 0)} tok / {float(s2.get('wall_s', 0.0)):.2f}s`"
                    ram_str = f"`{s2.get('ram_experts', 0)}`"
            except Exception:
                pass
        lines.append(f"| {label} | `{pinned}` | `{kv_desc}` | `{drafter}` | **{verdict}** | {tok_s_str} | {wall_str} | {ram_str} |")
    lines.append("")

bench_tsv = src / "bench_list.tsv"
if bench_tsv.exists() and bench_tsv.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 3. Stage 2B Single-Stream (`batch=1`, `kVerifyMaxT=8`) `512K` Non-Regression (`basalt-bench`, `seed=42, rd=0.0`)",
        "",
        "| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |",
    ])
    for raw in bench_tsv.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        tag, label, jpath, ldir, kv_desc = (raw.split("\t") + [""] * 5)[:5]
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
            res_by_test.setdefault(item.get("test", ""), []).append(item)

        def fmt_pp(tname: str) -> str:
            it = s_map.get(tname)
            if not it:
                return "—"
            reps = res_by_test.get(tname, [])
            mean_v = float(it.get("tok_s_mean", 0.0))
            warm_v = reps[-1].get("engine_tok_s") or reps[-1].get("tok_s") if reps else None
            if warm_v and len(reps) > 1:
                return f"**{mean_v:,.0f}** / `{float(warm_v):,.0f}`"
            return f"**{mean_v:,.0f}**"

        def fmt_tg(tname: str) -> str:
            it = s_map.get(tname)
            if not it:
                return "—"
            reps = res_by_test.get(tname, [])
            acc = float(it.get("accept_pct_mean", 0.0))
            dl = float(it.get("draft_len_mean", 0.0))
            if len(reps) > 1:
                c0 = float(reps[0].get("tok_s", 0.0))
                w1 = float(reps[-1].get("tok_s", 0.0))
                return f"{c0:.1f} / **{w1:.1f}** · {acc:.1f}% · dl={dl:.2f}"
            mean_v = float(it.get("tok_s_mean", 0.0))
            return f"**{mean_v:.1f}** · {acc:.1f}% · dl={dl:.2f}"

        log_blob = ""
        if ldir and pathlib.Path(ldir).is_dir():
            for lf in sorted(pathlib.Path(ldir).glob("*")):
                if lf.is_file():
                    log_blob += lf.read_text(encoding="utf-8", errors="replace") + "\n"
        sl_p = src / f"{tag}.stderr.log"
        if sl_p.exists():
            log_blob += sl_p.read_text(encoding="utf-8", errors="replace")

        m_slots = re.search(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)", log_blob)
        m_hits = re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", log_blob)
        ei = data.get("engine_info") or {}
        if m_slots:
            slots_str = f"`{m_slots.group(1)}` ({m_slots.group(2)})"
        elif ei.get("expert_slots"):
            slots_str = f"`{ei['expert_slots']}`"
        else:
            slots_str = "—"
        hit_str = f"{float(m_hits[-1]):.1f}%" if m_hits else "—"
        if hit_str == "—" and res_by_test.get("tg struct"):
            hp = res_by_test["tg struct"][-1].get("hit_pct")
            if hp is not None:
                hit_str = f"{float(hp):.1f}%"
        lines.append(
            f"| {label} | {slots_str} | {hit_str} | `{kv_desc}` | {fmt_pp('pp2048')} | {fmt_pp('pp16384')} | "
            f"{fmt_tg('tg conv')} | {fmt_tg('tg struct')} | {fmt_tg('tg prose')} |"
        )
    lines.append("")

http_jsonl = src / "http_dual_matrix.jsonl"
if http_jsonl.exists() and http_jsonl.read_text(encoding="utf-8").strip():
    lines.extend([
        "## 4. Stage 3 Live HTTP `*-dual` Concurrent Workload Matrix, `ov_active` Overlapped Prefill & Lifecycle",
        "",
        "| Mode | Init VRAM Slots | Drafter | `struct + struct` Agg `tok/s` | `code + code` Agg `tok/s` | `conv + conv` Agg `tok/s` | `code + prose` Asymmetric `tok/s` | `ov_active` (`decode + 12K prefill`) | `/v1/vram` + `/v1/trim` + `SLEEP/WAKE` |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ])
    for raw in http_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        ss_cell = (
            f"**{r['struct_struct_tps']:.1f} tok/s** (`{r.get('struct_struct_dl', '')}`)"
            if "struct_struct_tps" in r else "—"
        )
        lines.append(
            f"| `{r['mode']}` | `{r.get('init_slots', '?')}` | `{r.get('drafter', '?')}` | "
            f"{ss_cell} | "
            f"**{r['code_code_tps']:.1f} tok/s** (`{r.get('code_code_dl', '')}`) | "
            f"**{r['conv_conv_tps']:.1f} tok/s** (`{r.get('conv_conv_dl', '')}`) | "
            f"**{r['mixed_tps']:.1f} tok/s** (`{r.get('mixed_dl', '')}`) | "
            f"**{r['ov_status']}** (`{r.get('ov_note', '')}`) | "
            f"**{r['lifecycle_status']}** |"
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

kill_active_server() {
  if [[ -n "$ACTIVE_SRV_PID" ]] && kill -0 "$ACTIVE_SRV_PID" 2>/dev/null; then
    kill -TERM -- "-$ACTIVE_SRV_PID" 2>/dev/null || kill -TERM "$ACTIVE_SRV_PID" 2>/dev/null || true
    wait "$ACTIVE_SRV_PID" 2>/dev/null || true
  fi
  ACTIVE_SRV_PID=""
  sleep 1
}

ENGINE_BR="$(git -C "$BASALT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)"
ENGINE_SHA="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
SCRIPTS_BR="$(git -C "$ROOT" symbolic-ref --quiet --short HEAD 2>/dev/null || echo detached)"
SCRIPTS_SHA="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"

if [[ "$STAGE0_ONLY" -eq 0 ]]; then
  _built_sha=""
  if [[ -f "$BUILD_DIR/BUILD_INFO.txt" ]]; then
    _built_sha="$(sed -n 's/^engine_commit=//p' "$BUILD_DIR/BUILD_INFO.txt" | head -n 1)"
  fi
  if [[ ! -x "$BUILD_DIR/basalt" ]]; then
    if [[ "$BUILD_IF_MISSING" -eq 1 ]]; then
      "$ROOT/build-basalt.sh" "$DETECTED_VER" --testing
      BUILD_DIR="$BASALT_DIR/build-${DETECTED_VER}"
    else
      echo "ERROR: $BUILD_DIR/basalt not found. Run './build-basalt.sh $DETECTED_VER --testing' or pass --build (or --stage0-only)." >&2
      exit 1
    fi
  elif [[ -n "$_built_sha" && "$ENGINE_SHA" != "unknown" && "$_built_sha" != "$ENGINE_SHA" ]]; then
    if [[ "$BUILD_IF_MISSING" -eq 1 ]]; then
      echo "[Build] $BUILD_DIR is at $_built_sha (HEAD=$ENGINE_SHA); syncing via build-basalt.sh $DETECTED_VER --testing..."
      "$ROOT/build-basalt.sh" "$DETECTED_VER" --testing
      BUILD_DIR="$BASALT_DIR/build-${DETECTED_VER}"
    else
      echo "WARNING: $BUILD_DIR was built from Basalt-Ada@$_built_sha, but current HEAD is $ENGINE_SHA (pass --build to sync)." >&2
    fi
  fi
fi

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
  local rc=0
  set +e
  ( set -euo pipefail; "$@" ) > "$log_f" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then
    t1="$(date +%s.%N)"
    dur="$("$PY" -c "print(f'{float($t1)-float($t0):.2f}')")"
    printf "%s\tPASS\t%s\tOK\n" "$name" "$dur" >> "$GATES_TSV"
  else
    t1="$(date +%s.%N)"
    dur="$("$PY" -c "print(f'{float($t1)-float($t0):.2f}')")"
    printf "%s\tFAIL(rc=%d)\t%s\tSee %s\n" "$name" "$rc" "$dur" "$log_f" >> "$GATES_TSV"
    echo "ERROR: Gate '$name' failed (rc=$rc). Tail of $log_f:" >&2
    tail -n 45 "$log_f" >&2 || true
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
    if curl -fsS "http://127.0.0.1:${port}/health" 2>/dev/null | grep -q '"loaded":[[:space:]]*true'; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR: Server on port $port timed out after 180s." >&2
  tail -n 50 "$log_f" >&2 || true
  exit 1
}

# ------------------------------------------------------------------------------
# Stage 0: 12-Config Validation, 51-Patch Plain-Text Audit & Offline Self-Tests
# ------------------------------------------------------------------------------
echo "[Stage 0] Validating 12 JSON presets (isolated prof/cache, temp=1.0, dual nvfp4+fp32, 1M kv-resident=131072), orthogonal patches, and offline tests..."

run_gate "12-config serve.config + dual parallel=2 + 61-patch plain-text audit" "$PY" - "$ROOT" "$BASALT_DIR" "$BUILD_DIR/basalt" <<'PYEOF'
import glob, json, os, pathlib, subprocess, sys

root, basalt_dir, bin_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(basalt_dir))
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings

has_bin = os.path.isfile(bin_path) and os.access(bin_path, os.X_OK)
known = engine_flags_of(bin_path) if has_bin else None
if known is not None:
    for req_flag in ("--ple-model", "--qsa-idx", "--kv-resident", "--max-context", "--drafter", "--spec"):
        assert req_flag in known, f"Engine binary missing {req_flag}"

cfgs = [p for p in sorted(glob.glob(str(root / "configs" / "*.json"))) if not p.endswith(".totals.json")]
assert len(cfgs) == 12, f"Expected 12 configs (256K / 512K / 1M / dual), found {len(cfgs)}"
count_1m = 0
count_dual = 0
profs_by_fam = {}
caches_by_fam = {}
for p in cfgs:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ["--config", p])[0]
    if known is not None:
        check_engine_flags(file_eng, known, p)
    assert getattr(a, "vision", None) == "off", f"{p}: vision must be off, got {getattr(a, 'vision', None)!r}"
    assert "--relaxed-drafting" not in file_eng and "--relaxed-drafting" not in extra, f"{p}: relaxed-drafting must remain unset/0.0"
    assert "--rope-scaling" not in file_eng and "--rope-scale" not in file_eng, f"{p}: native 1M RoPE <=1M must not enable YaRN/rope-scaling"
    raw_doc = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    raw_m = raw_doc["models"][0]
    assert raw_m.get("ple-io") == "direct", f"{p}: expected ple-io=direct"
    assert raw_m.get("ple-row-cache") == 4194304, f"{p}: expected ple-row-cache=4194304"
    assert raw_m.get("temperature") == 1.0, f"{p}: expected Qwen4 Thinking Mode temperature=1.0, got {raw_m.get('temperature')!r}"
    assert raw_m.get("expert-profile") == raw_m.get("expert-profile-save"), f"{p}: expert-profile / expert-profile-save mismatch"
    stem_name = pathlib.Path(p).stem
    fam = "iq4" if "-iq4-" in f"-{stem_name}-" else "q5" if "-q5-" in f"-{stem_name}-" else "gsq"
    profs_by_fam.setdefault(fam, set()).add(raw_m.get("expert-profile"))
    caches_by_fam.setdefault(fam, set()).add((raw_doc.get("engine") or {}).get("conversation-cache-dir"))
    if p.endswith("-dual.json"):
        count_dual += 1
        assert raw_m.get("parallel") == 2, f"{p}: expected parallel=2"
        assert raw_m.get("kv") == "nvfp4" and raw_m.get("qsa-idx") == "fp32", f"{p}: expected dual kv=nvfp4 + qsa-idx=fp32"
        assert raw_m.get("drafter") in ("auto", "dflash2"), f"{p}: unexpected drafter={raw_m.get('drafter')!r}"
        assert int(raw_m.get("spec", 8)) == 8, f"{p}: expected spec=8"
    if p.endswith("-1m.json"):
        count_1m += 1
        assert raw_m.get("max-context") == 1048576 and raw_m.get("kv") == "nvfp4"
        assert raw_m.get("qsa-idx") == "fp32" and raw_m.get("kv-resident") == 131072
    print("OK:", pathlib.Path(p).name, "parallel=", raw_m.get("parallel", 1), "ctx=", raw_m.get("max-context"), "kv=", raw_m.get("kv"))
assert count_dual == 3, f"Expected 3 *-dual.json presets, got {count_dual}"
assert count_1m == 3, f"Expected 3 *-1m.json presets, got {count_1m}"
all_profs = [next(iter(v)) for v in profs_by_fam.values()]
all_caches = [next(iter(v)) for v in caches_by_fam.values()]
assert len(set(all_profs)) == 3 and all(len(v) == 1 for v in profs_by_fam.values()), f"Profile collision across families: {profs_by_fam}"
assert len(set(all_caches)) == 3 and all(len(v) == 1 for v in caches_by_fam.values()), f"Cache dir collision across families: {caches_by_fam}"

patches = sorted(pathlib.Path(root / "patch").glob("*.patch"))
tgzs = list(pathlib.Path(root / "patch").glob("*.tgz"))
assert len(patches) >= 61, f"Expected >= 61 orthogonal topic patches (0001..0061+) in patch/, found {len(patches)}"
if (basalt_dir / ".git").exists():
    rev = subprocess.run(
        ["git", "-C", str(basalt_dir), "rev-list", "--count", "620095845f868e4cb618fd3e092905a35fe31ecb..HEAD"],
        capture_output=True, text=True, check=False,
    )
    if rev.returncode == 0 and rev.stdout.strip().isdigit():
        exp_n = int(rev.stdout.strip())
        assert len(patches) == exp_n, f"patch/ count ({len(patches)}) != Basalt-Ada commits above 620095845f86 ({exp_n})"
for idx, pat in enumerate(patches, start=1):
    assert pat.name.startswith(f"{idx:04d}-"), f"Patch sequence gap at {pat.name} (expected {idx:04d}-*)"
assert not tgzs, f"Unexpected .tgz archives in patch/: {tgzs}"
print(f"OK: 12 JSON configs & {len(patches)} orthogonal topic patches (0001..{len(patches):04d}) verified, 0 .tgz tarballs.")
PYEOF

run_gate "bench-longctx.py --self-test" "$PY" "$ROOT/tests/bench-longctx.py" --self-test
run_gate "test-capability-guard.py --self-test" "$PY" "$ROOT/tests/test-capability-guard.py" --self-test
gate_python_unit_suite() {
  PYTHONPATH="$BASALT_DIR:$BASALT_DIR/tools/convert" "$PY" -m unittest tools.convert.test_convert tools.test_tools_fixes
  "$PY" - "$BASALT_DIR" "$PY" <<'PYPAR'
import concurrent.futures, glob, os, pathlib, re, subprocess, sys
bdir, py = sys.argv[1], sys.argv[2]
mods = sorted(f"serve.tests.{pathlib.Path(p).stem}" for p in glob.glob(os.path.join(bdir, "serve", "tests", "test_*.py")))
env = dict(os.environ, PYTHONPATH=bdir)
def run_one(m):
    p = subprocess.run([py, "-m", "unittest", m], cwd=bdir, env=env, capture_output=True, text=True, timeout=240)
    return m, p.returncode, p.stdout + p.stderr
fails = []
total_tests = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for m, rc, out in ex.map(run_one, mods):
        mm = re.search(r"Ran (\d+) tests? in ([\d.]+s)", out)
        n = int(mm.group(1)) if mm else 0
        dt = mm.group(2) if mm else "?"
        total_tests += n
        st = "OK" if rc == 0 else f"FAIL(rc={rc})"
        print(f"  {st:<10} {m:<42} ({n} tests, {dt})", flush=True)
        if rc != 0:
            fails.append((m, out[-1500:]))
if fails:
    still_bad = []
    for m, _ in fails:
        _, rc2, out2 = run_one(m)
        if rc2 == 0:
            print(f"  OK(retry)  {m:<42} (serial retry clean)", flush=True)
        else:
            still_bad.append((m, out2[-1500:]))
    if still_bad:
        for m, tail in still_bad:
            print(f"=== FAILED: {m} ===\n{tail}", file=sys.stderr)
        sys.exit(1)
print(f"OK: {len(mods)} serve.tests modules passed ({total_tests} unit tests total).")
PYPAR
}

run_gate "tools/convert & serve Python unit tests (all modules isolated)" gate_python_unit_suite

run_gate "run-qwen4.sh SIGTERM forwarding + TMP_CFG/LOG_FILE cleanup self-test" "$PY" - "$ROOT" <<'PYEOF'
import os, pathlib, signal, subprocess, tempfile, time

root = pathlib.Path(os.sys.argv[1])
with tempfile.TemporaryDirectory() as td:
    td_p = pathlib.Path(td)
    mock_bdir = td_p / "mock-build"
    mock_bdir.mkdir()
    child_pid_file = td_p / "child.pid"
    cfg_seen_file = td_p / "cfg.path"
    log_file = td_p / "server.log"
    fake_model = td_p / "dummy.basalt"
    fake_model.write_bytes(b"BASALT")

    mock_bin = mock_bdir / "basalt"
    mock_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, signal, sys, time\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()))\n"
        "if '--config' in sys.argv:\n"
        "    c = sys.argv[sys.argv.index('--config') + 1]\n"
        f"    pathlib.Path({str(cfg_seen_file)!r}).write_text(c)\n"
        "stop = False\n"
        "def on_term(s, f):\n"
        "    global stop\n"
        "    print('[mock-basalt] graceful SIGTERM shutdown', flush=True)\n"
        "    stop = True\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "print('[mock-basalt] ready', flush=True)\n"
        "while not stop:\n"
        "    time.sleep(0.05)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    mock_bin.chmod(0o755)

    env = dict(os.environ, BASALT_MODEL=str(fake_model), LOG_FILE=str(log_file))
    proc = subprocess.Popen(
        [str(root / "run-qwen4.sh"), "--build", str(mock_bdir), "iq4"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if child_pid_file.exists() and log_file.exists() and "[mock-basalt] ready" in log_file.read_text(encoding="utf-8"):
            break
        time.sleep(0.05)
    assert child_pid_file.exists(), "mock basalt child never started"
    cpid = int(child_pid_file.read_text().strip())
    tmp_cfg = pathlib.Path(cfg_seen_file.read_text().strip())
    assert tmp_cfg.name.startswith("basalt-config-") and tmp_cfg.exists(), f"Expected temp config, got {tmp_cfg}"

    # Send SIGTERM ONLY to the run-qwen4.sh wrapper PID (not process group), simulating systemd KillMode=process
    os.kill(proc.pid, signal.SIGTERM)
    rc = proc.wait(timeout=10.0)
    assert rc == 0, f"Expected clean rc=0 after forwarded SIGTERM, got {rc}"
    assert not tmp_cfg.exists(), f"Temporary config {tmp_cfg} was leaked!"
    try:
        os.kill(cpid, 0)
        raise AssertionError(f"Child process {cpid} still alive (orphaned)!")
    except ProcessLookupError:
        pass
    log_txt = log_file.read_text(encoding="utf-8")
    assert "[mock-basalt] graceful SIGTERM shutdown" in log_txt, f"Missing graceful shutdown line in {log_txt!r}"

    # Sub-test B: pure LOG_FILE mode (no BASALT_MODEL / TMP_CFG="") must exit 0 and flush all trailing output
    pure_log = td_p / "pure_log.log"
    mock_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdout.write('pure-log-line\\n' * 2000)\n"
        "sys.stdout.flush()\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    mock_bin.chmod(0o755)
    env_pure = dict(os.environ, LOG_FILE=str(pure_log))
    env_pure.pop("BASALT_MODEL", None)
    env_pure.pop("BASALT_PLE_MODEL", None)
    res_pure = subprocess.run(
        [str(root / "run-qwen4.sh"), "--build", str(mock_bdir), "iq4"],
        env=env_pure,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10.0,
    )
    assert res_pure.returncode == 0, f"Pure LOG_FILE clean exit returned rc={res_pure.returncode} (stderr={res_pure.stderr!r})"
    assert pure_log.read_text(encoding="utf-8").count("pure-log-line\n") == 2000, "LOG_FILE truncated trailing lines before exit"

    # Sub-test C: instant non-zero child failure (exit 42) must never be swallowed by SIGCHLD / cleanup races
    mock_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stderr.write('instant fatal error\\n')\n"
        "sys.exit(42)\n",
        encoding="utf-8",
    )
    mock_bin.chmod(0o755)
    for trial in range(8):
        env_fail = dict(env_pure) if (trial % 2 == 0) else dict(os.environ, BASALT_MODEL=str(fake_model), LOG_FILE=str(pure_log))
        res_fail = subprocess.run(
            [str(root / "run-qwen4.sh"), "--build", str(mock_bdir), "iq4"],
            env=env_fail,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
        assert res_fail.returncode == 42, f"Trial {trial}: expected rc=42 on instant child failure, got {res_fail.returncode}"
print("OK: run-qwen4.sh forwards non-group SIGTERM, preserves pure-LOG_FILE & fast-fail exit codes, flushes tee, and removes TMP_CFG.")
PYEOF

gate_host_cpp_unit_suite() {
  bash -n "$ROOT/run-qwen4.sh" "$ROOT/build-basalt.sh" "$ROOT/container/scripts/basalt-serve" "$ROOT/tests/test-iter20.sh" "$ROOT/tests/test-iter20-fix2.sh"
  local tdir
  tdir="$(mktemp -d "${TMPDIR:-/tmp}/basalt-v20-host-XXXXXX")"
  trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$tdir"' RETURN
  mkdir -p "$tdir/cfg/sub/tok" "$tdir/cfg/sub/imgs" "$tdir/obj" "$tdir/fakehome/certs" "$tdir/mockbin"
  touch "$tdir/cfg/sub/m.basalt" "$tdir/cfg/sub/p.gguf" "$tdir/cfg/sub/e.prof" "$tdir/fakehome/certs/cv.gguf"
  cat > "$tdir/cfg/rel.json" <<'JSON'
{
  "version": 2,
  "server": {"tokenizer": "sub/tok", "image_dir": ["~/certs", "sub/imgs"]},
  "engine": {"conversation_cache_dir": "sub/cache"},
  "models": [{
    "model": "sub/m.basalt",
    "ple_model": "sub/p.gguf",
    "expert-profile": "sub/e.prof",
    "control-vector": "~/certs/cv.gguf",
    "control-vector-scaled": "sub/cvs.gguf:0.5"
  }]
}
JSON
  HOME="$tdir/fakehome" "$PY" - "$tdir/cfg/rel.json" "$BASALT_DIR" <<'PYCHK'
import os, sys
sys.path.insert(0, sys.argv[2])
from serve.config import build_parser, model_settings
ap = build_parser()
a, extra, file_eng, cli_eng = model_settings(ap, ["--config", sys.argv[1]])[0]
for flag in ("--ple-model", "--expert-profile", "--conversation-cache-dir", "--control-vector"):
    idx = file_eng.index(flag)
    assert os.path.isabs(file_eng[idx + 1]), f"{flag} not canonicalized: {file_eng[idx + 1]}"
idx_s = file_eng.index("--control-vector-scaled")
assert os.path.isabs(file_eng[idx_s + 1].rpartition(":")[0]), f"--control-vector-scaled not canonicalized: {file_eng[idx_s + 1]}"
assert os.path.isabs(a.tokenizer) and all(os.path.isabs(p) for p in a.image_dir), (a.tokenizer, a.image_dir)
print("serve.config ENGINE_CONFIG_PATHS canonicalization OK")
PYCHK

  cat > "$tdir/mockbin/basalt" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
echo "ARGS:$*"
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--config" ]]; then
    cp "$2" "${DUMP_CFG:?}"
    exit 0
  fi
  shift
done
exit 1
MOCK
  chmod +x "$tdir/mockbin/basalt"
  HOME="$tdir/fakehome" BASALT_BUILD="$tdir/mockbin" BASALT_DIR="$BASALT_DIR" \
    BASALT_MODEL="$tdir/cfg/sub/m.basalt" DUMP_CFG="$tdir/dumped.json" \
    "$ROOT/run-qwen4.sh" gsq-512k --threads 8 --config "$tdir/cfg/rel.json" --max-tokens 64 > "$tdir/run_out.txt"
  "$PY" - "$tdir/dumped.json" "$tdir/run_out.txt" "$tdir/fakehome" <<'PYRUN'
import json, os, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
fhome = sys.argv[3]
assert "--threads 8 --max-tokens 64" in out and "--config " in out, f"unexpected forwarded args: {out}"
assert os.path.isabs(d["server"]["tokenizer"]), d["server"]
assert d["server"]["image_dir"][0] == os.path.join(fhome, "certs") and os.path.isabs(d["server"]["image_dir"][1]), d["server"]
assert os.path.isabs(d["engine"]["conversation_cache_dir"]), d["engine"]
m = d["models"][0]
assert os.path.isabs(m["ple_model"]) and os.path.isabs(m["expert-profile"]), m
assert m["control-vector"] == os.path.join(fhome, "certs/cv.gguf"), m["control-vector"]
assert os.path.isabs(m["control-vector-scaled"].rpartition(":")[0]), m["control-vector-scaled"]
print("run-qwen4.sh --config & v1/v2 path canonicalization OK")
PYRUN

  if command -v g++ >/dev/null 2>&1; then
    for src in "$BASALT_DIR"/src/platform/*.cpp; do
      g++ -std=c++20 -O2 -Wall -Wextra -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" -c "$src" -o "$tdir/obj/$(basename "${src%.cpp}").o"
    done
    ar rcs "$tdir/libplatform.a" "$tdir"/obj/*.o
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" "$BASALT_DIR/tests/core/conversation_cache_test.cpp" -o "$tdir/conversation_cache_test"
    "$tdir/conversation_cache_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" "$BASALT_DIR/tests/core/conversation_memory_test.cpp" "$BASALT_DIR/src/core/conversation_memory.cpp" "$tdir/libplatform.a" -lpthread -o "$tdir/conversation_memory_test"
    "$tdir/conversation_memory_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" "$BASALT_DIR/tests/program/conv_cache_test.cpp" -o "$tdir/conv_cache_test"
    "$tdir/conv_cache_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" "$BASALT_DIR/tests/spec/draft_policy_test.cpp" "$BASALT_DIR/src/spec/draft_policy.cpp" -o "$tdir/draft_policy_test"
    "$tdir/draft_policy_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" "$BASALT_DIR/tests/models/qwen4exp/dual_dflash2_plan_test.cpp" "$BASALT_DIR/src/spec/draft_policy.cpp" -o "$tdir/dual_dflash2_plan_test"
    "$tdir/dual_dflash2_plan_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" "$BASALT_DIR/tests/models/qwen4exp/v20_fix1_host_test.cpp" "$BASALT_DIR/src/spec/draft_policy.cpp" -o "$tdir/v20_fix1_host_test"
    "$tdir/v20_fix1_host_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" "$BASALT_DIR/tests/models/qwen4exp/kernels/nvfp4_idx_fp8_host_test.cpp" -o "$tdir/nvfp4_idx_fp8_host_test"
    "$tdir/nvfp4_idx_fp8_host_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" "$BASALT_DIR/tests/models/qwen4exp/load/ple_io_test.cpp" "$tdir/libplatform.a" -lpthread -o "$tdir/ple_io_test"
    "$tdir/ple_io_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" "$BASALT_DIR/tests/core/shipped_profiles_test.cpp" "$tdir/libplatform.a" -lpthread -o "$tdir/shipped_profiles_test"
    "$tdir/shipped_profiles_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" "$BASALT_DIR/tests/platform/env_test.cpp" "$tdir/libplatform.a" -lpthread -o "$tdir/platform_env_test"
    "$tdir/platform_env_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" -I"$BASALT_DIR/src" "$BASALT_DIR/tests/models/qwen4exp/serve/draft_round_state_test.cpp" -o "$tdir/draft_round_state_test"
    "$tdir/draft_round_state_test"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$BASALT_DIR/include" "$BASALT_DIR/tests/platform/compiler_test.cpp" "$tdir/libplatform.a" -lpthread -o "$tdir/platform_compiler_test"
    "$tdir/platform_compiler_test"
  fi
  "$PY" - "$ROOT" "$tdir" "$BASALT_DIR" <<'PYWRAP'
import json, os, pathlib, subprocess, sys
root, tdir, bdir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
# 1. Verify build-basalt.sh has no .bin-backup or BIN_DIR unlink logic on --no-activate
bb_txt = (root / "build-basalt.sh").read_text(encoding="utf-8")
assert ".bin-backup-" not in bb_txt and "rm -f \"${SHIPPED_EXES[@]/#/$BIN_DIR/}\"" not in bb_txt, "build-basalt.sh still mutates BIN_DIR"
# 2. Verify run-qwen4.sh default fp32-exact mode leaves BASALT_BF16_MMA / BASALT_QSA_DEC_TC unset, fast-mma sets =1, and iq4-dual-int8 sets --kv int8
env_dump_bin = tdir / "envbin"
env_dump_bin.mkdir(exist_ok=True)
(env_dump_bin / "basalt").write_text(
    "#!/usr/bin/env python3\nimport json, os, sys\n"
    "print(json.dumps({'argv': sys.argv[1:], 'bf16': os.environ.get('BASALT_BF16_MMA'), 'qsa_tc': os.environ.get('BASALT_QSA_DEC_TC')}))\n",
    encoding="utf-8",
)
(env_dump_bin / "basalt").chmod(0o755)
clean_env = {k: v for k, v in os.environ.items() if k not in ("BASALT_BF16_MMA", "BASALT_QSA_DEC_TC", "BASALT_PRECISION_MODE", "BASALT_MODEL", "BASALT_PLE_MODEL", "LOG_FILE")}
clean_env["BASALT_DIR"] = str(bdir)
r_def = json.loads(subprocess.check_output([str(root / "run-qwen4.sh"), "--build", str(env_dump_bin), "iq4-dual-int8"], env=clean_env, text=True).strip())
assert r_def["bf16"] is None and r_def["qsa_tc"] is None, f"fp32-exact polluted env: {r_def}"
assert "--kv" in r_def["argv"] and r_def["argv"][r_def["argv"].index("--kv") + 1] == "int8", r_def["argv"]
fast_env = dict(clean_env, BASALT_PRECISION_MODE="fast-mma")
r_fast = json.loads(subprocess.check_output([str(root / "run-qwen4.sh"), "--build", str(env_dump_bin), "iq4"], env=fast_env, text=True).strip())
assert r_fast["bf16"] == "1" and r_fast["qsa_tc"] == "1", f"fast-mma missing =1 exports: {r_fast}"
# 3. Verify container/scripts/basalt-serve loopback CIDR (127.0.0.2 allowed, 0.0.0.0 refused without key) + BASALT_PLE_MODEL=none
c_bdir = tdir / "c_basalt"
(c_bdir / "bin").mkdir(parents=True, exist_ok=True)
(c_bdir / "bin" / "basalt").write_text(
    "#!/usr/bin/env python3\nimport json, os, pathlib, sys\n"
    "if '--version' in sys.argv: sys.exit(0)\n"
    "cfg_p = sys.argv[sys.argv.index('--config') + 1]\n"
    "print(json.dumps({'argv': sys.argv[1:], 'cfg': json.loads(pathlib.Path(cfg_p).read_text()), 'bf16': os.environ.get('BASALT_BF16_MMA')}))\n",
    encoding="utf-8",
)
(c_bdir / "bin" / "basalt").chmod(0o755)
c_env = dict(clean_env, WORKSPACE=str(root), BASALT_DIR=str(c_bdir), BASALT_PYTHON=sys.executable, RUNTIME_DIR=str(tdir / "c_rt"))
bad_res = subprocess.run([str(root / "container/scripts/basalt-serve"), "iq4"], env=dict(c_env, HOST="0.0.0.0"), capture_output=True, text=True)
assert bad_res.returncode == 2, f"Expected HOST=0.0.0.0 without auth to fail with 2, got {bad_res.returncode}"
ok_res = subprocess.check_output([str(root / "container/scripts/basalt-serve"), "iq4-dual-int8"], env=dict(c_env, HOST="127.0.0.2", BASALT_PLE_MODEL="none"), text=True)
c_parsed = json.loads(ok_res.strip())
assert c_parsed["bf16"] is None and c_parsed["cfg"]["models"][0].get("no-ple-model") is True, c_parsed
assert "ple-model" not in c_parsed["cfg"]["models"][0], c_parsed["cfg"]["models"][0]
assert "--kv" in c_parsed["argv"] and c_parsed["argv"][c_parsed["argv"].index("--kv") + 1] == "int8", c_parsed["argv"]
print("Wrapper env cleanliness, *-dual-int8, container loopback CIDR & BASALT_PLE_MODEL, and build-basalt safety OK")
PYWRAP
}

run_gate "ENGINE_CONFIG_PATHS canonicalization & host C++20/AVX-512 unit suite (12 binaries)" gate_host_cpp_unit_suite

if [[ "$STAGE0_ONLY" -eq 1 ]]; then
  synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
  echo "[Stage 0] Completed cleanly (--stage0-only) -> $WORK_DIR"
  exit 0
fi

# ------------------------------------------------------------------------------
# Stage 1: Host & sm_89 CUDA Parity Gates + cuobjdump <= 384 B Stack-Frame Audit
# ------------------------------------------------------------------------------
if [[ "$SKIP_PARITY" -eq 0 ]]; then
  echo "[Stage 1] Running dual_dflash2_plan_test, CUDA parity binaries & sm_89 stack-frame audit..."
  wait_vram_free "$MIN_FREE_MIB" >/dev/null

  if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    MISSING_V20_BINS=()
    for req_t in dual_dflash2_plan_test v20_fix1_host_test dense_tc_parity bf16_gemv_parity gqa_attn_parity q6k_vhead_parity q6k_head_parity hc8_parity gr_parity rope_parity route_window_parity qsa_scores_parity qsa_seg_parity qsa_dec_attn_parity qsa_prompt_attn_parity nvfp4_idx_fp8_host_test kv_stream_parity sampler_parity iq_multi_parity dec_moe_parity; do
      [[ -n "$(find_test_bin "$req_t")" ]] || MISSING_V20_BINS+=("$req_t")
    done
    if [[ "${#MISSING_V20_BINS[@]}" -gt 0 ]]; then
      echo "[Stage 1] Incrementally building v20 test targets in $BUILD_DIR: ${MISSING_V20_BINS[*]}..."
      cmake --build "$BUILD_DIR" --target "${MISSING_V20_BINS[@]}" -j "$(nproc 2>/dev/null || echo 16)"
    fi
  fi

  PLAN_BIN="$(find_test_bin dual_dflash2_plan_test)"
  [[ -n "$PLAN_BIN" ]] || { echo "ERROR: dual_dflash2_plan_test missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "dual_dflash2_plan_test (dual-constant 8/16 + 8+8 & 8+3 batch_round + 3-store ctx_rows + DraftPolicy)" "$PLAN_BIN"

  FIX1_BIN="$(find_test_bin v20_fix1_host_test)"
  [[ -n "$FIX1_BIN" ]] || { echo "ERROR: v20_fix1_host_test missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "v20_fix1_host_test (QSA prefill plan + folded admit_draft + persistent DraftPolicy + wide sampler tail)" "$FIX1_BIN"

  DTC_BIN="$(find_test_bin dense_tc_parity)"
  [[ -n "$DTC_BIN" ]] || { echo "ERROR: dense_tc_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "dense_tc_parity (native single-beat 1..16-col sm_89 MMA across 9 quant formats + dense_tc_pair)" "$DTC_BIN"

  Q6V_BIN="$(find_test_bin q6k_vhead_parity)"
  [[ -n "$Q6V_BIN" ]] || { echo "ERROR: q6k_vhead_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "q6k_vhead_parity 65536 5 (native single-beat 1..16-col TC vscore + vrescore + col_from invariance)" "$Q6V_BIN" 65536 5

  Q6H_BIN="$(find_test_bin q6k_head_parity)"
  [[ -n "$Q6H_BIN" ]] || { echo "ERROR: q6k_head_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "q6k_head_parity 8192 5 (native single-beat 1..16-col q6k_head_mmvq & rows_multi bitwise)" "$Q6H_BIN" 8192 5

  HC8_BIN="$(find_test_bin hc8_parity)"
  [[ -n "$HC8_BIN" ]] || { echo "ERROR: hc8_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "hc8_parity --bench (native single-beat 1..16-row hc8_gr + inline FTZ/IEEE q8_1 + L2 microbench)" "$HC8_BIN" --bench

  GRP_BIN="$(find_test_bin gr_parity)"
  [[ -n "$GRP_BIN" ]] || { echo "ERROR: gr_parity missing in $BUILD_DIR" >&2; exit 1; }
  run_gate "gr_parity --selftest (kFusedGrMaxT=16 single-beat fused_gr_read_multi + CUDA Graph replay)" "$GRP_BIN" --selftest

  RWP_BIN="$(find_test_bin route_window_parity)"
  [[ -n "$RWP_BIN" ]] && run_gate "route_window_parity (1..16-row bf16_mmvf_multi NR=2/4 + 256-CTA fused router bitwise)" "$RWP_BIN"

  DFL_BIN="$(find_test_bin dflash2_parity)"
  [[ -n "$DFL_BIN" ]] && run_gate "dflash2_parity" "$DFL_BIN"

  QSC_BIN="$(find_test_bin qsa_scores_parity)"
  [[ -n "$QSC_BIN" ]] && run_gate "qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)" "$QSC_BIN" 20

  QSEG_BIN="$(find_test_bin qsa_seg_parity)"
  [[ -n "$QSEG_BIN" ]] && run_gate "qsa_seg_parity (G=8 & G=12 nvfp4/int8/fp16 segmented batch attention)" "$QSEG_BIN"

  NV4_BIN="$(find_test_bin nvfp4_idx_fp8_host_test)"
  [[ -n "$NV4_BIN" ]] && run_gate "nvfp4_idx_fp8_host_test (NVFP4/FP8 E4M3 host precision contract)" "$NV4_BIN"

  KVS_BIN="$(find_test_bin kv_stream_parity)"
  [[ -n "$KVS_BIN" ]] && run_gate "kv_stream_parity" "$KVS_BIN"

  BF16_BIN="$(find_test_bin bf16_gemv_parity)"
  [[ -n "$BF16_BIN" ]] && run_gate "bf16_gemv_parity --selftest (BF16 GEMV + opt-in 2xBF16 MMA row invariance)" "$BF16_BIN" --selftest

  GQA_BIN="$(find_test_bin gqa_attn_parity)"
  [[ -n "$GQA_BIN" ]] && run_gate "gqa_attn_parity (DFlash2/GQA pure-FP32 4-part RoPE + Hadamard NVFP4 cache)" "$GQA_BIN"

  ROPE_BIN="$(find_test_bin rope_parity)"
  [[ -n "$ROPE_BIN" ]] && run_gate "rope_parity --selftest (1M..4M pure-FP32 4-part 2*pi modulo parity)" "$ROPE_BIN" --selftest

  QDA_BIN="$(find_test_bin qsa_dec_attn_parity)"
  [[ -n "$QDA_BIN" ]] && run_gate "qsa_dec_attn_parity (opt-in sm_89 FP32-acc MMA allow_tc=true & bitwise allow_tc=false)" "$QDA_BIN"

  QPA_BIN="$(find_test_bin qsa_prompt_attn_parity)"
  [[ -n "$QPA_BIN" ]] && run_gate "qsa_prompt_attn_parity 4096 256 2 (NVFP4 V-bias + page=-1 & alignment guards)" "$QPA_BIN" 4096 256 2

  SAMP_BIN="$(find_test_bin sampler_parity)"
  if [[ -n "$SAMP_BIN" ]]; then
    run_gate "sampler_parity --selftest" "$SAMP_BIN" --selftest
    run_gate "sampler_parity --split" "$SAMP_BIN" --split
    run_gate "sampler_parity --drawn (wide speculative drawn drafts)" "$SAMP_BIN" --drawn
  fi

  IQM_BIN="$(find_test_bin iq_multi_parity)"
  [[ -n "$IQM_BIN" ]] && run_gate "iq_multi_parity" "$IQM_BIN"

  DEC_MOE_BIN="$(find_test_bin dec_moe_parity)"
  if [[ -n "$DEC_MOE_BIN" ]]; then
    run_gate "dec_moe_parity --kq --35b (includes IQ4_XS+Q6_K & CPU double ref)" "$DEC_MOE_BIN" --kq --35b
    run_gate "dec_moe_parity --gsq (27 GSQ-RCO pairs + CPU double ref)" "$DEC_MOE_BIN" --gsq
    if [[ -f "$GSQ_GGUF" ]]; then
      run_gate "dec_moe_parity (40-layer GSQ-RCO real-weight glue)" "$DEC_MOE_BIN" "$GSQ_GGUF"
    fi
  fi

  if [[ -x "$CUDA_ROOT/bin/cuobjdump" ]]; then
    run_gate "cuobjdump sm_89 single-GPU stack-frame <= 288 B + 0 B native 16-row v20 kernel audit (basalt)" "$PY" - "$CUDA_ROOT/bin/cuobjdump" "$BUILD_DIR/basalt" <<'PYEOF'
import re, subprocess, sys
cuobjdump, exe = sys.argv[1], sys.argv[2]
out = subprocess.check_output([cuobjdump, "-res-usage", exe], text=True, errors="replace")
cur_fn = "unknown"
max_single = 0
max_fn = ""
bad = []
zero_req = (
    "claim_append_kernel",
    "thin_kernel",
    "block_scores_bf16_kernel",
    "partition_kernel",
    "merge_kernel",
    "point_group_kernel",
    "dense_tc_kernel",
    "dense_tc_tile",
    "dense_tc_s",
    "dense_tc_one",
    "dense_tc_pair_kernel",
    "dense_tc_pair_tile",
    "dense_tc_pair_s",
    "q6k_vscore_kernel",
    "q6k_vrescore_kernel",
    "q6k_head_kernel",
    "q6k_rows_mapped_kernel",
    "hc8_down_kernel",
    "hc8_down_wide_kernel",
    "hc8_up_kernel",
    "hc8_up_wide_kernel",
    "hc8_up_q8_kernel",
    "hc8_up_q8_wide_kernel",
    "hc8_up_generic_kernel",
    "gr_down_multi_kernel",
    "gr_up_multi_kernel",
    "gr_down_gen_kernel",
    "gr_up_gen_kernel",
    "bf16_f32_mmvf_multi_kernel",
    "bf16_f32_mmvf_multi_nr_kernel",
    "bf16_mma_fp32_cols_kernel",
    "draft_attn_chunk",
)
new_stacks = {}
for ln in out.splitlines():
    m_fn = re.search(r"Function\s+([^\s:]+)", ln)
    if m_fn:
        cur_fn = m_fn.group(1)
    m_st = re.search(r"STACK:\s*(\d+)", ln)
    if m_st:
        st = int(m_st.group(1))
        if any(tag in cur_fn for tag in zero_req):
            new_stacks[cur_fn] = st
            if st != 0:
                bad.append((cur_fn, st))
        if "dm_peer_kernel" in cur_fn or "8inkling2" in cur_fn:
            continue
        if st > max_single:
            max_single, max_fn = st, cur_fn
        if st > 288:
            bad.append((cur_fn, st))
assert not bad, f"qwen4exp single-GPU kernels exceeding 288 B (or non-0B v20 kernels): {bad[:8]}"
print(f"OK: max qwen4exp sm_89 stack = {max_single} B <= 288 B ({max_fn}), 0-B audited v17..v20 kernels = {len(new_stacks)}")
PYEOF
  fi
fi

# ------------------------------------------------------------------------------
# Stage 2: Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup
#          (tools/batch_identity.py --slots 2) + Solo 512K basalt-bench Non-Regression
# ------------------------------------------------------------------------------
BATCH_ID_LIST="$WORK_DIR/batch_identity_list.tsv"
BENCH_LIST="$WORK_DIR/bench_list.tsv"
: > "$BATCH_ID_LIST"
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

run_batch_identity_arm() {
  local tag="$1"
  local label="$2"
  local eng_bin="$3"
  local pack="$4"
  local pinned_slots="$5"
  local kv_fmt="$6"
  local idx_fmt="$7"
  local drafter="$8"
  local ple_src="$9"

  local out_json="$WORK_DIR/batch_id_${tag}.json"
  local log_sub="$WORK_DIR/batch_id_logs_${tag}"
  local stdout_log="$WORK_DIR/batch_id_${tag}.stdout.log"
  mkdir -p "$log_sub"

  local ple_flags=(--ple-io direct)
  if [[ -n "$ple_src" ]]; then
    ple_flags=(--ple-model "$ple_src" --ple-io direct --ple-row-cache 4194304)
  fi

  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 2A] batch_identity (--slots 2, tokens=$BATCH_TOKENS): $label [kv=$kv_fmt+$idx_fmt, drafter=$drafter, pinned=$pinned_slots]..."

  if "$PY" "$BASALT_DIR/tools/batch_identity.py" "$eng_bin" \
      --model "$pack" \
      --slots 2 \
      --tokens "$BATCH_TOKENS" \
      --out "$out_json" \
      --log-dir "$log_sub" \
      -- "${ple_flags[@]}" \
         --max-context 8192 \
         --kv-pool off \
         --kv "$kv_fmt" \
         --qsa-idx "$idx_fmt" \
         --drafter "$drafter" \
         --spec 8 \
         --expert-cache "$pinned_slots" \
         --adapt-swaps 0 \
         --peer-adapt-swaps 0 \
      > "$stdout_log" 2>&1; then
    cat "$stdout_log"
    printf "%s\t%s\t%s\t%s\t%s\tBATCH IDENTICAL\t%s\n" \
      "$tag" "$label" "$pinned_slots" "${kv_fmt}+${idx_fmt}" "$drafter" "$out_json" >> "$BATCH_ID_LIST"
  else
    local rc=$?
    echo "ERROR: batch_identity failed for '$label' (rc=$rc):" >&2
    cat "$stdout_log" >&2 || true
    tail -n 40 "$log_sub"/batch_identity.*.log >&2 || true
    exit 1
  fi
}

run_solo_bench() {
  local tag="$1"
  local label="$2"
  local bench_bin="$3"
  local pack="$4"
  local max_ctx="$5"
  local kv_desc="$6"
  local ple_src="$7"
  local out_json="$WORK_DIR/${tag}.json"
  local stderr_log="$WORK_DIR/${tag}.stderr.log"
  local log_sub="$WORK_DIR/logs_${tag}"
  mkdir -p "$log_sub"

  local extra_ple=()
  [[ -n "$ple_src" ]] && extra_ple+=(--ple-model "$ple_src")

  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  echo "[Stage 2B] solo basalt-bench: $label (ctx=$max_ctx [$kv_desc], reps=$REPS)..."

  "$bench_bin" \
    --model "$pack" \
    -o json \
    --seed "$SEED" \
    -p 2048,16384 \
    -t conv,struct,prose \
    -r "$REPS" \
    --logs "$log_sub" \
    -- --kv nvfp4 --qsa-idx fp32 --max-context "$max_ctx" --drafter dflash2 --spec 8 \
       --resident-experts --ple-io direct --ple-row-cache 4194304 "${extra_ple[@]}" \
       --prefill-cpu-share 0.5 --vram-reserve-mib 450 --ram-reserve-mib 6144 \
    > "$out_json" 2> "$stderr_log"

  printf "%s\t%s\t%s\t%s\t%s\n" "$tag" "$label" "$out_json" "$log_sub" "$kv_desc" >> "$BENCH_LIST"
}

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  BASE_DIR="$BASALT_DIR/build-${BASELINE_VER#iter/}"
  BASE_ENG_BIN="$BASE_DIR/basalt"
  BASE_BENCH_BIN="$BASE_DIR/basalt-bench"
  if [[ "${BASELINE_VER#iter/}" == "v19" ]]; then
    BASE_DESC="${BASELINE_VER} 两拍宿主切片基线"
  else
    BASE_DESC="${BASELINE_VER} 基线"
  fi

  if [[ -f "$GSQ_PACK" ]]; then
    PLE_GSQ="$(resolve_ple_for_pack "$GSQ_PACK")"
    if [[ -x "$BASE_ENG_BIN" ]]; then
      run_batch_identity_arm "gsq_base_dflash2_int8" "GSQ-RCO (${BASE_DESC} · DFlash2)" "$BASE_ENG_BIN" "$GSQ_PACK" 5000 "int8" "fp32" "auto" "$PLE_GSQ"
    fi
    run_batch_identity_arm "gsq_v20_mtp_int8"     "GSQ-RCO (${DETECTED_VER} 同二进制对照 · --drafter mtp)"              "$BUILD_DIR/basalt" "$GSQ_PACK" 5000 "int8"  "fp32" "mtp"  "$PLE_GSQ"
    run_batch_identity_arm "gsq_v20_dflash2_int8" "GSQ-RCO (${DETECTED_VER} 原生单拍 16 行核 · DFlash2 int8+fp32)"     "$BUILD_DIR/basalt" "$GSQ_PACK" 5000 "int8"  "fp32" "auto" "$PLE_GSQ"
    run_batch_identity_arm "gsq_v20_dflash2_nv4"  "GSQ-RCO (${DETECTED_VER} 原生单拍 16 行核 · DFlash2 nvfp4+fp32)"    "$BUILD_DIR/basalt" "$GSQ_PACK" 5000 "nvfp4" "fp32" "auto" "$PLE_GSQ"

    if [[ "$SKIP_SOLO" -eq 0 ]]; then
      if [[ -x "$BASE_BENCH_BIN" ]]; then
        run_solo_bench "gsq_solo_base_512k" "GSQ-RCO (${BASELINE_VER} 单流 512K 基线 · kVerifyMaxT=8)" "$BASE_BENCH_BIN" "$GSQ_PACK" 524288 "512k-nvfp4" "$PLE_GSQ"
      fi
      run_solo_bench "gsq_solo_v20_512k" "GSQ-RCO (${DETECTED_VER} 单流 512K 零增量显存隔离核验 · kVerifyMaxT=8)" "$BUILD_DIR/basalt-bench" "$GSQ_PACK" 524288 "512k-nvfp4" "$PLE_GSQ"
    fi
  fi

  if [[ "$QUICK" -eq 0 && -f "$IQ4_PACK" ]]; then
    PLE_IQ4="$(resolve_ple_for_pack "$IQ4_PACK")"
    if [[ -x "$BASE_ENG_BIN" ]]; then
      run_batch_identity_arm "iq4_base_dflash2_int8" "UD-IQ4_XS (${BASE_DESC} · DFlash2)" "$BASE_ENG_BIN" "$IQ4_PACK" 4000 "int8" "fp32" "auto" "$PLE_IQ4"
    fi
    run_batch_identity_arm "iq4_v20_mtp_int8"     "UD-IQ4_XS (${DETECTED_VER} 同二进制对照 · --drafter mtp)"             "$BUILD_DIR/basalt" "$IQ4_PACK" 4000 "int8" "fp32" "mtp"  "$PLE_IQ4"
    run_batch_identity_arm "iq4_v20_dflash2_int8" "UD-IQ4_XS (${DETECTED_VER} 原生单拍 16 行核 · DFlash2 int8+fp32)"    "$BUILD_DIR/basalt" "$IQ4_PACK" 4000 "int8" "fp32" "auto" "$PLE_IQ4"
    if [[ "$SKIP_SOLO" -eq 0 ]]; then
      if [[ -x "$BASE_BENCH_BIN" ]]; then
        run_solo_bench "iq4_solo_base_512k" "UD-IQ4_XS (${BASELINE_VER} 单流 512K 基线)" "$BASE_BENCH_BIN" "$IQ4_PACK" 524288 "512k-nvfp4" "$PLE_IQ4"
      fi
      run_solo_bench "iq4_solo_v20_512k" "UD-IQ4_XS (${DETECTED_VER} 单流 512K 零增量显存隔离核验)" "$BUILD_DIR/basalt-bench" "$IQ4_PACK" 524288 "512k-nvfp4" "$PLE_IQ4"
    fi
  fi

  if [[ "$WITH_Q5" -eq 1 && "$QUICK" -eq 0 && -f "$Q5_PACK" ]]; then
    PLE_Q5="$(resolve_ple_for_pack "$Q5_PACK")"
    if [[ -x "$BASE_ENG_BIN" ]]; then
      run_batch_identity_arm "q5_base_dflash2_int8" "UD-Q5_K_XL (${BASE_DESC} · DFlash2)" "$BASE_ENG_BIN" "$Q5_PACK" 2800 "int8" "fp32" "auto" "$PLE_Q5"
    fi
    run_batch_identity_arm "q5_v20_mtp_int8"     "UD-Q5_K_XL (${DETECTED_VER} 同二进制对照 · --drafter mtp)"            "$BUILD_DIR/basalt" "$Q5_PACK" 2800 "int8" "fp32" "mtp"  "$PLE_Q5"
    run_batch_identity_arm "q5_v20_dflash2_int8" "UD-Q5_K_XL (${DETECTED_VER} 原生单拍 16 行核 · DFlash2 int8+fp32)"   "$BUILD_DIR/basalt" "$Q5_PACK" 2800 "int8" "fp32" "auto" "$PLE_Q5"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Live HTTP *-dual Concurrent Workload Matrix, ov_active & Lifecycle
# ------------------------------------------------------------------------------
HTTP_JSONL="$WORK_DIR/http_dual_matrix.jsonl"
: > "$HTTP_JSONL"

run_dual_http_matrix() {
  local mode="$1"
  local expected_alias="$2"
  local pack="$3"
  local test_sleep="$4"
  local srv_log="$WORK_DIR/http_srv_${mode}.log"
  local cache_dir="$WORK_DIR/conv_cache_${mode}"
  mkdir -p "$cache_dir"

  [[ -f "$pack" ]] || return 0
  wait_vram_free "$MIN_FREE_MIB" >/dev/null

  local sleep_sec=0
  [[ "$test_sleep" -eq 1 ]] && sleep_sec=5

  echo "[Stage 3] Starting dual-slot HTTP server: mode=$mode idle_sleep=${sleep_sec}s port=$TEST_PORT..."
  setsid env BASALT_MODEL="$pack" \
    "$ROOT/run-qwen4.sh" --build "$BUILD_DIR" "$mode" \
    --port "$TEST_PORT" --request-lines --idle-sleep "$sleep_sec" \
    --conversation-cache-dir "$cache_dir" --conversation-cache-disk-mib 8192 \
    > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  "$PY" - "$TEST_PORT" "$mode" "$expected_alias" "$test_sleep" "$srv_log" "$cache_dir" >> "$HTTP_JSONL" <<'PYEOF'
import concurrent.futures
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
mode, expected_alias = sys.argv[2], sys.argv[3]
test_sleep = int(sys.argv[4])
srv_log = pathlib.Path(sys.argv[5])
cache_dir = pathlib.Path(sys.argv[6])
base = f"http://127.0.0.1:{port}"

def get_json(path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def post_json(path: str, body: dict, timeout: int = 300) -> tuple[int, dict]:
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
        raise SystemExit(f"HTTP {exc.code} on POST {path}: {err_body}") from None

props0 = get_json("/props")
total_slots = int(props0.get("total_slots", 0))
n_ctx = int(props0.get("default_generation_settings", {}).get("n_ctx", 0))
assert total_slots == 2, f"Expected total_slots=2 on {mode}, got {total_slots}"
assert n_ctx == 262144, f"Expected n_ctx=262144 on {mode}, got {n_ctx}"

models = get_json("/v1/models")
model_id = models["data"][0]["id"]
assert model_id == expected_alias, f"Alias mismatch: {model_id} != {expected_alias}"

RE_DONE = re.compile(r"\[server\]\s+s(\d+)\s+done\s+pp=\d+/\d+c.*?tg=(\d+)(?:\s+[\d.]+t/s)?(?:\s+acc=(\d+)%)?(?:\s+dl=([\d.]+))?")

def run_pair(prompt_a: str, prompt_b: str, temp_a: float, temp_b: float, max_tok: int = 384, delay_b: float = 0.0) -> tuple[float, str, int, int]:
    log_off = srv_log.stat().st_size if srv_log.exists() else 0

    def call_one(prompt: str, temp: float, seed: int, delay_s: float) -> int:
        if delay_s > 0:
            time.sleep(delay_s)
        st, resp = post_json("/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "seed": seed,
            "max_tokens": max_tok,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        assert st == 200
        txt = resp["choices"][0]["message"]["content"]
        assert txt and len(txt.strip()) > 0, "Empty completion returned"
        return int(resp.get("usage", {}).get("completion_tokens", 0))

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(call_one, prompt_a, temp_a, 42, 0.0)
        fb = ex.submit(call_one, prompt_b, temp_b, 43, delay_b)
        ca = fa.result()
        cb = fb.result()
    wall = time.monotonic() - t0
    agg_tps = (ca + cb) / wall if wall > 0 else 0.0

    time.sleep(0.15)
    seg = srv_log.read_text(encoding="utf-8", errors="replace")[log_off:] if srv_log.exists() else ""
    dls = []
    for m in RE_DONE.finditer(seg):
        slot_id, _, acc, dl = m.groups()
        if dl:
            dls.append(f"s{slot_id}:dl={dl}" + (f"/{acc}%" if acc else ""))
    return agg_tps, ", ".join(dls) if dls else f"{ca}+{cb}tok", ca, cb

# 3S: High-acceptance dual deterministic structured JSON schema array (avg ~15 rows/win -> tests native single-beat 9..16-row path)
struct_a = (
    "Emit a strict JSON array of 32 objects with keys `id` (1..32), `layer` (0..31), `kind` (\"GDN\" or \"QSA\"), "
    "and `dim` (2048), ordered by `id` ascending. Output raw JSON only."
)
struct_b = (
    "Emit a strict JSON array of 32 objects with keys `slot` (0..31), `tier` (\"VRAM\" or \"RAM\"), `hits` (slot * 16), "
    "and `pinned` (true), ordered by `slot` ascending. Output raw JSON only."
)
struct_tps, struct_dl, _, _ = run_pair(struct_a, struct_b, 0.0, 0.0, 384)

# 3A: Dual structured C++20 / JSON synthesis
code_a = (
    "Write a self-contained C++20 header implementing a lock-free ring buffer template `RingQueue<T, Capacity>` "
    "with `try_push`, `try_pop`, `size_approx`, cache-line alignment (`alignas(64)`), and static_assert power-of-two capacity. Output code only."
)
code_b = (
    "Write a self-contained C++20 header implementing an intrusive DoublyLinkedList<T> and an O(1) LRUCache<K, V> "
    "with `get`, `put`, `erase`, and deterministic eviction callbacks. Output code only."
)
code_tps, code_dl, _, _ = run_pair(code_a, code_b, 0.0, 0.0, 384)

# 3B: Dual technical conversation
conv_a = "Explain how CUDA Hopper/Ada warp-level asynchronous copies interact with shared-memory bank conflicts and register pressure in 4 concise sections."
conv_b = "Compare Linux io_uring direct I/O with mmap page-cache reads for random 4 KiB embedding lookups across NVMe queues in 4 concise sections."
conv_tps, conv_dl, _, _ = run_pair(conv_a, conv_b, 0.6, 0.6, 384)

# 3C: Asymmetric mixed workload (slot A deterministic structured C++20 + slot B open-ended architectural essay)
prose_b = "Discuss the historical evolution of speculative decoding, block verification trade-offs, and memory-bandwidth ceilings on desktop GPUs."
mix_tps, mix_dl, _, _ = run_pair(code_a, prose_b, 0.0, 0.8, 384)

# 3D: ov_active overlapped background ~12K-token prefill while partner slot decodes
blocks = []
salt = int(time.time())
for idx in range(52):
    h = hashlib.sha256(f"iter20-ov-{salt}-{idx}".encode("utf-8")).hexdigest()[:16]
    blocks.append(
        f"namespace ov_sec_{idx:03d} {{ constexpr uint64_t kTag = 0x{h}ULL; "
        f"inline uint64_t step(uint64_t x) noexcept {{ return (x ^ kTag) * 0x9e3779b97f4a7c15ULL + {idx * 37}ULL; }} }}\n" * 6
    )
long_prompt_b = (
    "Below is an uncached C++20 module archive:\n" + "".join(blocks) +
    "\nSummarize the hash-mixing pattern and write a 120-line C++20 benchmark harness exercising `ov_sec_000::step` through `ov_sec_015::step`."
)
def read_full_log() -> str:
    txt_l = srv_log.read_text(encoding="utf-8", errors="replace") if srv_log.exists() else ""
    m_e = re.search(r"\[server\]\s+engine log:\s*(\S+)", txt_l)
    if m_e:
        ep_l = pathlib.Path(m_e.group(1))
        if ep_l.exists():
            raw_e = ep_l.read_text(encoding="utf-8", errors="replace")
            lb = raw_e.rfind("basalt: system:")
            txt_l = txt_l + "\n" + (raw_e[lb:] if lb >= 0 else raw_e)
    return txt_l

ov_tps, ov_dl, ov_ca, ov_cb = run_pair(code_b, long_prompt_b, 0.0, 0.2, 448, delay_b=0.40)
m_ov_3d = list(re.finditer(r"overlapped prompt read:\s*(\d+)\s+windows.*?beside\s+(\d+)\s+chunk jobs", read_full_log()))
ov_extra = f", ov={m_ov_3d[-1].group(1)}w/{m_ov_3d[-1].group(2)}c" if m_ov_3d else ""
assert m_ov_3d, f"Expected overlapped prompt read (ov_active) on {mode}, but none logged"
ov_status = "PASS" if (ov_ca > 64 and ov_cb > 64 and bool(m_ov_3d)) else "FAIL"

# 3E: Live /v1/vram (resize if --vram-elastic is enabled; else verify clean HTTP 400 elastic-KV mutual-exclusion guard),
#     /v1/trim, and optional SLEEP -> WAKE
st_stat0 = get_json("/v1/status")
vram_elastic_on = bool((st_stat0.get("vram") or {}).get("elastic"))
if vram_elastic_on:
    st_v1, _ = post_json("/v1/vram", {"reserve_mib": 1024})
    st_v2, _ = post_json("/v1/vram", {"reserve_mib": None})
    assert st_v1 in (200, 202) and st_v2 in (200, 202), f"/v1/vram failed: {st_v1}/{st_v2}"
    vram_note = "vram=OK"
else:
    req_v = urllib.request.Request(
        base + "/v1/vram",
        data=json.dumps({"reserve_mib": 1024}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req_v, timeout=30) as r:
            raise SystemExit(f"Expected HTTP 400 on /v1/vram with elastic KV (kv-pool=true), got {r.status}")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        assert exc.code == 400 and "vram-elastic" in err_body, f"Unexpected /v1/vram error {exc.code}: {err_body}"
    vram_note = "vram-guard=400"
# Populate both dual slots with distinct >=8,192-token conversations (QfnRuntime::disk_min_tokens() == 8192)
# right before POST /v1/trim, keeping Step 3D's short-decode + delayed-12K ov_active test untouched.
def make_trim_prompt(tag: str) -> str:
    segs = []
    for idx in range(48):
        h = hashlib.sha256(f"iter20-trim-{tag}-{salt}-{idx}".encode("utf-8")).hexdigest()[:16]
        segs.append(
            f"namespace trim_{tag}_{idx:03d} {{ constexpr uint64_t kTag = 0x{h}ULL; "
            f"inline uint64_t mix(uint64_t x) noexcept {{ return (x ^ kTag) * 0x9e3779b97f4a7c15ULL + {idx * 41}ULL; }} }}\n" * 6
        )
    return (
        f"Archive {tag}:\n" + "".join(segs) +
        f"\nReply with a single C++20 static_assert line confirming `trim_{tag}_000::kTag != trim_{tag}_047::kTag`."
    )

run_pair(make_trim_prompt("slot_a"), make_trim_prompt("slot_b"), 0.0, 0.0, 32)

st_tr, _ = post_json("/v1/trim", {})
assert st_tr == 200, f"/v1/trim failed: {st_tr}"
conv_bcs = [p for p in cache_dir.glob("*.bcs") if re.fullmatch(r"[0-9a-f]{16}-[0-9a-f]{16}\.bcs", p.name)]
assert len(conv_bcs) >= 2, (
    f"Expected >=2 spilled top-level slot conversation .bcs files in {cache_dir} after /v1/trim, "
    f"found {len(conv_bcs)} (all .bcs={len(list(cache_dir.glob('*.bcs')))})"
)
# Reclaim tmpfs (/tmp) RAM immediately after verifying .bcs persistence so idle-sleep RAM checks and subsequent
# high-footprint modes (especially q5-dual on 64 GiB hosts) do not lose MemAvailable to multi-GiB .bcs snapshots.
for bcs_f in cache_dir.glob("*.bcs"):
    bcs_f.unlink(missing_ok=True)

life_note = f"{vram_note}+trim=OK"
if test_sleep == 1:
    slept = False
    ram_guarded = False
    for _ in range(30):
        time.sleep(0.5)
        pr = get_json("/props")
        st_s = get_json("/v1/status")
        if pr.get("is_sleeping") is True and st_s.get("asleep") is True:
            slept = True
            break
        cur_log = srv_log.read_text(encoding="utf-8", errors="replace") if srv_log.exists() else ""
        if "the model stays awake (RAM:" in cur_log:
            ram_guarded = True
            break
    assert slept or ram_guarded, "Dual-slot server did not enter idle-sleep (or RAM safety guard) within 15s"
    st_w, r_w = post_json("/v1/chat/completions", {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with READY after wake."}],
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    assert st_w == 200 and r_w["choices"][0]["message"]["content"].strip()
    life_note = f"{vram_note}+trim+sleep/wake=OK" if slept else f"{vram_note}+trim+sleep-ram-guard=OK"

full_log = read_full_log()

m_slots_all = list(re.finditer(r"expert cache\s+(\d+)\s+slots", full_log))
init_slots = int(m_slots_all[-1].group(1)) if m_slots_all else 0
m_df2 = re.search(r"dflash2:\s*5 layers.*?stores=(\d+)", full_log, re.IGNORECASE)
drafter_tag = f"dflash2 ({m_df2.group(1)}-store 16-row)" if m_df2 else ("dflash2" if "dflash2" in full_log.lower() else "mtp/other")
assert "dflash2" in full_log.lower(), f"Expected DFlash2 active on {mode}, check {srv_log}"
if not ov_extra:
    m_ov = list(re.finditer(r"overlapped prompt read:\s*(\d+)\s+windows.*?beside\s+(\d+)\s+chunk jobs", full_log))
    ov_extra = f", ov={m_ov[0].group(1)}w/{m_ov[0].group(2)}c" if m_ov else ""

print(json.dumps({
    "mode": mode,
    "init_slots": init_slots,
    "drafter": drafter_tag,
    "struct_struct_tps": round(struct_tps, 2),
    "struct_struct_dl": struct_dl,
    "code_code_tps": round(code_tps, 2),
    "code_code_dl": code_dl,
    "conv_conv_tps": round(conv_tps, 2),
    "conv_conv_dl": conv_dl,
    "mixed_tps": round(mix_tps, 2),
    "mixed_dl": mix_dl,
    "ov_status": ov_status,
    "ov_note": f"{ov_tps:.1f} t/s ({ov_dl}{ov_extra})",
    "lifecycle_status": f"PASS ({life_note})",
}))
PYEOF

  kill_active_server
  rm -rf -- "$cache_dir"
}

run_dual_sleep_wake_probe() {
  local pack="$1"
  local ple_src="$2"
  [[ -f "$pack" ]] || return 0
  wait_vram_free "$MIN_FREE_MIB" >/dev/null
  local srv_log="$WORK_DIR/http_srv_sleep_wake.log"
  local ple_args=()
  [[ -n "$ple_src" ]] && ple_args=(--ple-model "$ple_src" --ple-io direct --ple-row-cache 4194304)
  echo "[Stage 3F] Dedicated dual-slot DFlash2 SLEEP -> WAKE + post-wake concurrent decode probe..."
  setsid "$BUILD_DIR/basalt" serve "$pack" \
    --port "$TEST_PORT" --parallel 2 --kv-pool --kv int8 --max-context 262144 \
    --drafter auto --spec 8 "${ple_args[@]}" --mmap-experts --idle-sleep 3 --request-lines \
    > "$srv_log" 2>&1 &
  ACTIVE_SRV_PID=$!
  wait_http_ready "$TEST_PORT" "$srv_log"

  run_gate "Dual-slot 16-row DFlash2 SLEEP -> WAKE + post-wake concurrent decode" "$PY" - "$TEST_PORT" "$srv_log" <<'PYEOF'
import concurrent.futures, json, pathlib, re, sys, time, urllib.request

port, srv_log = int(sys.argv[1]), pathlib.Path(sys.argv[2])
base = f"http://127.0.0.1:{port}"
def get_json(p):
    with urllib.request.urlopen(base + p, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))
def post_json(p, b):
    req = urllib.request.Request(base + p, data=json.dumps(b).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, json.loads(r.read().decode("utf-8"))

props0 = get_json("/props")
assert int(props0.get("total_slots", 0)) == 2, f"Expected 2 slots, got {props0}"
mid = get_json("/v1/models")["data"][0]["id"]
st0, r0 = post_json("/v1/chat/completions", {
    "model": mid, "messages": [{"role": "user", "content": "Reply with PRE_SLEEP_OK."}],
    "temperature": 0.0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False},
})
assert st0 == 200 and r0["choices"][0]["message"]["content"].strip()

slept = False
sleep_vram = None
for _ in range(40):
    time.sleep(0.5)
    pr, st = get_json("/props"), get_json("/v1/status")
    if pr.get("is_sleeping") is True and st.get("asleep") is True:
        slept = True
        sleep_vram = ((st.get("machine") or {}).get("gpu") or {}).get("used_mib")
        break
assert slept, f"Dual-slot mmap server did not enter SLEEP within 20s; check {srv_log}"

t0 = time.monotonic()
def call(msg):
    return post_json("/v1/chat/completions", {
        "model": mid, "messages": [{"role": "user", "content": msg}],
        "temperature": 0.0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
    })
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    f1 = ex.submit(call, "Write a 6-line C++20 struct Point { int x, y; }; with operator==.")
    f2 = ex.submit(call, "Reply with POST_WAKE_OK and list 3 prime numbers.")
    s1, r1 = f1.result()
    s2, r2 = f2.result()
wake_wall = time.monotonic() - t0
assert s1 == 200 and r1["choices"][0]["message"]["content"].strip()
assert s2 == 200 and r2["choices"][0]["message"]["content"].strip()
assert get_json("/props").get("is_sleeping") is False
print(f"OK: dual-slot DFlash2 SLEEP (VRAM={sleep_vram} MiB) -> WAKE + 2-slot concurrent decode ({wake_wall:.2f}s)")
PYEOF

  kill_active_server
}

if [[ "$SKIP_HTTP" -eq 0 ]]; then
  run_dual_http_matrix "gsq-dual" "qwen4-35b-a3b-gsq-rco-iq3_xxs" "$GSQ_PACK" 1
  if [[ "$QUICK" -eq 0 ]]; then
    run_dual_http_matrix "iq4-dual" "qwen4-35b-a3b-ud-iq4_xs" "$IQ4_PACK" 0
    if [[ "$WITH_Q5" -eq 1 ]]; then
      run_dual_http_matrix "q5-dual" "qwen4-35b-a3b-ud-q5_k_xl" "$Q5_PACK" 0
    fi
  fi
  PLE_SW="$(resolve_ple_for_pack "$GSQ_PACK")"
  run_dual_sleep_wake_probe "$GSQ_PACK" "$PLE_SW"
fi

# ------------------------------------------------------------------------------
# Stage 4: Synthesize Final Markdown Report
# ------------------------------------------------------------------------------
synthesize_report "$WORK_DIR" "$OUT_MD" "$RUNNER"
echo "[Done] Iteration 20 verification suite completed cleanly -> $OUT_MD (raw logs: $WORK_DIR)"
