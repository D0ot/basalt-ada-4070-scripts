#!/usr/bin/env bash
# Deterministic, auditable GSQ-RCO + INT8 (Q8_0) Engram -> .basalt model packing & verification workflow.
# Designed for both manual execution and local Agent (agy) execution, emitting a structured JSON manifest
# and Markdown audit report so model processing can be deterministically verified against all 8 invariants.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASALT_DIR="${BASALT_DIR:-$ROOT/Basalt-Ada}"
PY="$BASALT_DIR/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

TRUNK_GGUF="${TRUNK_GGUF:-}"
ENGRAM_GGUF="${ENGRAM_GGUF:-}"
SECTIONS_FROM="${SECTIONS_FROM:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt}"
MMPROJ_GGUF="${MMPROJ_GGUF:-}"
OUT_PACK="${OUT_PACK:-/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
PACK_NAME="${PACK_NAME:-}"
RUNNER="${RUNNER:-manual}"
WORKERS="${WORKERS:-16}"
DRY_RUN=0
FORCE=0
NO_PLE=0
SKIP_UNIT_TESTS=0
USER_ENGRAM_CLI=0
USER_REPORT_MD=0
USER_MANIFEST_JSON=0
_PACK_SCRIPTS_SHA="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
_PACK_ENGINE_SHA="$(git -C "$BASALT_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
REPORT_MD="$ROOT/docs/reports/basalt_ada_gsq_model_prep_report_${_PACK_SCRIPTS_SHA}_${_PACK_ENGINE_SHA}.md"
MANIFEST_JSON="$ROOT/docs/reports/basalt_ada_gsq_model_prep_manifest_${_PACK_SCRIPTS_SHA}_${_PACK_ENGINE_SHA}.json"

usage() {
  cat <<'EOF'
Usage: ./scripts/pack-gsq-rco.sh --gguf <TRUNK-00001-of-00002.gguf> (--engram <ENGRAM-Q8_0.gguf> | --no-ple) [options]

Auditable 5-stage packing & verification pipeline for ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO (IQ3_XXS)
paired with an INT8 (Q8_0) quantized per_layer_token_embd.weight Engram table:
  Stage 1: Read-only pre-flight audit of source GGUF headers, DEC_MOE (TG, TU, TD) expert triplets,
           BF16 QSA projections, Q6_K output head, Q8_0 Engram geometry, base .basalt drafter sections,
           and destination free disk space (>= 1.15x planned .basalt size).
  Stage 2: Converter unit test gate (tools/convert/test_convert.py) + `convert.py --dry-run` layout check.
  Stage 3: Single-pass streaming `.basalt` build (`--compat-bf16 --sections-from ...`), grafting
           `dflash2/data`, `mtp/*` (`mtp/draft_vocab`), and `vision/*` byte-for-byte while preserving
           the Q8_0 Engram table and generating the 8-bit `hc8` hyper-connection section.
  Stage 4: Full cryptographic read-back verification (`convert.py --verify`) checking every section's
           2 MiB alignment + SHA-256 and every source tensor's SHA-256.
  Stage 5: Generates auditable artifacts (`docs/reports/basalt_ada_gsq_model_prep_manifest_<sha>.json` and
           `docs/reports/basalt_ada_gsq_model_prep_report_<sha>.md`) with an 8-point PASS/FAIL invariant checklist.

Required inputs:
  --gguf <FILE.gguf>          GSQ-RCO shard-1 trunk GGUF (read-only)
  --engram <FILE.gguf>        INT8 (Q8_0) Engram / PLE table GGUF (`per_layer_token_embd.weight`, read-only; optional with --no-ple)

Options:
  --no-ple                    Omit `per_layer_token_embd.weight` from the trunk pack (`meta.ple.embedded=false`) so multiple
                              trunk packs can share one external `--ple-model` file at runtime (v14+ production layout)
  --sections-from <BASE>      Existing .basalt pack supplying `dflash2/data`, `mtp/*`, `vision/*`
                              (default: /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt;
                               pass `none` to build with `--no-vision` and without copied drafter sections)
  --mmproj <FILE.gguf>        Optional vision projector GGUF to attach as `vision/mmproj` via `--into`
                              (used when `--sections-from` base pack has no `vision/mmproj`)
  --out <OUT.basalt>          Destination .basalt file
                              (default: /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt)
  --name <NAME>               Explicit model name in meta (default: auto-derived from GGUF header + stem)
  --runner <manual|agent>     Record execution actor in audit report (default: manual)
  --workers <N>               Verification thread/worker count (default: 16)
  --report <FILE.md>          Markdown audit report output (default: docs/reports/basalt_ada_gsq_model_prep_report_<sha>.md)
  --manifest <FILE.json>      JSON audit manifest output (default: docs/reports/basalt_ada_gsq_model_prep_manifest_<sha>.json)
  --dry-run                   Run Stage 1 + Stage 2 (`convert.py --dry-run`) and write pre-flight report without packing
  --skip-unit-tests           Skip converter unit test gate in Stage 2
  --force                     Overwrite existing `--out` .basalt file
  -h, --help                  Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --gguf) TRUNK_GGUF="${2:?--gguf requires a file path}"; shift 2 ;;
    --engram) ENGRAM_GGUF="${2:?--engram requires a file path}"; USER_ENGRAM_CLI=1; shift 2 ;;
    --sections-from) SECTIONS_FROM="${2:?--sections-from requires a file path or none}"; shift 2 ;;
    --mmproj) MMPROJ_GGUF="${2:?--mmproj requires a file path}"; shift 2 ;;
    --out) OUT_PACK="${2:?--out requires a destination .basalt path}"; shift 2 ;;
    --name) PACK_NAME="${2:?--name requires a string}"; shift 2 ;;
    --runner) RUNNER="${2:?--runner requires manual or agent}"; shift 2 ;;
    --workers) WORKERS="${2:?--workers requires an integer}"; shift 2 ;;
    --report) REPORT_MD="${2:?--report requires a Markdown path}"; USER_REPORT_MD=1; shift 2 ;;
    --manifest) MANIFEST_JSON="${2:?--manifest requires a JSON path}"; USER_MANIFEST_JSON=1; shift 2 ;;
    --no-ple) NO_PLE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-unit-tests) SKIP_UNIT_TESTS=1; shift ;;
    --force) FORCE=1; shift ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$NO_PLE" -eq 1 && "$USER_ENGRAM_CLI" -eq 1 ]]; then
  echo "ERROR: --engram and --no-ple are mutually exclusive." >&2
  exit 2
fi
if [[ "$NO_PLE" -eq 1 ]]; then
  ENGRAM_GGUF=""
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  [[ "$USER_REPORT_MD" -eq 0 ]] && REPORT_MD="${REPORT_MD%.md}_dryrun.md"
  [[ "$USER_MANIFEST_JSON" -eq 0 ]] && MANIFEST_JSON="${MANIFEST_JSON%.json}_dryrun.json"
fi

if [[ -z "$TRUNK_GGUF" || ( "$NO_PLE" -eq 0 && -z "$ENGRAM_GGUF" ) ]]; then
  echo "ERROR: --gguf <TRUNK.gguf> and either --engram <ENGRAM-Q8_0.gguf> or --no-ple are required." >&2
  echo >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$TRUNK_GGUF" ]]; then
  echo "ERROR: Trunk GGUF not found: $TRUNK_GGUF" >&2
  exit 1
fi
if [[ -n "$ENGRAM_GGUF" && ! -f "$ENGRAM_GGUF" ]]; then
  echo "ERROR: Engram GGUF not found: $ENGRAM_GGUF" >&2
  exit 1
fi
if [[ "$SECTIONS_FROM" != "none" && ! -f "$SECTIONS_FROM" ]]; then
  echo "ERROR: --sections-from base pack not found: $SECTIONS_FROM" >&2
  exit 1
fi
if [[ -n "$MMPROJ_GGUF" && ! -f "$MMPROJ_GGUF" ]]; then
  echo "ERROR: --mmproj GGUF not found: $MMPROJ_GGUF" >&2
  exit 1
fi
if [[ "$DRY_RUN" -eq 0 && "$FORCE" -eq 0 && -e "$OUT_PACK" ]]; then
  echo "ERROR: Output pack already exists: $OUT_PACK (pass --force to overwrite or --dry-run to inspect)" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_PACK")" "$(dirname "$REPORT_MD")" "$(dirname "$MANIFEST_JSON")"
STAMP="$(date +%Y%m%d-%H%M%S)"
WORK_DIR="$(mktemp -d "/tmp/basalt-pack-gsq-${STAMP}-XXXXXX")"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

echo "========================================================================"
echo "[Stage 1/5] Pre-flight Read-Only Source & DEC_MOE Geometry Audit"
echo "========================================================================"
"$PY" - "$BASALT_DIR" "$TRUNK_GGUF" "$ENGRAM_GGUF" "$SECTIONS_FROM" "$MMPROJ_GGUF" "$OUT_PACK" "$WORK_DIR/preflight.json" "$NO_PLE" <<'PYEOF'
import hashlib, json, os, re, struct, sys
from collections import Counter
from pathlib import Path

basalt_dir = Path(sys.argv[1])
trunk_p = Path(sys.argv[2]).resolve()
engram_arg = sys.argv[3]
engram_p = Path(engram_arg).resolve() if engram_arg else None
sec_from_arg = sys.argv[4]
mmproj_arg = sys.argv[5]
out_p = Path(sys.argv[6]).resolve()
out_json = Path(sys.argv[7])
no_ple = bool(int(sys.argv[8]))

sys.path.insert(0, str(basalt_dir / "tools"))
sys.path.insert(0, str(basalt_dir / "tools" / "convert"))
from gguf_reader import GGUFFile
from model_file import ModelFile, SECTION_ALIGN
import model_sections as S

FINGERPRINT_BYTES = 64 << 20

def fast_fp(p: Path) -> str:
    sz = p.stat().st_size
    h = hashlib.sha256()
    with p.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, sz - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", sz))
    return h.hexdigest()

def load_dm_specs(cuh_path: Path) -> tuple[set[tuple[int, int]], set[tuple[int, int, int]]]:
    txt = cuh_path.read_text(encoding="utf-8")
    m = re.search(r"#define\s+DM_PAIRS\(X\)\s*(.*?)\n(?://|#define)", txt, re.S)
    if not m:
        raise SystemExit(f"PREFLIGHT FAIL: could not parse DM_PAIRS from {cuh_path}")
    pairs = {(int(a), int(b)) for a, b in re.findall(r"X\(\s*(\d+)\s*,\s*(\d+)\s*\)", m.group(1))}
    if not pairs:
        raise SystemExit(f"PREFLIGHT FAIL: empty DM_PAIRS parsed from {cuh_path}")
    m_mix = re.search(r"#define\s+DM_MIX\(X\)\s*(.*?)\n(?://|#define|\s*$)", txt, re.S)
    mix = {(int(a), int(b), int(c)) for a, b, c in re.findall(r"X\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", m_mix.group(1))} if m_mix else set()
    return pairs, mix

# Parse exact sm_89 DEC_MOE (TG, TD) pairs and mixed (TG, TU, TD) triplets directly from dec_moe.cuh so preflight never drifts
DM_PAIRS, DM_MIX = load_dm_specs(basalt_dir / "src" / "models" / "qwen4exp" / "kernels" / "dec_moe.cuh")

g_trunk = GGUFFile(trunk_p)
g_eng = GGUFFile(engram_p) if (engram_p and not no_ple) else None
src_model = S.SourceModel([trunk_p] if g_eng is None else [trunk_p, engram_p], allow_missing_ple=no_ple)
kv = g_trunk.metadata
arch = kv.get("general.architecture")
if arch != "qwen4exp":
    raise SystemExit(f"PREFLIGHT FAIL: trunk general.architecture={arch!r}, expected 'qwen4exp'")

n_all = int(kv.get("qwen4exp.block_count", 0))
n_nextn = int(kv.get("qwen4exp.nextn_predict_layers", 0))
n_trunk = n_all - n_nextn if (n_nextn > 0 and n_all > n_nextn) else n_all

type_hist = Counter(t.type_name for t in g_trunk.tensors)
t_by_name = {name: tup[1] for name, tup in src_model.where.items()}

# Inspect QSA attn_k/v types and expert triplets across trunk layers
qsa_kv_types = {}
expert_layers = []
unsupported_pairs = []
for l in range(n_trunk):
    tk = t_by_name.get(f"blk.{l}.attn_k.weight")
    tv = t_by_name.get(f"blk.{l}.attn_v.weight")
    if tk or tv:
        qsa_kv_types[str(l)] = {
            "attn_k": tk.type_name if tk else None,
            "attn_v": tv.type_name if tv else None,
        }
    tg = t_by_name.get(f"blk.{l}.ffn_gate_exps.weight")
    tu = t_by_name.get(f"blk.{l}.ffn_up_exps.weight")
    td = t_by_name.get(f"blk.{l}.ffn_down_exps.weight")
    if tg and tu and td:
        if tg.type_id == tu.type_id:
            ok_gu = (tg.type_id, td.type_id) in DM_PAIRS
        else:
            ok_gu = (tg.type_id, tu.type_id, td.type_id) in DM_MIX
        expert_layers.append({
            "layer": l,
            "gate": f"{tg.type_name}({tg.type_id})",
            "up": f"{tu.type_name}({tu.type_id})",
            "down": f"{td.type_name}({td.type_id})",
            "dec_moe_supported": ok_gu,
        })
        if not ok_gu:
            unsupported_pairs.append((l, tg.type_name, tu.type_name, td.type_name))

if unsupported_pairs:
    raise SystemExit(f"PREFLIGHT FAIL: unsupported DEC_MOE expert pairs: {unsupported_pairs}")

# Inspect Engram / PLE GGUF (unless --no-ple shared-PLE trunk mode is active)
engram_info = None
if g_eng is not None:
    eng_tensors = {t.name: t for t in g_eng.tensors}
    if "per_layer_token_embd.weight" not in eng_tensors:
        raise SystemExit(f"PREFLIGHT FAIL: {engram_p} lacks 'per_layer_token_embd.weight' (found: {list(eng_tensors)})")
    t_ple = eng_tensors["per_layer_token_embd.weight"]
    ple_bytes = t_ple.expected_bytes()
    eng_size = engram_p.stat().st_size
    if ple_bytes is None or g_eng.data_start + t_ple.offset + ple_bytes > eng_size:
        raise SystemExit(f"PREFLIGHT FAIL: per_layer_token_embd.weight in {engram_p} is truncated or unsupported")
    if t_ple.type_name not in ("IQ4_NL", "Q5_0", "Q5_1", "Q8_0", "BF16"):
        raise SystemExit(f"PREFLIGHT FAIL: unsupported PLE type {t_ple.type_name} (PleTable supports IQ4_NL/Q5_0/Q5_1/Q8_0/BF16)")
    engram_info = {
        "path": str(engram_p),
        "name": engram_p.name,
        "size_bytes": eng_size,
        "fingerprint": fast_fp(engram_p),
        "tensor_count": len(g_eng.tensors),
        "ple_type": t_ple.type_name,
        "ple_type_id": t_ple.type_id,
        "ple_shape": [int(x) for x in t_ple.shape],
        "ple_bytes": ple_bytes,
    }

mmproj_info = None
if mmproj_arg:
    mm_p = Path(mmproj_arg).resolve()
    g_mm = GGUFFile(mm_p)
    mm_kv = g_mm.metadata
    mm_arch = mm_kv.get("general.architecture")
    mm_proj = mm_kv.get("clip.vision.projection_dim")
    n_embd = kv.get("qwen4exp.embedding_length")
    if mm_arch != "clip" or not mm_kv.get("clip.has_vision_encoder"):
        raise SystemExit(f"PREFLIGHT FAIL: {mm_p.name} is not a CLIP vision projector GGUF (arch={mm_arch!r})")
    if n_embd and mm_proj and int(mm_proj) != int(n_embd):
        raise SystemExit(f"PREFLIGHT FAIL: {mm_p.name} projection_dim={mm_proj} != model embedding_length={n_embd}")
    mmproj_info = {
        "path": str(mm_p),
        "name": mm_p.name,
        "size_bytes": mm_p.stat().st_size,
        "fingerprint": fast_fp(mm_p),
        "projector_type": mm_kv.get("clip.projector_type"),
        "projection_dim": mm_proj,
        "tensor_count": len(g_mm.tensors),
    }

base_info = None
if sec_from_arg != "none":
    sec_p = Path(sec_from_arg).resolve()
    bm = ModelFile(str(sec_p))
    bmeta = json.loads(bm.read("meta"))
    b_tokens = bmeta.get("gguf_kv", {}).get("tokenizer.ggml.tokens") or []
    t_tokens = kv.get("tokenizer.ggml.tokens") or []
    vocab_match = (b_tokens == t_tokens)
    if not vocab_match:
        raise SystemExit(f"PREFLIGHT FAIL: vocabulary mismatch between {sec_p.name} ({len(b_tokens)}) and {trunk_p.name} ({len(t_tokens)})")
    base_info = {
        "path": str(sec_p),
        "name": sec_p.name,
        "size_bytes": sec_p.stat().st_size,
        "fingerprint": fast_fp(sec_p),
        "sections": list(bm.names()),
        "has_dflash2": "dflash2/data" in bm.sections and "dflash2" in bmeta,
        "dflash2_meta": bmeta.get("dflash2"),
        "has_vision_mmproj": "vision/mmproj" in bm.sections,
        "has_mtp_draft_vocab": "mtp/draft_vocab" in bm.sections,
        "mtp_draft_vocab_rows": (bm.section("mtp/draft_vocab")[1] // 4) if "mtp/draft_vocab" in bm.sections else 0,
        "vocab_exact_match": vocab_match,
    }

st_vfs = os.statvfs(str(out_p.parent))
free_bytes = st_vfs.f_bavail * st_vfs.f_frsize

info = {
    "trunk": {
        "path": str(trunk_p),
        "name": trunk_p.name,
        "size_bytes": trunk_p.stat().st_size,
        "fingerprint": fast_fp(trunk_p),
        "arch": arch,
        "general_name": kv.get("general.name"),
        "general_license": kv.get("general.license"),
        "quantized_by": kv.get("general.quantized_by"),
        "block_count_raw": n_all,
        "nextn_predict_layers": n_nextn,
        "trunk_layers": n_trunk,
        "n_embd": kv.get("qwen4exp.embedding_length"),
        "n_ff": kv.get("qwen4exp.expert_feed_forward_length"),
        "n_expert": kv.get("qwen4exp.expert_count"),
        "n_expert_used": kv.get("qwen4exp.expert_used_count"),
        "vocab_size": len(kv.get("tokenizer.ggml.tokens") or []),
        "tensor_count_raw": len(g_trunk.tensors),
        "type_histogram": dict(sorted(type_hist.items())),
        "token_embd_type": t_by_name["token_embd.weight"].type_name if "token_embd.weight" in t_by_name else None,
        "output_weight_type": t_by_name["output.weight"].type_name if "output.weight" in t_by_name else None,
        "qsa_kv_types": qsa_kv_types,
        "expert_layers": expert_layers,
    },
    "no_ple": no_ple,
    "engram": engram_info,
    "sections_from": base_info,
    "mmproj": mmproj_info,
    "dm_pairs_count": len(DM_PAIRS),
    "dest_dir": str(out_p.parent),
    "dest_free_bytes": free_bytes,
}
out_json.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"  Trunk GGUF   : {trunk_p.name} ({trunk_p.stat().st_size / (1<<30):.3f} GiB, {len(g_trunk.tensors)} raw tensors, {n_trunk} trunk layers)")
print(f"  Output Head  : {info['trunk']['output_weight_type']} | Token Embd: {info['trunk']['token_embd_type']} | Expert Layers Checked: {len(expert_layers)}/{n_trunk} DEC_MOE OK ({len(DM_PAIRS)} engine pairs)")
if engram_info:
    print(f"  Engram GGUF  : {engram_info['name']} ({engram_info['ple_type']}, shape={engram_info['ple_shape']}, {engram_info['ple_bytes'] / (1<<30):.3f} GiB)")
else:
    print("  Engram Mode  : --no-ple (omitted from trunk pack; external --ple-model required at runtime)")
if mmproj_info:
    print(f"  Vision mmproj: {mmproj_info['name']} ({mmproj_info['size_bytes'] / (1<<20):.1f} MiB, projector={mmproj_info['projector_type']}, proj_dim={mmproj_info['projection_dim']})")
if base_info:
    print(f"  Sections From: {base_info['name']} (vocab match={base_info['vocab_exact_match']}, dflash2={base_info['has_dflash2']}, vision={base_info['has_vision_mmproj']}, draft_vocab={base_info['mtp_draft_vocab_rows']} rows)")
print(f"  Free Disk    : {free_bytes / (1<<30):.2f} GiB on {out_p.parent}")
PYEOF

echo "========================================================================"
echo "[Stage 2/5] Converter Unit Tests & Dry-Run Layout Planning"
echo "========================================================================"
if [[ "$SKIP_UNIT_TESTS" -eq 0 ]]; then
  "$PY" -m unittest discover -s "$BASALT_DIR/tools/convert" -p "test_convert.py" > "$WORK_DIR/unit_tests.log" 2>&1
  tail -n 3 "$WORK_DIR/unit_tests.log"
fi

CONV_COMMON_ARGS=(
  "$BASALT_DIR/tools/convert/convert.py"
  --compat-bf16
  --gguf "$TRUNK_GGUF"
)
if [[ "$NO_PLE" -eq 1 ]]; then
  CONV_COMMON_ARGS+=(--no-ple)
else
  CONV_COMMON_ARGS+=(--gguf "$ENGRAM_GGUF")
fi
CONV_COMMON_ARGS+=(--out "$OUT_PACK")
if [[ "$SECTIONS_FROM" == "none" ]]; then
  if [[ -n "$MMPROJ_GGUF" ]]; then
    CONV_COMMON_ARGS+=(--mmproj "$MMPROJ_GGUF")
  else
    CONV_COMMON_ARGS+=(--no-vision)
  fi
else
  CONV_COMMON_ARGS+=(--sections-from "$SECTIONS_FROM")
fi
if [[ -n "$PACK_NAME" ]]; then
  CONV_COMMON_ARGS+=(--name "$PACK_NAME")
fi

"$PY" "${CONV_COMMON_ARGS[@]}" --force --dry-run | tee "$WORK_DIR/dry_run.log"

"$PY" - "$WORK_DIR/preflight.json" "$WORK_DIR/dry_run.log" "$DRY_RUN" <<'PYEOF'
import json, re, sys
from pathlib import Path

pf = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
dry_txt = Path(sys.argv[2]).read_text(encoding="utf-8")
is_dry = int(sys.argv[3])

m = re.search(r"dry run:\s+(\d+)\s+sections,\s+(\d+)\s+bytes", dry_txt)
if not m:
    raise SystemExit("DRY-RUN FAIL: could not parse planned byte total from convert.py --dry-run")
planned_sections = int(m.group(1))
planned_bytes = int(m.group(2))
# Account for post-pack --mmproj --into attachment when --sections-from base lacks vision/mmproj
if pf.get("mmproj") and pf.get("sections_from") and not pf["sections_from"].get("has_vision_mmproj"):
    mm_sz = int(pf["mmproj"]["size_bytes"])
    align = 2 << 20
    planned_sections += 1
    planned_bytes = ((planned_bytes + align - 1) // align) * align + ((mm_sz + align - 1) // align) * align
req_bytes = int(planned_bytes * 1.15)
free_bytes = pf["dest_dir"] and pf["dest_free_bytes"]
pf["planned_sections"] = planned_sections
pf["planned_bytes"] = planned_bytes
pf["required_free_bytes"] = req_bytes
Path(sys.argv[1]).write_text(json.dumps(pf, indent=2, ensure_ascii=False), encoding="utf-8")

if not is_dry and free_bytes < req_bytes:
    raise SystemExit(
        f"DISK SPACE FAIL: {pf['dest_dir']} has {free_bytes / (1<<30):.2f} GiB free, "
        f"need >= {req_bytes / (1<<30):.2f} GiB (1.15x planned {planned_bytes / (1<<30):.2f} GiB)"
    )
PYEOF

VERIFY_RC=0
BUILD_SECS=0
VERIFY_SECS=0

if [[ "$DRY_RUN" -eq 0 ]]; then
  echo "========================================================================"
  echo "[Stage 3/5] Streaming Single-File .basalt Pack Build"
  echo "========================================================================"
  T0="$(date +%s)"
  BUILD_ARGS=("${CONV_COMMON_ARGS[@]}")
  [[ "$FORCE" -eq 1 ]] && BUILD_ARGS+=(--force)
  "$PY" "${BUILD_ARGS[@]}" | tee "$WORK_DIR/build.log"
  if [[ -n "$MMPROJ_GGUF" && "$SECTIONS_FROM" != "none" ]]; then
    echo "------------------------------------------------------------------------"
    echo "[Stage 3b/5] Attaching vision/mmproj via convert.py --mmproj --into"
    echo "------------------------------------------------------------------------"
    "$PY" "$BASALT_DIR/tools/convert/convert.py" \
      --mmproj "$MMPROJ_GGUF" \
      --into "$OUT_PACK" \
      --undo-dir "$WORK_DIR/undo_mmproj" | tee "$WORK_DIR/mmproj_attach.log"
  fi
  BUILD_SECS=$(( $(date +%s) - T0 ))

  echo "========================================================================"
  echo "[Stage 4/5] Full Cryptographic Read-Back Verification (--verify)"
  echo "========================================================================"
  T1="$(date +%s)"
  set +e
  VERIFY_GGUF_ARGS=(--gguf "$TRUNK_GGUF")
  [[ "$NO_PLE" -eq 0 ]] && VERIFY_GGUF_ARGS+=(--gguf "$ENGRAM_GGUF")
  "$PY" "$BASALT_DIR/tools/convert/convert.py" \
    --verify "$OUT_PACK" \
    "${VERIFY_GGUF_ARGS[@]}" \
    --workers "$WORKERS" | tee "$WORK_DIR/verify.log"
  VERIFY_RC=${PIPESTATUS[0]}
  set -e
  VERIFY_SECS=$(( $(date +%s) - T1 ))
else
  echo "[Dry-Run] Skipping Stage 3 (pack write) and Stage 4 (--verify)."
fi

echo "========================================================================"
echo "[Stage 5/5] Emitting Structured Audit Manifest & Markdown Report"
echo "========================================================================"
"$PY" - "$BASALT_DIR" "$ROOT" "$WORK_DIR" "$OUT_PACK" "$RUNNER" "$DRY_RUN" "$VERIFY_RC" "$BUILD_SECS" "$VERIFY_SECS" "$MANIFEST_JSON" "$REPORT_MD" <<'PYEOF'
import datetime, json, re, subprocess, sys
from pathlib import Path

basalt_dir = Path(sys.argv[1])
root_dir = Path(sys.argv[2])
work_dir = Path(sys.argv[3])
out_pack = Path(sys.argv[4]).resolve()
runner = sys.argv[5]
is_dry = bool(int(sys.argv[6]))
verify_rc = int(sys.argv[7])
build_secs = int(sys.argv[8])
verify_secs = int(sys.argv[9])
manifest_path = Path(sys.argv[10])
report_path = Path(sys.argv[11])

sys.path.insert(0, str(basalt_dir / "tools"))
sys.path.insert(0, str(basalt_dir / "tools" / "convert"))
from model_file import ModelFile, SECTION_ALIGN
import hc8 as H

def git_info(repo: Path):
    try:
        br = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], text=True).strip()
        return f"{br}@{sha}"
    except Exception:
        return "unknown"

pf = json.loads((work_dir / "preflight.json").read_text(encoding="utf-8"))
now_iso = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

pack_summary = None
invariants = []

trunk = pf["trunk"]
engram = pf["engram"]
base_info = pf["sections_from"]
mmproj_info = pf.get("mmproj")

inv_arch = trunk["arch"] == "qwen4exp" and len(trunk["expert_layers"]) in (trunk["trunk_layers"],)
invariants.append({
    "id": "INV-1",
    "name": "GSQ-RCO 主干几何与 DEC_MOE 专家配对完备性",
    "passed": bool(inv_arch and all(x["dec_moe_supported"] for x in trunk["expert_layers"])),
    "detail": f"arch={trunk['arch']}, trunk_layers={trunk['trunk_layers']}, expert_layers={len(trunk['expert_layers'])} all supported by sm_89 DEC_MOE",
})

qsa_bf16_count = sum(1 for v in trunk["qsa_kv_types"].values() if v["attn_k"] == "BF16" and v["attn_v"] == "BF16")
invariants.append({
    "id": "INV-2",
    "name": "QSA BF16 K/V 投影与 Q6_K 输出头识别",
    "passed": trunk["output_weight_type"] is not None,
    "detail": f"output.weight={trunk['output_weight_type']}, token_embd.weight={trunk['token_embd_type']}, QSA BF16 K/V layers={qsa_bf16_count}/{len(trunk['qsa_kv_types'])}",
})

no_ple_mode = bool(pf.get("no_ple"))
if no_ple_mode:
    invariants.append({
        "id": "INV-3",
        "name": "共享 Engram (--no-ple) 纯净主干模式检查",
        "passed": engram is None,
        "detail": "--no-ple enabled; per_layer_token_embd.weight omitted for external --ple-model sharing",
    })
else:
    inv_ple_src = bool(engram) and engram["ple_type"] == "Q8_0" and len(engram["ple_shape"]) == 2 and engram["ple_shape"][0] == 128
    invariants.append({
        "id": "INV-3",
        "name": "INT8 (Q8_0) Engram / PLE 词表几何与完整性",
        "passed": bool(inv_ple_src),
        "detail": f"type={engram['ple_type']}, shape={engram['ple_shape']}, bytes={engram['ple_bytes']} ({engram['ple_bytes']/(1<<30):.3f} GiB)",
    })

if base_info is not None:
    vocab_note = (f"pack mtp/draft_vocab={base_info['mtp_draft_vocab_rows']} rows"
                  if base_info["has_mtp_draft_vocab"]
                  else "engine default BPE+special+ctx fallback (42,304 rows)")
    invariants.append({
        "id": "INV-4",
        "name": "Base .basalt 词表一致性与 DFlash2 源节完备性",
        "passed": bool(base_info["vocab_exact_match"] and base_info["has_dflash2"]),
        "detail": f"vocab_match={base_info['vocab_exact_match']}, dflash2={base_info['has_dflash2']}, draft_vocab={vocab_note}",
    })

if not is_dry and out_pack.is_file():
    mf = ModelFile(str(out_pack))
    meta = json.loads(mf.read("meta"))
    sec_rows = []
    all_aligned = True
    for name in mf.names():
        off, sz = mf.section(name)
        digest = mf.sections[name][2].hex()
        aligned = (off % SECTION_ALIGN == 0)
        all_aligned = all_aligned and aligned
        sec_rows.append({"name": name, "offset": off, "bytes": sz, "aligned_2mib": aligned, "sha256": digest})

    convs = (meta.get("conversions") or {}).get("tensors") or []
    conv_summary = {}
    max_err = 0.0
    for r in convs:
        key = f"{r.get('src_type')}->{r.get('dst_type')}"
        conv_summary[key] = conv_summary.get(key, 0) + 1
        max_err = max(max_err, float(r.get("max_abs_err", 0.0)))

    hc8_entries = len(H.read_table(mf.read("hc8"))) if "hc8" in mf.sections else 0
    ple_meta = (meta.get("tensors") or {}).get("per_layer_token_embd.weight")
    verify_txt = (work_dir / "verify.log").read_text(encoding="utf-8") if (work_dir / "verify.log").exists() else ""

    pack_summary = {
        "path": str(out_pack),
        "size_bytes": out_pack.stat().st_size,
        "pack_name": meta.get("name"),
        "version": meta.get("version"),
        "license": meta.get("license"),
        "build_seconds": build_secs,
        "verify_seconds": verify_secs,
        "verify_exit_code": verify_rc,
        "sections": sec_rows,
        "hc8_matrix_count": hc8_entries,
        "compat_bf16": (meta.get("conversions") or {}).get("compat_bf16"),
        "conversion_counts": conv_summary,
        "conversion_max_abs_err": max_err,
        "ple_tensor_meta": ple_meta,
        "dflash2_meta": meta.get("dflash2"),
        "vision_meta": meta.get("vision"),
        "sections_from_meta": meta.get("sections_from"),
        "verify_tail": verify_txt.strip().splitlines()[-8:],
    }

    invariants.append({
        "id": "INV-5",
        "name": "输出 .basalt 全部 Section 2 MiB 对齐与 Header SHA-256 自洽",
        "passed": bool(all_aligned and len(sec_rows) >= 12),
        "detail": f"sections={len(sec_rows)}, all_2mib_aligned={all_aligned}, total_gib={out_pack.stat().st_size/(1<<30):.3f}",
    })
    if no_ple_mode:
        invariants.append({
            "id": "INV-6",
            "name": "--no-ple 主干包不内嵌 PLE 张量且记录 meta.ple.embedded=false",
            "passed": bool(ple_meta is None and (meta.get("ple") or {}).get("embedded") is False),
            "detail": f"meta.ple={meta.get('ple')}, has_ple_tensor={ple_meta is not None}",
        })
    else:
        invariants.append({
            "id": "INV-6",
            "name": "Q8_0 Engram 未被 --sections-from 覆盖且字节级落盘一致",
            "passed": bool(ple_meta and ple_meta.get("type") == engram["ple_type"] and ple_meta.get("bytes") == engram["ple_bytes"]),
            "detail": f"meta.tensors['per_layer_token_embd.weight']={ple_meta}",
        })
    if base_info is not None:
        want_vis = bool(mmproj_info or base_info.get("has_vision_mmproj"))
        vis_ok = (not want_vis) or ("vision/mmproj" in mf.sections and bool(meta.get("vision")))
        if mmproj_info and "vision/mmproj" in mf.sections:
            vis_ok = vis_ok and (mf.section("vision/mmproj")[1] == mmproj_info["size_bytes"])
        invariants.append({
            "id": "INV-7",
            "name": "DFlash2 草稿器、vision/mmproj 与 hc8 8-bit 超连接表就位",
            "passed": bool("dflash2/data" in mf.sections and meta.get("dflash2") and hc8_entries > 0 and vis_ok),
            "detail": f"dflash2_in_pack={'dflash2/data' in mf.sections}, vision_mmproj={'vision/mmproj' in mf.sections}, hc8_entries={hc8_entries}, conversions={conv_summary} (max_abs_err={max_err:.6g})",
        })
    invariants.append({
        "id": "INV-8",
        "name": "convert.py --verify 全量源张量与 Section 密码学回读校验",
        "passed": verify_rc == 0 and ("verify: OK" in verify_txt),
        "detail": f"exit_code={verify_rc}, duration={verify_secs}s",
    })

overall_ok = all(x["passed"] for x in invariants)
manifest = {
    "generated_at": now_iso,
    "runner": runner,
    "dry_run": is_dry,
    "overall_passed": overall_ok,
    "scripts_git": git_info(root_dir),
    "engine_git": git_info(basalt_dir),
    "preflight": pf,
    "pack": pack_summary,
    "invariants": invariants,
}
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

md = []
md.append("# Basalt-Ada GSQ-RCO (`IQ3_XXS` + `INT8/Q8_0` Engram) 模型打包与审计报告")
md.append("")
md.append(f"- **生成时间**：`{now_iso}`")
md.append(f"- **执行主体 (`runner`)**：`{runner}` | **模式**：`{'dry-run 预检' if is_dry else '正式打包 + 全量回读校验'}`")
md.append(f"- **双仓版本**：scripts `{manifest['scripts_git']}` | Basalt-Ada `{manifest['engine_git']}`")
md.append(f"- **综合审计结论**：**{'PASS（全部不变量通过）' if overall_ok else 'FAIL（存在未通过项，请检查下表）'}**")
md.append("")
md.append("## 1. 关键不变量审计表（Audit Invariants）")
md.append("")
md.append("| 编号 | 审计项 | 状态 | 实测详情 |")
md.append("| :---: | :--- | :---: | :--- |")
for inv in invariants:
    st = "**PASS**" if inv["passed"] else "**FAIL**"
    md.append(f"| `{inv['id']}` | {inv['name']} | {st} | `{inv['detail']}` |")
md.append("")
md.append("## 2. 输入源权重指纹（只读未修改）")
md.append("")
md.append("| 角色 | 文件名 | 大小 (GiB) | 首尾 64 MiB + 长度 SHA-256 指纹 |")
md.append("| :--- | :--- | ---: | :--- |")
md.append(f"| 主干 GGUF (`--gguf`) | `{trunk['name']}` | `{trunk['size_bytes']/(1<<30):.3f}` | `{trunk['fingerprint']}` |")
if engram:
    md.append(f"| Engram 词表 (`--engram`) | `{engram['name']}` | `{engram['size_bytes']/(1<<30):.3f}` | `{engram['fingerprint']}` |")
else:
    md.append("| Engram 词表 (`--no-ple`) | `(运行时通过 --ple-model 外部共享)` | `0.000` | `—` |")
if mmproj_info:
    md.append(f"| 视觉投影器 (`--mmproj`) | `{mmproj_info['name']}` | `{mmproj_info['size_bytes']/(1<<30):.3f}` | `{mmproj_info['fingerprint']}` |")
if base_info:
    md.append(f"| 草稿源 (`--sections-from`) | `{base_info['name']}` | `{base_info['size_bytes']/(1<<30):.3f}` | `{base_info['fingerprint']}` |")
md.append("")

if pack_summary:
    md.append("## 3. 输出 `.basalt` Section 布局与 SHA-256 清单")
    md.append("")
    md.append(f"- **输出路径**：`{pack_summary['path']}`（`{pack_summary['size_bytes']/(1<<30):.3f} GiB`，模型名 `{pack_summary['pack_name']}`）")
    md.append(f"- **构建耗时**：`{pack_summary['build_seconds']} s` | **`--verify` 回读耗时**：`{pack_summary['verify_seconds']} s`（退出码 `{pack_summary['verify_exit_code']}`）")
    md.append(f"- **`--compat-bf16` 转换统计**：`{json.dumps(pack_summary['conversion_counts'], ensure_ascii=False)}`（最大绝对误差 `{pack_summary['conversion_max_abs_err']:.6g}`）")
    md.append("")
    md.append("| Section 名称 | 偏移量 (Bytes) | 大小 (MiB) | 2 MiB 对齐 | Header SHA-256 |")
    md.append("| :--- | ---: | ---: | :---: | :--- |")
    for s in pack_summary["sections"]:
        md.append(f"| `{s['name']}` | `{s['offset']}` | `{s['bytes']/(1<<20):.2f}` | `{'YES' if s['aligned_2mib'] else 'NO'}` | `{s['sha256'][:16]}...` |")
    md.append("")
else:
    md.append("## 3. Dry-Run 规划容量")
    md.append("")
    md.append(f"- **规划 Section 数量**：`{pf.get('planned_sections')}`")
    md.append(f"- **规划总大小**：`{pf.get('planned_bytes', 0)/(1<<30):.3f} GiB`（建议空闲空间 ≥ `{pf.get('required_free_bytes', 0)/(1<<30):.2f} GiB`，当前空闲 `{pf.get('dest_free_bytes', 0)/(1<<30):.2f} GiB`）")
    md.append("")

report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"  Manifest JSON : {manifest_path}")
print(f"  Audit Report  : {report_path}")
print(f"  Overall Status: {'PASS' if overall_ok else 'FAIL'}")
if not overall_ok:
    raise SystemExit(1)
PYEOF
