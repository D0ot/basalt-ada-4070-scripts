#!/usr/bin/env python3
"""
Standalone Capability & Historical Backtracking Anti-Regression Suite for Basalt-Ada (Qwen4-35B-A3B).

Closes two critical engineering blind spots:
  (A) Forward Silent-Degradation Guard: Ensures low-level CUDA optimizations (Tensor-Core reordering,
      FTZ q8_1 fusion, cp.async pipelines) and lossy KV/Indexer compression (--kv nvfp4 --qsa-idx fp8)
      never degrade reasoning, C++20 code generation, multi-hop state tracking, or 512K recall.
  (B) Historical / Upstream Anchor Backtracking (--ref-engine): Compares the current build directly
      against pristine upstream Basalt-Ada (commit 620095845f86, 0 patches) or any historical build
      (v10..v14) via full-vocabulary float32 log-prob KL-divergence (`score_top=0`) and greedy token
      identity (`tools/greedy_identity.py`), proving development never drifted on a flawed foundation.

Four orthogonal capability defense stages:
  Stage 1 - Greedy Token, Batch, Speculative T-Width, .bcs Snapshot & Cross-Version Identity:
            (1A) Basalt-Ada/tools/batch_identity.py (batch=1 vs batch=2 alone vs batch=2 concurrent)
                 under --kv int8 --qsa-idx fp8 at temperature=0 (batch windows support int8/fp16/nvfp4 KV).
            (1B) Speculative window invariance (--spec 0 pure AR vs --spec 8 multi-token verify)
                 and disk .bcs (format=36, nvfp4+fp8) park -> cold-restart -> reload greedy equivalence
                 with strict RESUME >= 8400 & log restore assertion.
            (1C) [When --ref-engine is passed] Basalt-Ada/tools/greedy_identity.py comparing REF_ENGINE
                 (e.g. pristine upstream 620095845f86) vs current ENGINE at pinned --expert-cache.
  Stage 2 - Pinned-Slot Full-Vocabulary Teacher-Forced PPL & Exact KL-Divergence Matrix (`score_top=0`):
            Uses basalt --serve --ppl-out with `score=<pos> score_top=0 ppl_t=1` over the non-repeating
            evaluation stream (prefill.ids[:5418] + tokenized docs) with pinned --expert-cache and --adapt-swaps 0
            across Band A (pos 4096..4607) and Band B (pos 14336..14847, deep sparse Top-512 QSA).
            Audits:
              * [When --ref-engine is passed] Pristine REF_ENGINE (int8 or fp16) vs current int8+fp32
                (isolating patches 0001..0017!) AND vs current nvfp4+fp32 / nvfp4+fp8 (cumulative 0001..0021 drift!)
              * nvfp4 + fp32 (production 512K default) vs int8 + fp32 (exact full-vocab Forward/Reverse KLD, TV, delta-PPL, Top-1%)
              * nvfp4 + fp8 & rotated nvfp4_rot=1 ablations (verifying unrotated QAT prior & FP8 indexer drift on real logits)
              * IEEE native_mmvq (BASALT_DTC_MASK=0 BASALT_HC8_ATTN_Q8=0) vs default dense_tc + FTZ q8_1
              * Optional external independent llama.cpp .kld base via tools/ppl_gate.py (--kld-base)
  Stage 3 - Executable C++20 Unit-Test + 32K/64K Multi-Hop State-Ledger + <tool_call> Same-Seed A/B:
            Runs tests/eval-relaxed-drafting.py at strict lossless --rds 0.0 across identical seeds on
            <tier> (int8+fp32) vs <tier>-nvfp4 (nvfp4+fp32), compiling generated C++20 with g++ -std=c++20 -O2.
  Stage 4 - 64K -> 192K -> 384K -> 490K Full-512K Extreme-Sparsity (0.39% Top-512) 3-Needle & Synthesis:
            Runs tests/bench-longctx.py on <tier>-512k up to ~501K tokens, requiring 3/3 exact sentinels
            at every depth step with zero context overflow or OOM.

Usage:
  chmod +x tests/test-capability-guard.py
  ./tests/test-capability-guard.py --self-test
  ./tests/test-capability-guard.py --build v20 --tier gsq
  ./tests/test-capability-guard.py --build v20 --tier gsq --quick
  # Historical backtracking against pristine upstream 620095845f86 on an embedded-PLE IQ4 pack:
  ./tests/test-capability-guard.py --build v16 --tier iq4 \
    --ref-engine Basalt-Ada/build-v0-upstream/basalt \
    --ref-model /mnt/storage/doot/models/basalt/tmp_iq4_embedded_q8ple.basalt \
    --ref-embedded-ple --skip-stage3 --skip-stage4
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # Fast vectorized path for 248,320-vocab float32 log-prob rows
except ImportError:
    np = None  # Pure-Python fallback remains supported


DEFAULT_PINNED_SLOTS: Dict[str, int] = {
    "gsq": 5000,
    "iq4": 4000,
    "q5": 2800,
}

TIER_ALIASES: Dict[str, str] = {
    "gsq": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
    "iq4": "qwen4-35b-a3b-ud-iq4_xs",
    "q5": "qwen4-35b-a3b-ud-q5_k_xl",
}


@dataclass
class GateVerdict:
    stage: str
    name: str
    passed: bool
    detail: str
    duration_s: float = 0.0


@dataclass
class BandDiffMetrics:
    arm: str
    ref_arm: str
    band_label: str
    first_pos: int
    rows: int
    n_vocab: int
    ppl_ref: float
    ppl_arm: float
    delta_ppl: float
    ln_ppl_ratio: float
    kld_fwd_mean: float
    kld_fwd_median: float
    kld_fwd_p99: float
    kld_fwd_max: float
    kld_rev_mean: float
    tv_mean: float
    top1_agree_pct: float
    mean_abs_dlogp_top1: float
    max_abs_dnll: float
    nonfinite_rows: int
    passed: bool
    threshold_note: str
    enforced: bool = True


_ACTIVE_PGIDS: set[int] = set()


def _register_proc(p: subprocess.Popen[Any]) -> None:
    try:
        _ACTIVE_PGIDS.add(os.getpgid(p.pid))
    except ProcessLookupError:
        pass


def _stop_proc(p: Optional[subprocess.Popen[Any]], timeout_s: float = 25.0) -> None:
    if p is None:
        return
    pgid: Optional[int] = None
    try:
        pgid = os.getpgid(p.pid)
    except ProcessLookupError:
        pass
    if p.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                p.terminate()
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    p.kill()
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
    if pgid is not None:
        _ACTIVE_PGIDS.discard(pgid)


def _cleanup_all_procs() -> None:
    for pgid in list(_ACTIVE_PGIDS):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            _ACTIVE_PGIDS.discard(pgid)


atexit.register(_cleanup_all_procs)


def resolve_root_dir(explicit_root: str) -> Path:
    if explicit_root:
        p = Path(explicit_root).expanduser().resolve()
        if (p / "run-qwen4.sh").is_file():
            return p
        raise FileNotFoundError(f"--root {p} does not contain run-qwen4.sh")

    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent,
        here.parent,
        Path.cwd(),
        Path("/home/doot/repo/basalt-ada"),
    ]
    for c in candidates:
        if (c / "run-qwen4.sh").is_file() and (c / "Basalt-Ada").is_dir():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate basalt-ada workspace root (containing run-qwen4.sh and Basalt-Ada/). Pass --root DIR."
    )


def resolve_python(basalt_dir: Path) -> str:
    venv_py = basalt_dir / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable or "python3"


def resolve_engine_bin(basalt_dir: Path, build_sel: str) -> Path:
    raw = Path(build_sel).expanduser()
    if raw.is_file() and os.access(raw, os.X_OK):
        return raw.resolve()
    if raw.is_dir() and (raw / "basalt").is_file():
        return (raw / "basalt").resolve()

    sel = build_sel.strip()
    if sel.startswith("iter/"):
        sel = sel[len("iter/"):]
    if sel == "bin":
        cand = basalt_dir / "bin" / "basalt"
    elif sel.startswith("build-"):
        cand = basalt_dir / sel / "basalt"
    elif sel.isdigit():
        cand = basalt_dir / f"build-v{sel}" / "basalt"
    elif sel.startswith("v"):
        cand = basalt_dir / f"build-{sel}" / "basalt"
    else:
        cand = basalt_dir / sel / "basalt"
    if not (cand.is_file() and os.access(cand, os.X_OK)):
        raise FileNotFoundError(f"Engine binary not found or not executable: {cand}")
    return cand.resolve()


def load_tier_paths(root_dir: Path, tier: str) -> Tuple[Path, Optional[Path]]:
    cfg_256 = root_dir / "configs" / f"qwen4-{tier}-256k.json"
    if not cfg_256.is_file():
        raise FileNotFoundError(f"Missing config: {cfg_256}")
    data = json.loads(cfg_256.read_text(encoding="utf-8"))
    m = data["models"][0]
    model_str = os.environ.get("BASALT_MODEL") or m["model"]
    ple_env = os.environ.get("BASALT_PLE_MODEL", "")
    if ple_env == "self":
        ple_path: Optional[Path] = None
    elif ple_env:
        ple_path = Path(ple_env).expanduser().resolve()
    elif m.get("ple-model"):
        ple_path = Path(m["ple-model"]).expanduser().resolve()
    else:
        ple_path = None
    return Path(model_str).expanduser().resolve(), ple_path


def _cuda_libdir_from_root(root: Path) -> str:
    arch = os.uname().machine if hasattr(os, "uname") else "x86_64"
    for rel in ("lib64", f"targets/{arch}-linux/lib", f"lib/{arch}-linux-gnu", "lib"):
        cand = root / rel
        if cand.is_dir():
            return str(cand)
    return ""


def detect_cuda_lib64() -> str:
    cuda_root = os.environ.get("CUDA_ROOT", "").strip() or os.environ.get("CUDA_HOME", "").strip()
    if cuda_root:
        found = _cuda_libdir_from_root(Path(cuda_root))
        return found
    for root_str in ("/opt/cuda", "/usr/local/cuda"):
        found = _cuda_libdir_from_root(Path(root_str))
        if found:
            return found
    nvcc = shutil.which("nvcc")
    if nvcc:
        found = _cuda_libdir_from_root(Path(nvcc).resolve().parent.parent)
        if found:
            return found
    return ""


def cuda_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    ld = env.get("LD_LIBRARY_PATH", "")
    cuda_lib = detect_cuda_lib64()
    if cuda_lib:
        env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{ld}" if ld else cuda_lib
    if extra_env:
        env.update(extra_env)
    return env


def load_eval_stream(basalt_dir: Path, model_path: Optional[Path] = None, min_tokens: int = 15000) -> Tuple[List[int], str]:
    """
    Builds a deterministic >=min_tokens evaluation token stream whose `mid_4k` (4096..4607) AND `deep_14k`
    (14336..14847) bands are both non-repeating real text.

    Note: `Basalt-Ada/data/bench/prefill.ids` repeats its first 5,418 tokens 3x for prefill speed benchmarking,
    which makes pos 14336..14847 trivial verbatim copy-paste (PPL ~1.0003). To keep `mid_4k` reproducible with
    `prefill.ids` while giving `deep_14k` genuine unseen technical prose (true 14.3% sparse QSA recall), we keep
    the unique 5,418-token prefix of `prefill.ids` and append natural Markdown docs tokenized by `model_path`'s
    embedded tokenizer when available.
    """
    ids_file = basalt_dir / "data" / "bench" / "prefill.ids"
    if not ids_file.is_file():
        raise FileNotFoundError(f"Missing evaluation token stream: {ids_file}")
    best: List[int] = []
    for line in ids_file.read_text(encoding="utf-8").splitlines():
        toks = [int(x.strip()) for x in line.split(",") if x.strip()]
        if len(toks) > len(best):
            best = toks
    if len(best) < min_tokens:
        raise RuntimeError(f"Expected >={min_tokens} tokens in {ids_file}, found {len(best)}")

    # Detect exact repeat period in prefill.ids (5,418 in Qwen4 bench fixture)
    unique_prefix_len = len(best)
    for period in range(512, min(len(best) // 2, 10000)):
        if best[:32] == best[period : period + 32]:
            unique_prefix_len = period
            break

    if model_path is not None and unique_prefix_len < min_tokens:
        try:
            tools_dir = str(basalt_dir / "tools")
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            from model_file import ModelFile  # type: ignore
            import tokenizer as st_tok  # type: ignore

            mf = ModelFile(str(model_path), versions=(1, 2))
            if "tokenizer/vocab.json" in mf.sections and "tokenizer/merges.txt" in mf.sections:
                vocab = json.loads(mf.read("tokenizer/vocab.json").decode("utf-8"))
                tokens = [""] * len(vocab)
                for t_str, idx in vocab.items():
                    tokens[idx] = t_str
                merges = mf.read("tokenizer/merges.txt").decode("utf-8").split("\n")
                ttypes = json.loads(mf.read("tokenizer/token_type.json").decode("utf-8")) if "tokenizer/token_type.json" in mf.sections else None
                pre = "qwen35"
                if "tokenizer/tokenizer.json" in mf.sections:
                    pre = json.loads(mf.read("tokenizer/tokenizer.json").decode("utf-8")).get("pre", "qwen35")
                tk = st_tok.Tokenizer(tokens, merges, ttypes, pre=pre)

                out = list(best[:unique_prefix_len])
                docs_dir = basalt_dir / "docs"
                for md_file in sorted(docs_dir.rglob("*.md")):
                    if len(out) >= min_tokens + 2048:
                        break
                    txt = md_file.read_text(encoding="utf-8", errors="ignore")
                    if txt.strip():
                        out.extend(tk.encode("\n\n" + txt))
                if len(out) >= min_tokens:
                    return out, f"prefill.ids[:{unique_prefix_len}] + Basalt-Ada/docs/*.md (non-repeating, {len(out)} toks)"
        except Exception:
            pass

    return best, f"prefill.ids ({len(best)} toks, repeat_period={unique_prefix_len})"


class RawServeSession:
    """Drives `basalt --serve` directly over stdin/stdout line protocol."""

    def __init__(self, cmd: Sequence[str], log_path: Path, env: Optional[Dict[str, str]] = None, timeout_s: float = 240.0):
        self.log_path = log_path
        self.last_resume = 0
        self._log_fh = log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_fh,
            text=True,
            bufsize=1,
            env=cuda_env(env),
            preexec_fn=os.setsid,
        )
        _register_proc(self.proc)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log_fh.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1600:]
                raise RuntimeError(f"basalt --serve exited before READY (rc={self.proc.returncode}):\n{tail}")
            assert self.proc.stdout is not None
            line = self.proc.stdout.readline()
            if line.startswith("READY"):
                return
        self.close()
        raise TimeoutError(f"basalt --serve timed out waiting for READY (see {log_path})")

    def gen_tokens(self, max_new: int, ids: Sequence[int], kv_opts: str = "") -> List[int]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.last_resume = 0
        opt_part = f" {kv_opts.strip()}" if kv_opts.strip() else ""
        id_csv = ",".join(str(t) for t in ids)
        self.proc.stdin.write(f"GEN {max_new}{opt_part} {id_csv}\n")
        self.proc.stdin.flush()
        out_toks: List[int] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self._log_fh.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"basalt --serve EOF during GEN:\n{tail}")
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if parts[0] == "RESUME" and len(parts) >= 2:
                self.last_resume = int(parts[1])
            elif parts[0] == "T":
                out_toks.extend(int(x) for x in parts[1:])
            elif parts[0] == "ERR":
                raise RuntimeError(f"Engine returned error: {s}")
            elif parts[0] == "DONE":
                return out_toks

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None and not self.proc.stdin.closed:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30.0)
            except Exception:
                pass
        _stop_proc(self.proc)
        try:
            self._log_fh.close()
        except Exception:
            pass


# ==============================================================================
# Stage 2 Binary `score_top=0` Full-Vocabulary Log-Prob Parser & Exact KLD Math
# ==============================================================================

def infer_vocab_from_score_bin(bin_path: Path, expected_rows: int) -> int:
    size = bin_path.stat().st_size
    if expected_rows <= 0 or size <= 0 or size % expected_rows != 0:
        raise ValueError(f"Score file {bin_path} size {size} is not divisible by expected_rows={expected_rows}")
    row_bytes = size // expected_rows
    if row_bytes <= 12 or (row_bytes - 12) % 4 != 0:
        raise ValueError(f"Invalid row_bytes={row_bytes} in {bin_path}")
    return (row_bytes - 12) // 4


def compare_full_vocab_score_bins(
    ref_bin: Path,
    arm_bin: Path,
    expected_rows: int,
    arm_name: str,
    ref_name: str,
    band_label: str,
    first_pos: int,
    max_ln_ppl_ratio: float,
    max_median_kld: float,
    max_mean_kld: float,
    max_p99_kld: float,
    min_top1_agree_pct: float,
) -> BandDiffMetrics:
    """
    Streams two `score_top=0` binary files row-by-row (each row: int64 pos, int32 target, float32[V] logprobs)
    and computes exact full-vocabulary NLL, PPL, Forward/Reverse KL divergence, Total Variation distance,
    and Top-1 argmax agreement with O(V) memory footprint.
    """
    v_ref = infer_vocab_from_score_bin(ref_bin, expected_rows)
    v_arm = infer_vocab_from_score_bin(arm_bin, expected_rows)
    if v_ref != v_arm:
        raise ValueError(f"Vocab mismatch between {ref_bin} ({v_ref}) and {arm_bin} ({v_arm})")
    V = v_ref
    row_bytes = 12 + 4 * V

    nll_ref_list: List[float] = []
    nll_arm_list: List[float] = []
    kld_fwd_list: List[float] = []
    kld_rev_list: List[float] = []
    tv_list: List[float] = []
    dlogp_top1_list: List[float] = []
    dnll_list: List[float] = []
    same_top1 = 0
    nonfinite_rows = 0

    with ref_bin.open("rb") as fr, arm_bin.open("rb") as fa:
        for r_idx in range(expected_rows):
            hdr_r = fr.read(12)
            hdr_a = fa.read(12)
            if len(hdr_r) != 12 or len(hdr_a) != 12:
                raise ValueError(f"Unexpected EOF at row {r_idx}")
            pos_r, tgt_r = struct.unpack("<qi", hdr_r)
            pos_a, tgt_a = struct.unpack("<qi", hdr_a)
            if pos_r != pos_a or tgt_r != tgt_a:
                raise ValueError(
                    f"Row {r_idx} alignment mismatch: ref=(pos={pos_r}, tgt={tgt_r}) vs arm=(pos={pos_a}, tgt={tgt_a})"
                )
            buf_r = fr.read(4 * V)
            buf_a = fa.read(4 * V)
            if len(buf_r) != 4 * V or len(buf_a) != 4 * V:
                raise ValueError(f"Truncated float32 payload at row {r_idx} (expected {row_bytes} B/row)")

            if np is not None:
                lr = np.frombuffer(buf_r, dtype="<f4").astype(np.float64, copy=False)
                la = np.frombuffer(buf_a, dtype="<f4").astype(np.float64, copy=False)
                if not (np.all(np.isfinite(lr)) and np.all(np.isfinite(la))):
                    nonfinite_rows += 1
                    continue
                # Re-normalize in float64 to remove ~1e-7 float32 lse rounding before exact KLD/TV reduction
                mr = float(np.max(lr))
                ma = float(np.max(la))
                lr = lr - (mr + math.log(float(np.sum(np.exp(lr - mr)))))
                la = la - (ma + math.log(float(np.sum(np.exp(la - ma)))))
                top_r = int(np.argmax(lr))
                top_a = int(np.argmax(la))
                if top_r == top_a:
                    same_top1 += 1
                nll_r = float(-lr[tgt_r])
                nll_a = float(-la[tgt_r])
                pr = np.exp(lr)
                pa = np.exp(la)
                diff_ra = lr - la
                kld_f = float(np.sum(pr * diff_ra))
                kld_r = float(np.sum(pa * (-diff_ra)))
                tv = float(0.5 * np.sum(np.abs(pr - pa)))
                dlogp1 = float(abs(la[top_r] - lr[top_r]))
            else:
                lr_t = struct.unpack(f"<{V}f", buf_r)
                la_t = struct.unpack(f"<{V}f", buf_a)
                if not (all(math.isfinite(x) for x in lr_t) and all(math.isfinite(x) for x in la_t)):
                    nonfinite_rows += 1
                    continue
                top_r = max(range(V), key=lr_t.__getitem__)
                top_a = max(range(V), key=la_t.__getitem__)
                if top_r == top_a:
                    same_top1 += 1
                nll_r = -float(lr_t[tgt_r])
                nll_a = -float(la_t[tgt_r])
                kld_f = 0.0
                kld_r = 0.0
                tv_acc = 0.0
                for j in range(V):
                    vr = float(lr_t[j])
                    va = float(la_t[j])
                    pr_j = math.exp(vr)
                    pa_j = math.exp(va)
                    kld_f += pr_j * (vr - va)
                    kld_r += pa_j * (va - vr)
                    tv_acc += abs(pr_j - pa_j)
                tv = 0.5 * tv_acc
                dlogp1 = abs(float(la_t[top_r]) - float(lr_t[top_r]))

            kld_f = max(0.0, kld_f)
            kld_r = max(0.0, kld_r)
            nll_ref_list.append(nll_r)
            nll_arm_list.append(nll_a)
            kld_fwd_list.append(kld_f)
            kld_rev_list.append(kld_r)
            tv_list.append(tv)
            dlogp_top1_list.append(dlogp1)
            dnll_list.append(abs(nll_a - nll_r))

    valid_n = len(nll_ref_list)
    if valid_n == 0:
        return BandDiffMetrics(
            arm=arm_name, ref_arm=ref_name, band_label=band_label, first_pos=first_pos,
            rows=expected_rows, n_vocab=V, ppl_ref=math.nan, ppl_arm=math.nan,
            delta_ppl=math.nan, ln_ppl_ratio=math.nan, kld_fwd_mean=math.nan,
            kld_fwd_median=math.nan, kld_fwd_p99=math.nan, kld_fwd_max=math.nan,
            kld_rev_mean=math.nan, tv_mean=math.nan, top1_agree_pct=0.0,
            mean_abs_dlogp_top1=math.nan, max_abs_dnll=math.nan,
            nonfinite_rows=nonfinite_rows, passed=False, threshold_note="ALL ROWS NON-FINITE",
        )

    mean_nll_r = sum(nll_ref_list) / valid_n
    mean_nll_a = sum(nll_arm_list) / valid_n
    ppl_r = math.exp(mean_nll_r)
    ppl_a = math.exp(mean_nll_a)
    ln_ratio = mean_nll_a - mean_nll_r
    ks = sorted(kld_fwd_list)
    pct = lambda q: ks[min(valid_n - 1, int(round(q * (valid_n - 1))))]
    kld_mean = sum(kld_fwd_list) / valid_n
    kld_med = pct(0.50)
    kld_p99 = pct(0.99)
    kld_max = ks[-1]
    kld_rev = sum(kld_rev_list) / valid_n
    tv_m = sum(tv_list) / valid_n
    top1_pct = 100.0 * same_top1 / valid_n
    dlogp_m = sum(dlogp_top1_list) / valid_n
    max_dnll = max(dnll_list)

    reasons: List[str] = []
    if nonfinite_rows > 0:
        reasons.append(f"nonfinite_rows={nonfinite_rows}!=0")
    if ln_ratio > max_ln_ppl_ratio:
        reasons.append(f"ln(PPL/ref)={ln_ratio:+.5f}>{max_ln_ppl_ratio:+.5f}")
    if kld_med > max_median_kld:
        reasons.append(f"med_KLD={kld_med:.5f}>{max_median_kld:.5f}")
    if kld_mean > max_mean_kld:
        reasons.append(f"mean_KLD={kld_mean:.5f}>{max_mean_kld:.5f}")
    if kld_p99 > max_p99_kld:
        reasons.append(f"p99_KLD={kld_p99:.5f}>{max_p99_kld:.5f}")
    if top1_pct < min_top1_agree_pct:
        reasons.append(f"top1={top1_pct:.2f}%<{min_top1_agree_pct:.2f}%")

    ok = len(reasons) == 0
    note = "OK" if ok else "; ".join(reasons)
    return BandDiffMetrics(
        arm=arm_name,
        ref_arm=ref_name,
        band_label=band_label,
        first_pos=first_pos,
        rows=expected_rows,
        n_vocab=V,
        ppl_ref=ppl_r,
        ppl_arm=ppl_a,
        delta_ppl=ppl_a - ppl_r,
        ln_ppl_ratio=ln_ratio,
        kld_fwd_mean=kld_mean,
        kld_fwd_median=kld_med,
        kld_fwd_p99=kld_p99,
        kld_fwd_max=kld_max,
        kld_rev_mean=kld_rev,
        tv_mean=tv_m,
        top1_agree_pct=top1_pct,
        mean_abs_dlogp_top1=dlogp_m,
        max_abs_dnll=max_dnll,
        nonfinite_rows=nonfinite_rows,
        passed=ok,
        threshold_note=note,
    )


def score_bands_for_arm(
    engine_bin: Path,
    model_path: Path,
    ple_path: Optional[Path],
    use_ple_row_cache_flag: bool,
    stream_ids: Sequence[int],
    bands: Sequence[Tuple[str, int, int]],
    pinned_slots: int,
    extra_flags: Sequence[str],
    extra_env: Optional[Dict[str, str]],
    work_dir: Path,
    arm_tag: str,
) -> Tuple[Dict[str, Path], int]:
    """
    Runs a single `basalt --serve` process with pinned `--expert-cache` and `--adapt-swaps 0`,
    scores each `(band_label, first_pos, n_rows)` band into `<arm_tag>_<band>.bin`, and returns paths.
    """
    out_paths: Dict[str, Path] = {}
    max_needed = max(first_pos + n_rows + 64 for _, first_pos, n_rows in bands)
    max_ctx = max(32768, 1 << (max_needed - 1).bit_length())

    combined_bin = work_dir / f"score_{arm_tag}_combined.bin"
    combined_bin.unlink(missing_ok=True)
    log_path = work_dir / f"score_{arm_tag}.log"

    cmd: List[str] = [
        str(engine_bin),
        "--serve",
        "--model", str(model_path),
        "--max-context", str(max_ctx),
        "--kv-pool", "off",
        "--expert-cache", str(pinned_slots),
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--spec", "8",
        "--ppl-out", str(combined_bin),
    ]
    if ple_path is not None:
        cmd.extend(["--ple-model", str(ple_path), "--ple-io", "direct"])
        if use_ple_row_cache_flag:
            cmd.extend(["--ple-row-cache", "4194304"])
    else:
        cmd.extend(["--ple-io", "direct"])
    cmd.extend(extra_flags)

    sess = RawServeSession(cmd, log_path, env=extra_env)
    try:
        prev_off = 0
        for b_label, first_pos, n_rows in bands:
            sub_ids = stream_ids[: first_pos + 1 + n_rows]
            # ppl_t=1 is kept uniformly for compatibility with --ref-engine anchors that predate
            # patch/0021 (pristine upstream 620095845f86 and build-v10..v14), whose decode_loop.hpp
            # still has the `a = T - 1` / stale `emit_a` bug that duplicates scored rows when ppl_t > 1.
            # The multi-row teacher-forced path is covered by reply_rows_test (Stage 1 unit gate) and
            # by tools/ppl_gate.py --t 4 under --kld-base, so candidate arms stay at ppl_t=1 for an
            # apples-to-apples comparison with the anchor.
            _ = sess.gen_tokens(1, sub_ids, kv_opts=f"score={first_pos} score_top=0 ppl_t=1")
            cur_size = combined_bin.stat().st_size if combined_bin.exists() else 0
            delta = cur_size - prev_off
            if delta <= 0:
                raise RuntimeError(f"Arm {arm_tag} band {b_label} wrote 0 bytes to {combined_bin} (see {log_path})")
            band_bin = work_dir / f"score_{arm_tag}_{b_label}.bin"
            with combined_bin.open("rb") as src_f, band_bin.open("wb") as dst_f:
                src_f.seek(prev_off)
                shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)
            prev_off = cur_size
            out_paths[b_label] = band_bin
    finally:
        sess.close()
        combined_bin.unlink(missing_ok=True)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    m_sl = re.search(r"expert cache\s+(\d+)\s+slots", log_txt)
    actual_slots = int(m_sl.group(1)) if m_sl else -1
    return out_paths, actual_slots


# ==============================================================================
# Stage 1, 3, 4 Gate Runners
# ==============================================================================

def run_stage1_invariance(
    py_bin: str,
    basalt_dir: Path,
    engine_bin: Path,
    model_path: Path,
    ple_path: Optional[Path],
    ref_engine_bin: Optional[Path],
    ref_model_path: Optional[Path],
    ref_embedded_ple: bool,
    ref_kv: str,
    stream_ids: Sequence[int],
    pinned_slots: int,
    tokens_check: int,
    work_dir: Path,
) -> List[GateVerdict]:
    verdicts: List[GateVerdict] = []
    ple_args: List[str] = []
    if ple_path is not None:
        ple_args = ["--ple-model", str(ple_path), "--ple-io", "direct", "--ple-row-cache", "4194304"]
    else:
        ple_args = ["--ple-io", "direct"]

    # 1A: tools/batch_identity.py (batch=1 vs batch=2 alone vs batch=2 concurrent under int8 + fp8 idx;
    #     note: batch windows in qwen4exp support int8/fp16 KV by design, while QsaSegSlot supports fp8 indexer)
    t0 = time.monotonic()
    batch_json = work_dir / "stage1_batch_identity.json"
    batch_log_dir = work_dir / "batch_id_logs"
    batch_log_dir.mkdir(parents=True, exist_ok=True)
    cmd_1a = [
        py_bin,
        str(basalt_dir / "tools" / "batch_identity.py"),
        str(engine_bin),
        "--model", str(model_path),
        "--slots", "2",
        "--tokens", str(tokens_check),
        "--out", str(batch_json),
        "--log-dir", str(batch_log_dir),
        "--",
        *ple_args,
        "--max-context", "8192",
        "--kv-pool", "off",
        "--kv", "int8",
        "--qsa-idx", "fp8",
        "--expert-cache", str(pinned_slots),
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
    ]
    res_1a = subprocess.run(cmd_1a, capture_output=True, text=True, env=cuda_env())
    dt_1a = time.monotonic() - t0
    ok_1a = res_1a.returncode == 0 and "BATCH IDENTICAL" in res_1a.stdout
    last_lines = " | ".join(l.strip() for l in res_1a.stdout.strip().splitlines()[-2:])
    verdicts.append(GateVerdict(
        stage="Stage 1A",
        name="batch_identity (batch=1 vs batch=2 concurrent greedy invariance on int8+fp8)",
        passed=ok_1a,
        detail=last_lines if last_lines else (res_1a.stderr.strip()[-240:] or f"rc={res_1a.returncode}"),
        duration_s=dt_1a,
    ))

    # 1A-NVFP4: Dual-slot unrotated NVFP4 + FP32 indexer greedy batch invariance (unlocked in iter/v16 patch/0023+0025)
    t0_nv = time.monotonic()
    batch_nv_json = work_dir / "stage1_batch_identity_nvfp4.json"
    batch_nv_log_dir = work_dir / "batch_id_nvfp4_logs"
    batch_nv_log_dir.mkdir(parents=True, exist_ok=True)
    cmd_1a_nv = [
        py_bin,
        str(basalt_dir / "tools" / "batch_identity.py"),
        str(engine_bin),
        "--model", str(model_path),
        "--slots", "2",
        "--tokens", str(tokens_check),
        "--out", str(batch_nv_json),
        "--log-dir", str(batch_nv_log_dir),
        "--",
        *ple_args,
        "--max-context", "8192",
        "--kv-pool", "off",
        "--kv", "nvfp4",
        "--qsa-idx", "fp32",
        "--expert-cache", str(pinned_slots),
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
    ]
    res_1a_nv = subprocess.run(cmd_1a_nv, capture_output=True, text=True, env=cuda_env())
    dt_1a_nv = time.monotonic() - t0_nv
    ok_1a_nv = res_1a_nv.returncode == 0 and "BATCH IDENTICAL" in res_1a_nv.stdout
    last_lines_nv = " | ".join(l.strip() for l in res_1a_nv.stdout.strip().splitlines()[-2:])
    verdicts.append(GateVerdict(
        stage="Stage 1A-NV",
        name="batch_identity (batch=1 vs batch=2 concurrent greedy invariance on unrotated nvfp4+fp32)",
        passed=ok_1a_nv,
        detail=last_lines_nv if last_lines_nv else (res_1a_nv.stderr.strip()[-240:] or f"rc={res_1a_nv.returncode}"),
        duration_s=dt_1a_nv,
    ))

    # 1B: Speculative T-width (--spec 0 vs --spec 8) & .bcs format=36 disk snapshot park/reload equivalence
    # Note: QfnRuntime::disk_min_tokens() is 8192, so the parked prompt must be >= 8192 tokens!
    t1 = time.monotonic()
    bcs_dir = work_dir / "bcs_format36_guard"
    bcs_dir.mkdir(parents=True, exist_ok=True)
    p1_ids = list(stream_ids[:8400])
    p1_ext_ids = list(stream_ids[:8432])
    p2_evict_ids = list(stream_ids[10000:12200])

    base_common = [
        str(engine_bin), "--serve",
        "--model", str(model_path),
        *ple_args,
        "--max-context", "32768",
        "--kv-pool", "off",
        "--kv", "nvfp4", "--qsa-idx", "fp8",
        "--expert-cache", str(pinned_slots),
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
    ]

    try:
        s_ar = RawServeSession(
            [*base_common, "--prompt-cache", "0", "--spec", "0", "--suffix-draft", "0"],
            work_dir / "stage1b_pure_ar.log",
        )
        try:
            toks_ar = s_ar.gen_tokens(tokens_check, p1_ext_ids)
        finally:
            s_ar.close()

        s_spec = RawServeSession(
            [
                *base_common,
                "--spec", "8",
                "--prompt-cache", "1",
                "--conversation-cache-mib", "0",
                "--conversation-cache-slots", "2",
                "--conversation-cache-disk-mib", "2048",
                "--conversation-cache-min-tokens", "1024",
                "--conversation-cache-dir", str(bcs_dir),
            ],
            work_dir / "stage1b_spec_park.log",
        )
        try:
            toks_spec = s_spec.gen_tokens(tokens_check, p1_ext_ids)
            # Build exact 8400-token live state (p1_ids), then immediately continue into p1_ext_ids (live RESUME=8400)
            # to establish the bit-exact reference for 8400-reused + 32-windowed-read; then rebuild & evict p1_ids to .bcs.
            _ = s_spec.gen_tokens(1, p1_ids)
            toks_live_resume = s_spec.gen_tokens(tokens_check, p1_ext_ids)
            live_resumed = s_spec.last_resume
            _ = s_spec.gen_tokens(1, p1_ids)
            _ = s_spec.gen_tokens(1, p2_evict_ids)
        finally:
            s_spec.close()

        bcs_files = list(bcs_dir.glob("*.bcs"))

        reload_log = work_dir / "stage1b_bcs_reload.log"
        s_reload = RawServeSession(
            [
                *base_common,
                "--spec", "8",
                "--prompt-cache", "1",
                "--conversation-cache-mib", "0",
                "--conversation-cache-slots", "2",
                "--conversation-cache-disk-mib", "2048",
                "--conversation-cache-min-tokens", "1024",
                "--conversation-cache-dir", str(bcs_dir),
            ],
            reload_log,
        )
        try:
            toks_reload = s_reload.gen_tokens(tokens_check, p1_ext_ids)
            reload_resumed = s_reload.last_resume
        finally:
            s_reload.close()

        dt_1b = time.monotonic() - t1
        reload_log_txt = reload_log.read_text(encoding="utf-8", errors="replace") if reload_log.exists() else ""
        reload_hit_disk = (
            reload_resumed >= len(p1_ids)
            and live_resumed >= len(p1_ids)
            and "conversation cache: restored" in reload_log_txt
            and "restoring a parked conversation failed" not in reload_log_txt
        )
        spec_match = sum(1 for a, b in zip(toks_ar, toks_spec) if a == b)
        reload_match = sum(1 for a, b in zip(toks_live_resume, toks_reload) if a == b)
        reload_exact = (toks_reload == toks_live_resume) and len(bcs_files) > 0 and reload_hit_disk
        spec_exact = (toks_ar == toks_spec)
        verdicts.append(GateVerdict(
            stage="Stage 1B",
            name="Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance",
            passed=(spec_exact and reload_exact),
            detail=(
                f"spec=0 vs spec=8: {spec_match}/{len(toks_ar)} identical "
                f"({'EXACT' if spec_exact else 'DRIFT'}); "
                f".bcs files={len(bcs_files)}, live/disk RESUME={live_resumed}/{reload_resumed} "
                f"({'DISK-HIT' if reload_hit_disk else 'NO-DISK-HIT'}), disk-reload vs live-resume: "
                f"{reload_match}/{len(toks_live_resume)} ({'BIT-IDENTICAL' if toks_reload == toks_live_resume else 'MISMATCH'})"
            ),
            duration_s=dt_1b,
        ))
    except Exception as exc:
        verdicts.append(GateVerdict(
            stage="Stage 1B",
            name="Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance",
            passed=False,
            detail=f"Exception: {exc}",
            duration_s=time.monotonic() - t1,
        ))
    finally:
        shutil.rmtree(bcs_dir, ignore_errors=True)

    # 1C: Optional Cross-Version / Upstream Historical Greedy Token Comparison
    if ref_engine_bin is not None:
        t_1c = time.monotonic()
        shared_m = ref_model_path if ref_model_path is not None else model_path
        if ref_embedded_ple:
            # Both REF_ENGINE (e.g. pristine upstream 620095845f86) and CAND_ENGINE load the same embedded-PLE pack!
            cmd_1c = [
                py_bin,
                str(basalt_dir / "tools" / "greedy_identity.py"),
                str(ref_engine_bin),
                str(engine_bin),
                "--model", str(shared_m),
                "--tokens", str(tokens_check),
                "--",
                "--kv-pool", "off",
                "--kv", ref_kv,
                "--ple-io", "direct",
                "--expert-cache", str(pinned_slots),
                "--adapt-swaps", "0",
                "--peer-adapt-swaps", "0",
            ]
        else:
            cmd_1c = [
                py_bin,
                str(basalt_dir / "tools" / "greedy_identity.py"),
                str(ref_engine_bin),
                str(engine_bin),
                "--model", str(shared_m),
                "--tokens", str(tokens_check),
                "--",
                *ple_args,
                "--kv-pool", "off",
                "--kv", ref_kv,
                "--expert-cache", str(pinned_slots),
                "--adapt-swaps", "0",
                "--peer-adapt-swaps", "0",
            ]
        # Note: between upstream (native_mmvq) and v15 (dense_tc), tiny 1e-4 FP reordering can flip a near-tie
        # greedy token after dozens of steps, while BASALT_DTC_MASK=0 BASALT_HC8_ATTN_Q8=0 tests strict bitwise path.
        res_1c_ieee = subprocess.run(
            cmd_1c,
            capture_output=True,
            text=True,
            env=cuda_env({"BASALT_DTC_MASK": "0", "BASALT_HC8_ATTN_Q8": "0"}),
        )
        ok_1c = res_1c_ieee.returncode == 0 and "GREEDY IDENTICAL" in res_1c_ieee.stdout
        out_line = " | ".join(l.strip() for l in res_1c_ieee.stdout.strip().splitlines()[-3:])
        verdicts.append(GateVerdict(
            stage="Stage 1C",
            name=f"Historical greedy_identity ({ref_engine_bin.parent.name} vs {engine_bin.parent.name} under IEEE MMVQ)",
            passed=ok_1c,
            detail=out_line if out_line else (res_1c_ieee.stderr.strip()[-240:] or f"rc={res_1c_ieee.returncode}"),
            duration_s=time.monotonic() - t_1c,
        ))

    return verdicts


def _two_prop_z(p_ref: float, p_cand: float, n: int) -> float:
    if n <= 0 or p_cand >= p_ref:
        return 0.0
    p_pool = 0.5 * (p_ref + p_cand)
    if p_pool <= 0.0 or p_pool >= 1.0:
        return 0.0
    se = math.sqrt(p_pool * (1.0 - p_pool) * (2.0 / n))
    return (p_cand - p_ref) / se if se > 0.0 else 0.0


def evaluate_stage3_ab_pair(
    ref_row: Dict[str, Any],
    cand_row: Dict[str, Any],
    n_cpp_samples: int = 40,
    n_cpp_tasks: int = 8,
) -> Tuple[bool, str]:
    """Regression check between lossless rd=0.0 int8 baseline and nvfp4+fp32 candidate.

    On full runs (n_cpp_samples >= 20, default n=40), enforces the deterministic -6% (-0.06) drop threshold.
    On --quick smoke runs (n_cpp_samples < 20, e.g. 2 seeds x 4 tasks = 8 samples where a 1-sample flip is 12.5%),
    requires both drop < -0.06 and a two-proportion z-score < -1.96 (95% CI) to fail C++20 stochastic metrics,
    while always enforcing 0% tolerance on relaxed_kept, <tool_call> validity, and Multi-Hop Ledger EM.
    """
    reasons: List[str] = []
    ci_notes: List[str] = []
    if int(ref_row.get("relaxed_kept", 0)) != 0 or int(cand_row.get("relaxed_kept", 0)) != 0:
        reasons.append(f"relaxed_kept!=0 ({ref_row.get('relaxed_kept')}/{cand_row.get('relaxed_kept')})")

    d_comp = cand_row["cpp_compile_rate"] - ref_row["cpp_compile_rate"]
    d_p1 = cand_row["cpp_pass_at_1"] - ref_row["cpp_pass_at_1"]
    d_pk = cand_row["cpp_pass_at_k"] - ref_row["cpp_pass_at_k"]
    d_led = cand_row["ledger_em"] - ref_row["ledger_em"]
    d_tool = cand_row["tool_valid_rate"] - ref_row["tool_valid_rate"]

    small_sample = n_cpp_samples < 20
    for label, delta, p_r, p_c, n_eff in (
        ("C++20 compile", d_comp, ref_row["cpp_compile_rate"], cand_row["cpp_compile_rate"], n_cpp_samples),
        ("C++20 Pass@1", d_p1, ref_row["cpp_pass_at_1"], cand_row["cpp_pass_at_1"], n_cpp_samples),
        ("C++20 Pass@k", d_pk, ref_row["cpp_pass_at_k"], cand_row["cpp_pass_at_k"], n_cpp_tasks),
    ):
        if delta < -0.06:
            z = _two_prop_z(p_r, p_c, n_eff)
            if small_sample and z > -1.96:
                ci_notes.append(f"{label} {delta*100:+.1f}% (z={z:.2f}, n={n_eff} within 95% CI)")
            else:
                reasons.append(f"{label} dropped {delta*100:+.1f}%" + (f" (z={z:.2f})" if small_sample else ""))

    if d_led < -0.13:
        reasons.append(f"Multi-Hop Ledger EM dropped {d_led*100:+.1f}%")
    if cand_row["tool_valid_rate"] < min(1.0, ref_row["tool_valid_rate"]):
        reasons.append(f"Tool JSON valid dropped ({cand_row['tool_valid_rate']*100:.1f}% vs {ref_row['tool_valid_rate']*100:.1f}%)")

    summary = (
        f"C++20 Pass@1: {ref_row['cpp_pass_at_1']*100:.1f}% -> {cand_row['cpp_pass_at_1']*100:.1f}% ({d_p1*100:+.1f}%), "
        f"Pass@k: {ref_row['cpp_pass_at_k']*100:.1f}% -> {cand_row['cpp_pass_at_k']*100:.1f}% ({d_pk*100:+.1f}%), "
        f"Ledger EM: {ref_row['ledger_em']*100:.1f}% -> {cand_row['ledger_em']*100:.1f}% ({d_led*100:+.1f}%), "
        f"Tool Valid: {ref_row['tool_valid_rate']*100:.1f}% -> {cand_row['tool_valid_rate']*100:.1f}% ({d_tool*100:+.1f}%), "
        f"Decode: {ref_row['mean_tps']:.1f} -> {cand_row['mean_tps']:.1f} tok/s"
    )
    if ci_notes:
        summary += f" [quick sample note: {'; '.join(ci_notes)}]"
    if reasons:
        return False, f"REGRESSION ({'; '.join(reasons)}) | {summary}"
    return True, summary


def run_stage3_executable_ab(
    py_bin: str,
    root_dir: Path,
    build_sel: str,
    tier: str,
    port: int,
    seeds: str,
    ledger_tokens: int,
    quick: bool,
    work_dir: Path,
) -> Tuple[GateVerdict, Dict[str, Any]]:
    t0 = time.monotonic()
    eval_script = root_dir / "tests" / "eval-relaxed-drafting.py"
    arm_records: Dict[str, Any] = {}
    for arm_key, mode in (("int8", tier), ("nvfp4_fp32", f"{tier}-nvfp4")):
        out_json = work_dir / f"stage3_{mode}.json"
        out_md = work_dir / f"stage3_{mode}.md"
        cmd = [
            py_bin, str(eval_script),
            "--mode", mode,
            "--build", build_sel,
            "--port", str(port),
            "--rds", "0.0",
            "--seeds", seeds,
            "--ledger-tokens", str(ledger_tokens),
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ]
        if quick:
            cmd.append("--quick")
        print(f"[Stage 3] Running executable C++20 + {ledger_tokens // 1024}K multi-hop ledger suite on mode={mode}...")
        res = subprocess.run(cmd, env=cuda_env())
        if res.returncode != 0 or not out_json.is_file():
            return (
                GateVerdict(
                    stage="Stage 3",
                    name=f"Executable C++20 g++ + {ledger_tokens // 1024}K Multi-Hop Ledger + <tool_call> A/B ({tier} vs {tier}-nvfp4)",
                    passed=False,
                    detail=f"eval-relaxed-drafting failed on mode={mode} (rc={res.returncode})",
                    duration_s=time.monotonic() - t0,
                ),
                arm_records,
            )
        arm_records[arm_key] = json.loads(out_json.read_text(encoding="utf-8"))

    ref_row = arm_records["int8"]["thresholds"][0]
    cand_row = arm_records["nvfp4_fp32"]["thresholds"][0]
    n_seeds = len(arm_records["int8"].get("seeds") or [])
    n_cpp_samples = int(ref_row.get("cpp_total") or (n_seeds * (4 if quick else 8)) or 40)
    n_cpp_tasks = max(1, n_cpp_samples // max(1, n_seeds)) if n_seeds > 0 else (4 if quick else 8)
    ok, detail = evaluate_stage3_ab_pair(ref_row, cand_row, n_cpp_samples=n_cpp_samples, n_cpp_tasks=n_cpp_tasks)
    return (
        GateVerdict(
            stage="Stage 3",
            name=f"Executable C++20 g++ + {ledger_tokens // 1024}K Multi-Hop Ledger + <tool_call> A/B ({tier} vs {tier}-nvfp4)",
            passed=ok,
            detail=detail,
            duration_s=time.monotonic() - t0,
        ),
        arm_records,
    )


def wait_http_healthy(port: int, proc: subprocess.Popen[Any], log_path: Path, timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.exists() else ""
            raise RuntimeError(f"HTTP server exited prematurely (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"HTTP server on port {port} did not become ready within {timeout_s}s")


def evaluate_stage4_longctx_rows(rows: Sequence[Dict[str, Any]], expected_count: int) -> Tuple[bool, str]:
    if len(rows) != expected_count:
        return False, f"Expected {expected_count} depth records, got {len(rows)}"
    parts: List[str] = []
    all_ok = True
    for r in rows:
        hit = int(r.get("needles_hit", 0))
        tot = int(r.get("needles_total", 3))
        ptoks = int(r.get("actual_prompt_tokens", r.get("target_depth", 0)))
        pp_tps = r.get("prefill_tps", 0.0)
        tg_tps = r.get("engine_tps", r.get("wall_tps", 0.0))
        slots = r.get("live_slots", "?")
        end_reason = r.get("srv_end", "")
        step_ok = (hit == tot) and (end_reason != "error")
        if not step_ok:
            all_ok = False
        parts.append(f"{ptoks // 1024}K: {hit}/{tot} needles (pp={pp_tps} t/s, tg={tg_tps} t/s, slots={slots})")
    return all_ok, " | ".join(parts)


def run_stage4_extreme_longctx(
    py_bin: str,
    root_dir: Path,
    build_sel: str,
    tier: str,
    model_path: Path,
    ple_path: Optional[Path],
    port: int,
    depths_csv: str,
    max_tokens: int,
    seed: int,
    work_dir: Path,
) -> Tuple[GateVerdict, List[Dict[str, Any]]]:
    t0 = time.monotonic()
    mode_512k = f"{tier}-512k"
    alias = TIER_ALIASES[tier]
    srv_log = work_dir / f"stage4_{mode_512k}.log"
    out_jsonl = work_dir / f"stage4_{mode_512k}.jsonl"
    out_jsonl.unlink(missing_ok=True)

    depths = [int(x.strip()) for x in depths_csv.split(",") if x.strip()]
    cmd_srv = [
        str(root_dir / "run-qwen4.sh"),
        "--build", build_sel,
        mode_512k,
        "--port", str(port),
        "--request-lines",
        "--idle-sleep", "0",
        "--conversation-cache-disk-mib", "0",
    ]
    env_extra: Dict[str, str] = {"BASALT_MODEL": str(model_path)}
    env_extra["BASALT_PLE_MODEL"] = str(ple_path) if ple_path is not None else "self"
    env = cuda_env(env_extra)
    proc: Optional[subprocess.Popen[Any]] = None
    rows: List[Dict[str, Any]] = []
    try:
        with srv_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd_srv, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
        _register_proc(proc)
        wait_http_healthy(port, proc, srv_log)

        cmd_bench = [
            py_bin,
            str(root_dir / "tests" / "bench-longctx.py"),
            "--port", str(port),
            "--srv-log", str(srv_log),
            "--phase", build_sel,
            "--mode", mode_512k,
            "--label", f"{tier.upper()} ({build_sel} {mode_512k} extreme-sparsity guard)",
            "--expected-alias", alias,
            "--depths", depths_csv,
            "--seed", str(seed),
            "--max-tokens", str(max_tokens),
            "--out-jsonl", str(out_jsonl),
        ]
        res = subprocess.run(cmd_bench, env=env)
        if out_jsonl.is_file():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        if res.returncode != 0:
            return (
                GateVerdict(
                    stage="Stage 4",
                    name=f"Extreme-Sparsity 512K ({depths_csv}) 3-Needle & Synthesis ({mode_512k})",
                    passed=False,
                    detail=f"bench-longctx exited with rc={res.returncode} (see {srv_log})",
                    duration_s=time.monotonic() - t0,
                ),
                rows,
            )
    except Exception as exc:
        return (
            GateVerdict(
                stage="Stage 4",
                name=f"Extreme-Sparsity 512K ({depths_csv}) 3-Needle & Synthesis ({mode_512k})",
                passed=False,
                detail=f"Exception: {exc}",
                duration_s=time.monotonic() - t0,
            ),
            rows,
        )
    finally:
        _stop_proc(proc)
        time.sleep(2.0)

    ok, detail = evaluate_stage4_longctx_rows(rows, len(depths))
    return (
        GateVerdict(
            stage="Stage 4",
            name=f"Extreme-Sparsity 512K ({' -> '.join(str(d // 1024) + 'K' for d in depths)}) 3-Needle & Synthesis ({mode_512k})",
            passed=ok,
            detail=detail,
            duration_s=time.monotonic() - t0,
        ),
        rows,
    )


# ==============================================================================
# Report Synthesis & Offline Self-Test
# ==============================================================================

def render_guard_report(
    meta: Dict[str, Any],
    verdicts: Sequence[GateVerdict],
    band_diffs: Sequence[BandDiffMetrics],
    stage3_data: Dict[str, Any],
    stage4_rows: Sequence[Dict[str, Any]],
    kld_base_diff_text: str,
    out_md: Path,
) -> None:
    n_pass = sum(1 for v in verdicts if v.passed)
    n_tot = len(verdicts)
    overall = "ALL PASS" if n_pass == n_tot else f"FAILED ({n_tot - n_pass} gate(s) failed)"

    lines: List[str] = [
        f"# Basalt-Ada Capability & Historical Anti-Regression Report (`{meta['build']}` · `{meta['tier']}`)",
        "",
        f"- **Generated At**: `{meta['timestamp']}` · **Overall Verdict**: **{overall} (`{n_pass}/{n_tot}`)**",
        f"- **Candidate Engine**: `{meta['engine_bin']}`",
        f"- **Reference Engine**: `{meta.get('ref_engine_bin') or 'self (intra-build int8+fp32 reference)'}`",
        f"- **Model Trunk**: `{meta['model_path']}`",
        f"- **Shared Engram (`--ple-model`)**: `{meta['ple_path'] or 'embedded'}` (`direct + 4M` row cache)",
        f"- **Pinned Expert Slots (Stages 1 & 2)**: `{meta['pinned_slots']}` (`--adapt-swaps 0`, isolating pure algorithmic precision)",
        "",
        "## 1. Executive Gate Ledger",
        "",
        "| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |",
        "| :--- | :--- | :---: | ---: | :--- |",
    ]
    for v in verdicts:
        badge = "`PASS`" if v.passed else "**`FAIL`**"
        lines.append(f"| **{v.stage}** | {v.name} | {badge} | {v.duration_s:.1f} | {v.detail} |")

    if band_diffs:
        lines.extend([
            "",
            "## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)",
            "",
            "| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for b in band_diffs:
            if getattr(b, "enforced", True):
                g = "`PASS`" if b.passed else "**`FAIL`**"
            else:
                g = "`INFO (PASS)`" if b.passed else "`INFO (DIAG)`"
            lines.append(
                f"| `{b.arm}` | `{b.ref_arm}` | `{b.band_label}` (`{b.first_pos}..{b.first_pos + b.rows - 1}`) | "
                f"{b.ppl_ref:.5f} | **{b.ppl_arm:.5f}** (`{b.delta_ppl:+.5f}`) | `{b.ln_ppl_ratio:+.5f}` | "
                f"{b.kld_fwd_median:.6f} | **{b.kld_fwd_mean:.5f}** | {b.kld_fwd_p99:.4f} / {b.kld_fwd_max:.4f} | {b.tv_mean:.5f} | "
                f"**{b.top1_agree_pct:.2f}%** | {b.nonfinite_rows} | {g} |"
            )

    if kld_base_diff_text:
        lines.extend([
            "",
            "### External Independent `llama.cpp` `.kld` Base Differential (`tools/ppl_gate.py --diff`)",
            "",
            "```text",
            kld_base_diff_text.strip(),
            "```",
        ])

    nv_s3_key = "nvfp4_fp32" if "nvfp4_fp32" in stage3_data else ("nvfp4_fp8" if "nvfp4_fp8" in stage3_data else "")
    if "int8" in stage3_data and nv_s3_key:
        r_i8 = stage3_data["int8"]["thresholds"][0]
        r_nv = stage3_data[nv_s3_key]["thresholds"][0]
        nv_s3_desc = "nvfp4 + fp32" if nv_s3_key == "nvfp4_fp32" else "nvfp4 + fp8"
        k_seeds = len(stage3_data["int8"]["seeds"])
        lines.extend([
            "",
            f"## 3. Stage 3 Same-Seed Lossless (`rd=0.0`) Executable C++20 & Multi-Hop Ledger A/B (`k={k_seeds}` seeds)",
            "",
            "| Arm (`rd=0.0`) | C++20 `g++` Compile % | C++20 `Pass@1` | C++20 `Pass@k` | Multi-Hop Ledger EM | `<tool_call>` Valid % | Mean Decode `tok/s` | Mean `dl` | `relaxed_kept` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |",
            f"| `{meta['tier']}` (`int8 + fp32`) | {r_i8['cpp_compile_rate']*100:.1f}% | **{r_i8['cpp_pass_at_1']*100:.1f}%** | **{r_i8['cpp_pass_at_k']*100:.1f}%** | **{r_i8['ledger_em']*100:.1f}%** | **{r_i8['tool_valid_rate']*100:.1f}%** | {r_i8['mean_tps']:.1f} | {r_i8['mean_dl']:.2f} | {r_i8['relaxed_kept']} |",
            f"| `{meta['tier']}-nvfp4` (`{nv_s3_desc}`) | {r_nv['cpp_compile_rate']*100:.1f}% | **{r_nv['cpp_pass_at_1']*100:.1f}%** | **{r_nv['cpp_pass_at_k']*100:.1f}%** | **{r_nv['ledger_em']*100:.1f}%** | **{r_nv['tool_valid_rate']*100:.1f}%** | {r_nv['mean_tps']:.1f} | {r_nv['mean_dl']:.2f} | {r_nv['relaxed_kept']} |",
        ])

    if stage4_rows:
        lines.extend([
            "",
            "## 4. Stage 4 Extreme-Sparsity `512K` (`64K -> 490K`) 3-Needle & Synthesis Matrix (`*-512k` default `nvfp4 + fp32`)",
            "",
            "| Target Depth | Actual Prompt Tokens | Reused / Read | Live Expert Slots | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM (GiB) |",
            "| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |",
        ])
        for r in stage4_rows:
            lines.append(
                f"| `{r['target_depth'] // 1024}K` | `{r.get('actual_prompt_tokens', '?')}` | "
                f"`{r.get('reused_tokens', 0)} / {r.get('prompt_read_tokens', '?')}` | "
                f"`{r.get('init_slots', '?')} -> {r.get('live_slots', '?')}` | "
                f"**{r.get('prefill_tps', 0.0):.1f}** | {r.get('ttft_s', 0.0):.1f} | "
                f"**{r.get('engine_tps', r.get('wall_tps', 0.0)):.1f}** | "
                f"{r.get('accept_pct', 0.0):.1f}% / {r.get('draft_len', 0.0):.2f} | "
                f"{r.get('hit_pct', 0.0) or 0.0:.1f}% | **`{r.get('needles_hit', 0)}/{r.get('needles_total', 3)}`** | "
                f"{r.get('mem_avail_gib', 0.0):.2f} |"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_score_bin(path: Path, logits_rows: Sequence[Sequence[float]], targets: Sequence[int], pos0: int = 4096) -> None:
    with path.open("wb") as f:
        for idx, (lg, tgt) in enumerate(zip(logits_rows, targets)):
            mx = max(lg)
            lse = mx + math.log(sum(math.exp(x - mx) for x in lg))
            lps = [float(x - lse) for x in lg]
            f.write(struct.pack("<qi", pos0 + idx, tgt))
            f.write(struct.pack(f"<{len(lps)}f", *lps))


def run_self_test() -> int:
    print("[self-test] Verifying full-vocabulary binary score_top=0 KLD/PPL/TV parser & failure detectors...")
    with tempfile.TemporaryDirectory(prefix="cap_guard_selftest_") as td:
        td_p = Path(td)
        V = 64
        rows = 16
        targets = [(r * 7 + 3) % V for r in range(rows)]
        base_logits: List[List[float]] = []
        for r in range(rows):
            row = [math.sin(0.37 * (r + 1) * (v + 1)) * 1.5 for v in range(V)]
            row[targets[r]] = 3.5  # Realistic peaked LLM target logit margin
            base_logits.append(row)
        near_logits = [[x + 0.025 * math.cos(v + r) for v, x in enumerate(row)] for r, row in enumerate(base_logits)]
        bad_logits = [list(reversed(row)) for row in base_logits]

        f_ref = td_p / "ref.bin"
        f_near = td_p / "near.bin"
        f_bad = td_p / "bad.bin"
        f_nan = td_p / "nan.bin"
        _write_synthetic_score_bin(f_ref, base_logits, targets)
        _write_synthetic_score_bin(f_near, near_logits, targets)
        _write_synthetic_score_bin(f_bad, bad_logits, targets)

        # Identical distribution -> 0 KLD, 100% top-1 agreement
        m_id = compare_full_vocab_score_bins(f_ref, f_ref, rows, "ref", "ref", "pos4k", 4096, 0.001, 0.0005, 0.001, 0.005, 99.9)
        assert m_id.passed and m_id.kld_fwd_mean < 1e-7 and m_id.top1_agree_pct == 100.0, f"Identical failed: {m_id}"

        # Small perturbation -> passes realistic NVFP4 threshold
        m_near = compare_full_vocab_score_bins(f_ref, f_near, rows, "nvfp4", "int8", "pos4k", 4096, 0.01, 0.005, 0.025, 0.35, 90.0)
        assert m_near.passed and 0.0 < m_near.kld_fwd_mean < 0.005, f"Near perturbation failed: {m_near}"

        # Corrupted distribution -> MUST fail gate!
        m_bad = compare_full_vocab_score_bins(f_ref, f_bad, rows, "broken", "int8", "pos4k", 4096, 0.01, 0.005, 0.025, 0.35, 90.0)
        assert not m_bad.passed and m_bad.kld_fwd_mean > 0.5, f"Corrupted logits were not caught: {m_bad}"

        # NaN injection -> MUST fail gate!
        raw = bytearray(f_near.read_bytes())
        raw[12:16] = struct.pack("<f", float("nan"))
        f_nan.write_bytes(raw)
        m_nan = compare_full_vocab_score_bins(f_ref, f_nan, rows, "nan_arm", "int8", "pos4k", 4096, 0.05, 0.02, 0.05, 0.35, 50.0)
        assert not m_nan.passed and m_nan.nonfinite_rows == 1, f"NaN row was not caught: {m_nan}"

        # Stage 3 & Stage 4 gate evaluators
        ok_s3, _ = evaluate_stage3_ab_pair(
            {"cpp_compile_rate": 1.0, "cpp_pass_at_1": 0.85, "cpp_pass_at_k": 1.0, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 210.0, "relaxed_kept": 0},
            {"cpp_compile_rate": 1.0, "cpp_pass_at_1": 0.85, "cpp_pass_at_k": 1.0, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 214.0, "relaxed_kept": 0},
        )
        assert ok_s3
        # Quick n=8 1-2 sample Binomial noise stays PASS with CI note, while catastrophic drop (6/8 -> 0/8) still FAILS
        ok_s3_q, note_q = evaluate_stage3_ab_pair(
            {"cpp_compile_rate": 0.625, "cpp_pass_at_1": 0.50, "cpp_pass_at_k": 0.75, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 290.0, "relaxed_kept": 0},
            {"cpp_compile_rate": 0.375, "cpp_pass_at_1": 0.375, "cpp_pass_at_k": 0.50, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 285.0, "relaxed_kept": 0},
            n_cpp_samples=8,
            n_cpp_tasks=4,
        )
        assert ok_s3_q and "quick sample note" in note_q, f"Expected quick Binomial CI pass, got: {ok_s3_q}, {note_q}"
        bad_s3_q, _ = evaluate_stage3_ab_pair(
            {"cpp_compile_rate": 0.75, "cpp_pass_at_1": 0.625, "cpp_pass_at_k": 0.75, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 290.0, "relaxed_kept": 0},
            {"cpp_compile_rate": 0.0, "cpp_pass_at_1": 0.0, "cpp_pass_at_k": 0.0, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 285.0, "relaxed_kept": 0},
            n_cpp_samples=8,
            n_cpp_tasks=4,
        )
        assert not bad_s3_q
        bad_s3, _ = evaluate_stage3_ab_pair(
            {"cpp_compile_rate": 1.0, "cpp_pass_at_1": 0.85, "cpp_pass_at_k": 1.0, "ledger_em": 1.0, "tool_valid_rate": 1.0, "mean_tps": 210.0, "relaxed_kept": 0},
            {"cpp_compile_rate": 1.0, "cpp_pass_at_1": 0.60, "cpp_pass_at_k": 0.75, "ledger_em": 0.75, "tool_valid_rate": 1.0, "mean_tps": 220.0, "relaxed_kept": 0},
        )
        assert not bad_s3

        ok_s4, _ = evaluate_stage4_longctx_rows(
            [{"needles_hit": 3, "needles_total": 3, "actual_prompt_tokens": 500912, "prefill_tps": 4610.0, "engine_tps": 312.0, "live_slots": 5120, "srv_end": "stop"}],
            1,
        )
        assert ok_s4
        bad_s4, _ = evaluate_stage4_longctx_rows(
            [{"needles_hit": 2, "needles_total": 3, "actual_prompt_tokens": 500912, "prefill_tps": 4610.0, "engine_tps": 312.0, "live_slots": 5120, "srv_end": "stop"}],
            1,
        )
        assert not bad_s4

        md_out = td_p / "report.md"
        render_guard_report(
            meta={
                "timestamp": "2026-12-08T00:00:00Z",
                "build": "v15",
                "tier": "gsq",
                "engine_bin": "/path/to/basalt",
                "ref_engine_bin": "/path/to/build-v0-upstream/basalt",
                "model_path": "/path/to/gsq.basalt",
                "ple_path": "/path/to/ngram-Q8_0.gguf",
                "pinned_slots": 6400,
            },
            verdicts=[GateVerdict("Stage 2", "Pinned KLD", True, "mean KLD=0.0012", 12.3)],
            band_diffs=[m_near],
            stage3_data={},
            stage4_rows=[],
            kld_base_diff_text="",
            out_md=md_out,
        )
        assert md_out.is_file() and "ALL PASS" in md_out.read_text(encoding="utf-8")

    print(f"[self-test] ALL OFFLINE CHECKS PASSED (numpy={'enabled' if np is not None else 'pure-python fallback'}).")
    return 0



PRODUCTION_STAGE2_ARMS = ("int8_fp32", "nvfp4_fp32")


def effective_ln_ppl_limit(base_limit: float, n_rows: int) -> float:
    """Scale mean-NLL (ln PPL ratio) tolerance by sqrt(512 / n_rows) on short --quick windows (<512 rows)."""
    if n_rows <= 0 or n_rows >= 512:
        return base_limit
    # Add 0.0005 rounding margin for 1-token MoE discrete expert boundary flips on 256-row sub-windows.
    return round(base_limit * math.sqrt(512.0 / float(n_rows)) + 0.0005, 5)


def reparse_existing_json(
    src_json: Path,
    out_md: Optional[Path],
    out_json: Optional[Path],
    max_ln_ppl_ratio: float,
    max_median_kld: float,
    max_mean_kld: float,
    max_p99_kld: float,
    min_top1_agree: float,
    fix_init_slots: int = 0,
) -> int:
    data = json.loads(src_json.read_text(encoding="utf-8"))
    meta = data["meta"]
    score_rows = int(meta.get("score_rows") or 512)
    eff_nv_ln = effective_ln_ppl_limit(max_ln_ppl_ratio, score_rows)
    eff_i8_ln = effective_ln_ppl_limit(0.010, score_rows)

    band_diffs: List[BandDiffMetrics] = []
    for raw_b in data.get("stage2_band_diffs", []):
        arm = raw_b["arm"]
        enforced = arm in PRODUCTION_STAGE2_ARMS
        lim_ln = eff_i8_ln if arm.startswith("int8") else (0.025 if "rot1" in arm else eff_nv_ln)
        lim_med = 0.003 if arm.startswith("int8") else max_median_kld
        lim_mean = 0.010 if arm.startswith("int8") else (0.050 if "rot1" in arm else max_mean_kld)
        lim_p99 = 0.180 if arm.startswith("int8") else (0.500 if "rot1" in arm else max_p99_kld)
        lim_top1 = 97.0 if arm.startswith("int8") else (85.0 if "rot1" in arm else min_top1_agree)

        fails: List[str] = []
        if int(raw_b["nonfinite_rows"]) > 0:
            fails.append(f"nonfinite={raw_b['nonfinite_rows']}")
        if float(raw_b["ln_ppl_ratio"]) > lim_ln:
            fails.append(f"ln(PPL/ref)={raw_b['ln_ppl_ratio']:+.5f}>+{lim_ln:.5f}")
        if float(raw_b["kld_fwd_median"]) > lim_med:
            fails.append(f"med_KLD={raw_b['kld_fwd_median']:.6f}>{lim_med:.6f}")
        if float(raw_b["kld_fwd_mean"]) > lim_mean:
            fails.append(f"mean_KLD={raw_b['kld_fwd_mean']:.5f}>{lim_mean:.5f}")
        if float(raw_b["kld_fwd_p99"]) > lim_p99:
            fails.append(f"p99_KLD={raw_b['kld_fwd_p99']:.4f}>{lim_p99:.4f}")
        if float(raw_b["top1_agree_pct"]) < lim_top1:
            fails.append(f"top1={raw_b['top1_agree_pct']:.2f}%<{lim_top1:.2f}%")

        raw_b["passed"] = len(fails) == 0
        raw_b["threshold_note"] = "OK" if not fails else ", ".join(fails)
        raw_b["enforced"] = enforced
        band_diffs.append(BandDiffMetrics(**raw_b))

    stage3_data = data.get("stage3_ab") or {}
    stage4_rows = data.get("stage4_longctx") or []
    if fix_init_slots > 0:
        for r in stage4_rows:
            r["init_slots"] = fix_init_slots

    verdicts: List[GateVerdict] = []
    for raw_v in data.get("verdicts", []):
        st = raw_v["stage"]
        if st == "Stage 2H":
            hist_diffs = [b for b in band_diffs if b.ref_arm.startswith("hist_")]
            enf = [b for b in hist_diffs if b.enforced]
            diag_notes = [f"DIAG {b.arm}@{b.band_label} ({b.threshold_note})" for b in hist_diffs if not b.enforced and not b.passed]
            det = "; ".join(
                f"{d.arm}@{d.band_label}: med/mean KLD={d.kld_fwd_median:.5f}/{d.kld_fwd_mean:.5f}, top1={d.top1_agree_pct:.1f}%"
                for d in hist_diffs
            )
            if diag_notes:
                det += "; " + "; ".join(diag_notes)
            verdicts.append(GateVerdict(st, raw_v["name"], all(b.passed for b in enf), det, float(raw_v.get("duration_s", 0.0))))
        elif st == "Stage 2":
            intra_diffs = [b for b in band_diffs if b.ref_arm == "int8_fp32"]
            enf = [b for b in intra_diffs if b.enforced]
            unrot_vals = [b.kld_fwd_mean for b in intra_diffs if b.arm == "nvfp4_fp8"]
            rot_vals = [b.kld_fwd_mean for b in intra_diffs if b.arm == "nvfp4_rot1_fp8"]
            rot_note = ""
            if unrot_vals and rot_vals:
                rot_note = f"; unrotated vs rotated mean KLD: {sum(unrot_vals)/len(unrot_vals):.5f} vs {sum(rot_vals)/len(rot_vals):.5f}"
            nv_summary = "; ".join(
                f"{b.band_label}: PPL {b.ppl_ref:.4f}->{b.ppl_arm:.4f} (KLD={b.kld_fwd_mean:.5f}, top1={b.top1_agree_pct:.1f}%)"
                for b in intra_diffs if b.arm == "nvfp4_fp32"
            )
            enf_fails = [f"FAILED {b.arm}@{b.band_label} ({b.threshold_note})" for b in enf if not b.passed]
            diag_notes = [f"DIAG {b.arm}@{b.band_label} ({b.threshold_note})" for b in intra_diffs if not b.enforced and not b.passed]
            extra = "; ".join(enf_fails + diag_notes)
            verdicts.append(GateVerdict(
                st,
                raw_v["name"],
                all(b.passed for b in enf),
                nv_summary + rot_note + (f"; {extra}" if extra else ""),
                float(raw_v.get("duration_s", 0.0)),
            ))
        elif st == "Stage 3" and "int8" in stage3_data:
            nv_key = "nvfp4_fp32" if "nvfp4_fp32" in stage3_data else "nvfp4_fp8"
            ref_row = stage3_data["int8"]["thresholds"][0]
            cand_row = stage3_data[nv_key]["thresholds"][0]
            n_seeds = len(stage3_data["int8"].get("seeds") or [])
            n_cpp_samples = int(ref_row.get("cpp_total") or (n_seeds * (4 if n_seeds <= 2 else 8)) or 40)
            n_cpp_tasks = max(1, n_cpp_samples // max(1, n_seeds)) if n_seeds > 0 else 8
            ok3, det3 = evaluate_stage3_ab_pair(ref_row, cand_row, n_cpp_samples=n_cpp_samples, n_cpp_tasks=n_cpp_tasks)
            verdicts.append(GateVerdict(st, raw_v["name"], ok3, det3, float(raw_v.get("duration_s", 0.0))))
        elif st == "Stage 4" and stage4_rows:
            ok4, det4 = evaluate_stage4_longctx_rows(stage4_rows, len(stage4_rows))
            verdicts.append(GateVerdict(st, raw_v["name"], ok4, det4, float(raw_v.get("duration_s", 0.0))))
        else:
            verdicts.append(GateVerdict(st, raw_v["name"], bool(raw_v["passed"]), raw_v["detail"], float(raw_v.get("duration_s", 0.0))))

    dst_json = out_json if out_json is not None else src_json
    dst_md = out_md if out_md is not None else src_json.with_suffix(".md")
    render_guard_report(meta, verdicts, band_diffs, stage3_data, stage4_rows, "", dst_md)
    data["all_passed"] = all(v.passed for v in verdicts)
    data["verdicts"] = [asdict(v) for v in verdicts]
    data["stage2_band_diffs"] = [asdict(b) for b in band_diffs]
    data["stage4_longctx"] = stage4_rows
    dst_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_ok = sum(1 for v in verdicts if v.passed)
    print(f"[reparse] {dst_md.name}: {n_ok}/{len(verdicts)} PASS (all_passed={data['all_passed']})")
    return 0 if data["all_passed"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone capability & historical backtracking guard suite for Basalt-Ada.")
    ap.add_argument("--self-test", action="store_true", help="Run offline math, NaN-injection & gate unit tests and exit.")
    ap.add_argument("--root", default="", help="Path to basalt-ada workspace root (auto-detected by default).")
    ap.add_argument("--build", default="v20", help="Candidate Basalt-Ada build selector or binary path (default: v20).")
    ap.add_argument("--tier", choices=("gsq", "iq4", "q5"), default="gsq", help="Model tier to audit (default: gsq).")
    ap.add_argument("--ref-engine", default="", help="Optional historical/upstream engine binary or build selector (e.g. v0-upstream, v12, v14).")
    ap.add_argument("--ref-model", default="", help="Optional embedded-PLE .basalt path for historical --ref-engine builds pre-patch/0016.")
    ap.add_argument("--ref-embedded-ple", action="store_true", help="Pass when --ref-engine predates --ple-model/--ple-row-cache (pre-v14 / upstream 620095845f86).")
    ap.add_argument("--ref-kv", choices=("int8", "fp16"), default="int8", help="Reference KV mode on --ref-engine (default: int8; use fp16 for unquantized KV ground truth).")
    ap.add_argument("--port", type=int, default=18096, help="Temporary local HTTP port for Stages 3 & 4 (default: 18096).")
    ap.add_argument("--pinned-slots", type=int, default=0, help="Pinned --expert-cache slots for Stages 1-2 (0 = auto per tier).")
    ap.add_argument("--score-rows", type=int, default=512, help="Scored rows per context band in Stage 2 (default: 512).")
    ap.add_argument("--kld-base", default="", help="Optional independent llama-perplexity --kl-divergence-base .kld file for ppl_gate.py.")
    ap.add_argument("--seeds", default="42,43,44,45,46", help="Seeds for Stage 3 C++20 & multi-hop ledger A/B (default: 42..46).")
    ap.add_argument("--ledger-tokens", type=int, default=32768, help="Multi-hop ledger prompt tokens in Stage 3 (32768 or 65536).")
    ap.add_argument("--longctx-depths", default="65536,196608,393216,501760", help="Stage 4 depths up to 490K inside 512K arena.")
    ap.add_argument("--longctx-max-tokens", type=int, default=512, help="Max completion tokens per Stage 4 depth step (default: 512).")
    ap.add_argument("--quick", action="store_true", help="Fast ~12-min mode (256 score rows, 2 seeds / 4 C++ tasks, 64K->384K->490K).")
    ap.add_argument("--skip-stage1", action="store_true", help="Skip Stage 1 batch/spec/.bcs/greedy invariance checks.")
    ap.add_argument("--skip-stage2", action="store_true", help="Skip Stage 2 full-vocab PPL/KLD differential checks.")
    ap.add_argument("--skip-ablations", action="store_true", help="In Stage 2, skip nvfp4_fp8/rot/mmvq diagnostic arms.")
    ap.add_argument("--skip-stage3", action="store_true", help="Skip Stage 3 C++20 g++ & multi-hop ledger A/B suite.")
    ap.add_argument("--skip-stage4", action="store_true", help="Skip Stage 4 384K/490K extreme-sparsity 512K 3-needle suite.")
    ap.add_argument("--max-ln-ppl-ratio", type=float, default=0.012, help="Stage 2 max ln(PPL_nvfp4 / PPL_ref) (default: 0.012).")
    ap.add_argument("--max-median-kld", type=float, default=0.010, help="Stage 2 max median full-vocab KLD in nats (default: 0.010).")
    ap.add_argument("--max-mean-kld", type=float, default=0.025, help="Stage 2 max mean full-vocab KLD in nats (default: 0.025).")
    ap.add_argument("--max-p99-kld", type=float, default=0.350, help="Stage 2 max p99 full-vocab KLD in nats (default: 0.350; accounts for 40-layer MoE discrete Top-8 flips).")
    ap.add_argument("--min-top1-agree", type=float, default=92.0, help="Stage 2 min Top-1 argmax agreement %% (default: 92.0).")
    ap.add_argument("--reparse-json", default="", help="Re-evaluate and re-render an existing capability guard JSON ledger in place (or to --out-md/--out-json).")
    ap.add_argument("--fix-init-slots", type=int, default=0, help="When used with --reparse-json, override stale Stage 4 init_slots captured before engine.log offset fix.")
    ap.add_argument("--work-dir", default="", help="Scratch directory for logs and raw outputs.")
    ap.add_argument("--out-md", default="", help="Output Markdown report path.")
    ap.add_argument("--out-json", default="", help="Output JSON ledger path.")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.reparse_json:
        return reparse_existing_json(
            src_json=Path(args.reparse_json).expanduser().resolve(),
            out_md=Path(args.out_md).expanduser().resolve() if args.out_md else None,
            out_json=Path(args.out_json).expanduser().resolve() if args.out_json else None,
            max_ln_ppl_ratio=args.max_ln_ppl_ratio,
            max_median_kld=args.max_median_kld,
            max_mean_kld=args.max_mean_kld,
            max_p99_kld=args.max_p99_kld,
            min_top1_agree=args.min_top1_agree,
            fix_init_slots=args.fix_init_slots,
        )

    root_dir = resolve_root_dir(args.root)
    basalt_dir = root_dir / "Basalt-Ada"
    py_bin = resolve_python(basalt_dir)
    engine_bin = resolve_engine_bin(basalt_dir, args.build)
    ref_engine_bin = resolve_engine_bin(basalt_dir, args.ref_engine) if args.ref_engine else None
    model_path, ple_path = load_tier_paths(root_dir, args.tier)

    ref_model_path = Path(args.ref_model).expanduser().resolve() if args.ref_model else None
    if ref_model_path is not None:
        if not ref_model_path.is_file():
            print(f"ERROR: --ref-model file not found: {ref_model_path}", file=sys.stderr)
            return 2
        if args.ref_embedded_ple:
            # Use the exact same embedded-PLE pack on both engines so PLE precision is 100% identical!
            model_path = ref_model_path
            ple_path = None

    if not model_path.is_file():
        print(f"ERROR: Model file not found: {model_path}", file=sys.stderr)
        return 2
    if ple_path is not None and not ple_path.is_file():
        print(f"ERROR: Shared --ple-model file not found: {ple_path}", file=sys.stderr)
        return 2

    pinned_slots = args.pinned_slots if args.pinned_slots > 0 else DEFAULT_PINNED_SLOTS[args.tier]
    score_rows = 256 if (args.quick and args.score_rows == 512) else args.score_rows
    longctx_depths = (
        "65536,393216,501760"
        if (args.quick and args.longctx_depths == "65536,196608,393216,501760")
        else args.longctx_depths
    )

    ts_tag = time.strftime("%Y%m%d-%H%M%S")
    build_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", args.build).strip("_") or "build"
    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(f"/tmp/basalt-cap-guard-{build_tag}-{args.tier}-{ts_tag}")
    work_dir.mkdir(parents=True, exist_ok=True)

    def _git_sha12(repo: Path) -> str:
        try:
            r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
            return r.stdout.strip()[:12] if r.returncode == 0 and r.stdout.strip() else "unknown"
        except OSError:
            return "unknown"

    scripts_sha12 = _git_sha12(root_dir)
    engine_sha12 = ""
    binfo = engine_bin.parent / "BUILD_INFO.txt"
    if binfo.is_file():
        m_ec = re.search(r"^engine_commit=([0-9a-fA-F]{12})", binfo.read_text(encoding="utf-8", errors="replace"), flags=re.M)
        if m_ec:
            engine_sha12 = m_ec.group(1)[:12]
    if not engine_sha12:
        engine_sha12 = _git_sha12(basalt_dir if basalt_dir.exists() else root_dir.parent / "Basalt-Ada")

    ref_suffix = f"_vs_{ref_engine_bin.parent.name}_{args.ref_kv}" if ref_engine_bin else ""
    out_md = (
        Path(args.out_md).resolve()
        if args.out_md
        else (root_dir / "docs" / "reports" / f"basalt_ada_capability_guard_{build_tag}_{args.tier}{ref_suffix}_{scripts_sha12}_{engine_sha12}.md")
    )
    out_json = (
        Path(args.out_json).resolve()
        if args.out_json
        else out_md.with_suffix(".json")
    )

    print(f"=== Basalt-Ada Capability & Historical Anti-Regression Guard ({args.build} · {args.tier}) ===")
    print(f"  Candidate Engine : {engine_bin}")
    if ref_engine_bin:
        print(f"  Historical Anchor: {ref_engine_bin} (--ref-kv={args.ref_kv}, embedded_ple={args.ref_embedded_ple})")
    print(f"  Model Trunk      : {model_path}")
    print(f"  Shared Engram    : {ple_path or 'embedded'}")
    print(f"  Pinned Slots     : {pinned_slots} (--adapt-swaps 0)")
    print(f"  Workdir          : {work_dir}")

    stream_ids, stream_desc = load_eval_stream(basalt_dir, model_path=model_path, min_tokens=15000)
    print(f"  Eval Stream      : {stream_desc}")
    verdicts: List[GateVerdict] = []
    band_diffs: List[BandDiffMetrics] = []
    stage3_data: Dict[str, Any] = {}
    stage4_rows: List[Dict[str, Any]] = []
    kld_base_diff_text = ""

    # --------------------------------------------------------------------------
    # Stage 1: Greedy Batch, Speculative T-Width, .bcs Snapshot & Historical Identity
    # --------------------------------------------------------------------------
    if not args.skip_stage1:
        print("\n[Stage 1] Auditing greedy batch_identity, speculative T-width, .bcs reload & historical greedy_identity...")
        s1_verdicts = run_stage1_invariance(
            py_bin=py_bin,
            basalt_dir=basalt_dir,
            engine_bin=engine_bin,
            model_path=model_path,
            ple_path=ple_path,
            ref_engine_bin=ref_engine_bin,
            ref_model_path=ref_model_path,
            ref_embedded_ple=args.ref_embedded_ple,
            ref_kv=args.ref_kv,
            stream_ids=stream_ids,
            pinned_slots=pinned_slots,
            tokens_check=128 if args.quick else 256,
            work_dir=work_dir,
        )
        for v in s1_verdicts:
            print(f"  [{'PASS' if v.passed else 'FAIL'}] {v.stage} {v.name}: {v.detail} ({v.duration_s:.1f}s)")
        verdicts.extend(s1_verdicts)

    # --------------------------------------------------------------------------
    # Stage 2: Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix
    # --------------------------------------------------------------------------
    if not args.skip_stage2:
        dt_hist_score = 0.0
        bands = [
            ("mid_4k", 4096, score_rows),
            ("deep_14k", 14336, score_rows),
        ]
        print(f"\n[Stage 2] Scoring full-vocabulary log-probs across {bands} at pinned --expert-cache {pinned_slots} (--kv-pool off)...")
        arm_bins: Dict[str, Dict[str, Path]] = {}
        arm_slots: Dict[str, int] = {}

        try:
            # Optional Historical / Upstream Golden Reference Arm (e.g. pristine 620095845f86)
            hist_ref_tag = ""
            if ref_engine_bin is not None:
                hist_ref_tag = f"hist_{ref_engine_bin.parent.name}_{args.ref_kv}"
                t_hr = time.monotonic()
                print(f"  -> Scoring HISTORICAL ANCHOR `{hist_ref_tag}` via {ref_engine_bin}...")
                arm_bins[hist_ref_tag], arm_slots[hist_ref_tag] = score_bands_for_arm(
                    engine_bin=ref_engine_bin,
                    model_path=ref_model_path if ref_model_path is not None else model_path,
                    ple_path=None if args.ref_embedded_ple else ple_path,
                    use_ple_row_cache_flag=not args.ref_embedded_ple,
                    stream_ids=stream_ids,
                    bands=bands,
                    pinned_slots=pinned_slots,
                    extra_flags=["--kv", args.ref_kv],
                    extra_env=None,
                    work_dir=work_dir,
                    arm_tag=hist_ref_tag,
                )
                dt_hist_score = time.monotonic() - t_hr
                print(f"     done in {dt_hist_score:.1f}s (loaded VRAM slots={arm_slots[hist_ref_tag]})")

            eff_nv_ln = effective_ln_ppl_limit(args.max_ln_ppl_ratio, score_rows)
            eff_i8_ln = effective_ln_ppl_limit(0.010, score_rows)
            arms: List[Tuple[str, List[str], Optional[Dict[str, str]], float, float, float, float, float]] = [
                ("int8_fp32", ["--kv", "int8", "--qsa-idx", "fp32"], None, eff_i8_ln, 0.001, 0.010, 0.180, 97.0),
                (
                    "nvfp4_fp32",
                    ["--kv", "nvfp4", "--qsa-idx", "fp32"],
                    None,
                    eff_nv_ln,
                    args.max_median_kld,
                    args.max_mean_kld,
                    args.max_p99_kld,
                    args.min_top1_agree,
                ),
            ]
            if not args.skip_ablations:
                arms.extend([
                    (
                        "nvfp4_fp8",
                        ["--kv", "nvfp4", "--qsa-idx", "fp8"],
                        None,
                        eff_nv_ln,
                        args.max_median_kld,
                        args.max_mean_kld,
                        args.max_p99_kld,
                        args.min_top1_agree,
                    ),
                    (
                        "nvfp4_rot1_fp8",
                        ["--kv", "nvfp4", "--qsa-idx", "fp8"],
                        {"BASALT_NVFP4_ROT": "1"},
                        0.025,
                        0.010,
                        0.050,
                        0.500,
                        85.0,
                    ),
                    (
                        "int8_ieee_mmvq",
                        ["--kv", "int8", "--qsa-idx", "fp32"],
                        {"BASALT_DTC_MASK": "0", "BASALT_HC8_ATTN_Q8": "0"},
                        0.010,
                        0.003,
                        0.010,
                        0.180,
                        97.0,
                    ),
                ])

            t_cand = time.monotonic()
            for arm_tag, flags, env_ov, _, _, _, _, _ in arms:
                t_arm = time.monotonic()
                print(f"  -> Scoring candidate arm `{arm_tag}` ({' '.join(flags)}" + (f", env={env_ov}" if env_ov else "") + ")...")
                arm_bins[arm_tag], arm_slots[arm_tag] = score_bands_for_arm(
                    engine_bin=engine_bin,
                    model_path=model_path,
                    ple_path=ple_path,
                    use_ple_row_cache_flag=(ple_path is not None),
                    stream_ids=stream_ids,
                    bands=bands,
                    pinned_slots=pinned_slots,
                    extra_flags=flags,
                    extra_env=env_ov,
                    work_dir=work_dir,
                    arm_tag=arm_tag,
                )
                print(f"     done in {time.monotonic() - t_arm:.1f}s (loaded VRAM slots={arm_slots[arm_tag]})")
            dt_cand_score = time.monotonic() - t_cand

            unique_slots = {k: v for k, v in arm_slots.items() if v > 0}
            if len(set(unique_slots.values())) > 1:
                raise RuntimeError(
                    f"Stage 2 slot pinning violated across arms: {unique_slots}. "
                    f"Lower --pinned-slots so all arms load identical VRAM expert sets."
                )

            # 2A: If historical anchor was provided, audit candidate int8_ieee_mmvq, int8_fp32 (patches 0001..0017),
            # production default nvfp4_fp32, and (when enabled) nvfp4_fp8 (patches 0001..0021) directly against the historical anchor!
            if hist_ref_tag:
                t_hist_cmp = time.monotonic()
                hist_bins = arm_bins[hist_ref_tag]
                hist_i8_ln = effective_ln_ppl_limit(0.010 if args.ref_kv == "int8" else 0.012, score_rows)
                hist_checks = [
                    (
                        "int8_fp32",
                        hist_i8_ln,
                        0.003 if args.ref_kv == "int8" else 0.005,
                        0.010 if args.ref_kv == "int8" else 0.015,
                        0.180 if args.ref_kv == "int8" else 0.250,
                        97.0 if args.ref_kv == "int8" else 95.0,
                    ),
                    ("nvfp4_fp32", eff_nv_ln, args.max_median_kld, args.max_mean_kld, args.max_p99_kld, args.min_top1_agree),
                ]
                if "nvfp4_fp8" in arm_bins:
                    hist_checks.append(
                        ("nvfp4_fp8", eff_nv_ln, args.max_median_kld, args.max_mean_kld, args.max_p99_kld, args.min_top1_agree)
                    )
                if "int8_ieee_mmvq" in arm_bins:
                    hist_checks.insert(
                        0,
                        (
                            "int8_ieee_mmvq",
                            hist_i8_ln,
                            0.003 if args.ref_kv == "int8" else 0.005,
                            0.010 if args.ref_kv == "int8" else 0.015,
                            0.180 if args.ref_kv == "int8" else 0.250,
                            97.0 if args.ref_kv == "int8" else 95.0,
                        ),
                    )
                hist_diffs: List[BandDiffMetrics] = []
                for c_tag, lim_ln, lim_med, lim_kld, lim_p99, lim_top1 in hist_checks:
                    for b_label, first_pos, n_rows in bands:
                        dm = compare_full_vocab_score_bins(
                            ref_bin=hist_bins[b_label],
                            arm_bin=arm_bins[c_tag][b_label],
                            expected_rows=n_rows,
                            arm_name=c_tag,
                            ref_name=hist_ref_tag,
                            band_label=b_label,
                            first_pos=first_pos,
                            max_ln_ppl_ratio=lim_ln,
                            max_median_kld=lim_med,
                            max_mean_kld=lim_kld,
                            max_p99_kld=lim_p99,
                            min_top1_agree_pct=lim_top1,
                        )
                        dm.enforced = c_tag in PRODUCTION_STAGE2_ARMS
                        band_diffs.append(dm)
                        hist_diffs.append(dm)
                        tag_lbl = ("PASS" if dm.passed else "FAIL") if dm.enforced else ("INFO" if dm.passed else "DIAG")
                        print(
                            f"  [{tag_lbl}] HISTORICAL {c_tag} vs {hist_ref_tag} @ {b_label}: "
                            f"PPL {dm.ppl_ref:.5f} -> {dm.ppl_arm:.5f} (ln={dm.ln_ppl_ratio:+.5f}), "
                            f"med/mean KLD={dm.kld_fwd_median:.6f}/{dm.kld_fwd_mean:.5f}, p99={dm.kld_fwd_p99:.4f}, "
                            f"top1={dm.top1_agree_pct:.2f}% ({dm.threshold_note})"
                        )
                hist_enf = [d for d in hist_diffs if d.enforced]
                hist_diag = [f"DIAG {d.arm}@{d.band_label} ({d.threshold_note})" for d in hist_diffs if not d.enforced and not d.passed]
                hist_det = "; ".join(
                    f"{d.arm}@{d.band_label}: med/mean KLD={d.kld_fwd_median:.5f}/{d.kld_fwd_mean:.5f}, top1={d.top1_agree_pct:.1f}%"
                    for d in hist_diffs
                )
                if hist_diag:
                    hist_det += "; " + "; ".join(hist_diag)
                verdicts.append(GateVerdict(
                    stage="Stage 2H",
                    name=f"Historical Upstream Anchor KLD & PPL ({engine_bin.parent.name} vs {hist_ref_tag})",
                    passed=all(d.passed for d in hist_enf),
                    detail=hist_det,
                    duration_s=dt_hist_score + (time.monotonic() - t_hist_cmp),
                ))

            t_s2_intra = time.monotonic()
            # 2B: Intra-build differential against candidate's own int8_fp32
            ref_bins = arm_bins["int8_fp32"]
            intra_diffs: List[BandDiffMetrics] = []
            for arm_tag, _, _, lim_ln, lim_med, lim_kld, lim_p99, lim_top1 in arms[1:]:
                for b_label, first_pos, n_rows in bands:
                    diff_m = compare_full_vocab_score_bins(
                        ref_bin=ref_bins[b_label],
                        arm_bin=arm_bins[arm_tag][b_label],
                        expected_rows=n_rows,
                        arm_name=arm_tag,
                        ref_name="int8_fp32",
                        band_label=b_label,
                        first_pos=first_pos,
                        max_ln_ppl_ratio=lim_ln,
                        max_median_kld=lim_med,
                        max_mean_kld=lim_kld,
                        max_p99_kld=lim_p99,
                        min_top1_agree_pct=lim_top1,
                    )
                    diff_m.enforced = arm_tag in PRODUCTION_STAGE2_ARMS
                    band_diffs.append(diff_m)
                    intra_diffs.append(diff_m)
                    tag_lbl = ("PASS" if diff_m.passed else "FAIL") if diff_m.enforced else ("INFO" if diff_m.passed else "DIAG")
                    print(
                        f"  [{tag_lbl}] {arm_tag} vs int8_fp32 @ {b_label}: "
                        f"PPL {diff_m.ppl_ref:.5f} -> {diff_m.ppl_arm:.5f} (ln={diff_m.ln_ppl_ratio:+.5f}), "
                        f"med/mean KLD={diff_m.kld_fwd_median:.6f}/{diff_m.kld_fwd_mean:.5f}, p99={diff_m.kld_fwd_p99:.4f}, "
                        f"top1={diff_m.top1_agree_pct:.2f}% ({diff_m.threshold_note})"
                    )

            enforced = [b for b in intra_diffs if b.enforced]
            rot_note = ""
            if not args.skip_ablations:
                unrot_vals = [b.kld_fwd_mean for b in intra_diffs if b.arm == "nvfp4_fp8"]
                rot_vals = [b.kld_fwd_mean for b in intra_diffs if b.arm == "nvfp4_rot1_fp8"]
                unrot_kld = sum(unrot_vals) / max(1, len(unrot_vals))
                rot_kld = sum(rot_vals) / max(1, len(rot_vals))
                rot_note = f"; unrotated vs rotated mean KLD: {unrot_kld:.5f} vs {rot_kld:.5f}"

            nv_summary = "; ".join(
                f"{b.band_label}: PPL {b.ppl_ref:.4f}->{b.ppl_arm:.4f} (KLD={b.kld_fwd_mean:.5f}, top1={b.top1_agree_pct:.1f}%)"
                for b in intra_diffs if b.arm == "nvfp4_fp32"
            )
            enf_fails = [f"FAILED {b.arm}@{b.band_label} ({b.threshold_note})" for b in enforced if not b.passed]
            diag_notes = [f"DIAG {b.arm}@{b.band_label} ({b.threshold_note})" for b in intra_diffs if not b.enforced and not b.passed]
            extra_notes = "; ".join(enf_fails + diag_notes)
            verdicts.append(GateVerdict(
                stage="Stage 2",
                name="Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands)",
                passed=all(b.passed for b in enforced),
                detail=nv_summary + rot_note + (f"; {extra_notes}" if extra_notes else ""),
                duration_s=dt_cand_score + (time.monotonic() - t_s2_intra),
            ))
        finally:
            for d in arm_bins.values():
                for p in d.values():
                    p.unlink(missing_ok=True)

        # Optional external independent llama.cpp .kld base run via tools/ppl_gate.py
        if args.kld_base:
            kld_path = Path(args.kld_base).expanduser().resolve()
            t_kld = time.monotonic()
            ple_cli = (
                ["--ple-model", str(ple_path), "--ple-io", "direct", "--ple-row-cache", "4194304"]
                if ple_path else ["--ple-io", "direct"]
            )
            out_i8 = work_dir / "ppl_gate_i8"
            out_nv = work_dir / "ppl_gate_nvfp4"
            chunks_n = "10" if args.quick else "20"
            rc1 = subprocess.run([
                py_bin, str(basalt_dir / "tools" / "ppl_gate.py"),
                "--model", str(model_path), "--architecture", "qwen4exp",
                "--engine-bin", str(engine_bin), "--base", str(kld_path),
                "--out", str(out_i8), "--chunks", chunks_n, "--t", "4",
                "--expert-cache", str(pinned_slots), "--kv", "int8", "--qsa-idx", "fp32", *ple_cli,
            ], env=cuda_env()).returncode
            rc2 = subprocess.run([
                py_bin, str(basalt_dir / "tools" / "ppl_gate.py"),
                "--model", str(model_path), "--architecture", "qwen4exp",
                "--engine-bin", str(engine_bin), "--base", str(kld_path),
                "--out", str(out_nv), "--chunks", chunks_n, "--t", "4",
                "--expert-cache", str(pinned_slots), "--kv", "nvfp4", "--qsa-idx", "fp32", *ple_cli,
            ], env=cuda_env()).returncode
            diff_res = subprocess.run([
                py_bin, str(basalt_dir / "tools" / "ppl_gate.py"),
                "--diff", str(out_i8 / "rows.tsv"), str(out_nv / "rows.tsv"),
            ], capture_output=True, text=True)
            kld_base_diff_text = diff_res.stdout.strip()
            verdicts.append(GateVerdict(
                stage="Stage 2B",
                name="External independent llama.cpp .kld base differential (tools/ppl_gate.py --diff)",
                passed=(rc1 == 0 and rc2 == 0 and diff_res.returncode == 0),
                detail=kld_base_diff_text or f"rc=({rc1},{rc2})",
                duration_s=time.monotonic() - t_kld,
            ))

    # --------------------------------------------------------------------------
    # Stage 3: Executable C++20 g++ + Multi-Hop State-Ledger + <tool_call> A/B
    # --------------------------------------------------------------------------
    if not args.skip_stage3:
        v_s3, stage3_data = run_stage3_executable_ab(
            py_bin=py_bin,
            root_dir=root_dir,
            build_sel=args.build,
            tier=args.tier,
            port=args.port,
            seeds=args.seeds,
            ledger_tokens=args.ledger_tokens,
            quick=args.quick,
            work_dir=work_dir,
        )
        print(f"  [{'PASS' if v_s3.passed else 'FAIL'}] {v_s3.stage} {v_s3.name}: {v_s3.detail} ({v_s3.duration_s:.1f}s)")
        verdicts.append(v_s3)

    # --------------------------------------------------------------------------
    # Stage 4: Extreme-Sparsity 512K (64K -> 192K -> 384K -> 490K) 3-Needle Gate
    # --------------------------------------------------------------------------
    if not args.skip_stage4:
        print(f"\n[Stage 4] Running extreme-sparsity 512K 3-needle sweep ({longctx_depths}) on {args.tier}-512k...")
        v_s4, stage4_rows = run_stage4_extreme_longctx(
            py_bin=py_bin,
            root_dir=root_dir,
            build_sel=args.build,
            tier=args.tier,
            model_path=model_path,
            ple_path=ple_path,
            port=args.port,
            depths_csv=longctx_depths,
            max_tokens=args.longctx_max_tokens,
            seed=42,
            work_dir=work_dir,
        )
        print(f"  [{'PASS' if v_s4.passed else 'FAIL'}] {v_s4.stage} {v_s4.name}: {v_s4.detail} ({v_s4.duration_s:.1f}s)")
        verdicts.append(v_s4)

    # --------------------------------------------------------------------------
    # Stage 5: Synthesize Markdown & JSON Capability Report
    # --------------------------------------------------------------------------
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "build": args.build,
        "tier": args.tier,
        "engine_bin": str(engine_bin),
        "ref_engine_bin": str(ref_engine_bin) if ref_engine_bin else None,
        "model_path": str(model_path),
        "ple_path": str(ple_path) if ple_path else None,
        "pinned_slots": pinned_slots,
        "score_rows": score_rows,
        "longctx_depths": longctx_depths,
        "work_dir": str(work_dir),
    }
    render_guard_report(
        meta=meta,
        verdicts=verdicts,
        band_diffs=band_diffs,
        stage3_data=stage3_data,
        stage4_rows=stage4_rows,
        kld_base_diff_text=kld_base_diff_text,
        out_md=out_md,
    )
    payload = {
        "meta": meta,
        "all_passed": all(v.passed for v in verdicts),
        "verdicts": [asdict(v) for v in verdicts],
        "stage2_band_diffs": [asdict(b) for b in band_diffs],
        "stage3_ab": stage3_data,
        "stage4_longctx": stage4_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n_ok = sum(1 for v in verdicts if v.passed)
    print(f"\n[Summary] {n_ok}/{len(verdicts)} capability & historical guard gates PASSED.")
    print(f"[Report]  Markdown: {out_md}")
    print(f"[Ledger]  JSON    : {out_json}")
    return 0 if n_ok == len(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
