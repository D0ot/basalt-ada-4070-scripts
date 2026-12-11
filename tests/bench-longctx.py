#!/usr/bin/env python3
"""Deterministic ultra-long-context (64K -> 1,013K) prefix-cached incremental benchmark for Basalt-Ada.

Measures how elastic KV cache expansion (`QfnRuntime::kv_fit` + `xcache.shrink`) trades VRAM hot-expert
slots against KV depth across `UD-IQ4_XS` (4,922 initial slots) and `GSQ-RCO-IQ3_XXS` (7,333 initial slots):
  1. Generates a single monotonically extendable, high-entropy multi-domain technical corpus (C++20/CUDA
     systems kernels, distributed consensus state machines, compiler SSA/IR passes, and numerical linear
     algebra notes) so consecutive depth targets D_1 < D_2 < ... < D_k share an exact byte prefix and reuse
     `basalt serve`'s prompt/conversation cache (`reused + read`).
  2. Plants deterministic SHA-256 sentinel records every 8,192 tokens and queries 3 sentinels located near
     10%, 50%, and 90% of each target depth D (`needles_hit / 3`), followed by a 400-512 token `<think>` +
     C++20 synthesis task to measure steady-state decode tok/s, DFlash2 acceptance/window width, live VRAM
     expert slots after `xcache.shrink`, decode expert cache hit rate, adaptive swaps, and free system RAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

RE_PROMPT_LINE = re.compile(
    r"prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*"
    r"(\d+)\s+generated\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*drafts\s+accepted\s+(\d+)\s+of\s+(\d+)"
)
RE_DONE_LINE = re.compile(
    r"\[server\]\s+s\d+\s+done\s+pp=(\d+)/(\d+)c(?:\s+([\d.]+)s(?:\s+([\d.]+)t/s)?)?\s+"
    r"tg=(\d+)(?:\s+([\d.]+)t/s)?(?:\s+acc=(\d+)%)?(?:\s+dl=([\d.]+))?(?:\s+ttft=([\d.]+)s)?.*?\bend=(\S+)"
)
RE_ELASTIC_GROW = re.compile(
    r"elastic KV:\s*(\d+)\s+cells backed\s+\(\+([\d.]+)\s+MiB\),\s+the expert cache\s+(\d+)\s*->\s*(\d+)\s+slots,\s+in\s+([\d.]+)\s+ms"
)
RE_ELASTIC_REL = re.compile(
    r"elastic KV:\s*(\d+)\s*->\s*(\d+)\s+cells backed,\s+the expert cache\s+(\d+)\s*->\s*(\d+)\s+slots,\s+in\s+([\d.]+)\s+ms"
)
RE_INIT_SLOTS = re.compile(r"expert cache\s+(\d+)\s+slots,\s*([\d.]+\s*GiB)")
RE_HIT_RATE = re.compile(r"decode expert cache hit rate:\s*([\d.]+)%")
RE_ADAPT_SWAPS = re.compile(
    r"adaptive swaps:\s*(\d+)\s+into the VRAM tier this request,\s*(\d+)\s+deferred"
)
RE_DRAFT_HEAD = re.compile(r"basalt dflash2: draft head:\s*(.+)")
RE_KV_STREAM = re.compile(
    r"KV streaming:\s*([\d.]+)%\s+of\s+(\d+)\s+block reads hit VRAM,\s*([\d.]+)\s+MiB read from RAM"
    r"(\s*-\s*OVERFLOW\s*\(too few resident cells\))?"
)
RE_EXPERT_TIERS = re.compile(
    r"expert tiers:\s*GPU\s+(\d+)\s+hits this request;\s*since the start RAM\s+(\d+)\s+blobs,\s*"
    r"files\s+(\d+)\s+blobs\s+([\d.]+)\s+MB read"
)

# Calibrated to Qwen4 BPE tokenizer on this C++/hex/LaTeX technical corpus (~2.984 chars/token measured).
CHARS_PER_TOKEN = 2.98
SENTINEL_INTERVAL_TOKENS = 8192


def sentinel_code(block_idx: int, seed: int = 42) -> str:
    h = hashlib.sha256(f"basalt-iter11-longctx-{seed}-blk-{block_idx:04d}".encode("utf-8")).hexdigest()[:12].upper()
    return f"BSLT11_K{block_idx:03d}_{h}"


def _render_subchunk(sub_idx: int) -> str:
    """Deterministic ~256-token high-entropy technical block with zero trivial n-gram loops."""
    d = hashlib.sha256(f"subchunk-v11-{sub_idx}".encode("utf-8")).digest()
    a = int.from_bytes(d[0:4], "little")
    b = int.from_bytes(d[4:8], "little")
    c = int.from_bytes(d[8:12], "little")
    kind = sub_idx % 4
    if kind == 0:
        return (
            f"namespace basalt::longctx::sec_{sub_idx:05d} {{\n"
            f"struct PageDescriptor_{sub_idx:05d} {{\n"
            f"    static constexpr uint32_t kSaltA = 0x{a:08x}u;\n"
            f"    static constexpr uint32_t kSaltB = 0x{b:08x}u;\n"
            f"    static constexpr int kHeadGroups = {(a % 7) + 2};\n"
            f"    static constexpr int kTileSpan = {((b % 8) + 1) * 32};\n"
            f"    uint64_t mix_epoch(uint64_t step, uint32_t slot_mask) const noexcept {{\n"
            f"        uint64_t v = (step ^ (uint64_t(kSaltA) << 17)) * 0x9e3779b97f4a7c15ULL;\n"
            f"        v ^= (uint64_t(kSaltB ^ slot_mask) << 9) + 0x{c:08x}ULL;\n"
            f"        return (v >> 29) ^ (v & 0x1fffffffULL);\n"
            f"    }}\n"
            f"}};\n"
            f"}} // namespace basalt::longctx::sec_{sub_idx:05d}\n"
        )
    if kind == 1:
        return (
            f"### Consensus Quorum Note #{sub_idx:05d} (Lease Epoch `0x{a:08x}`)\n"
            f"When partition coordinator `node_{(a % 64):02d}` advances ballot `{b % 999983}` across "
            f"`{(c % 5) + 3}` storage replicas, witness frames carry a monotonic CRC64 guard `0x{c:08x}` "
            f"and cap speculative WAL prefetch to `{(a % 19) + 5}` MiB per shard. Recovery aborts any "
            f"uncommitted range whose durable watermark lags commit index `{(b % 4096) + 512}` by more than "
            f"`{(c % 11) + 2}` heartbeats, ensuring linearizable snapshot reads under asymmetric link jitter.\n"
        )
    if kind == 2:
        return (
            f"### Compiler SSA Pass Log #{sub_idx:05d} (`ir_hash=0x{b:08x}`)\n"
            f"Loop-invariant register pressure analysis on basic block `bb_{sub_idx:05d}` hoisted "
            f"`{(a % 14) + 3}` address-generation expressions out of the inner warp reduction while "
            f"constraining live 32-bit predicates below `{(b % 24) + 28}` registers. Post-dominator "
            f"rematerialization fused `{(c % 6) + 2}` shared-memory barrier intervals and eliminated "
            f"redundant int8-to-fp32 sign extensions along edge `bb_{sub_idx:05d} -> bb_{sub_idx + 1:05d}`.\n"
        )
    return (
        f"### Numerical Spectral Audit #{sub_idx:05d} (`seed_tag=0x{c:08x}`)\n"
        f"Given block-diagonal preconditioner $M_{{{sub_idx}}}$ with condition estimate "
        f"$\\kappa = {1.0 + (a % 8500) / 100.0:.2f}$ and residual tolerance $\\epsilon = 10^{{-{(b % 6) + 4}}}$, "
        f"randomized Walsh-Hadamard sketching over dimension $d = {((c % 8) + 2) * 128}$ bounds the "
        f"subspace distortion within $\\delta = {0.01 + (a % 37) * 0.002:.3f}$ across `{(b % 9) + 4}` "
        f"Lanczos restarts without breaking orthogonality of the trailing Ritz vectors.\n"
    )


class IncrementalCorpus:
    """Monotonically growing prefix-stable corpus with deterministic sentinels every 8,192 tokens."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._chunks: list[str] = [
            "You are auditing a multi-subsystem C++20/CUDA/distributed-systems repository archive. "
            "Each checkpoint registry entry defines an exact `SENTINEL_TOKEN` code that may be queried at the end.\n\n"
        ]
        self._char_len = len(self._chunks[0])
        self._next_sub = 0
        self._sentinels: dict[int, tuple[int, str]] = {}  # block_idx -> (approx_tok_pos, code)

    def build_prefix_for_tokens(self, target_tokens: int) -> tuple[str, list[tuple[int, int, str]]]:
        # Reserve ~450 tokens for the trailing retrieval + synthesis instruction.
        body_tokens = max(2048, target_tokens - 450)
        target_chars = int(body_tokens * CHARS_PER_TOKEN)

        while self._char_len < target_chars:
            approx_tok_now = int(self._char_len / CHARS_PER_TOKEN)
            blk_idx = approx_tok_now // SENTINEL_INTERVAL_TOKENS
            if blk_idx not in self._sentinels and approx_tok_now >= max(512, blk_idx * SENTINEL_INTERVAL_TOKENS):
                code = sentinel_code(blk_idx, self.seed)
                marker = (
                    f"\n/* === CHECKPOINT REGISTRY BLOCK {blk_idx:03d} ===\n"
                    f" * SENTINEL_TOKEN[{blk_idx:03d}] = \"{code}\"\n"
                    f" * MODULE_BUDGET_NS[{blk_idx:03d}] = {1000 + blk_idx * 137}\n"
                    f" */\n"
                )
                self._chunks.append(marker)
                self._char_len += len(marker)
                self._sentinels[blk_idx] = (approx_tok_now, code)

            piece = _render_subchunk(self._next_sub) + "\n"
            self._next_sub += 1
            self._chunks.append(piece)
            self._char_len += len(piece)

        prefix = "".join(self._chunks)
        # Slices up to target_chars on a newline boundary so smaller depths remain an EXACT prefix of larger depths!
        if len(prefix) > target_chars:
            nl = prefix.find("\n", target_chars)
            prefix = prefix[: nl + 1] if nl != -1 else prefix[:target_chars]

        max_tok_in_prefix = int(len(prefix) / CHARS_PER_TOKEN)
        avail = [(b, pos, code) for b, (pos, code) in sorted(self._sentinels.items()) if code in prefix]
        if len(avail) < 3:
            raise RuntimeError(f"Expected >=3 sentinels in {target_tokens}-token prefix, got {len(avail)}")

        def pick_near(frac: float) -> tuple[int, int, str]:
            want = frac * max_tok_in_prefix
            return min(avail, key=lambda item: abs(item[1] - want))

        p10 = pick_near(0.10)
        p50 = pick_near(0.50)
        p90 = pick_near(0.90)
        # Ensure 3 distinct blocks when possible
        picked: list[tuple[int, int, str]] = []
        used = set()
        for cand in (p10, p50, p90):
            if cand[0] not in used:
                picked.append(cand)
                used.add(cand[0])
        for cand in avail:
            if len(picked) >= 3:
                break
            if cand[0] not in used:
                picked.append(cand)
                used.add(cand[0])
        picked.sort(key=lambda x: x[0])
        return prefix, picked[:3]


def parse_log_metrics(
    full_head: str,
    new_log: str,
    prev_slots: int | None,
    cached_init_slots: int | None = None,
    cached_init_gib: str = "",
    cached_draft_head: str = "",
) -> dict:
    # engine.log is appended across server runs; read the window ending at the step's start offset
    # and cache startup metadata across depth steps so multi-MB long-context logs never scroll past startup.
    m_inits = list(RE_INIT_SLOTS.finditer(full_head))
    m_init = m_inits[-1] if m_inits else None
    init_slots = int(m_init.group(1)) if m_init else cached_init_slots
    init_gib = m_init.group(2) if m_init else cached_init_gib
    m_heads = list(RE_DRAFT_HEAD.finditer(full_head))
    m_head = m_heads[-1] if m_heads else None
    draft_head = m_head.group(1).strip() if m_head else cached_draft_head

    live_slots = prev_slots if prev_slots is not None else init_slots
    kv_backed_cells = None
    kv_added_mib = 0.0
    kv_grow_ms = 0.0

    for m in RE_ELASTIC_GROW.finditer(new_log):
        kv_backed_cells = int(m.group(1))
        kv_added_mib += float(m.group(2))
        live_slots = int(m.group(4))
        kv_grow_ms += float(m.group(5))

    for m in RE_ELASTIC_REL.finditer(new_log):
        kv_backed_cells = int(m.group(2))
        live_slots = int(m.group(4))

    m_srv = RE_PROMPT_LINE.findall(new_log)
    m_done = RE_DONE_LINE.findall(new_log)
    m_hit = RE_HIT_RATE.findall(new_log)
    m_swaps = RE_ADAPT_SWAPS.findall(new_log)
    m_kvs = list(RE_KV_STREAM.finditer(new_log))
    m_tiers = list(RE_EXPERT_TIERS.finditer(new_log))

    eng: dict = {
        "init_slots": init_slots,
        "init_slots_gib": init_gib,
        "live_slots": live_slots,
        "kv_backed_cells": kv_backed_cells,
        "kv_added_mib": round(kv_added_mib, 1),
        "kv_grow_ms": round(kv_grow_ms, 1),
        "draft_head": draft_head,
        "hit_pct": float(m_hit[-1]) if m_hit else None,
        "adaptive_swaps": sum(int(x[0]) for x in m_swaps) if m_swaps else 0,
        "deferred_swaps": sum(int(x[1]) for x in m_swaps) if m_swaps else 0,
        "kv_stream_hit_pct": float(m_kvs[-1].group(1)) if m_kvs else None,
        "kv_stream_lookups": int(m_kvs[-1].group(2)) if m_kvs else None,
        "kv_stream_ram_mib": float(m_kvs[-1].group(3)) if m_kvs else None,
        "kv_stream_overflow": bool(m_kvs[-1].group(4)) if m_kvs else False,
        "ram_blob_reads": int(m_tiers[-1].group(2)) if m_tiers else None,
        "file_blob_reads": int(m_tiers[-1].group(3)) if m_tiers else None,
        "file_read_mb": float(m_tiers[-1].group(4)) if m_tiers else None,
    }

    if m_srv:
        p_tot, p_reuse, p_read, p_ms, p_tps = m_srv[0][:5]
        gen_sum = sum(int(x[5]) for x in m_srv)
        dec_ms_sum = sum(int(x[6]) for x in m_srv)
        acc_sum = sum(int(x[8]) for x in m_srv)
        off_sum = sum(int(x[9]) for x in m_srv)
        wins_sum = max(gen_sum - acc_sum, 1)
        eng.update({
            "prompt_tokens": int(p_tot),
            "reused_tokens": int(p_reuse),
            "prompt_read_tokens": int(p_read),
            "prefill_ms": int(p_ms),
            "prefill_tps": float(p_tps),
            "gen_tokens": gen_sum,
            "decode_ms": dec_ms_sum,
            "engine_tps": round(1000.0 * gen_sum / dec_ms_sum, 1) if dec_ms_sum > 0 else float(m_srv[-1][7]),
            "accepted": acc_sum,
            "offered": off_sum,
            "accept_pct": round(100.0 * acc_sum / off_sum, 1) if off_sum > 0 else 0.0,
            "draft_len": round(gen_sum / wins_sum, 2),
        })

    if m_done:
        _, _, _, _, _, d_tgtps, d_acc, d_dl, d_ttft, d_end = m_done[-1]
        eng["srv_end"] = d_end
        if d_ttft:
            eng["srv_ttft_s"] = round(float(d_ttft), 2)
        if d_tgtps and not eng.get("engine_tps"):
            eng["engine_tps"] = float(d_tgtps)
        if d_acc and d_dl and "accept_pct" not in eng:
            eng["accept_pct"] = float(d_acc)
            eng["draft_len"] = float(d_dl)

    return eng


def read_mem_avail_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as mf:
            for line in mf:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 0.0


def run_self_test() -> None:
    corp = IncrementalCorpus(seed=42)
    p64, s64 = corp.build_prefix_for_tokens(65536)
    p128, s128 = corp.build_prefix_for_tokens(131072)
    assert p128.startswith(p64), "128K corpus prefix must strictly start with 64K corpus prefix!"
    assert len(s64) == 3 and len(s128) == 3, "Must select 3 distinct sentinels!"
    for _, _, code in s128:
        assert code in p128, f"Sentinel {code} missing from prefix!"

    fake_head = (
        "[info] basalt serve: expert cache 7333 slots, 8.08 GiB\n"
        "[info] basalt dflash2: draft head: Listed 42304 rows (q80p)\n"
    )
    fake_new = (
        "[info] basalt serve: elastic KV: 262144 cells backed (+2688 MiB), the expert cache 7333 -> 4910 slots, in 42.3 ms\n"
        "prompt 229410 tokens = 131020 reused + 98390 read in 21500 ms (4576.3 tok/s), "
        "512 generated in 2840 ms (180.3 tok/s), drafts accepted 396 of 504\n"
        "[info] basalt serve: decode expert cache hit rate: 92.4%\n"
        "[info] basalt serve: adaptive swaps: 38 into the VRAM tier this request, 0 deferred (no free RAM place)\n"
        "[info] basalt serve: expert tiers: GPU 18420 hits this request; since the start RAM 412 blobs, files 0 blobs 0.0 MB read\n"
        "[info] basalt serve: KV streaming: 96.42% of 248000 block reads hit VRAM, 19.5 MiB read from RAM\n"
        "[server] s1 done  pp=229410/131020c 21.5s 4576.3t/s  tg=512 180.3t/s acc=79% dl=4.41 ttft=21.6s  end=length\n"
    )
    parsed = parse_log_metrics(fake_head, fake_new, prev_slots=7333)
    assert parsed["kv_stream_hit_pct"] == 96.42 and parsed["kv_stream_ram_mib"] == 19.5
    assert parsed["kv_stream_overflow"] is False and parsed["file_blob_reads"] == 0
    assert parsed["init_slots"] == 7333
    assert parsed["live_slots"] == 4910
    assert parsed["kv_backed_cells"] == 262144
    assert parsed["reused_tokens"] == 131020
    assert parsed["prompt_read_tokens"] == 98390
    assert parsed["engine_tps"] == 180.3
    assert parsed["hit_pct"] == 92.4
    assert parsed["adaptive_swaps"] == 38
    # Verify multi-run appended engine.log selects latest startup and preserves cached init_slots after log scroll
    appended_head = (
        "expert cache 7343 slots, 8.04 GiB\nbasalt dflash2: draft head: old\n"
        + ("x" * 1024)
        + "\nexpert cache 7535 slots, 8.24 GiB\nbasalt dflash2: draft head: Q6_K listed\n"
    )
    m_step0 = parse_log_metrics(appended_head, "[info] basalt serve: elastic KV: 65536 cells backed (+230 MiB), the expert cache 7535 -> 7199 slots, in 12.0 ms\n", None)
    assert m_step0["init_slots"] == 7535 and m_step0["live_slots"] == 7199, f"Unexpected step0 parse: {m_step0}"
    m_step2 = parse_log_metrics(
        "no startup lines left in scrolled window\n",
        "[info] basalt serve: elastic KV: 503808 cells backed (+3100 MiB), the expert cache 7199 -> 4580 slots, in 35.0 ms\n",
        m_step0["live_slots"],
        cached_init_slots=m_step0["init_slots"],
        cached_init_gib=m_step0["init_slots_gib"],
        cached_draft_head=m_step0["draft_head"],
    )
    assert m_step2["init_slots"] == 7535 and m_step2["live_slots"] == 4580, f"Unexpected step2 parse: {m_step2}"
    print("bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic ultra-long-context prefix-cached benchmark for Basalt-Ada.")
    ap.add_argument("--self-test", action="store_true", help="Run offline corpus & log-parser unit tests and exit")
    ap.add_argument("--port", type=int, default=18093, help="Local basalt serve HTTP port")
    ap.add_argument("--srv-log", type=str, default="", help="Path to server stdout/stderr log file")
    ap.add_argument("--label", type=str, default="UD-IQ4_XS", help="Human-readable run label")
    ap.add_argument("--phase", type=str, default="v11", help="Phase/build tag (e.g. phase0-v10-gsq or v11)")
    ap.add_argument("--mode", type=str, default="iq4-512k", help="run-qwen4.sh preset mode name")
    ap.add_argument("--expected-alias", type=str, default="", help="Expected /v1/models[0].id")
    ap.add_argument("--depths", type=str, default="65536,131072,229376", help="Comma-separated target prompt token depths")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per depth step (default: 512)")
    ap.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (default: 0.6)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic sampling & corpus seed (default: 42)")
    ap.add_argument("--timeout", type=int, default=1800, help="HTTP timeout in seconds per step (default: 1800)")
    ap.add_argument("--out-jsonl", type=str, required=False, default="", help="Append JSONL records to this path")
    ap.add_argument("--followup-turn", action="store_true",
                    help="After the deepest step, issue a short 2nd-turn follow-up on the same prefix to measure follow-up TTFT & KV streaming PCIe MiB delta")
    ap.add_argument("--followup-max-tokens", type=int, default=512,
                    help="Max completion tokens for --followup-turn (default: 512)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    if not depths:
        raise SystemExit("No depths specified in --depths")

    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=15) as r:
        model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
    if args.expected_alias and model_id != args.expected_alias:
        raise SystemExit(f"Alias mismatch on /v1/models: got {model_id!r}, expected {args.expected_alias!r}")

    corpus = IncrementalCorpus(seed=args.seed)
    live_slots_tracker: int | None = None
    session_init_slots: int | None = None
    session_init_gib: str = ""
    session_draft_head: str = ""
    prev_kv_ram_mib: float = 0.0
    prev_kv_lookups: int = 0
    last_turn_ctx: tuple[int, str, str, str, list[tuple[int, int, str]]] | None = None

    for target_d in depths:
        prefix, needles = corpus.build_prefix_for_tokens(target_d)
        b0, _, c0 = needles[0]
        b1, _, c1 = needles[1]
        b2, _, c2 = needles[2]
        query_tail = (
            f"\n\n=== AUDIT QUERY AT TARGET DEPTH ~{target_d} TOKENS ===\n"
            f"1. First, retrieve and output verbatim the exact `SENTINEL_TOKEN` strings for:\n"
            f"   - `SENTINEL_TOKEN[{b0:03d}]` (early ~10% depth)\n"
            f"   - `SENTINEL_TOKEN[{b1:03d}]` (middle ~50% depth)\n"
            f"   - `SENTINEL_TOKEN[{b2:03d}]` (late ~90% depth)\n"
            f"2. Then design a compact C++20 `LongContextCheckpointVerifier` class that validates those three "
            f"`SENTINEL_TOKEN` strings and combines their `MODULE_BUDGET_NS` budgets into a lock-free ring summary. "
            f"Think concisely in English first, then write the exact tokens and C++20 code."
        )
        prompt = prefix + query_tail

        eng_log_path = ""
        srv_before = 0
        eng_before = 0
        if args.srv_log and os.path.exists(args.srv_log):
            try:
                with open(args.srv_log, "r", encoding="utf-8", errors="replace") as sf:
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
            "temperature": args.temperature,
            "top_p": 0.95,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        }).encode("utf-8")

        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )

        t_start = time.perf_counter()
        t_first = None
        pieces: list[str] = []
        reasoning_pieces: list[str] = []
        content_pieces: list[str] = []
        usage: dict = {}

        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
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
                        pieces.append(rc)
                        reasoning_pieces.append(rc)
                    if cc:
                        pieces.append(cc)
                        content_pieces.append(cc)

        t_end = time.perf_counter()
        time.sleep(0.5)

        combined_out = "".join(pieces)
        needle_hits = [int(code in combined_out) for _, _, code in needles]

        if not eng_log_path and args.srv_log and os.path.exists(args.srv_log):
            try:
                with open(args.srv_log, "r", encoding="utf-8", errors="replace") as sf:
                    m_el = re.search(r"\[server\] engine log:\s*(\S+)", sf.read())
                    if m_el and os.path.exists(m_el.group(1)):
                        eng_log_path = m_el.group(1)
            except OSError:
                pass

        new_log = ""
        full_head = ""
        for lpath, off in ((eng_log_path, eng_before), (args.srv_log, srv_before)):
            if not lpath or not os.path.exists(lpath):
                continue
            try:
                with open(lpath, "rb") as lf:
                    # Read 512 KiB immediately preceding `off` (where this server instance booted),
                    # so neither older server runs at offset 0 nor >512 KiB of new prefill logs clobber startup lines.
                    win_start = max(0, off - 524288)
                    lf.seek(win_start)
                    full_head += lf.read(max(0, off - win_start)).decode("utf-8", errors="replace") + "\n"
                    lf.seek(off)
                    new_log += lf.read().decode("utf-8", errors="replace") + "\n"
            except OSError:
                pass

        eng = parse_log_metrics(
            full_head,
            new_log,
            live_slots_tracker,
            cached_init_slots=session_init_slots,
            cached_init_gib=session_init_gib,
            cached_draft_head=session_draft_head,
        )
        if session_init_slots is None and eng.get("init_slots") is not None:
            session_init_slots = eng["init_slots"]
            session_init_gib = eng.get("init_slots_gib") or ""
        if not session_draft_head and eng.get("draft_head"):
            session_draft_head = eng["draft_head"]
        if eng.get("live_slots") is not None:
            live_slots_tracker = eng["live_slots"]

        comp_toks = usage.get("completion_tokens") or eng.get("gen_tokens") or 0
        prompt_toks = usage.get("prompt_tokens") or eng.get("prompt_tokens") or target_d
        if comp_toks <= 0 or eng.get("srv_end") == "error":
            raise SystemExit(
                f"Long-context step FAILED for {args.label} at target={target_d}: "
                f"comp_toks={comp_toks}, srv_end={eng.get('srv_end')!r}. Check {args.srv_log}"
            )

        cur_kv_mib = eng.get("kv_stream_ram_mib")
        cur_kv_look = eng.get("kv_stream_lookups")
        delta_kv_mib = (
            round(cur_kv_mib - prev_kv_ram_mib, 2) if cur_kv_mib >= prev_kv_ram_mib else round(cur_kv_mib, 2)
        ) if cur_kv_mib is not None else None
        delta_kv_look = (
            (cur_kv_look - prev_kv_lookups) if cur_kv_look >= prev_kv_lookups else cur_kv_look
        ) if cur_kv_look is not None else None
        if cur_kv_mib is not None:
            prev_kv_ram_mib = cur_kv_mib
        if cur_kv_look is not None:
            prev_kv_lookups = cur_kv_look
        assistant_reasoning = "".join(reasoning_pieces)
        assistant_reply = "".join(content_pieces).strip() or combined_out
        last_turn_ctx = (target_d, prompt, assistant_reasoning, assistant_reply, needles)

        wall_dec_s = (t_end - t_first) if (t_first and t_end > t_first) else max(t_end - t_start, 1e-6)
        rec = {
            "kind": "depth",
            "phase": args.phase,
            "label": args.label,
            "mode": args.mode,
            "model_id": model_id,
            "target_depth": target_d,
            "actual_prompt_tokens": prompt_toks,
            "temperature": args.temperature,
            "ttft_s": round((t_first - t_start) if t_first else (t_end - t_start), 2),
            "wall_tps": round(comp_toks / wall_dec_s, 1),
            "needles_hit": sum(needle_hits),
            "needles_total": 3,
            "needle_detail": {f"b{b:03d}": bool(h) for (b, _, _), h in zip(needles, needle_hits)},
            "mem_avail_gib": read_mem_avail_gib(),
            "delta_kv_stream_ram_mib": delta_kv_mib,
            "delta_kv_stream_lookups": delta_kv_look,
            **eng,
        }
        js = json.dumps(rec, ensure_ascii=False)
        print(js, flush=True)
        if args.out_jsonl:
            Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_jsonl, "a", encoding="utf-8") as outf:
                outf.write(js + "\n")

    if args.followup_turn and last_turn_ctx is not None:
        target_d, base_prompt, base_reasoning, base_reply, needles = last_turn_ctx
        b0, _, c0 = needles[0]
        b2, _, c2 = needles[2]
        followup_user = (
            f"Follow-up audit on the exact repository above (be brief, under 60 words, no code): "
            f"re-confirm `SENTINEL_TOKEN[{b0:03d}]` and `SENTINEL_TOKEN[{b2:03d}]` verbatim, and "
            f"output `(MODULE_BUDGET_NS[{b0:03d}] + MODULE_BUDGET_NS[{b2:03d}])` as a single integer."
        )
        eng_log_path = ""
        srv_before = 0
        eng_before = 0
        if args.srv_log and os.path.exists(args.srv_log):
            try:
                with open(args.srv_log, "r", encoding="utf-8", errors="replace") as sf:
                    stxt = sf.read()
                    srv_before = len(stxt.encode("utf-8"))
                    m_el = re.search(r"\[server\] engine log:\s*(\S+)", stxt)
                    if m_el and os.path.exists(m_el.group(1)):
                        eng_log_path = m_el.group(1)
                        eng_before = os.path.getsize(eng_log_path)
            except OSError:
                pass
        asst_msg: dict = {"role": "assistant", "content": base_reply}
        if base_reasoning.strip():
            asst_msg["reasoning_content"] = base_reasoning
        f_payload = json.dumps({
            "model": model_id,
            "messages": [
                {"role": "user", "content": base_prompt},
                asst_msg,
                {"role": "user", "content": followup_user},
            ],
            "temperature": args.temperature,
            "top_p": 0.95,
            "seed": args.seed,
            "max_tokens": args.followup_max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        }).encode("utf-8")
        f_req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=f_payload,
            headers={"Content-Type": "application/json"},
        )
        t_start = time.perf_counter()
        t_first = None
        f_pieces: list[str] = []
        f_usage: dict = {}
        with urllib.request.urlopen(f_req, timeout=args.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    f_usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    cc = delta.get("content") or ""
                    if (rc or cc) and t_first is None:
                        t_first = time.perf_counter()
                    if rc:
                        f_pieces.append(rc)
                    if cc:
                        f_pieces.append(cc)
        t_end = time.perf_counter()
        time.sleep(0.5)
        f_out = "".join(f_pieces)
        expected_sum = str((1000 + b0 * 137) + (1000 + b2 * 137))
        f_hits = [int(c0 in f_out), int(c2 in f_out), int(expected_sum in f_out.replace(",", ""))]
        new_log = ""
        full_head = ""
        for lpath, off in ((eng_log_path, eng_before), (args.srv_log, srv_before)):
            if not lpath or not os.path.exists(lpath):
                continue
            try:
                with open(lpath, "rb") as lf:
                    win_start = max(0, off - 524288)
                    lf.seek(win_start)
                    full_head += lf.read(max(0, off - win_start)).decode("utf-8", errors="replace") + "\n"
                    lf.seek(off)
                    new_log += lf.read().decode("utf-8", errors="replace") + "\n"
            except OSError:
                pass
        f_eng = parse_log_metrics(
            full_head, new_log, live_slots_tracker,
            cached_init_slots=session_init_slots,
            cached_init_gib=session_init_gib,
            cached_draft_head=session_draft_head,
        )
        cur_kv_mib = f_eng.get("kv_stream_ram_mib")
        cur_kv_look = f_eng.get("kv_stream_lookups")
        delta_kv_mib = (
            round(cur_kv_mib - prev_kv_ram_mib, 2) if cur_kv_mib >= prev_kv_ram_mib else round(cur_kv_mib, 2)
        ) if cur_kv_mib is not None else None
        delta_kv_look = (
            (cur_kv_look - prev_kv_lookups) if cur_kv_look >= prev_kv_lookups else cur_kv_look
        ) if cur_kv_look is not None else None
        comp_toks = f_usage.get("completion_tokens") or f_eng.get("gen_tokens") or 0
        prompt_toks = f_usage.get("prompt_tokens") or f_eng.get("prompt_tokens") or target_d
        wall_dec_s = (t_end - t_first) if (t_first and t_end > t_first) else max(t_end - t_start, 1e-6)
        f_rec = {
            "kind": "followup",
            "phase": args.phase,
            "label": args.label,
            "mode": args.mode,
            "model_id": model_id,
            "target_depth": target_d,
            "actual_prompt_tokens": prompt_toks,
            "temperature": args.temperature,
            "ttft_s": round((t_first - t_start) if t_first else (t_end - t_start), 2),
            "wall_tps": round(comp_toks / wall_dec_s, 1) if comp_toks > 0 else 0.0,
            "needles_hit": sum(f_hits),
            "needles_total": 3,
            "needle_detail": {f"b{b0:03d}": bool(f_hits[0]), f"b{b2:03d}": bool(f_hits[1]), "budget_sum": bool(f_hits[2])},
            "mem_avail_gib": read_mem_avail_gib(),
            "delta_kv_stream_ram_mib": delta_kv_mib,
            "delta_kv_stream_lookups": delta_kv_look,
            **f_eng,
        }
        f_js = json.dumps(f_rec, ensure_ascii=False)
        print(f_js, flush=True)
        if args.out_jsonl:
            with open(args.out_jsonl, "a", encoding="utf-8") as outf:
                outf.write(f_js + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
