#!/usr/bin/env python3
"""Atomically graft an updated Qwen4-35B-A3B MTP GGUF (e.g. Unsloth MTP v2 BF16)
into an existing .basalt v2 model pack in place, with bit-exact --rollback.

Why in-place grafting is required for Qwen4-35B-A3B (.basalt v2):
  1. `SourceModel._normalize_qwen4exp()` skips trailing `blk.40.*` inside
     41-layer trunk GGUFs, and `--sections-from` copies old `mtp/*` sections.
  2. `MtpFromGguf` performs one-shot quantization from BF16 -> Q2_0 (256 routed
     experts, 216.00 MiB), Q8_0 (10 dense projections, ~60.6 MiB), BF16 (routers
     & hyper-connection matrices), and F32 (RMSNorm weights).
  3. `MtpDrafter::load()` under `hc8_only()` adopts the 8 `mtp.*hyper_connection*`
     matrices from the pack's `hc8` section rather than `mtp/dense`, so updating
     MTP MUST update `mtp/dense`, `mtp/dense.index`, `mtp/experts`, `hc8`, and
     `meta` together as one atomic transaction.

Usage:
  # Offline synthetic end-to-end self-test
  python3 scripts/graft-mtp-v2.py --selftest

  # Dry-run check (touches nothing)
  python3 scripts/graft-mtp-v2.py \
    --mtp-gguf /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16-v2.gguf \
    --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
    --dry-run

  # Live atomic graft with bit-exact undo backup (~642 MiB backup, ~3-5 s on NVMe)
  python3 scripts/graft-mtp-v2.py \
    --mtp-gguf /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16-v2.gguf \
    --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
    --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_v2_gsq

  # Bit-exact rollback to MTP v1 (~0.2 s)
  python3 scripts/graft-mtp-v2.py \
    --rollback \
    --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
    --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_v2_gsq
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import time
from pathlib import Path


def locate_basalt_tools(explicit_dir: str | None) -> Path:
    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    if os.environ.get("BASALT_DIR"):
        candidates.append(Path(os.environ["BASALT_DIR"]))
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "Basalt-Ada",
        here.parent / "Basalt-Ada",
        Path.cwd() / "Basalt-Ada",
    ])
    for base in candidates:
        tools = base / "tools"
        if (tools / "model_file.py").is_file() and (tools / "convert" / "model_sections.py").is_file():
            return tools.resolve()
    raise SystemExit(
        "graft-mtp-v2: cannot locate Basalt-Ada/tools; pass --basalt-dir /path/to/Basalt-Ada"
    )


def fsync_file(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_section_filename(sec_name: str) -> str:
    return sec_name.replace("/", "__") + ".bin"


def rollback_pack(MF, pack_path: Path, undo_dir: Path) -> None:
    t0 = time.time()
    manifest_path = undo_dir / "undo_manifest.json"
    header_path = undo_dir / "header.bin"
    if not manifest_path.is_file() or not header_path.is_file():
        raise SystemExit(f"graft-mtp-v2: invalid undo directory (missing manifest or header): {undo_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    head = header_path.read_bytes()
    if len(head) != MF.HEADER_BYTES:
        raise SystemExit(f"graft-mtp-v2: corrupt header.bin ({len(head)} B != {MF.HEADER_BYTES} B)")

    magic, version, _, old_file_bytes, _ = MF.HEADER.unpack_from(head, 0)
    if magic != MF.MAGIC or version != MF.VERSION:
        raise SystemExit("graft-mtp-v2: header.bin magic/version mismatch")

    with open(pack_path, "r+b") as f:
        cur_size = os.path.getsize(pack_path)
        if cur_size < old_file_bytes:
            f.seek(cur_size)
            f.write(b"\0" * (old_file_bytes - cur_size))

        for item in manifest["backed_up_sections"]:
            sec = item["name"]
            off = int(item["offset"])
            size = int(item["bytes"])
            raw = (undo_dir / item["file"]).read_bytes()
            if len(raw) != size or sha256_bytes(raw) != item["sha256"]:
                raise SystemExit(f"graft-mtp-v2: backup payload mismatch for {sec}")
            f.seek(off)
            f.write(raw)
            pad_zero = int(item.get("zero_tail", 0))
            if pad_zero > 0:
                f.write(b"\0" * pad_zero)

        fsync_file(f)
        f.seek(0)
        f.write(head)
        if os.path.getsize(pack_path) > old_file_bytes:
            f.truncate(old_file_bytes)
        fsync_file(f)

    m = MF.ModelFile(str(pack_path))
    for item in manifest["backed_up_sections"]:
        sec = item["name"]
        if not m.verify(sec):
            raise SystemExit(f"graft-mtp-v2: post-rollback SHA-256 verification failed on {sec}")

    print(
        f"rollback OK: restored {pack_path.name} ({old_file_bytes / (1 << 30):.3f} GiB) "
        f"bit-for-bit in {time.time() - t0:.2f} s"
    )


def graft_pack(
    MF,
    S,
    H,
    convert_mod,
    mtp_gguf: Path,
    pack_path: Path,
    undo_dir: Path | None,
    manifest_out: Path | None,
    workers: int,
    dry_run: bool,
    force: bool,
) -> dict:
    t0 = time.time()
    if not mtp_gguf.is_file():
        raise SystemExit(f"graft-mtp-v2: missing --mtp-gguf: {mtp_gguf}")
    if not pack_path.is_file():
        raise SystemExit(f"graft-mtp-v2: missing --into pack: {pack_path}")
    if not dry_run:
        if undo_dir is None:
            raise SystemExit("graft-mtp-v2: --undo-dir is required unless --dry-run is set")
        if undo_dir.exists():
            raise SystemExit(f"graft-mtp-v2: --undo-dir already exists (refusing to overwrite): {undo_dir}")

    m = MF.ModelFile(str(pack_path))
    required_sections = ("dense", "dense.index", "mtp/dense", "mtp/dense.index", "mtp/experts", "hc8", "meta")
    missing = [s for s in required_sections if s not in m.sections]
    if missing:
        raise SystemExit(f"graft-mtp-v2: {pack_path.name} is missing required sections: {', '.join(missing)}")

    print(f"[1/4] Auditing existing sections in {pack_path.name} ...", flush=True)
    for s in ("dense.index", "mtp/dense", "mtp/dense.index", "mtp/experts", "hc8", "meta"):
        if not m.verify(s):
            raise SystemExit(f"graft-mtp-v2: existing section {s!r} failed SHA-256 check; aborting")

    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    arch = meta.get("arch") or kv.get("general.architecture")
    if arch != "qwen4exp":
        raise SystemExit(f"graft-mtp-v2: expected qwen4exp pack, got {arch!r}")

    mtp = S.MtpFromGguf(str(mtp_gguf))
    trunk_h = int(kv.get("qwen4exp.embedding_length", mtp.h))
    trunk_ff = int(kv.get("qwen4exp.expert_feed_forward_length", mtp.ff))
    trunk_ne = int(kv.get("qwen4exp.expert_count", mtp.ne))
    if (mtp.h, mtp.ff, mtp.ne) != (trunk_h, trunk_ff, trunk_ne):
        raise SystemExit(
            f"graft-mtp-v2: geometry mismatch: MTP GGUF is (H={mtp.h}, FF={mtp.ff}, NE={mtp.ne}) "
            f"vs pack (H={trunk_h}, FF={trunk_ff}, NE={trunk_ne})"
        )

    new_src_sha = mtp.source_sha256()
    old_mtp_meta = meta.get("mtp") or {}
    old_src_sha = old_mtp_meta.get("source_sha256")
    if old_src_sha == new_src_sha and not force:
        print(f"skip: {pack_path.name} already carries MTP source_sha256={new_src_sha[:16]}... (use --force to rewrite)")
        return {"status": "skipped_already_grafted", "pack": str(pack_path), "source_sha256": new_src_sha}

    print(
        f"[2/4] Quantizing & building MTP v2 sections from {mtp_gguf.name} "
        f"(layer={mtp.layer}, H={mtp.h}, FF={mtp.ff}, NE={mtp.ne}, workers={workers}) ...",
        flush=True,
    )
    t_build = time.time()
    new_mtp_dense = b"".join(mtp.dense_chunks())
    new_mtp_index = mtp.dense_index()
    n_workers = max(1, min(workers, mtp.n_expert))
    if n_workers > 1:
        with multiprocessing.Pool(n_workers) as pool:
            new_mtp_experts = b"".join(mtp.expert_chunks(pool))
    else:
        new_mtp_experts = b"".join(mtp.expert_chunks())

    if len(new_mtp_experts) != mtp.expert_bytes:
        raise SystemExit(
            f"graft-mtp-v2: mtp/experts size mismatch ({len(new_mtp_experts)} != {mtp.expert_bytes})"
        )

    dense_index_bytes = m.read("dense.index")
    dense_off, dense_len = m.section("dense")
    with open(pack_path, "rb") as pack_ro:
        def read_for_hc8(sec: str, off: int, size: int) -> bytes:
            if sec == "mtp/dense":
                if off < 0 or off + size > len(new_mtp_dense):
                    raise ValueError("hc8 read out of range in new mtp/dense")
                return new_mtp_dense[off:off + size]
            if sec == "dense":
                if off < 0 or off + size > dense_len:
                    raise ValueError("hc8 read out of range in trunk dense")
                pack_ro.seek(dense_off + off)
                return pack_ro.read(size)
            raise ValueError(f"unexpected section requested by hc8: {sec}")

        new_hc8 = H.section(read_for_hc8, dense_index_bytes, new_mtp_index)

    old_hc_map = H.read_table(m.read("hc8"))
    new_hc_map = H.read_table(new_hc8)
    trunk_diff = [k for k in old_hc_map if not k.startswith("mtp.") and old_hc_map[k] != new_hc_map.get(k)]
    mtp_changed = [k for k in new_hc_map if k.startswith("mtp.") and old_hc_map.get(k) != new_hc_map[k]]
    if trunk_diff:
        raise SystemExit(f"graft-mtp-v2: trunk hc8 invariance check failed on {trunk_diff[:4]}")

    build_s = time.time() - t_build
    print(
        f"      Built in {build_s:.2f} s: "
        f"mtp/dense={len(new_mtp_dense) / (1 << 20):.2f} MiB, "
        f"mtp/experts={len(new_mtp_experts) / (1 << 20):.2f} MiB (Q2_0), "
        f"hc8={len(new_hc8) / (1 << 20):.2f} MiB ({len(mtp_changed)}/8 mtp.* hc8 matrices updated)",
        flush=True,
    )

    new_meta_obj = dict(meta)
    had_draft_vocab = "mtp/draft_vocab" in m.sections
    new_meta_obj["mtp"] = {
        "source_sha256": new_src_sha,
        "expert_format": "q2_0",
        "draft_vocab": bool(old_mtp_meta.get("draft_vocab", had_draft_vocab)),
        "dense": {"tuning": None},
        "grafted_from": {
            "path": mtp_gguf.name,
            "size": mtp_gguf.stat().st_size,
            "sha256": new_src_sha,
            "previous_source_sha256": old_src_sha,
        },
    }
    src_rec = convert_mod.source_record(mtp_gguf)
    sources = list(new_meta_obj.get("sources") or [])
    sources = [s for s in sources if not (isinstance(s, dict) and str(s.get("path", "")).startswith("mtp-"))]
    sources.append(src_rec)
    new_meta_obj["sources"] = sources
    new_meta_bytes = json.dumps(new_meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    ordered = sorted(((k, v[0], v[1], v[2]) for k, v in m.sections.items()), key=lambda x: x[1])
    file_bytes = os.path.getsize(pack_path)
    slot_cap: dict[str, int] = {}
    for idx, (k, off, sz, _) in enumerate(ordered):
        next_off = ordered[idx + 1][1] if idx + 1 < len(ordered) else file_bytes
        slot_cap[k] = next_off - off
    last_section_name = ordered[-1][0]

    replacements = {
        "mtp/dense": new_mtp_dense,
        "mtp/dense.index": new_mtp_index,
        "mtp/experts": new_mtp_experts,
        "hc8": new_hc8,
    }
    section_checks = {}
    for sec, payload in replacements.items():
        old_off, old_sz = m.section(sec)
        cap = slot_cap[sec]
        if sec != last_section_name and len(payload) > cap:
            raise SystemExit(
                f"graft-mtp-v2: new {sec} ({len(payload)} B) exceeds in-place 2 MiB slot capacity ({cap} B)"
            )
        section_checks[sec] = {
            "offset": old_off,
            "old_bytes": old_sz,
            "new_bytes": len(payload),
            "slot_capacity_bytes": cap,
            "new_sha256": sha256_bytes(payload),
        }
        print(
            f"      Slot check {sec:<16}: old={old_sz:>10} B -> new={len(payload):>10} B (slot_cap={cap} B) OK"
        )

    meta_off, meta_old_sz = m.section("meta")
    relocate_meta = False
    if last_section_name == "meta":
        new_meta_off = meta_off
        new_file_bytes = new_meta_off + len(new_meta_bytes)
    elif len(new_meta_bytes) <= slot_cap["meta"]:
        new_meta_off = meta_off
        new_file_bytes = file_bytes
    else:
        relocate_meta = True
        new_meta_off = MF._align(file_bytes)
        new_file_bytes = new_meta_off + len(new_meta_bytes)

    section_checks["meta"] = {
        "offset": new_meta_off,
        "old_bytes": meta_old_sz,
        "new_bytes": len(new_meta_bytes),
        "relocated": relocate_meta,
        "new_sha256": sha256_bytes(new_meta_bytes),
    }
    print(
        f"      Slot check {'meta':<16}: old={meta_old_sz:>10} B -> new={len(new_meta_bytes):>10} B "
        f"({'relocated past EOF' if relocate_meta else 'in-place'}) OK"
    )

    result = {
        "status": "dry_run_ok" if dry_run else "grafted_ok",
        "pack": str(pack_path),
        "mtp_gguf": str(mtp_gguf),
        "old_mtp_source_sha256": old_src_sha,
        "new_mtp_source_sha256": new_src_sha,
        "old_file_bytes": file_bytes,
        "new_file_bytes": new_file_bytes,
        "mtp_hc8_matrices_updated": len(mtp_changed),
        "trunk_hc8_matrices_preserved": len(old_hc_map) - len(mtp_changed),
        "sections": section_checks,
    }

    if dry_run:
        if manifest_out:
            manifest_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"[dry-run] All checks passed for {pack_path.name} ({new_file_bytes / (1 << 30):.3f} GiB); no bytes written."
        )
        return result

    assert undo_dir is not None
    print(f"[3/4] Writing bit-exact undo backup to {undo_dir} ...", flush=True)
    undo_dir.mkdir(parents=True, exist_ok=False)
    with open(pack_path, "rb") as f_in:
        orig_head = f_in.read(MF.HEADER_BYTES)
        with open(undo_dir / "header.bin", "wb") as hf:
            hf.write(orig_head)
            fsync_file(hf)

        backed = []
        for sec in ("mtp/dense", "mtp/dense.index", "mtp/experts", "hc8", "meta"):
            off, sz = m.section(sec)
            f_in.seek(off)
            raw = f_in.read(sz)
            fn = safe_section_filename(sec)
            with open(undo_dir / fn, "wb") as bf:
                bf.write(raw)
                fsync_file(bf)
            new_len = len(new_meta_bytes) if sec == "meta" and not relocate_meta else len(replacements.get(sec, b""))
            backed.append({
                "name": sec,
                "offset": off,
                "bytes": sz,
                "sha256": sha256_bytes(raw),
                "file": fn,
                "zero_tail": max(0, new_len - sz),
            })

    undo_manifest_bytes = json.dumps(
        {
            "pack": str(pack_path),
            "old_file_bytes": file_bytes,
            "new_file_bytes": new_file_bytes,
            "mtp_gguf": str(mtp_gguf),
            "new_mtp_source_sha256": new_src_sha,
            "backed_up_sections": backed,
        },
        indent=2,
    ).encode("utf-8")
    with open(undo_dir / "undo_manifest.json", "wb") as mf:
        mf.write(undo_manifest_bytes)
        fsync_file(mf)

    print(f"[4/4] Atomically grafting MTP v2 + hc8 + meta into {pack_path.name} ...", flush=True)
    magic, version, _, hdr_file_bytes, reserved = MF.HEADER.unpack_from(orig_head, 0)
    if hdr_file_bytes != file_bytes:
        raise SystemExit(f"graft-mtp-v2: file size {file_bytes} disagrees with header {hdr_file_bytes}")

    with open(pack_path, "r+b") as f:
        for sec, payload in replacements.items():
            off, old_sz = m.section(sec)
            f.seek(off)
            f.write(payload)
            if old_sz > len(payload):
                f.write(b"\0" * (old_sz - len(payload)))

        if relocate_meta:
            f.seek(file_bytes)
            f.write(b"\0" * (new_meta_off - file_bytes))
            f.write(new_meta_bytes)
        else:
            f.seek(new_meta_off)
            f.write(new_meta_bytes)
            if meta_old_sz > len(new_meta_bytes) and last_section_name != "meta":
                f.write(b"\0" * (meta_old_sz - len(new_meta_bytes)))

        fsync_file(f)

        new_table = []
        for k in m.names():
            if k in replacements:
                off, _ = m.section(k)
                payload = replacements[k]
                new_table.append((k, off, len(payload), hashlib.sha256(payload).digest()))
            elif k == "meta":
                new_table.append(("meta", new_meta_off, len(new_meta_bytes), hashlib.sha256(new_meta_bytes).digest()))
            else:
                off, sz, dg = m.sections[k]
                new_table.append((k, off, sz, dg))

        new_head = MF.HEADER.pack(magic, version, len(new_table), new_file_bytes, reserved)
        new_head += b"".join(MF.ENTRY.pack(k.encode(), o, b, d, b"\0" * 16) for k, o, b, d in new_table)
        if len(new_head) > MF.HEADER_BYTES:
            raise SystemExit("graft-mtp-v2: section header overflow")

        f.seek(0)
        f.write(new_head + b"\0" * (MF.HEADER_BYTES - len(new_head)))
        if new_file_bytes < os.path.getsize(pack_path):
            f.truncate(new_file_bytes)
        if relocate_meta:
            f.seek(meta_off)
            f.write(b"\0" * meta_old_sz)
        fsync_file(f)

    m_after = MF.ModelFile(str(pack_path))
    for sec in ("dense.index", "mtp/dense", "mtp/dense.index", "mtp/experts", "hc8", "meta"):
        if not m_after.verify(sec):
            raise SystemExit(f"graft-mtp-v2: post-graft SHA-256 verification FAILED on {sec}; run --rollback!")

    result["elapsed_s"] = round(time.time() - t0, 3)
    result["undo_dir"] = str(undo_dir)
    if manifest_out:
        manifest_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"done: grafted {mtp_gguf.name} -> {pack_path.name} "
        f"({new_file_bytes / (1 << 30):.3f} GiB) in {result['elapsed_s']:.2f} s (all SHA-256 checks PASS)"
    )
    return result


def run_selftest(tools_dir: Path) -> None:
    import numpy as np
    import gguf_writer as GW  # type: ignore
    import ggufq  # type: ignore
    import hc8 as H  # type: ignore
    import model_file as MF  # type: ignore
    import model_sections as S  # type: ignore
    import convert as convert_mod  # type: ignore

    def bf16_raw(arr: np.ndarray) -> bytes:
        return ggufq.quantize(np.ascontiguousarray(arr, dtype=np.float32), ggufq.GGMLQuantizationType.BF16).tobytes()

    def make_mtp_gguf(path: Path, seed: int) -> None:
        rng = np.random.default_rng(seed)
        H_DIM, FF_DIM, NE, HC, LR = 64, 64, 4, 4, 32
        w = GW.GGUFWriter()
        w.add("general.architecture", "qwen4exp")
        w.add("qwen4exp.embedding_length", H_DIM, "u32")
        w.add("qwen4exp.expert_feed_forward_length", FF_DIM, "u32")
        w.add("qwen4exp.expert_count", NE, "u32")
        w.add("qwen4exp.hyper_connection.count", HC, "u32")
        w.add("qwen4exp.hyper_connection.low_rank", LR, "u32")

        def add_bf16(name: str, ne0: int, ne1: int) -> None:
            arr = (rng.standard_normal((ne1, ne0)) * 0.1).astype(np.float32)
            w.add_raw(name, [ne0, ne1], "BF16", bf16_raw(arr))

        def add_bf16_3d(name: str, ne0: int, ne1: int, ne2: int) -> None:
            arr = (rng.standard_normal((ne2, ne1, ne0)) * 0.1).astype(np.float32)
            w.add_raw(name, [ne0, ne1, ne2], "BF16", bf16_raw(arr))

        def add_f32_1d(name: str, n: int) -> None:
            w.add_f32(name, np.ones(n, dtype=np.float32) * (1.0 + 0.01 * seed))

        L = 0
        add_bf16(f"blk.{L}.nextn.eh_proj.weight", 2 * H_DIM, H_DIM)
        add_f32_1d(f"blk.{L}.nextn.enorm.weight", H_DIM)
        add_f32_1d(f"blk.{L}.nextn.hnorm.weight", H_DIM)
        add_f32_1d(f"blk.{L}.nextn.hc_head_norm.weight", HC * H_DIM)
        add_bf16(f"blk.{L}.nextn.hc_head_down.weight", HC * H_DIM, LR)
        add_bf16(f"blk.{L}.nextn.hc_head_up.weight", LR, H_DIM)
        for gname in ("hc_attn", "hc_ffn"):
            add_f32_1d(f"blk.{L}.{gname}_norm.weight", HC * H_DIM)
            add_bf16(f"blk.{L}.{gname}_up.weight", LR, HC * H_DIM)
            add_bf16(f"blk.{L}.{gname}_down_inject.weight", HC * H_DIM, LR + HC)
        for suf in ("attn_q", "attn_k", "attn_v", "attn_output"):
            add_bf16(f"blk.{L}.{suf}.weight", H_DIM, H_DIM)
        add_f32_1d(f"blk.{L}.attn_q_norm.weight", 64)
        add_f32_1d(f"blk.{L}.attn_k_norm.weight", 64)
        add_bf16(f"blk.{L}.indexer.q_proj.weight", H_DIM, 64)
        add_bf16(f"blk.{L}.indexer.k_proj.weight", H_DIM, 64)
        add_f32_1d(f"blk.{L}.indexer.q_norm.weight", 64)
        add_f32_1d(f"blk.{L}.indexer.k_norm.weight", 64)
        add_bf16(f"blk.{L}.ffn_gate_inp.weight", H_DIM, NE)
        add_bf16(f"blk.{L}.ffn_gate_inp_shexp.weight", H_DIM, 1)
        add_bf16(f"blk.{L}.ffn_gate_shexp.weight", H_DIM, FF_DIM)
        add_bf16(f"blk.{L}.ffn_up_shexp.weight", H_DIM, FF_DIM)
        add_bf16(f"blk.{L}.ffn_down_shexp.weight", FF_DIM, H_DIM)
        add_bf16_3d(f"blk.{L}.ffn_gate_exps.weight", H_DIM, FF_DIM, NE)
        add_bf16_3d(f"blk.{L}.ffn_up_exps.weight", H_DIM, FF_DIM, NE)
        add_bf16_3d(f"blk.{L}.ffn_down_exps.weight", FF_DIM, H_DIM, NE)
        w.write(path)

    with tempfile.TemporaryDirectory(prefix="graft-mtp-selftest-") as td_str:
        td = Path(td_str)
        mtp_v1, mtp_v2 = td / "mtp-v1.gguf", td / "mtp-v2.gguf"
        make_mtp_gguf(mtp_v1, seed=1)
        make_mtp_gguf(mtp_v2, seed=2)

        m1 = S.MtpFromGguf(mtp_v1)
        d1 = b"".join(m1.dense_chunks())
        i1 = m1.dense_index()
        e1 = b"".join(m1.expert_chunks())
        trunk_hc_bf16 = bf16_raw(np.ones((32, 256), dtype=np.float32) * 0.25)
        dense_idx = (
            f"# dense index v3\n# align 64 pool {len(trunk_hc_bf16)} tensors 1\n"
            f"blk.0.hc_attn_down.weight 0 4 0 {len(trunk_hc_bf16)} 0 {len(trunk_hc_bf16)} 256 32 0 0 1 0 0 0 0 0 0 0\n"
        ).encode()

        pack = td / "selftest.basalt"
        mw = MF.ModelWriter(str(pack))
        mw.add_bytes("dense", trunk_hc_bf16)
        mw.add_bytes("dense.index", dense_idx)
        mw.add_bytes("mtp/dense", d1)
        mw.add_bytes("mtp/dense.index", i1)
        mw.add_bytes("mtp/experts", e1)
        mw.add_bytes("dflash2/data", b"DFLASH2_UNTOUCHED" * 256)
        hc1 = H.section(lambda sec, off, sz: (trunk_hc_bf16 if sec == "dense" else d1)[off:off + sz], dense_idx, i1)
        mw.add_bytes("hc8", hc1)
        meta1 = {
            "format": "basalt",
            "version": 2,
            "gguf_kv": {
                "general.architecture": "qwen4exp",
                "qwen4exp.embedding_length": 64,
                "qwen4exp.expert_feed_forward_length": 64,
                "qwen4exp.expert_count": 4,
            },
            "mtp": {"source_sha256": m1.source_sha256(), "expert_format": "q2_0", "draft_vocab": False},
            "sources": [{"path": "mtp-v1.gguf", "size": mtp_v1.stat().st_size}],
        }
        mw.add_bytes("meta", json.dumps(meta1).encode())
        mw.close()

        orig_sha = sha256_bytes(pack.read_bytes())
        graft_pack(MF, S, H, convert_mod, mtp_v2, pack, None, None, 2, dry_run=True, force=False)
        assert sha256_bytes(pack.read_bytes()) == orig_sha, "dry-run altered pack"

        undo = td / "undo"
        res = graft_pack(MF, S, H, convert_mod, mtp_v2, pack, undo, td / "manifest.json", 2, dry_run=False, force=False)
        assert res["mtp_hc8_matrices_updated"] == 8
        mf_after = MF.ModelFile(str(pack))
        for sec in mf_after.names():
            assert mf_after.verify(sec), f"verify failed on {sec}"
        assert mf_after.read("dflash2/data") == b"DFLASH2_UNTOUCHED" * 256

        rollback_pack(MF, pack, undo)
        assert sha256_bytes(pack.read_bytes()) == orig_sha, "rollback not bit-exact"
        print("graft-mtp-v2 selftest: PASS (dry-run, atomic graft, hc8 update, and bit-exact rollback verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Atomically graft Qwen4-35B-A3B MTP v2 GGUF into an existing .basalt pack.")
    ap.add_argument("--mtp-gguf", help="Standalone MTP v2 GGUF (e.g. mtp-Qwen4-35B-A3B-BF16-v2.gguf)")
    ap.add_argument("--into", help="Target .basalt v2 pack to update in place")
    ap.add_argument("--undo-dir", help="Directory to store bit-exact rollback backup (~642 MiB)")
    ap.add_argument("--manifest", help="Optional JSON output path recording section offsets and SHA-256s")
    ap.add_argument("--rollback", action="store_true", help="Restore --into pack bit-for-bit from --undo-dir")
    ap.add_argument("--dry-run", action="store_true", help="Build and validate MTP v2 + hc8 without modifying --into")
    ap.add_argument("--force", action="store_true", help="Graft even if source_sha256 matches existing meta.mtp")
    ap.add_argument("--selftest", action="store_true", help="Run offline synthetic round-trip + rollback self-test")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8), help="Worker processes for Q2_0 MTP experts")
    ap.add_argument("--basalt-dir", help="Path to Basalt-Ada repository root")
    args = ap.parse_args()

    tools_dir = locate_basalt_tools(args.basalt_dir)
    sys.path.insert(0, str(tools_dir))
    sys.path.insert(0, str(tools_dir / "convert"))

    if args.selftest:
        run_selftest(tools_dir)
        return

    if not args.into:
        raise SystemExit("graft-mtp-v2: --into is required (or pass --selftest)")

    import model_file as MF  # type: ignore
    import model_sections as S  # type: ignore
    import hc8 as H  # type: ignore
    import convert as convert_mod  # type: ignore

    pack_path = Path(args.into).resolve()
    undo_dir = Path(args.undo_dir).resolve() if args.undo_dir else None
    manifest_out = Path(args.manifest).resolve() if args.manifest else None

    if args.rollback:
        if undo_dir is None:
            raise SystemExit("graft-mtp-v2: --rollback requires --undo-dir")
        rollback_pack(MF, pack_path, undo_dir)
        return

    if not args.mtp_gguf:
        raise SystemExit("graft-mtp-v2: --mtp-gguf is required unless --rollback or --selftest is used")

    graft_pack(
        MF=MF,
        S=S,
        H=H,
        convert_mod=convert_mod,
        mtp_gguf=Path(args.mtp_gguf).resolve(),
        pack_path=pack_path,
        undo_dir=undo_dir,
        manifest_out=manifest_out,
        workers=args.workers,
        dry_run=args.dry_run,
        force=args.force,
    )


if __name__ == "__main__":
    main()
