#!/usr/bin/env python3
"""Single-source-of-truth synchronizer and offline Stage-0 freshness gate for the Basalt-Ada dual-repo workspace.

Eliminates manual number/hash drift across `AGENTS.md`, `README.md`, `patch/*.patch`, and `docs/active/*`:
  1. `--export-patches`: Exports missing/updated commits above `620095845f86` from `Basalt-Ada/` into `patch/`.
  2. `--sync`: Regenerates `docs/active/patch_catalog.md`, `docs/active/quant_support_matrix.md`, and refreshes
     the `<!-- BEGIN AUTO-STATE --> ... <!-- END AUTO-STATE -->` blocks inside `AGENTS.md` and `README.md`.
  3. `--verify-replay`: Replays `patch/*.patch` onto `620095845f86` in an isolated temporary git worktree and
     asserts `0` diff bytes against `Basalt-Ada` HEAD.
  4. `--check`: Fast (<1s) read-only verification gate asserting patch sequence integrity, target & preset counts,
     symlink & inner-repo `AGENTS.md` presence, zero stale `AUTO-STATE` blocks, and zero broken relative Markdown links
     across both outer and inner `AGENTS.md` / active docs.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_ANCHOR = "620095845f868e4cb618fd3e092905a35fe31ecb"
AUTO_BEGIN = "<!-- BEGIN AUTO-STATE -->"
AUTO_END = "<!-- END AUTO-STATE -->"


def _git(repo: pathlib.Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        capture_output=True,
        text=True,
    )


def _branch_info(repo: pathlib.Path) -> tuple[bool, str]:
    """Return (is_symbolic_branch, branch_name_or_short_sha)."""
    p = _git(repo, "symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    if p.returncode == 0 and p.stdout.strip():
        return True, p.stdout.strip()
    return False, _git(repo, "rev-parse", "--short=12", "HEAD").stdout.strip()


def read_build_targets(root: pathlib.Path = ROOT) -> tuple[list[str], list[str]]:
    path = root / "configs" / "build_targets_qwen4.txt"
    if not path.is_file():
        raise RuntimeError(f"Missing {path}")
    all_targets: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            all_targets.append(line)
    shipped = [t for t in all_targets if t.startswith("basalt")]
    return shipped, all_targets


def export_new_patches(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> int:
    bdir = basalt_dir or (root / "Basalt-Ada")
    if not (bdir / ".git").exists():
        raise RuntimeError(f"Inner repo not found at {bdir}")
    patch_dir = root / "patch"
    patch_dir.mkdir(parents=True, exist_ok=True)

    commits = [
        c.strip()
        for c in _git(bdir, "rev-list", "--reverse", f"{UPSTREAM_ANCHOR}..HEAD").stdout.splitlines()
        if c.strip()
    ]
    existing = sorted(patch_dir.glob("*.patch"))

    # Keep unchanged prefix patches byte-for-byte intact to avoid unnecessary git churn; export from first mismatch/new index.
    start_idx = 0
    for idx, sha in enumerate(commits):
        prefix = f"{idx + 1:04d}-"
        matches = [p for p in existing if p.name.startswith(prefix)]
        if len(matches) == 1:
            first_line = matches[0].read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if first_line.startswith(f"From {sha}"):
                start_idx = idx + 1
                continue
        break

    for p in existing:
        m = re.match(r"^(\d{4})-", p.name)
        if not m or int(m.group(1)) > start_idx:
            p.unlink()

    if start_idx < len(commits):
        rev_range = f"{UPSTREAM_ANCHOR}..HEAD" if start_idx == 0 else f"{commits[start_idx - 1]}..HEAD"
        _git(
            bdir,
            "format-patch",
            "--no-numbered",
            f"--start-number={start_idx + 1}",
            "-o",
            str(patch_dir),
            rev_range,
        )
    return len(commits)


def _classify_patch(subject: str, files: list[str]) -> str:
    """Classify a patch primarily by Conventional Commit scope and touched file paths."""
    CAT_SPEC = "DFlash2 / MTP 无损投机解码"
    CAT_QSA = "QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE"
    CAT_MOE = "MoE 专家路由 / 融合预填充与解码"
    CAT_DENSE = "稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头"
    CAT_SERVE = "持久化服务 / 共享 PLE / 弹性显存与会话快照"
    CAT_TOOLS = "工具链 / 转换器 / Agent 规范与硬件门禁"

    m_cc = re.match(r"^[a-z0-9_,/-]+(?:\(([^)]+)\))?!?:\s*(.*)$", subject.strip(), flags=re.I)
    scope_tokens = {
        tok.strip().lower()
        for tok in (m_cc.group(1).split(",") if (m_cc and m_cc.group(1)) else [])
        if tok.strip()
    }
    title_body = (m_cc.group(2) if m_cc else subject).lower()
    lower_files = [f.lower() for f in files]

    # 1. Pure docs/tools/agents/device-probe patches go straight to CAT_TOOLS
    if scope_tokens and scope_tokens.issubset({"agents", "docs", "tools", "convert", "sm_89", "device", "cmake", "platform", "cli"}):
        if not any("kernels/" in f and not f.endswith("device.cu") for f in lower_files):
            return CAT_TOOLS
    if lower_files and all(
        f.startswith(("tools/", "docs/", "cmake/")) or f.endswith("agents.md") for f in lower_files
    ):
        return CAT_TOOLS

    # 2. Score file-path affinity across engine & tooling subsystems
    scores = {CAT_SPEC: 0, CAT_QSA: 0, CAT_MOE: 0, CAT_DENSE: 0, CAT_SERVE: 0, CAT_TOOLS: 0}
    for f in lower_files:
        if any(p in f for p in ("dflash2", "/mtp/", "src/spec/", "draft_policy", "gqa_attn")):
            scores[CAT_SPEC] += 3
        if any(p in f for p in ("qsa", "kv_stream", "kv_q4", "kv_q8", "kv_hybrid", "rope", "nvfp4_idx")):
            scores[CAT_QSA] += 3
        if any(p in f for p in ("dec_moe", "moe_fused", "pk_moe", "shared_expert", "router", "expert_grouped", "mmq")):
            scores[CAT_MOE] += 3
        if any(p in f for p in ("dense_tc", "hc8", "hc_fused", "fused_gr", "q6k_", "q80_", "q5k_head", "bf16_gemv", "native_head")):
            scores[CAT_DENSE] += 3
        if any(p in f for p in ("/serve/", "/conversation/", "ple_reader", "ngram", "loan", "expert_cache", "expert_tier")):
            scores[CAT_SERVE] += 3
        if f.startswith(("tools/", "cmake/", "docs/")) or any(
            p in f for p in ("agents.md", "cmakelists.txt", "device.cu", "device.hpp", "device_main.cpp")
        ):
            scores[CAT_TOOLS] += 3

    # 3. Tie-break / boost with explicit Conventional Commit scope tokens, then exact title keywords
    for tok in scope_tokens:
        if tok in {"dflash2", "mtp", "spec", "sampler"}:
            scores[CAT_SPEC] += 4
        elif tok in {"qsa", "kv", "nvfp4", "rope", "longctx"}:
            scores[CAT_QSA] += 4
        elif tok in {"moe", "dec_moe", "router", "mmq", "gsq"}:
            scores[CAT_MOE] += 4
        elif tok in {"dense_tc", "hc8", "hc_fused", "vhead", "bf16", "head"}:
            scores[CAT_DENSE] += 4
        elif tok in {"serve", "ple", "cache", "loan", "trim", "bcs"}:
            scores[CAT_SERVE] += 4
        elif tok in {"tools", "agents", "docs", "convert", "device", "cmake", "platform", "cli"}:
            scores[CAT_TOOLS] += 4

    if max(scores.values()) > 0:
        best_cat = max(scores, key=lambda k: scores[k])
        if scores[best_cat] >= 3:
            return best_cat

    if any(k in title_body for k in ("dflash2", "mtp", "draftpolicy", "relaxed-drafting")):
        return CAT_SPEC
    if any(k in title_body for k in ("qsa", "nvfp4", "kv stream", "rope")):
        return CAT_QSA
    if any(k in title_body for k in ("moe", "router", "shared-expert", "sub-8")):
        return CAT_MOE
    if any(k in title_body for k in ("dense_tc", "hc8", "hc_fused", "vhead", "bf16")):
        return CAT_DENSE
    if any(k in title_body for k in ("serve", "ple", "conv_cache", "trim", "loan")):
        return CAT_SERVE
    return CAT_TOOLS


def build_patch_catalog_md(root: pathlib.Path = ROOT) -> str:
    patches = sorted((root / "patch").glob("*.patch"))
    rows: list[tuple[int, str, str, str, int]] = []
    by_cat: dict[str, list[int]] = {}

    for pat in patches:
        m_num = re.match(r"^(\d{4})-", pat.name)
        num = int(m_num.group(1)) if m_num else 0
        txt = pat.read_text(encoding="utf-8", errors="replace")
        hdr, _, _diff_part = txt.partition("\n---\n")

        subj_lines: list[str] = []
        in_subj = False
        sha12 = "?"
        for line in hdr.splitlines():
            if line.startswith("From ") and len(line.split()) >= 2:
                sha12 = line.split()[1][:12]
            if line.startswith("Subject:"):
                in_subj = True
                subj_lines.append(re.sub(r"^Subject:\s*(\[PATCH[^\]]*\]\s*)?", "", line).strip())
            elif in_subj:
                if line.startswith(" ") or line.startswith("\t"):
                    subj_lines.append(line.strip())
                else:
                    in_subj = False
        subject = " ".join(subj_lines)
        files = re.findall(r"^\+\+\+ b/(.+)$", txt, flags=re.M)
        cat = _classify_patch(subject, files)
        by_cat.setdefault(cat, []).append(num)
        rows.append((num, sha12, cat, subject, len(files)))

    lines = [
        f"# Basalt-Ada 正交纯文本补丁栈目录（`0001..{len(patches):04d}`）",
        "",
        f"> 本文件由 `./scripts/sync-iter.py --sync` 自动从 `patch/*.patch`（上游锚点 `KurrynDev13/Basalt-Ada@{UPSTREAM_ANCHOR[:12]}`）生成；严禁手工编辑。",
        "",
        "## 1. 按子系统分组速查（Agent 改码前先查冲突域）",
        "",
        "| 子系统域 | 补丁数量 | 涉及补丁编号 |",
        "| :--- | :---: | :--- |",
    ]
    for cat in sorted(by_cat):
        nums = ", ".join(f"`{n:04d}`" for n in by_cat[cat])
        lines.append(f"| **{cat}** | {len(by_cat[cat])} | {nums} |")

    lines.extend([
        "",
        f"## 2. 全栈线性序列明细（共 {len(patches)} 枚，`git am --3way` 零冲突）",
        "",
        "| 编号 | 内层 Commit | 子系统域 | 改动文件数 | 主题摘要（Conventional Commits） |",
        "| :---: | :---: | :--- | :---: | :--- |",
    ])
    for num, sha12, cat, subject, n_files in rows:
        safe_subj = subject.replace("|", "\\|")
        lines.append(f"| `{num:04d}` | `{sha12}` | {cat} | {n_files} | {safe_subj} |")
    lines.append("")
    return "\n".join(lines)


def build_auto_state_block(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> str:
    bdir = basalt_dir or (root / "Basalt-Ada")
    patches = sorted((root / "patch").glob("*.patch"))
    cfgs = [p for p in sorted((root / "configs").glob("*.json")) if not p.name.endswith(".totals.json")]
    shipped, all_targets = read_build_targets(root)

    inner_head = _git(bdir, "rev-parse", "--short=12", "HEAD").stdout.strip() if (bdir / ".git").exists() else "unknown"
    n_pat = len(patches)
    pat_span = f"0001..{n_pat:04d}" if n_pat else "none"
    return "\n".join([
        AUTO_BEGIN,
        "| 实时同步维度（`sync-iter.py` 单一事实源） | 当前核验状态 |",
        "| :--- | :--- |",
        f"| **内层引擎基线 / 上游根锚点** | `Basalt-Ada@{inner_head}`（相对 `KurrynDev13/Basalt-Ada@{UPSTREAM_ANCHOR[:12]}` 线性正交栈，双仓 `1:1` 同名分支对齐） |",
        f"| **正交纯文本补丁栈 (`patch/`)** | **{n_pat} 枚**（`patch/{pat_span}-*.patch`，`0` 个 `.tgz` 包，子系统索引见 [patch_catalog.md](docs/active/patch_catalog.md)） |",
        f"| **隔离构建目标 (`build_targets_qwen4.txt`)** | **{len(all_targets)} 个目标**（{len(shipped)} 个核心可执行程序 + {len(all_targets) - len(shipped)} 个 C++20/AVX-512 与 `sm_89` CUDA Parity 测试） |",
        f"| **生产无损配置矩阵 (`configs/`)** | **{len(cfgs)} 套正交 v2 JSON**（`iq4 / gsq / q5` × `256k / 512k / 1m / dual`，锁死 `rd=0.0`, `vision=\"off\"`, `ple-io=\"direct\"`） |",
        f"| **硬件与量化覆盖真值表** | `RTX 4070 12GB` (`sm_89`, 46 SMs, 36 MiB L2, `gpu_unlock` 2× FP32-acc MMA) · [量化快路径矩阵](docs/active/quant_support_matrix.md) · [八大不变量](docs/active/invariants_and_sm89.md) |",
        AUTO_END,
    ])


def _replace_auto_block(text: str, new_block: str, label: str) -> str:
    if AUTO_BEGIN not in text or AUTO_END not in text:
        raise RuntimeError(f"{label} is missing {AUTO_BEGIN} ... {AUTO_END} markers")
    pattern = re.compile(re.escape(AUTO_BEGIN) + r".*?" + re.escape(AUTO_END), flags=re.S)
    return pattern.sub(new_block, text, count=1)


def verify_patch_replay(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> None:
    bdir = basalt_dir or (root / "Basalt-Ada")
    patches = [str(p.resolve()) for p in sorted((root / "patch").glob("*.patch"))]
    if not patches:
        raise RuntimeError("No patches found in patch/")
    tmp_wt = pathlib.Path(tempfile.mkdtemp(prefix="basalt-patch-replay-"))
    try:
        _git(bdir, "worktree", "add", "--detach", str(tmp_wt), UPSTREAM_ANCHOR)
        _git(tmp_wt, "-c", "user.name=BasaltVerify", "-c", "user.email=verify@basalt.local", "am", "--3way", *patches)
        diff = subprocess.run(
            ["git", "-C", str(tmp_wt), "diff", "--binary", "HEAD", _git(bdir, "rev-parse", "HEAD").stdout.strip()],
            check=True,
            capture_output=True,
        )
        if len(diff.stdout) != 0:
            raise RuntimeError(f"Patch replay diff against Basalt-Ada HEAD is {len(diff.stdout)} bytes (expected 0)")
        print(f"OK: Replayed {len(patches)} patches onto {UPSTREAM_ANCHOR[:12]} with REPLAY_DIFF_BYTES = 0.")
    finally:
        _git(bdir, "worktree", "remove", "--force", str(tmp_wt), check=False)
        shutil.rmtree(tmp_wt, ignore_errors=True)


def check_markdown_links(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> list[str]:
    bdir = basalt_dir or (root / "Basalt-Ada")
    md_files: list[tuple[pathlib.Path, pathlib.Path]] = []
    for rel in ("AGENTS.md", "README.md", "container/README.md", "docs/INDEX.md"):
        p = root / rel
        if p.is_file():
            md_files.append((p, root))
    for sub in ("docs/active", "docs/guides"):
        d = root / sub
        if d.is_dir():
            for p in sorted(d.glob("*.md")):
                md_files.append((p, root))
    if (bdir / ".git").exists():
        for irel in ("AGENTS.md", "src/models/qwen4exp/AGENTS.md"):
            ip = bdir / irel
            if ip.is_file():
                md_files.append((ip, bdir))

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    fence_re = re.compile(r"^```")
    errors: list[str] = []
    for md, base in md_files:
        in_fence = False
        for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), start=1):
            if fence_re.match(line.strip()):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for raw_target in link_re.findall(line):
                target = raw_target.strip().split("#", 1)[0].strip()
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (md.parent / target).resolve()
                if not resolved.exists():
                    rel_label = f"Basalt-Ada/{md.relative_to(base)}" if base == bdir else str(md.relative_to(base))
                    errors.append(f"{rel_label}:{lineno}: broken link -> {raw_target}")
    return errors


def run_sync(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None, do_export: bool = False) -> None:
    bdir = basalt_dir or (root / "Basalt-Ada")
    if do_export:
        n = export_new_patches(root, bdir)
        print(f"Exported/verified {n} plain-text patches in patch/.")

    active_dir = root / "docs" / "active"
    active_dir.mkdir(parents=True, exist_ok=True)

    (active_dir / "patch_catalog.md").write_text(build_patch_catalog_md(root), encoding="utf-8")

    auditor = bdir / "tools" / "audit_pack_fastpaths.py"
    if auditor.is_file():
        mat = subprocess.run(
            [sys.executable, str(auditor), "--emit-matrix-md"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        (active_dir / "quant_support_matrix.md").write_text(mat, encoding="utf-8")

    block = build_auto_state_block(root, bdir)
    for doc_name in ("AGENTS.md", "README.md"):
        p = root / doc_name
        if p.is_file() and not p.is_symlink():
            updated = _replace_auto_block(p.read_text(encoding="utf-8"), block, doc_name)
            p.write_text(updated, encoding="utf-8")
    print("OK: Synchronized docs/active/{patch_catalog,quant_support_matrix}.md and AUTO-STATE blocks in AGENTS.md & README.md.")


def run_check(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> int:
    bdir = basalt_dir or (root / "Basalt-Ada")
    problems: list[str] = []

    # 1. Configs & build target list
    cfgs = [p for p in sorted((root / "configs").glob("*.json")) if not p.name.endswith(".totals.json")]
    if len(cfgs) != 12:
        problems.append(f"Expected 12 orthogonal JSON configs, found {len(cfgs)}")
    shipped, all_targets = read_build_targets(root)
    if len(shipped) != 5 or len(all_targets) < 70:
        problems.append(f"Unexpected build_targets_qwen4.txt counts: shipped={len(shipped)}, total={len(all_targets)}")

    # 2. Patch sequence, inner commit count & detached-HEAD-aware dual-repo branch alignment
    patches = sorted((root / "patch").glob("*.patch"))
    tgzs = list((root / "patch").glob("*.tgz"))
    if tgzs:
        problems.append(f"Forbidden .tgz archives in patch/: {tgzs}")
    for idx, pat in enumerate(patches, start=1):
        if not pat.name.startswith(f"{idx:04d}-"):
            problems.append(f"Patch sequence gap at {pat.name} (expected {idx:04d}-*)")
            break
    if (bdir / ".git").exists():
        exp_n = int(_git(bdir, "rev-list", "--count", f"{UPSTREAM_ANCHOR}..HEAD").stdout.strip())
        if len(patches) != exp_n:
            problems.append(f"patch/ count ({len(patches)}) != Basalt-Ada commits above {UPSTREAM_ANCHOR[:12]} ({exp_n})")
        outer_sym, outer_ref = _branch_info(root)
        inner_sym, inner_ref = _branch_info(bdir)
        if outer_sym and inner_sym:
            if outer_ref != inner_ref and outer_ref != "main":
                problems.append(f"Dual-repo branch mismatch: outer={outer_ref} vs inner={inner_ref}")
        elif outer_sym != inner_sym:
            problems.append(
                f"Dual-repo symbolic/detached mismatch: outer={'branch ' + outer_ref if outer_sym else 'detached@' + outer_ref} "
                f"vs inner={'branch ' + inner_ref if inner_sym else 'detached@' + inner_ref}"
            )

    # 3. 3-tier AGENTS.md & symlinks + zero Blackwell poison
    agents_md = root / "AGENTS.md"
    if not agents_md.is_file() or agents_md.is_symlink():
        problems.append("Outer AGENTS.md must be a regular canonical file")
    for link_name in ("AGENT.md", "CLAUDE.md"):
        lp = root / link_name
        if not lp.is_symlink() or os.readlink(lp) != "AGENTS.md":
            problems.append(f"Outer {link_name} must be a symlink to AGENTS.md")
    if (bdir / ".git").exists():
        inner_ag = bdir / "AGENTS.md"
        qwen_ag = bdir / "src" / "models" / "qwen4exp" / "AGENTS.md"
        if not inner_ag.is_file():
            problems.append("Missing inner Basalt-Ada/AGENTS.md")
        elif "built for NVIDIA Blackwell (sm_120)" in inner_ag.read_text(encoding="utf-8"):
            problems.append("Inner Basalt-Ada/AGENTS.md still contains upstream Blackwell (sm_120) poison!")
        if not qwen_ag.is_file():
            problems.append("Missing module-scoped Basalt-Ada/src/models/qwen4exp/AGENTS.md")

    # 4. Root clean of fossil docs & flat docs/ clean of unarchived clutter
    for fossil in ("basalt_ada_deployment_plan.md", "basalt_ada_implementation_report.md"):
        if (root / fossil).exists():
            problems.append(f"Root fossil doc still present: {fossil} (move to docs/archive/iterations/v01/)")
    loose_docs = [p.name for p in (root / "docs").glob("*") if p.is_file() and p.name != "INDEX.md"]
    if loose_docs:
        problems.append(f"Loose top-level files in docs/ (expected only INDEX.md + active/guides/archive): {loose_docs[:5]}")

    # 5. Freshness of AUTO-STATE blocks & generated active catalogs
    expected_block = build_auto_state_block(root, bdir)
    for doc_name in ("AGENTS.md", "README.md"):
        p = root / doc_name
        if p.is_file():
            cur = p.read_text(encoding="utf-8")
            try:
                want = _replace_auto_block(cur, expected_block, doc_name)
                if cur != want:
                    problems.append(f"{doc_name} AUTO-STATE block is out of sync (run ./scripts/sync-iter.py --sync)")
            except RuntimeError as exc:
                problems.append(str(exc))

    cat_path = root / "docs" / "active" / "patch_catalog.md"
    if not cat_path.is_file() or cat_path.read_text(encoding="utf-8") != build_patch_catalog_md(root):
        problems.append("docs/active/patch_catalog.md is missing or out of sync (run ./scripts/sync-iter.py --sync)")

    auditor = bdir / "tools" / "audit_pack_fastpaths.py"
    mat_path = root / "docs" / "active" / "quant_support_matrix.md"
    if auditor.is_file():
        want_mat = subprocess.run(
            [sys.executable, str(auditor), "--emit-matrix-md"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if not mat_path.is_file() or mat_path.read_text(encoding="utf-8") != want_mat:
            problems.append("docs/active/quant_support_matrix.md is missing or out of sync (run ./scripts/sync-iter.py --sync)")

    # 6. Cross-repo Markdown link check (outer + inner AGENTS.md)
    problems.extend(check_markdown_links(root, bdir))

    if problems:
        for pr in problems:
            print(f"FAIL: {pr}", file=sys.stderr)
        return 1

    print(
        f"OK: Workspace sync check passed ({len(patches)} patches, {len(all_targets)} build targets, "
        f"{len(cfgs)} configs, 3-tier AGENTS.md & docs/{'{active,guides,reports,archive}'} verified, 0 broken links)."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronize and verify Basalt-Ada dual-repo metadata & docs.")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="Outer workspace root")
    ap.add_argument("--basalt-dir", type=pathlib.Path, default=None, help="Inner Basalt-Ada repo path")
    ap.add_argument("--export-patches", action="store_true", help="Export updated plain-text patches from Basalt-Ada")
    ap.add_argument("--sync", action="store_true", help="Regenerate active catalogs and AUTO-STATE blocks")
    ap.add_argument("--verify-replay", action="store_true", help="Verify git am --3way replay onto upstream anchor")
    ap.add_argument("--check", action="store_true", help="Run read-only freshness and link integrity checks")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    bdir = args.basalt_dir.resolve() if args.basalt_dir else (root / "Basalt-Ada")

    if not (args.export_patches or args.sync or args.verify_replay or args.check):
        ap.error("Specify at least one action: --sync, --export-patches, --verify-replay, or --check")

    if args.export_patches and not args.sync:
        n = export_new_patches(root, bdir)
        print(f"Exported/verified {n} plain-text patches in patch/.")
    elif args.sync:
        run_sync(root, bdir, do_export=args.export_patches)
    if args.verify_replay:
        verify_patch_replay(root, bdir)
    if args.check:
        return run_check(root, bdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
