#!/usr/bin/env python3
"""Single-source-of-truth synchronizer and offline Stage-0 freshness gate for the Basalt-Ada dual-repo workspace.

Git-native dual-repo governance (outer `patch/` directory has been retired and must not exist):
  1. `--sync`: Regenerates `docs/active/commit_catalog.md` directly from `Basalt-Ada` Git history (`620095845f86..HEAD`),
     regenerates `docs/active/quant_support_matrix.md` from live C++/CUDA kernel macros, and refreshes the
     `<!-- BEGIN AUTO-STATE --> ... <!-- END AUTO-STATE -->` blocks inside `AGENTS.md` and `README.md`.
  2. `--check`: Fast (<1s) read-only verification gate asserting outer `patch/` remains absent (zero outer `.patch`/`.tgz`
     files), target & preset counts, dual-repo branch parity, 3-tier `AGENTS.md` & symlinks,
     `docs/{INDEX.md,active,guides,reports,archive}` layout, `AUTO-STATE` freshness, and `0` broken relative Markdown links.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys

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


def _classify_commit(subject: str, files: list[str]) -> str:
    """Classify an engine commit primarily by Conventional Commit scope and touched file paths."""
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

    if scope_tokens and scope_tokens.issubset({"agents", "contributing", "docs", "tools", "convert", "sm_89", "device", "cmake", "platform", "cli"}):
        if not any("kernels/" in f and not f.endswith("device.cu") for f in lower_files):
            return CAT_TOOLS
    if lower_files and all(
        f.startswith(("tools/", "docs/", "cmake/")) or f.endswith(("agents.md", "contributing.md")) for f in lower_files
    ):
        return CAT_TOOLS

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
            p in f for p in ("agents.md", "contributing.md", "cmakelists.txt", "device.cu", "device.hpp", "device_main.cpp")
        ):
            scores[CAT_TOOLS] += 3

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
        elif tok in {"tools", "agents", "contributing", "docs", "convert", "device", "cmake", "platform", "cli"}:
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


def _read_inner_commits(bdir: pathlib.Path) -> list[tuple[int, str, str, list[str]]]:
    raw = _git(
        bdir,
        "log",
        "--reverse",
        "--name-only",
        "--format=___COMMIT___%H\t%s",
        f"{UPSTREAM_ANCHOR}..HEAD",
    ).stdout
    entries: list[tuple[int, str, str, list[str]]] = []
    idx = 0
    for chunk in raw.split("___COMMIT___"):
        chunk = chunk.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        hdr = lines[0]
        full_sha, _, subject = hdr.partition("\t")
        files = [ln.strip() for ln in lines[1:] if ln.strip()]
        idx += 1
        entries.append((idx, full_sha[:12], subject.strip(), files))
    return entries


def build_commit_catalog_md(bdir: pathlib.Path) -> str:
    if not (bdir / ".git").exists():
        raise RuntimeError(f"Inner repo not found at {bdir}")
    commits = _read_inner_commits(bdir)
    rows: list[tuple[int, str, str, str, int]] = []
    by_cat: dict[str, list[int]] = {}

    for num, sha12, subject, files in commits:
        cat = _classify_commit(subject, files)
        by_cat.setdefault(cat, []).append(num)
        rows.append((num, sha12, cat, subject, len(files)))

    lines = [
        f"# Basalt-Ada 内层引擎提交栈子系统目录（`#0001..#{len(commits):04d}`）",
        "",
        f"> 本文件由 `./scripts/sync-iter.py --sync` 直接从内层 `Basalt-Ada` Git 线性提交历史（上游锚点 `KurrynDev13/Basalt-Ada@{UPSTREAM_ANCHOR[:12]}..HEAD`）生成；外层已彻底移除 `patch/` 目录，严禁手工编辑。",
        "",
        "## 1. 按子系统分组速查（Agent 改码前先查冲突域）",
        "",
        "| 子系统域 | 提交数量 | 涉及序号 |",
        "| :--- | :---: | :--- |",
    ]
    for cat in sorted(by_cat):
        nums = ", ".join(f"`{n:04d}`" for n in by_cat[cat])
        lines.append(f"| **{cat}** | {len(by_cat[cat])} | {nums} |")

    lines.extend([
        "",
        f"## 2. 全栈线性提交序列明细（共 {len(commits)} 笔细粒度自包含提交）",
        "",
        "| 序号 | 内层 Commit | 子系统域 | 改动文件数 | 主题摘要（Conventional Commits） |",
        "| :---: | :---: | :--- | :---: | :--- |",
    ])
    for num, sha12, cat, subject, n_files in rows:
        safe_subj = subject.replace("|", "\\|")
        lines.append(f"| `{num:04d}` | `{sha12}` | {cat} | {n_files} | {safe_subj} |")
    lines.append("")
    return "\n".join(lines)


def build_auto_state_block(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> str:
    bdir = basalt_dir or (root / "Basalt-Ada")
    cfgs = [p for p in sorted((root / "configs").glob("*.json")) if not p.name.endswith(".totals.json")]
    shipped, all_targets = read_build_targets(root)

    if (bdir / ".git").exists():
        inner_head = _git(bdir, "rev-parse", "--short=12", "HEAD").stdout.strip()
        n_commits = int(_git(bdir, "rev-list", "--count", f"{UPSTREAM_ANCHOR}..HEAD").stdout.strip())
    else:
        inner_head = "unknown"
        n_commits = 0
    return "\n".join([
        AUTO_BEGIN,
        "| 实时同步维度（`sync-iter.py` 单一事实源） | 当前核验状态 |",
        "| :--- | :--- |",
        f"| **内层引擎基线 / 上游根锚点** | `Basalt-Ada@{inner_head}`（相对 `KurrynDev13/Basalt-Ada@{UPSTREAM_ANCHOR[:12]}` 线性栈 **{n_commits} 笔提交**，双仓 `1:1` 同名分支对齐；子系统索引见 [commit_catalog.md](docs/active/commit_catalog.md)） |",
        "| **提交粒度与仓库边界** | **外层已彻底移除 `patch/`**（不再放置任何 `.patch`）；内外双仓均执行**按功能/修复细粒度拆分且单 Commit 自身完整不 broken** |",
        f"| **隔离构建目标 (`build_targets_qwen4.txt`)** | **{len(all_targets)} 个目标**（{len(shipped)} 个核心可执行程序 + {len(all_targets) - len(shipped)} 个 C++20/AVX-512 与 `sm_89` CUDA Parity 测试） |",
        f"| **生产无损配置矩阵 (`configs/`)** | **{len(cfgs)} 套正交 v2 JSON**（`iq4 / gsq / q5` × `256k / 512k / 1m / dual`，锁死 `rd=0.0`, `vision=\"off\"`, `ple-io=\"direct\"`） |",
        "| **硬件与量化覆盖真值表** | `RTX 4070 12GB` (`sm_89`, 46 SMs, 36 MiB L2, `gpu_unlock` 2× FP32-acc MMA) · [量化快路径矩阵](docs/active/quant_support_matrix.md) · [八大不变量](docs/active/invariants_and_sm89.md) |",
        AUTO_END,
    ])


def _replace_auto_block(text: str, new_block: str, label: str) -> str:
    if AUTO_BEGIN not in text or AUTO_END not in text:
        raise RuntimeError(f"{label} is missing {AUTO_BEGIN} ... {AUTO_END} markers")
    pattern = re.compile(re.escape(AUTO_BEGIN) + r".*?" + re.escape(AUTO_END), flags=re.S)
    return pattern.sub(new_block, text, count=1)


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
        for irel in ("AGENTS.md", "CONTRIBUTING.md", "src/models/qwen4exp/AGENTS.md"):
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


def run_sync(root: pathlib.Path = ROOT, basalt_dir: pathlib.Path | None = None) -> None:
    bdir = basalt_dir or (root / "Basalt-Ada")
    active_dir = root / "docs" / "active"
    active_dir.mkdir(parents=True, exist_ok=True)

    (active_dir / "commit_catalog.md").write_text(build_commit_catalog_md(bdir), encoding="utf-8")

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
    print("OK: Synchronized docs/active/{commit_catalog,quant_support_matrix}.md and AUTO-STATE blocks in AGENTS.md & README.md.")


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

    # 2. Retired outer patch/ enforcement & dual-repo branch alignment
    if (root / "patch").exists():
        problems.append("Outer patch/ directory has been retired and must not exist in the outer repository")
    stray_patches = list(root.glob("*.patch")) + list(root.glob("*_patches.tgz"))
    if stray_patches:
        problems.append(f"Forbidden patch/tarball artifacts in outer repository: {[p.name for p in stray_patches]}")

    exp_n = 0
    if (bdir / ".git").exists():
        exp_n = int(_git(bdir, "rev-list", "--count", f"{UPSTREAM_ANCHOR}..HEAD").stdout.strip())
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

    # 3. 3-tier AGENTS.md & symlinks + zero Blackwell-only poison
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
            problems.append("Inner Basalt-Ada/AGENTS.md still contains upstream Blackwell-only poison!")
        if not qwen_ag.is_file():
            problems.append("Missing module-scoped Basalt-Ada/src/models/qwen4exp/AGENTS.md")

    # 4. Root clean of fossil docs & flat docs/ clean of unarchived clutter
    for fossil in ("basalt_ada_deployment_plan.md", "basalt_ada_implementation_report.md"):
        if (root / fossil).exists():
            problems.append(f"Root fossil doc still present: {fossil} (move to docs/archive/iterations/v01/)")
    if (root / ".git").exists():
        ls_out = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "docs").stdout.splitlines()
        loose_docs = sorted(
            {
                pathlib.Path(rel).name
                for rel in ls_out
                if len(pathlib.Path(rel).parts) == 2 and pathlib.Path(rel).name != "INDEX.md" and (root / rel).is_file()
            }
        )
    else:
        loose_docs = [p.name for p in (root / "docs").glob("*") if p.is_file() and p.name != "INDEX.md"]
    if loose_docs:
        problems.append(f"Loose top-level files in docs/ (expected only INDEX.md + active/guides/reports/archive): {loose_docs[:5]}")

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

    cat_path = root / "docs" / "active" / "commit_catalog.md"
    if (bdir / ".git").exists():
        if not cat_path.is_file() or cat_path.read_text(encoding="utf-8") != build_commit_catalog_md(bdir):
            problems.append("docs/active/commit_catalog.md is missing or out of sync (run ./scripts/sync-iter.py --sync)")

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
    elif (bdir / ".git").exists():
        problems.append("Missing inner Basalt-Ada/tools/audit_pack_fastpaths.py")

    # 6. Cross-repo Markdown link check (outer + inner AGENTS.md & CONTRIBUTING.md)
    problems.extend(check_markdown_links(root, bdir))

    if problems:
        for pr in problems:
            print(f"FAIL: {pr}", file=sys.stderr)
        return 1

    print(
        f"OK: Workspace sync check passed ({exp_n} inner commits, 0 outer patches, "
        f"{len(all_targets)} build targets, {len(cfgs)} configs, 3-tier AGENTS.md & docs/{{active,guides,reports,archive}} verified, 0 broken links)."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronize and verify Basalt-Ada dual-repo metadata & docs (git-native, zero outer patches).")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="Outer workspace root")
    ap.add_argument("--basalt-dir", type=pathlib.Path, default=None, help="Inner Basalt-Ada repo path")
    ap.add_argument("--sync", action="store_true", help="Regenerate active catalogs and AUTO-STATE blocks from Basalt-Ada Git history")
    ap.add_argument("--check", action="store_true", help="Run read-only freshness, zero-patch, and link integrity checks")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    bdir = args.basalt_dir.resolve() if args.basalt_dir else (root / "Basalt-Ada")

    if not (args.sync or args.check):
        ap.error("Specify at least one action: --sync or --check")

    if args.sync:
        run_sync(root, bdir)
    if args.check:
        return run_check(root, bdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
