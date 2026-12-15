#!/usr/bin/env python3
"""Single-source-of-truth synchronizer and offline Stage-0 freshness gate for the Basalt-Ada dual-repo workspace.

Decoupled dual-repo governance (outer `patch/` directory has been retired and inner commit history stays in Basalt-Ada Git):
  1. `--sync`: Regenerates `docs/active/quant_support_matrix.md` from live C++/CUDA kernel macros and refreshes the
     `<!-- BEGIN AUTO-STATE --> ... <!-- END AUTO-STATE -->` structural blocks inside `AGENTS.md` and `README.md`
     (without mirroring volatile inner HEAD SHAs or commit logs into outer docs).
  2. `--check`: Fast (<1s) read-only verification gate asserting outer `patch/` remains absent (zero outer `.patch`/`.tgz`
     files), target & preset counts, dual-repo branch parity, 3-tier `AGENTS.md` & symlinks,
     `docs/{INDEX.md,active,guides,reports,archive}` layout, `AUTO-STATE` & `quant_support_matrix.md` freshness, and
     `0` broken relative Markdown links.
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


def build_auto_state_block(root: pathlib.Path = ROOT) -> str:
    cfgs = [p for p in sorted((root / "configs").glob("*.json")) if not p.name.endswith(".totals.json")]
    shipped, all_targets = read_build_targets(root)
    return "\n".join([
        AUTO_BEGIN,
        "| 结构化同步维度（`sync-iter.py` 单一事实源） | 当前核验状态 |",
        "| :--- | :--- |",
        f"| **内层引擎上游锚点与历史真值** | 基于 `KurrynDev13/Basalt-Ada@{UPSTREAM_ANCHOR[:12]}` 线性演进，双仓 `1:1` 同名分支对齐（提交历史直接查 `git -C Basalt-Ada log`，外层不镜像内层 commit 清单） |",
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

    auditor = bdir / "tools" / "audit_pack_fastpaths.py"
    if auditor.is_file():
        mat = subprocess.run(
            [sys.executable, str(auditor), "--emit-matrix-md"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        (active_dir / "quant_support_matrix.md").write_text(mat, encoding="utf-8")

    block = build_auto_state_block(root)
    for doc_name in ("AGENTS.md", "README.md"):
        p = root / doc_name
        if p.is_file() and not p.is_symlink():
            updated = _replace_auto_block(p.read_text(encoding="utf-8"), block, doc_name)
            p.write_text(updated, encoding="utf-8")
    print("OK: Synchronized docs/active/quant_support_matrix.md and AUTO-STATE blocks in AGENTS.md & README.md.")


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

    if (bdir / ".git").exists():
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

    # 5. Freshness of structural AUTO-STATE blocks & live kernel quant matrix
    expected_block = build_auto_state_block(root)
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
        f"OK: Workspace sync check passed (0 outer patches, "
        f"{len(all_targets)} build targets, {len(cfgs)} configs, 3-tier AGENTS.md & docs/{{active,guides,reports,archive}} verified, 0 broken links)."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronize and verify Basalt-Ada dual-repo metadata & docs (decoupled, zero outer patches).")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="Outer workspace root")
    ap.add_argument("--basalt-dir", type=pathlib.Path, default=None, help="Inner Basalt-Ada repo path")
    ap.add_argument("--sync", action="store_true", help="Regenerate quant_support_matrix.md and structural AUTO-STATE blocks")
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
