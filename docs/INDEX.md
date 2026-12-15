# Basalt-Ada 工作区文档分层总导航（`docs/INDEX.md`）

> **Agent 检索边界指令（强制）**：为避免被早期已废弃架构假设（如内嵌 `Q5_1` PLE、`k8v4` 512K 主力、两拍 8 行切片）污染上下文，所有本地与远程 Coding Agent 在日常开发、排障与重构时**默认只读取根目录 [`AGENTS.md`](../AGENTS.md)、本文件、`docs/active/` 热区与 `docs/guides/` 常青区**；除非专门排查历史版本退化，否则**不要**对 `docs/archive/` 执行全量文本检索。

## 1. 热区（`docs/active/` — 当前有效规格与源码同源真值）

反映当前活跃迭代终态（由 `./scripts/sync-iter.py --sync` 与 `--check` 门禁守护零滞后）：

| 文档 | 核心用途 | 维护方式 |
| :--- | :--- | :--- |
| **[`invariants_and_sm89.md`](active/invariants_and_sm89.md)** | `Qwen4-35B-A3B` 全量化 × `gpu_unlock` 2×TC RTX 4070 (`sm_89`) **八大隐形假设与系统不变量手册** | 架构/微架构契约变更时更新 |
| **[`quant_support_matrix.md`](active/quant_support_matrix.md)** | `Qwen4-35B-A3B` 在 `dense_tc`、`dec_moe_glue` (`DM_PAIRS`/`DM_MIX`)、`moe_fused_iq`、`vhead`、`PleTable` **五层算子快路径白名单** | `sync-iter.py` 从内层 C++/CUDA 宏自动提取 |
| **[`commit_catalog.md`](active/commit_catalog.md)** | 内层引擎全栈细粒度提交按子系统分组速查与线性序列明细（外层已移除 `patch/`） | `sync-iter.py` 从内层 `Basalt-Ada` Git 历史自动生成 |
| **[`current_iteration.md`](active/current_iteration.md)** | 当前主线迭代（`iter/v20` 收敛态，含单拍 16 行核、`fix1/fix2` 缺陷闭环与双仓 Agent 治理）综合实施报告 | 每轮迭代切换时更新 |
| **[`current_results.md`](active/current_results.md)** | 当前主线唯一权威硬件门禁实测账本（`32/32` 门禁通过） | 终版硬件验收后同步 |

## 2. 常青指南区（`docs/guides/` — 跨迭代长期有效）

| 文档 | 核心用途 |
| :--- | :--- |
| **[`qwen4_from_zero_guide.md`](guides/qwen4_from_zero_guide.md)** | 从零读懂 Transformer、`Qwen4-35B-A3B` 五大架构改造、`sm_89` 物理账本与内层源码精读路线 |
| **[`capability_and_historical_guard.md`](guides/capability_and_historical_guard.md)** | 跨代能力防退化与最初上游锚点（`620095845f86`）全词表 KLD / PPL 回溯验收手册 |
| **[`gsq_model_prep_report.md`](guides/gsq_model_prep_report.md)** | ISTA-DASLab `GSQ-RCO-IQ3_XXS` + 独立共享 `Q8_0` Engram 流式打包与 27 段 SHA-256 校验规范 |
| **[`upstream_pr_roadmap.md`](guides/upstream_pr_roadmap.md)** | 正交补丁栈向上游拆分回馈 PR 的分层路线参考 |

## 3. 双仓哈希实测报告区（`docs/reports/` — `_*_<scripts12>_<basalt12>.md`）

- 所有全量验收（`test-iter20.sh`）、跨代能力守卫（`test-capability-guard.py`）、松弛草稿评测（`eval-relaxed-drafting.py`）与 GSQ 打包审计（`pack-gsq-rco.sh`）报告统一归档于 `docs/reports/` 并绑定双仓 12 位提交哈希：
  - 最新全量 `70/72`（`2 SKIP(77)`） 硬件门禁报告：[`basalt_ada_test_results_iteration20_7c9f90018676_1852cdc94ce1.md`](reports/basalt_ada_test_results_iteration20_7c9f90018676_1852cdc94ce1.md)

## 4. 冷归档区（`docs/archive/` — 历史过程记录与原始评测清单）

- **`docs/archive/iterations/v01..v20/`**：按迭代版本归拢的历史 `deployment_plan.md`、`implementation_report.md` 与 `test_results.md`（其中 `v01/` 收录最初根目录阶段一部署方案与实施报告；`v10-gsq/`、`v12-mtp-v2/` 收录专项实验报告）。
- **`docs/archive/raw_evals/`**：`v12..v16` 期间产出的 `capability_guard` 与 `relaxed_drafting` 原始 `.json` 数据清单及单轮对照表。

## 5. 内层引擎仓库代码侧规范入口

- [`../Basalt-Ada/AGENTS.md`](../Basalt-Ada/AGENTS.md)：内层 `sm_89` 2×TC 构建门禁与细粒度完整提交总纲。
- [`../Basalt-Ada/src/models/qwen4exp/AGENTS.md`](../Basalt-Ada/src/models/qwen4exp/AGENTS.md)：贴近 C++/CUDA 算子的 `0 B` 栈帧、`128 KiB` L1 预算、双轨 `q8_1` 与 `T=1..16` 列不变性速查卡。
