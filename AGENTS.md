# Basalt-Ada Local Workspace — AGENTS.md

本工作区部署了基于 **[D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)** 的本地 **`Qwen4-35B-A3B` 全谱系量化变体（`UD-IQ4_XS` / `UD-Q5_K_XL` / `GSQ-RCO-IQ3_XXS` + 独立共享 `Q8_0` Engram 表 + 原生 `MTP v2` + 单/双槽 5 层 `DFlash2`）** 严格无损推理环境，专攻单卡 **NVIDIA GeForce RTX 4070 12 GB（Ada `sm_89`, 46 SMs, 36 MiB L2，已通过 `gpu_unlock` 解锁双倍 `FP16/BF16/TF32 -> FP32` Tensor Core 算力 `~89.82 TFLOPS @ 200W`）+ Ryzen 9 9950X + 64 GB DDR5-6000** 工作站的 Coding Agent、超长上下文研究与双并发 Agent（Hermes Agent）推理。

用户向启动说明见 [README.md](./README.md)，完整分层文档导航见 **[docs/INDEX.md](./docs/INDEX.md)**。本文件（同时通过 `AGENT.md` 与 `CLAUDE.md` 软链挂载）面向所有参与开发的 Agent 与维护者，定义**双仓 1:1 版本红线、实时同步状态、分层检索边界与八大系统不变量入口**。

## 0. 双仓实时同步状态（由 `./scripts/sync-iter.py` 自动维护）

<!-- BEGIN AUTO-STATE -->
| 实时同步维度（`sync-iter.py` 单一事实源） | 当前核验状态 |
| :--- | :--- |
| **内层引擎基线 / 上游根锚点** | `Basalt-Ada@4e22a5167f6f`（相对 `KurrynDev13/Basalt-Ada@620095845f86` 线性栈 **76 笔提交**，双仓 `1:1` 同名分支对齐；子系统索引见 [commit_catalog.md](docs/active/commit_catalog.md)） |
| **提交粒度与仓库边界** | **外层已彻底移除 `patch/`**（不再放置任何 `.patch`）；内外双仓均执行**按功能/修复细粒度拆分且单 Commit 自身完整不 broken** |
| **隔离构建目标 (`build_targets_qwen4.txt`)** | **88 个目标**（5 个核心可执行程序 + 83 个 C++20/AVX-512 与 `sm_89` CUDA Parity 测试） |
| **生产无损配置矩阵 (`configs/`)** | **12 套正交 v2 JSON**（`iq4 / gsq / q5` × `256k / 512k / 1m / dual`，锁死 `rd=0.0`, `vision="off"`, `ple-io="direct"`） |
| **硬件与量化覆盖真值表** | `RTX 4070 12GB` (`sm_89`, 46 SMs, 36 MiB L2, `gpu_unlock` 2× FP32-acc MMA) · [量化快路径矩阵](docs/active/quant_support_matrix.md) · [八大不变量](docs/active/invariants_and_sm89.md) |
<!-- END AUTO-STATE -->

## 1. Agent 必读分层导航（防止历史归档污染上下文）

1. **默认只读热区与常青区**：检索规格、补丁冲突域或量化支持范围时，优先查阅 [`docs/INDEX.md`](./docs/INDEX.md) 下的 **热区 `docs/active/`**：
   - 八大隐形假设与 `sm_89` 算子物理边界：[`docs/active/invariants_and_sm89.md`](./docs/active/invariants_and_sm89.md)
   - Qwen4 多量化五层算子快路径白名单（C++ 宏直出）：[`docs/active/quant_support_matrix.md`](./docs/active/quant_support_matrix.md)
   - 内层引擎提交栈按子系统分组目录：[`docs/active/commit_catalog.md`](./docs/active/commit_catalog.md)
   - 当前迭代综合摘要与实测账本：[`docs/active/current_iteration.md`](./docs/active/current_iteration.md) · [`docs/active/current_results.md`](./docs/active/current_results.md)
2. **冷区默认免扫**：`docs/archive/` 存放 Iter 1–20 历史过程文件与原始 JSON 清单，除非排查跨代回退，否则**勿对其做全局搜索**。
3. **进入内层改 C++/CUDA 前必读**：[`Basalt-Ada/AGENTS.md`](./Basalt-Ada/AGENTS.md) 与 [`Basalt-Ada/src/models/qwen4exp/AGENTS.md`](./Basalt-Ada/src/models/qwen4exp/AGENTS.md)（细化解锁版 `sm_89` 2×TC、`0 B` 栈帧与五层量化快路径红线）。

## 2. 双仓库 1:1 版本分支、隔离构建与同源同步规范（强制红线）

外层工作区（`D0ot/basalt-ada-4070-scripts`，本地 `/home/doot/repo/basalt-ada`）与内层引擎（`D0ot/Basalt-Ada`，本地 `/home/doot/repo/basalt-ada/Basalt-Ada`）必须遵守：

1. **双仓库分支名带版本号且 1:1 严格对应**：
   - 每轮迭代在两仓同时使用相同分支名 `iter/v<N>`；双仓 `main` 仅在全量硬件门禁通过后以 **`git merge --ff-only`** 快进对齐（严禁 `--no-ff` 合并提交破坏线性提交历史）。
2. **外层 `./build-basalt.sh` 版本化隔离编译 + `gpu_unlock` 2×TC 自检**：
   - 严禁修改内层默认构建路径或直接在内层跑无隔离 `cmake -B build`；统一执行 `./build-basalt.sh v<N> --testing` 编译 [`configs/build_targets_qwen4.txt`](./configs/build_targets_qwen4.txt) 中的全部 **88 个目标**至 `Basalt-Ada/build-v<N>/`（宿主机与 `container/scripts/basalt-build --tests` 共读同一目标清单）。
   - 构建末尾自动运行 `basalt-device --selftest`（含 `sm_89` 2× `BF16->FP32` MMA 吞吐探针，若驱动重载后 `gpu_unlock` 未生效导致 `< 1.40 TFLOPS/SM` 会立即告警；跑分前可用 `basalt-device --require-2x-tc` 强校验）。
3. **细粒度完整提交原则（外层已彻底移除 `patch/`）与 `./scripts/sync-iter.py` 同源闭环**：
   - **不再向外层仓库放置任何 `patch`**：外层仓库已删除 `patch/` 目录及全部 `patch/` 相关门禁；所有引擎变更直接通过内层 `Basalt-Ada` Git 仓库管理，严禁在外层新建 `patch/` 或放置任何 `.patch` / `.tgz` 文件。
   - **按功能细粒度拆分，禁止混放不同功能与修复，且单提交自身完整（禁止 Broken Commit）**：commits 按独立功能（`feat` / `perf` / `refactor`）与不同修复（`fix`）拆细并分开提交；**每一个 commit 单独检出时自身对项目均是“完整的”**，必须能正常编译、通过对应测试且绝不导致既有功能 broken。
   - **每次内层新增/调整提交或外层更新配置后，运行**：
     ```bash
     ./scripts/sync-iter.py --sync --check
     ```
     直接从内层 Git 历史与 C++ 宏刷新 `commit_catalog.md` / `quant_support_matrix.md` 及 `AGENTS.md` / `README.md` 的 `AUTO-STATE` 状态块，校验外层零 `patch/` 边界并检查全部相对链接零死链。
4. **人工与本地 Agent 执行等价性及 `docs/reports/` 双仓哈希报告归档红线**：
   - 每轮 `iter/v<N>` 在 `tests/test-iter<N>.sh` 维护固定随机种子（`--seed 42`）、临时关闭落盘会话缓存（`--conversation-cache-disk-mib 0`）并如实记录 `--runner manual|agent` 的自包含验收套件。
   - 所有正式测试、能力守卫与打包报告统一输出至 **`./docs/reports/`**，并以 **`_<scripts_sha12>_<basalt_sha12>.md`**（外层与内层 12 位 commit hash）作为后缀命名（如 [`docs/reports/basalt_ada_test_results_iteration20_7c9f90018676_1852cdc94ce1.md`](./docs/reports/basalt_ada_test_results_iteration20_7c9f90018676_1852cdc94ce1.md)），杜绝无哈希报告同名覆盖或散落顶层 `docs/`。

## 3. 目录与核心工具索引

| 路径 | 角色与单一事实源职责 |
| :--- | :--- |
| `build-basalt.sh` & `configs/build_targets_qwen4.txt` | **版本化隔离编译脚本与 88 目标单一事实源**（宿主机与容器 `basalt-build --tests` 共用，支持 `--use v20` 与 `--list`） |
| `run-qwen4.sh` & `scripts/resolve-preset.sh` | **统一服务启动器与共享预设路由组件**（宿主机与容器 `basalt-serve` 共用 12 套正交 JSON 及全部零文件 CLI 叠加态） |
| `scripts/sync-iter.py` | **双仓元数据同步器与离线防滞后门禁**（内层 Git 提交目录与量化矩阵生成、零外层 `patch/` 守卫、`AUTO-STATE` 刷新与 Markdown 死链检查） |
| `Basalt-Ada/tools/audit_pack_fastpaths.py` | **Qwen4 多量化五层算子快路径审计器**（校验 `.basalt`/`.gguf` 是否 100% 命中 `DM_PAIRS`/`dense_tc`/`moe_fused`/`vhead`） |
| `configs/qwen4-{iq4,gsq,q5}-{256k,512k,1m,dual}.json` | **12 套正交 v2 生产配置**（锁死 `"vision": "off"`、`rd=0.0` 无损、共享 `Q8_0` Direct PLE + `4M` 行缓存） |
| `docs/{INDEX.md, active/, guides/, reports/, archive/}` | **冷热分层文档与双哈希报告账本**（热区 5 份活跃规格、常青区 4 份指南、`reports/` 双仓 SHA 实测账本、`archive/` 按 `v01..v20` 冷归档） |
| `tests/` | 确定性迭代门禁套件（`test-iter20.sh`）、跨代能力守卫（`test-capability-guard.py`）与 `1M` 3-Needle 长上下文评测（`bench-longctx.py`） |
| `container/` | 无根 Podman + NVIDIA CDI 双容器开发与访客沙箱（参见 [`container/README.md`](./container/README.md)） |

## 4. 标准开发、编译与离线校验工作流

```bash
cd /home/doot/repo/basalt-ada

# 1. 离线快速自检：同步状态块、死链检查、12 套 JSON 配置与量化快路径矩阵核验（<2 秒，不占 GPU）
./scripts/sync-iter.py --check
python3 Basalt-Ada/tools/audit_pack_fastpaths.py --emit-matrix-md >/dev/null

# 2. 双仓库在 iter/v20 编译至隔离目录 Basalt-Ada/build-v20/（自动验证 sm_89 arena 与 2xTC 探针）
./build-basalt.sh v20 --testing
./Basalt-Ada/build-v20/basalt-device --require-2x-tc

# 3. 修改内层代码或外层文档后，一键从内层 Git 历史刷新文档状态块并执行零 patch/死链门禁
./scripts/sync-iter.py --sync --check

# 4. 日常启动服务
./run-qwen4.sh                 # 默认 Coding Agent (UD-IQ4_XS 256K int8, Direct Q8_0 PLE)
./run-qwen4.sh gsq-512k        # 512K 高吞吐主力 (GSQ-RCO nvfp4+fp32, 7,549 槽)
./run-qwen4.sh gsq-1m          # 1M 双层流式主力 (GSQ-RCO 128K 热窗, ~5,818 槽)
./run-qwen4.sh gsq-dual        # 高吞吐双并发 Agent (16 行单拍 DFlash2, 峰值 652/720 tok/s)
./run-qwen4.sh hermes          # Coding 双并发 Agent (UD-IQ4_XS parallel=2, 峰值 567/632 tok/s)
```

## 5. 不可逾越的安全与质量红线

1. **100% 严格无损默认 + 单流零字节显存隔离**：所有生产 `configs/*.json` 必须保持 `relaxed-drafting = 0.0`、`"vision": "off"`、`"ple-io": "direct"` + `4M` 行缓存；单流 `batch <= 1` 严格保持 `kVerifyMaxT = 8`（`+0 B` 显存增量），仅双槽 `batch == 2` 启用 `kBatchVerifyMaxT = 16`。
2. **CUDA 栈帧与列位置逐位不变性**：单卡 `sm_89` 全体核栈帧 `<= 288 B`，新增/改动热核 `cuobjdump -res-usage` 必须严格 **`0 B` 栈帧**，且 `1..16` 列算子必须满足列位置与窗口宽度逐位不变性。
3. **只读模型资产与硬件功耗保护**：`/mnt/storage/doot/models/` 全程只读；严禁篡改显卡频率与 `200 W` 功耗上限；新量化包入库必过 `audit_pack_fastpaths.py --strict`。
4. **启动前必查显存且不擅自杀进程或建常驻服务**：启动或跑分前先查 `nvidia-smi`（需空闲 `>= 11,000 MiB`），严禁未经确认强杀运行中进程，不注册 `systemd --user` 常驻守护服务，未经确认绝不 `git push`。
