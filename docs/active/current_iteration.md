# Basalt-Ada Iteration 20 (`iter/v20`) 综合实施与双仓 Agent 工程治理摘要

- **关联文档**：[八大系统不变量](invariants_and_sm89.md) · [多量化快路径矩阵](quant_support_matrix.md) · [内层引擎提交栈目录](commit_catalog.md) · [微架构 AB/Profile 剖析摘要](current_results.md) · [双仓哈希实测账本目录 (`docs/reports/`)](../reports/)
- **历史分阶段过程归档**：[v20 初始方案](../archive/iterations/v20/deployment_plan.md) · [v20 算子调优报告 (0037..0040)](../archive/iterations/v20/implementation_report.md) · [fix1 结果账本](../archive/iterations/v20/test_results_fix1.md) · [fix2 结果账本](../archive/iterations/v20/test_results_fix2.md)

## 1. 本轮主线完整演进范围（内层 `#0037+`，外层已彻底移除 `patch/`）

`iter/v20` 在 `iter/v19`（3-store 双槽 16 行 `DFlash2`）基础上完成了从“宿主两拍 `[0,8)+[8,R)` 切片”到 **`sm_89` 原生单拍 `1..16` 行验证核**、**1M 精度与服务闭环加固（`fix1` + `fix2`）** 以及 **静态门禁/微对偶全量闭环与双仓 Agent 协同治理（内层 `#0052+`）** 的全链路收口：

1. **原生单拍 `1..16` 行 `sm_89` 验证算子与零栈帧微架构深调（内层 `#0037..#0040`）**：
   - `dense_tc` / `dense_tc_pair`（9 种量化格式 `NB=1/2` 三阶段低 smem `launch_s` + `PairMat` `48 B -> 0 B` 栈消除）；
   - `q6k_vhead` / `q6k_head_mmvq`（单拍 `1..16` 列 INT8 TC 粗筛 + 精确重打分，单流 `T=8` 维持 `33,024 B` `+0 B` 显存增量）；
   - `hc8_gr` / `fused_gr`（`hc8_down_wide` `R=3` 双子趟省 `1.5x` L2 流量，`hc8_up_q8_wide` `#pragma unroll 1` + 双流配对消除 `152 KiB` SASS I-cache 抖动）；
   - `bf16_mmvf_multi_nr`（`NR=2/4` 跨行共享激活消除 QSA `128 KiB` L1 抖动，延迟 `39.34 -> 24.62 us`）；
   - 达成 **`363/363` 受检核严格 `0 B` 栈帧**（全二进制单卡上限 `280 B <= 288 B`），`gsq-dual` 吞吐跃升至 **HTTP `652.4` / 引擎 `720.1 tok/s`**（`code+code` `+25.6%` 至 `413.2 / 477.1 tok/s`）。
2. **服务稳定性、1M 精度与解锁版 `sm_89` Tensor Core 扩展（内层 `#0041..#0051`，`fix1` + `fix2`）**：
   - 修复折叠首窗 `BGEN 0` `admit_draft` 覆盖、`/v1/trim` 双槽 `.bcs` 同步刷盘与 `trim_ram()` 内存回收、多槽 `ConversationCache` 价值驱逐保护、`think_open` 跨接口传播与 `DraftPolicy` 跨请求硬件成本曲线继承；
   - 对齐 `1M..16M` 纯 FP32 四段式 `2π` 模约简 RoPE 精度（误差 `2.09e-7`）、NVFP4 `16×` V 缩放偏置（小幅值 V 信噪比提升 `+2.75..+8.36 dB`）、`BASALT_QSA_PREFILL_FP32` `>256K` 自动升 `3xTF32`；
   - 解锁 `dm_down_item` `KC` 权重预取、16 行 `route_warps` 路由，以及面向 `gpu_unlock` 2×TC RTX 4070 的可选 `BASALT_QSA_DEC_TC` / `BASALT_BF16_MMA` Tensor Core 路径，并清理 122B 几何硬编码盲区。
3. **面向 Agent 快速开发的硬件自检、量化快路径审计与双仓分层治理（内层 `#0052+` 细粒度提交 + 外层重构）**：
   - **硬件与量化不变量代码化（建于 `#0052..#0071` 统一 `basalt::platform::env`、静态门禁清零、16 行算子对偶扩展与 `kernels/geometry` 下沉之上）**：在 `basalt-device --selftest`（及 fail-closed `--require-2x-tc`）植入 `0 B` 栈帧 `BF16->FP32` `m16n8k16` 吞吐探针（自动识别 `sm_89` `gpu_unlock` 2× 算力是否掉回原厂 1× 限制）；将 QSA 预填充打分窗口改为按 `2/3 L2` 动态推导；在 `kernels/geometry.{hpp,cpp}` 增补 `has_active_geometry()` 状态守卫；新增 `tools/audit_pack_fastpaths.py` 审计任意 Qwen4 量化包的五层算子快路径命中率。
   - **三级 `AGENTS.md`、移除外层 `patch/` 与无滞后文档体系（内层 `#0071/#0076` + 外层 `sync-iter.py`）**：消除内层上游 Blackwell `AGENTS.md` 规则污染，建立外层工作区、内层根仓与 `qwen4exp` 算子目录三级 `AGENTS.md`（附 `AGENT.md` / `CLAUDE.md` 软链），将外层 70+ 文档重组为 `docs/{INDEX.md, active/, guides/, reports/, archive/}` 冷热三层，并通过 `configs/build_targets_qwen4.txt`、`scripts/resolve-preset.sh` 与 `scripts/sync-iter.py --check` 实现宿主机/容器与文档状态的同源同步（详细提交清单以自动生成的 [`commit_catalog.md`](commit_catalog.md) 为准）。
