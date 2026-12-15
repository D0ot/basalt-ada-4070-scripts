# Basalt-Ada Upstream Synchronization & PR Submission Roadmap (`iter/v12`)

## 1. 背景与双上游拓扑审计

截至 `Iteration 11`（`iter/v11@0ec0d28efe1d`），本地 `Basalt-Ada` 在早期锚点 `5d0151ade4ef` 之上线性累积了 **43 笔提交**（其中 `0015..0022` 已包含在 `KurrynDev13/Basalt-Ada@main` 中，其余 35 笔包含多次历史演进覆写，如 `hc8_gr.cu` 的 `0030 -> 0032 -> 0041`、`DFlash2` 的 `0005..0009 -> 0012 -> 0028..0029 -> 0036`、`DEC_MOE` 的 `0001 -> 0033 -> 0039 -> 0040`）。

对两个上游分支的代码树审计如下：

| 上游远端 | 当前最新提交 | 相对本地 `qwen4exp` 架构特征 | 同步定位 |
| :--- | :--- | :--- | :--- |
| **`kurryn/main`** (`KurrynDev13/Basalt-Ada`) | `620095845f86` | 保留 `sm_89` 友好的 `QfnRuntime` / `QfnDflash2` / `dec_moe_glue` / `hc8_gr.cu` 架构，已合入 `--loop` 侧车、AVX-512/VNNI CPU MoE 与语法草稿剪枝 | **本地直接 Rebase 基准锚点** |
| **`upstream/main`** (`jesdga95/basalt`) | `6137925e7504` | 已完成 `QfnEngine` 共享连续批处理重构（`#1216`）、`shape.hpp` 宽度抽离、`hc_fused_a3b.cu` / `mid_chain_a3b.cu`（`sm_90` TMA）与 `Dflash2Drafter` 共享内核化 | **精选 Cherry-Pick 来源 & 社区 PR 目标** |

## 2. 43 -> 10 正交主题栈重构（`patch/0001..0010-*.patch`）

在 `iter/v12` 中，我们将历史分支完整归档为标签 `archive/iter-v11-linear43`（`0ec0d28efe1d3e1a9d32180927c4676355d58aa3`），并基于 **`kurryn/main` (`620095845f868e4cb618fd3e092905a35fe31ecb`)** 将全部修改收敛为 **10 个零交叉污染的正交主题提交**（其中 `0001..0006` 提交后的 Git Tree Hash `1bd1522cf76fe0f1ce0cfedf38a21d984dbc5ed7` 与 `iter/v11` **零字节差异**）：

| 编号 | Commit SHA (`iter/v12`) | Conventional Commit 标题 | 归并的历史补丁 / 新增范围 | 上游耦合度 |
| :---: | :---: | :--- | :--- | :---: |
| **`0001`** | `a64beaa0d` | `fix(sm_89, gguf): guard sm_90 cluster tests on Ada and add IQ1_M type name` | 旧 `0003, 0031, 0037, 0043` | 极低（纯修复） |
| **`0002`** | `3b32ebb4b` | `feat(qwen4exp, convert): support GSQ-RCO mixed i-quant DEC_MOE, IQ1_M gu2, BF16 dense, and PLE sidecar` | 旧 `0001, 0014, 0033, 0034, 0035, 0039, 0040` | 低（自包含） |
| **`0003`** | `1a71bdc08` | `perf(qwen4exp): G=8 QSA decode, shared QSA page table, 256-CTA router, and zero-spill GDN` | 旧 `0002, 0010, 0013, 0026, 0027, 0038` | 低–中 |
| **`0004`** | `8f3c4bb62` | `perf(qwen4exp): tiled bank-conflict-free cold-L2 hc8 down/up and Half-0 inline q8_1 fusion` | 旧 `0030, 0032, 0041` | 低（`hc8_gr.cu` 独立） |
| **`0005`** | `e73c08750` | `perf(qwen4exp): 2048-dim DFlash2 Listed Q6_K/q80p heads, BF16 tail fusion, and async KV commit` | 旧 `0004..0009, 0011..0012, 0022, 0028..0029, 0036` | 中（`upstream` 已重构 `Dflash2Drafter`） |
| **`0006`** | `93dd04ab6` | `feat(serve): value-based conversation eviction, split checkpoint hold, and thinking tool-call guard` | 旧 `0023..0025, 0042` | 低（`0023..0025` 源自上游） |
| **`0007`** | `26bda90c3` | `perf(qwen4exp): single-CTA multi-warp router top-k and 2048-dim wide GDN mid_chain` | `iter/v12` 新增（单 CTA 多 warp `route_warps` + `469f58d2e` 对齐） | 极低 |
| **`0008`** | `5ddf5a54b` | `perf(kernels, qwen4exp): unlock 32-row sub8 Down kernel, hb=16 shared hq, and IQ3_S shared LUT for n_ff=512` | `iter/v12` 新增（`iq_kernels.cu` & `dec_moe`） | 低（通用算子层） |
| **`0009`** | `859cd5223` | `perf(qwen4exp): multi-width DFlash2 head CUDA graphs and adaptive 4/7-column Listed head gating` | `iter/v12` 新增（`BASALT_DF2_DYN_HEAD`） | 中 |
| **`0010`** | `2ea196f45` | `perf(qwen4exp): fuse Half-1 FFN inline IEEE q8_1 quantization and unlock 40-layer dec_moe_glue on NE=256` | `iter/v12` 新增（`BASALT_HC8_FFN_Q8`） | 低–中 |

## 3. 持续与上游同步的工作流（Rebase 规程）

1. **双远端跟踪配置**：
   ```bash
   git -C Basalt-Ada remote -v
   # origin    https://github.com/D0ot/Basalt-Ada.git
   # kurryn    https://github.com/KurrynDev13/Basalt-Ada.git
   # upstream  https://github.com/jesdga95/basalt.git
   ```
2. **当 `kurryn/main` 更新时**：
   - 先归档当前稳定分支标签（例如 `git tag archive/iter-v12-<date>`）。
   - 执行 `git checkout -B iter/v13 kurryn/main && git cherry-pick a64beaa0d^..iter/v12`（仅需重放 10 个正交主题提交；若某个提交已被上游合并，直接 `git cherry-pick --skip` 并在外层重新导出 `git format-patch`）。
3. **当从 `jesdga95/basalt` (`upstream/main`) 挑选改进时**：
   - 先核查目标提交是否依赖 `sm_90` TMA / Cluster（`#if BASALT_CUDA_CC >= 90`、`CUtensorMap`、`cooperative_groups::cluster_group`）。仅移植对 `sm_89` 实际生效或跨架构通用的修复与算子优化，拒绝空死代码补丁。
   - 合入对应主题层（`0001..0006` 基础设施层或当前 `iter/v<N>` 新增层），保持总补丁数始终控制在 **<= 12 个** 正交主题以内。

## 4. 向社区上游 (`jesdga95/basalt` & `KurrynDev13/Basalt-Ada`) 提交 PR 路线图

按**零争议度、跨架构通用性与审查成本从低到高**分为 P0、P1、P2 三批独立 PR：

### P0 梯队：纯 Bug 修复与架构守卫（零行为风险，建议最先提交）

1. **PR-P0-A (`fix(gguf, sm_89): add IQ1_M type name and guard sm_90 TMA/cluster paths on Ada`)** — 源自 **`0001`**
   - **目标仓库**：`jesdga95/basalt` & `KurrynDev13/Basalt-Ada`
   - **内容**：
     - `ggml_type_name` 补齐 `GGML_TYPE_IQ1_M (29) -> "iq1_m"`（修复 `basalt-probe` / 日志打印 `<unknown>`）。
     - `dec_moe_host.cuh` 中 `dec_moe_vram(kind == 1)` 同时检查 `BASALT_CUDA_CC >= 90 && __CUDA_ARCH__ >= 900`；`dense_ops_parity` 在 `cc_major < 9` 时优雅跳过 `gdn_gating_proj` cluster 子项而非崩溃。
   - **验证附上**：`ctest` 在 RTX 4070 (`sm_89`) 上 100% 通过日志。

2. **PR-P0-B (`fix(serve): parse <tool_call> inside unclosed <think> blocks and accept Codex additional_tools`)** — 源自 **`0006`**
   - **目标仓库**：`jesdga95/basalt`（注：上游 `#1391` 已合入主干可跳过，直接提给 `KurrynDev13/Basalt-Ada`）
   - **内容**：修复长思考链在 `</think>` 闭合前输出 `<tool_call>` 导致工具调用丢失的问题，并兼容 OpenAI Responses `additional_tools` 字段。
   - **验证附上**：`python3 -m unittest discover -s serve/tests -p 'test_*.py'` 全绿输出。

### P1 梯队：高收益跨卡通用 CUDA 算子与打包特性（含微基准数据，强说服力）

3. **PR-P1-A (`perf(kernels): stage IQ3_S LUT in shared memory and unlock 32-row sub8 Down + s_hq for n_ff=512`)** — 源自 **`0008`**
   - **目标仓库**：`jesdga95/basalt` & `KurrynDev13/Basalt-Ada`
   - **核心价值**：
     - `iq_kernels.cu` 中 `Split<16/17/18/19/22/29>` 均已启用共享内存 `s_grid`，唯独遗漏了 `Split<21>` (`IQ3_S`, `iq3s_grid[512]`)；补齐后消除 32-way 常量缓存 Bank 串行停顿。
     - 将 `native_down_sub8_kernel` 与 `s_hq_buf` 激活缓存解锁至 `n_ff = 512`（`Qwen4-35B-A3B` 全量化通用：i-quant 16 calls 消除 50% 空闲 lane，CTA 数缩减 4 倍），严格保持 IEEE-754 `__fadd_rn` 逐位一致。
   - **验证附上**：`dec_moe_parity`、`native_grouped_parity --glue` 逐位 0-diff 结果与 RTX 4070 T=1..8 微基准加速比。

4. **PR-P1-B (`feat(qwen4exp, convert): GSQ-RCO mixed i-quant DEC_MOE, IQ1_M gu2, and external PLE sidecar`)** — 源自 **`0002`**
   - **目标仓库**：`jesdga95/basalt` & `KurrynDev13/Basalt-Ada`
   - **核心价值**：
     - 支持社区 `ISTA-DASLab` 等发布的异构 RCO i-quant（同一层 `gate`/`up`/`down` 不同 i-quant 类型，含 `IQ1_M` `gu2::Fmt2<29>` 双行共享 LUT 内核）及独立 `Q8_0` Engram 侧车 GGUF、`convert.py --sections-from` 节拷贝。
   - **验证附上**：`dec_moe_parity --gsq`（27 组异构格式对）+ 真实 40 层权重 0-diff 校验与 `tools/convert/tests` 单元测试。

5. **PR-P1-C (`perf(qwen4exp): bank-conflict-free sm_89 hc8_gr_read_multi with inline FTZ/IEEE q8_1 fusion`)** — 源自 **`0004` + `0010` 前半部**
   - **目标仓库**：`jesdga95/basalt` & `KurrynDev13/Basalt-Ada`
   - **核心价值**：为所有非 `sm_90` TMA 显卡（RTX 30/40 系 Ampere/Ada，`sm_80..sm_89`）提供 `hc8_gr.cu` 的 `uint4` 多行复用、`8-lane` 零 Bank 冲突 `hc8_up` 以及 `hc8_up_q8_kernel`（同时支持 Half-0 FTZ `native_quantize_q8_1` 与 Half-1 IEEE `quantize_q8_1_rows` 逐位精确契约），在冷 L2 下降低 59% 超连接读取延迟并省去每层 2 次独立 `q8_1` 量化启动。
   - **验证附上**：`hc8_parity --bench` 冷/热 L2 对比及 FTZ/IEEE 双模式逐位 0-diff 断言。

### P2 梯队：架构级调度优化（需适配 `upstream/main` 新目录后提交）

6. **PR-P2-A (`perf(qwen4exp): single-CTA multi-warp router top-k + 256-CTA BF16 router GEMV + NE=256 dec_moe_glue`)** — 源自 **`0003` + `0007` + `0010` 后半部**
   - **目标仓库**：先提 `KurrynDev13/Basalt-Ada`，再适配 `jesdga95/basalt` 的 `QfnEngine` 录制器。
   - **核心价值**：消除 `route` 87.5% 空闲线程并把 `NE=256` 纳入 40 层 `dec_moe_glue` + `landed_ok()` 逐层自适应流式专家拷贝，每窗口减少 80 次 `dm_route_kernel` 启动与 80 对跨流事件同步（实测每层 `-18 ~ -23 us`，整窗 `-0.72 ~ -0.88 ms`）。

7. **PR-P2-B (`perf(qwen4exp): 2048-dim Listed Q6_K/q80p DFlash2 draft heads + multi-width head CUDA graphs`)** — 源自 **`0005` + `0009`**
   - **目标仓库**：`KurrynDev13/Basalt-Ada`（直接合入）；向 `jesdga95/basalt` 提交时将 `q6k_head_mmvq_rows_multi` 2048 维 `BPR=8` 支持与多宽度 `head_warm_mask_` CUDA Graph 机制移植到 `Dflash2Drafter`。
