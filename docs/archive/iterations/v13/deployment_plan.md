# Basalt-Ada Iteration 13 (`iter/v13`) 窄窗显存带宽攻坚、`DFlash2` 单图全捕获与三档量化 (`GSQ / IQ4 / Q5`) 部署方案

## 1. 迭代背景与 `Iteration 12` / `MTP v2` 实测复盘

基于 `Iteration 12`（`iter/v12@8bec11f02`）与 `MTP v2` 嫁接评测（`11,901 MHz` GDDR6X，引脚理论带宽 `571.2 GB/s`，`basalt-device` 实测物理可达极值 `548.0 GB/s`）的完整遥测，我们锁定了三条核心工程结论：

1. **`iter/v12` 窄窗与长思考链耗时瓶颈复盘**：

   * 在确定性 `Stage 2`（`--seed 42, rd = 0.0`）中，`iter/v12` 的 40 层 `dec_moe_glue` 与 32 行 `sub8` Down 核已使 `GSQ-RCO-IQ3_XXS` 在 `tg struct / conv / prose` 分别跃升至 **`504.2 / 268.2 / 220.2 tok/s`**（纯 AR `T=1` 达 `156.8 tok/s`）。

   * 但在 `Stage 3` `13.8K <think>` 动态窗口测试中，当 `BASALT_DF2_DYN_HEAD=1` 在高置信 `B=8`（`n_draft=7`）与低置信 `B=5`（`n_draft=4`）间动态切换时，`dflash2.cpp` 原先要求 `width_ok = (B == cap_B_)` 才命中 5 层草稿主干的 CUDA Graph，导致 **`B=5` 窄草稿窗发生 CUDA Graph 回退至逐核散射启动**，抵消了 4 列草稿头的计算收益。

   * 同时，在 `T = 2..4`（`dl ≈ 2.4–2.8`）主力思考窗口下，`GSQ-RCO` 实测有效显存带宽约为 `421.9–425.4 GB/s`（含 `DFlash2` 全窗折算 `~391.4 GB/s`），距离 `548 GB/s` 物理极值仍有约 `22%` 提升空间，主要损耗来自：**40 层共享专家走非 Tensor Core `mmvq` 路径**、**`sm_89` 稠密投影未解锁 `cp.async` 整块 `XR/DB` 流水与 `IQ3_S`/`IQ4_NL` Tensor Core 路径**，以及 **窄窗 MoE `gu2` / `sub8` 在 `pdl_wait()` 前未预热权重且 `sub8` 高并发组 `blockIdx.y` 过碎**。

2. **三档无损模型 (`GSQ-RCO` / `UD-IQ4_XS` / 5-bit `UD-Q5_K_XL`) 全覆盖与 `MTP v2` 定位**：

   * 在 `11,901 MHz` 同频无损实测中，`5-bit UD-Q5_K_XL`（`--ple-io direct`，`0.0 GiB` SSD 换页，`3,484` 显存热专家槽 + `14.9 GiB` 锁页 RAM）下 **5 层 `DFlash2` 达到 `375.9 struct / 173.3 conv / 163.8 prose tok/s`**，全面领先单层 `MTP v2`（`270.1 / 147.1 / 140.5 tok/s`，领先 `+39.2% / +17.8% / +16.6%`）；`GSQ-RCO` 下 `DFlash2` 同样以 `500.8 / 272.3 / 209.7 tok/s` 大幅领先 `MTP v2`（`358.3 / 212.4 / 189.1 tok/s`）。

   * 因此单流（`parallel = 1`）继续默认使用 5 层 `DFlash2`；而双并发槽（`parallel = 2`）由于仅支持 `MTP v2`，当两槽同时处于高熵 `<think>` 阶段（联合验证宽度 `T = T_0 + T_1` 膨胀至 `10..16` 而单槽接受步长偏低）时，固定 `spec = 8` 会放大无效验证算力浪费，需在 `slot_session.cpp` 引入双活跃槽自适应 MTP 截断门控。

   * 自 `Iteration 13` 起，`tests/test-iter13.sh` 默认开启 `WITH_Q5=1`，将 **`GSQ-RCO-IQ3_XXS` (3.25-bpw)**、**`UD-IQ4_XS` (4.25-bpw)** 与 **`UD-Q5_K_XL` (5-bit)** 全部纳入标准回归与消融矩阵。

## 2. `Iteration 13` 四笔正交内核与调度优化方案 (`0012..0015`)

全部 9 套生产配置严格保持 **`relaxed-drafting = 0.0`（100% 严格无损）**、**`"vision": "off"`** 与 **`<= 512K` 原生 1M RoPE（零 YaRN）**。四笔增量主题提交的设计与物理收益目标如下：

| 提交编号 | 核心优化机制 | 关键改动文件 | 目标单窗收益 (`T=2..4`) | 运行时 ABBA 消融环境变量 | 
| ----- | ----- | ----- | ----- | ----- | 
| **`0012`** | **`DFlash2` `B=5 / B=8` 单体多宽度整图捕获**：彻底消除 `width_ok` 在 `n_draft=4` (`B=5`) 切换时的逐层散射回退，按草稿宽度槽位将 5 层因果草稿主干 + 对应宽度 `Listed` Head + `selector` 合并捕获为 **单张完整 CUDA Graph (`1` 次 `cudaGraphLaunch` / 窗)** | `include/basalt/models/qwen4exp/decode/dflash2.hpp`, `src/models/qwen4exp/decode/dflash2.cpp` | **`-0.35 ~ -0.55 ms/win`**（彻底修复动态草稿头回退并削减 6→1 次图启动开销） | `BASALT_DFLASH2_GRAPH=1/0`, `BASALT_DF2_DYN_HEAD=1/0` | 
| **`0013`** | **40 层共享专家 `sh_defer_gate` 标量门控融合至 `dec_moe_combine` + 可选 `dense_tc` 路由**：将 40 层共享专家每窗 `[T, 2048]` `sigmoid_scale_rows_kernel` 全局读写收敛为 `T<=8` 标量 `sigmoid` 并内联进 `dec_moe_combine` 寄存器乘法（`BASALT_SH_DEFER_GATE=1` 默认开启）；`sm_89` 默认保持 `BASALT_SH_DTC=0` 使旁路流 `sh_hi_` `native_mmvq` 与主流 `dec_moe_glue` 零共享内存争用共驻 | `src/models/qwen4exp/kernels/shared_expert.cu`, `src/models/qwen4exp/decode/verify/record_layer.cpp`, `src/models/qwen4exp/decode/verify/record_moe.cpp`, `tests/models/qwen4exp/kernels/shared_expert_parity.cpp` | **`-0.08 ~ -0.15 ms/win`**（消除 40 次全局 `[T, 2048]` RMW 且零主流 SM 抢占） | `BASALT_SH_DEFER_GATE=1/0`, `BASALT_SH_DTC=0/1` | 
| **`0014`** | **补齐 `dense_tc` `IQ3_S` / `IQ4_NL` 与 `sm_89` `cp.async` 整块核，并校准 `sm_89` 高占用率默认策略**：补齐 `IQ3_S` (`type 21`) 与 `IQ4_NL` (`type 20`) Tensor Core 核及 `float64` 门禁；基于 RTX 4070 (`46 SM`, `100 KiB/SM`) 实测，按 `tile_smem <= 48 KiB`（`occ >= 2`）自适应分流：`n_in=2048` (`qkv/z/q/kv`, `92 CTAs` + 寄存器驻留 `x`) 走 `launch_tile`，`n_in>=4096` (`out [4096->2048]`) 自动走 3 级分块 `launch_s` (`128` 单波并发 CTAs 消除 `3 vs 2` 尾波)，同时保留纯净复测胜出的 `BASALT_DTC_MASK=63` 与 `BASALT_DTC_TYPES=511` | `src/models/qwen4exp/kernels/dense_tc.cu`, `src/models/qwen4exp/decode/verify/projection.cpp`, `tests/models/qwen4exp/kernels/dense_tc_parity.cpp` | **消除窄窗回退并保住宽窗 Tensor Core 峰值 (`504+ tok/s`)** | `BASALT_DTC_MASK=29/63`, `BASALT_DTC_TYPES=239/511`, `BASALT_DTC_TILE=0/1` | 
| **`0015`** | **窄窗 MoE `gu2` (`KC=64`) / `sub8` (`KC=16/32`) `pdl_wait()` 前权重预取 + `sub8` CTA `blockIdx.y` 上限收敛 + 双并发自适应 MTP 截断**：在 `pdl_wait()` 等待上游激活前先行发起首块专家权重全局内存加载隐藏尾延迟；将 `native_down_sub8_kernel` 的专家组维度 `grid.y` 收敛至 `BASALT_SUB8_GY=8` (`512` 常驻 CTAs，纯净复测在 `T=2..8` 全宽度节省 `0.17–0.32 ms/win`)；在 `slot_session.cpp` 当双槽同活且近期接受率偏低时自适应收敛单槽 MTP 步长上限 | `src/kernels/cuda/iq_kernels.cu`, `src/models/qwen4exp/kernels/dec_moe.cu`, `src/models/qwen4exp/serve/slot_session.cpp` | **`-0.25 ~ -0.40 ms/win`**（单流窄窗）；双并发满槽高熵吞吐提升 **`+8% ~ +15%`** | `BASALT_SUB8_GY=auto/8/16/0`, `BASALT_DUAL_MTP_TH=auto/0` | 

## 3. 内层 `Basalt-Ada` 15 笔正交主题提交栈 (`patch/0001..0015`)

`iter/v13` 在 `iter/v12` 的 `0001..0011` 基础上干净追加 `0012..0015`（全部纯文本归档于外层 `patch/0001..0015-*.patch`，零 `.tgz` 二进制包）：

1. **`0001..0006`**：Ada `sm_89` 守卫、GSQ-RCO 27 组异构 i-quant + `Q8_0` PLE 转换支持、`G=8` QSA 解码与零溢出 `gdnf=3` GDN、零 Bank 冲突 `hc8` + Half-0 内联 `q8_1`、2048 维 `DFlash2 Listed` + 65K 预填充、以及 `value` 会话缓存淘汰与 `<think>` 内 `<tool_call>` 解析修复。

2. **`0007..0011`**：单 CTA 多 warp 路由器 (`0007`)、32 行 `sub8` Down 核 + `IQ3_S` 共享 LUT (`0008`)、多宽度 `DFlash2` Head 图与 4/7 列动态门控 (`0009`)、Half-1 FFN 内联 IEEE `q8_1` + 40 层 `NE=256` `dec_moe_glue` (`0010`)、以及原生 `1M` `orig_ctx` 透传修复 (`0011`)。

3. **`0012`** (`e818b9624`)：`perf(dflash2): capture monolithic multi-width draft CUDA graphs for B=5 and B=8`。

4. **`0013`** (`72dd9319b`)：`perf(shared-expert): fuse verify gate scale into combine and support opt-in dense_tc routing`。

5. **`0014`** (`6c6996725`)：`perf(dense-tc): add IQ3_S and IQ4_NL support, keep sm_89 on high-occupancy launch_s, and tune masks`。

6. **`0015`** (`45fd3ac94`)：`perf(moe,serve): preload narrow-window gu2/sub8 weights, scale sub8 CTAs by width, and adapt dual-slot MTP cutoff`。

## 4. 构建脚本测试二进制补齐与全自动验收规程 (`tests/test-iter13.sh`)

### 4.1 外层 `build-basalt.sh` 测试目标默认开启说明

外层 `./build-basalt.sh` 已默认开启 `-DBUILD_TESTING=ON`（无需再手传 `--testing`；仅在需要极速跳过测试编译时传 `--no-testing`），并将 `dense_tc_parity`、`shared_expert_parity`、`ple_reader_test`、`ple_bf16_parity`、`kv_q4_parity`、`model_file_test`、`conversation_store_test`、`qwen4exp_kv_batch_test` 全部纳入显式构建列表，确保 `test-iter13.sh` Stage 1 的 30+ 项 CPU/CUDA 逐位等价门禁开箱即用。

### 4.2 工作站标准编译与测试命令

```
cd /home/doot/repo/basalt-ada

# 1. 同步双仓库至 iter/v13
git fetch origin && git checkout iter/v13 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v13 && git -C Basalt-Ada reset --hard origin/iter/v13

# 2. 构建 build-v13（默认已包含全部引擎与 Stage 1 parity/unit 测试二进制）
./build-basalt.sh v13

# 3. 执行完整三档模型（GSQ-RCO + UD-IQ4_XS + 5-bit UD-Q5_K_XL）确定性门禁与 ABBA 消融套件
./tests/test-iter13.sh --runner manual

```

测试完成后将自动生成 `docs/basalt_ada_test_results_iteration13.md` 汇总 Stage 0/1 逐位等价门禁、Stage 2 三档模型 `basalt-bench` 与 `0012..0015` 单项 ABBA 消融、以及 Stage 3 `13.8K` HTTP 流式与双并发 `BASALT_DUAL_MTP_TH` 对照结果。