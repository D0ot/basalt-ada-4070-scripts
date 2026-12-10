# Basalt-Ada RTX 4070 (`sm_89`) 部署与架构演进规划 — Iteration 20 (`iter/v20`)

> **收口状态（Finalized）**：`Basalt-Ada@491bcf08aa09`（`patch/0001..0040`，`REPLAY_40_PATCH_DIFF_BYTES = 0`）+ `basalt-ada-4070-scripts`（`23/23` Stage 0/1 门禁 PASS，`353/353` 受检核 `0 B` 栈帧，`10/10` 双槽 `BATCH IDENTICAL`，单流 `512K` `+0 B` 显存隔离；`gsq-dual struct_warm` HTTP **`652.4`** / 引擎 **`720.1 tok/s`**，`code+code` **`413.2 / 477.1 tok/s` `+25.6%`**，`iq4-dual struct_warm` **`567.0 / 631.8 tok/s`**）。完整实机排障与性能账本见 [basalt_ada_implementation_report_iteration20.md](./basalt_ada_implementation_report_iteration20.md) 与 [basalt_ada_test_results_iteration20.md](./basalt_ada_test_results_iteration20.md)。

**目标靶点**：原生单拍 16 行（`ncols = 9..16`）`sm_89` 验证内核体系（`dense_tc` / `dense_tc_pair`、`q6k_vhead` / `q6k_head_mmvq`、`fused_gr` / `hc8_gr_read_multi` 及伴随 `native_bf16` 多行 GEMV），彻底消除 `iter/v19` 跨 `R > 8` 时的宿主端 `[0, 8) + [8, R)` 两拍二次权重读取开销（实测 `+6.90 ms/win`）与 `~467` 次重复内核启动。

**基线锚点**：`Basalt-Ada@c60f47a2b09c`（`iter/v19`，36 个上游之上补丁 `0001..0036`）与 `basalt-ada-4070-scripts@2af2408`（`iter/v19`）。

**目标硬件**：Arch Linux 工作站（`NVIDIA GeForce RTX 4070 12 GB` `sm_89` · 46 SMs · 硬件解锁 2x `FP16/BF16/TF32 -> FP32` Tensor Core 吞吐 `89.82 TFLOPS` · `11,901 MHz` GDDR6X `548 GB/s` 实测带宽 ceiling + `AMD Ryzen 9 9950X` + `64 GB DDR5-6000` + `CUDA 13.2` + `GCC 15.3`）。

## 1. 背景归因与 `UD-IQ4_XS` / `GSQ-RCO` 瓶颈定量拆解

在 `iter/v19` 中，引擎通过双常量隔离（`kVerifyMaxT = 8` 单流隔离 vs `kBatchVerifyMaxT = 16` 双槽扩容）与双槽独立 16 行 `DFlash2` 投机草稿器，实现了 `100%` 贪心逐位等价（`BATCH IDENTICAL`）与单流 `512K` 零显存增量（`+0 B`）：

* **`GSQ-RCO` (`2.70-bit`, `7,091` 显存专家槽)**：双并发实盘吞吐提升 **`2.28x–2.36x`**（`struct+struct` `644.6 tok/s` / 引擎 `731.9 tok/s`，`code+code` `406.9 tok/s` / 引擎 `503.0 tok/s`）。

* **`UD-IQ4_XS` (`4.25-bit`, `4,776` 双流显存槽 / `5,058` 单流显存槽)**：

  * Stage 2A 锁槽双流（`4,000` 槽，`0` 冷专家 PCIe 搬运）：从 `MTP v2` 的 `144.5 tok/s`（引擎 `149.1 tok/s`，`draft = 8.01 ms/win`）跃升至 **`187.6 tok/s`**（引擎 **`195.5 tok/s`**，**`+29.8%` / `+31.1%`**），草稿耗时压降至 **`1.65 ms/win`（提速 `4.85x`）**。

  * Stage 2B 单流 `512K`（`512k-nvfp4`）：驻留槽数严守 **`5,058` 槽（`8.03 GiB`，`+0 B`）**，`pp2048 = 4,525 tok/s`、`pp16384 = 6,883 tok/s`、`tg struct = 468.9 tok/s`（`dl = 6.86`），确认零回退。

  * Stage 3 实盘双并发 `iq4-dual`（`256K int8 KV`）：`code+code` 达 **HTTP `294.5 tok/s` / 引擎 `345.7 tok/s`**（`avg 9.93 rows`，`run = 18.34 ms` = `GPU-reach 10.81 ms + CPU 6.02 ms`）；`code+prose` 达 **`248.3 / 283.8 tok/s`**（`avg 8.42 rows`）；`conv+conv` 达 **`229.5 / 241.4 tok/s`**（`avg 6.16 rows`）。

### 1.1 跨 `R > 8` 两拍切片的 `+6.90 ms` 开销构成与微架构边界

`iter/v19` Patch `0034` 为确保零栈帧风险，在 `ncols > 8` 时对稠密与词表路径采用了宿主端 `[0, 8) + [8, R)` 顺序两拍切片。当双槽合并窗口从 `R = 8` 跨入 `R = 9..16` 时，`GPU-reach` 跳变 `+6.90 ms`（其中路由 MoE `VRAM hits` 因去重命中专家数从 `~64` 增至 `~118` 次/层窗带来结构性增量，其余全部来自以下四大非专家模块的第二拍重复权重读取与重复网格启动）：

| 算子模块 | 单次前向读取权重规模（`Qwen4-35B-A3B`） | `iter/v19` (`R = 9..16`) 行为 | `iter/v20` 终版单拍架构（`patch/0037..0040`） | 实测微基准收益 |
| ----- | ----- | ----- | ----- | ----- |
| `dense_tc` + `dense_tc_pair` | `~1.05 GiB`（30 层 GDN `wqkv/wz/wo` + 10 层 QSA `wq/wo`） | 宿主 2 拍（全网额外 `+130..160` 次启动） | `NB = 2` 双 8 列 MMA 共享单次解包寄存器 + `sm_89` 默认 3 阶段 `launch_s`（留 `>=64 KiB` L1）+ `PairMat` 标量选择 `0 B` 栈 | `Q4_K 2048x8192` `T=16`: `71.6 -> 40.35 us` (`-43.6%`) |
| `q6k_vhead` + `q6k_head_mmvq` | `~400 MiB` `Q6_K`（`~80 MiB` 2-bit proxy + top 候选重评） | 宿主 2 拍（`vscore + vrescore` 各跑 2 次） | `q6k_vscore_kernel` `NB = 2` 双 MMA + `q6k_vrescore_kernel` 16 列统一扫描 + `VScratch` 单流 `+0 B` | `65536` 行 `T=16`: `286 -> 198.0 us` (`-30.8%`) |
| `fused_gr` + `hc8_gr_read_multi` | `~324 MiB` INT8 HC 副本（全网 `40 x 2 + 1 = 81` 次 HC 读取） | `kFusedGrMaxT = 8` 宿主 2 拍（`+243` 次启动） | `hc8_down_wide_kernel<TB, R=3>` 双编译期子趟 + `#pragma unroll 1` 双流配对 `(c0, c0+1)` `hc8_up_*_wide_kernel` | `2048x256 T=16`: `~74.5 -> 54.36 us` (`-27.0%`) |
| `bf16_gemv_fp32_mmvf_multi` | `~185 MiB` BF16（10 层 QSA `wk/wv/wiq/wik` + PLE + shexp） | `n_tok > 8` 宿主 2 拍（`+62` 次启动） | `bf16_f32_mmvf_multi_nr_kernel`（`NR = 2/4` 多输出行寄存器复用激活，根治 `128 KiB` L1 冲刷） | `2048x512 T=16`: `29.11 -> 24.62 us` (`-15.4%`) |

## 2. 核心不变量与硬件红线契约

1. **严格无损与配置零篡改**：`relaxed-drafting = 0.0`，`"vision": "off"`，原生 `1M` RoPE，脚本仓全部 12 个 `configs/qwen4-*.json` 保持 **`0` 字节改动**，保留 `"ple-io": "direct"` + `4M` `ple-row-cache` + 外部 `Q8_0` N-gram sidecar。

2. **单流 `T = 1..8` 编译期物理隔离（零回归铁律）**：

   * `o.batch <= 1` 继续维持 `kVerifyMaxT = 8`。

   * `1..8` 列的窄窗路径保持原归约树与网格拓扑（`hc8_down_kernel<6, 3, true>` 增补 `MinBlk = 4` 清零存量 `8 B` 栈帧，`dense_tc` `launch_s` 使 `T = 8` 同步提速）。

   * `q6k_vhead_scratch_bytes(int max_cols = 16)` 按 `max_cols <= 8 ? 8 : 16` 动态返回 `VScratch` 有效前缀字节数：单流 `T = 8` 时 `256 B` 对齐后仍为 **`33,024 B`（`+0 B` 绝对零显存增量）**，`GSQ-RCO` / `UD-IQ4_XS` 单流 `512K` 严守 `7,549` / `5,057` 驻留专家槽。

3. **CUDA 栈帧与共享内存硬红线**：

   * `cmake/check_kernel_stack.cmake` 对单卡构建强制执行 `kKernelStackLimitSingleGpuBytes = 288` B（实测全局最大单卡栈帧 `280 B`）。

   * 全部 **`353/353` 个受检 `v17..v20` 内核模板实例严格满足 `STACK = 0 B`**。

   * 所有动态共享内存严格控制在 `sm_89` `cudaDevAttrMaxSharedMemoryPerBlockOptin = 101,376 B`（`99 KiB`）以内。

4. **跨列数逐位确定性契约（Bitwise Column Invariance）**：

   * 任意列 `j < T` 在 `T = 1..16` 任意窗口宽度下的输出浮点数与 `T = 1` 及 `T = 8` 单独计算时**逐位相等（`memcmp == 0`）**。

## 3. 内核级微架构设计（含 `patch/0040` 终版收口）

### 3.1 Patch `0037` + `0040`：`dense_tc` / `dense_tc_pair` 原生单拍 `NB = 2`（`9..16` 列）`sm_89` MMA 内核

* **双 8 列块（`NB = 2`）单次权重解包复用**：

  * `mma.sync.aligned.m16n8k32` 与 `m16n8k16` 原生计算 `16` 行权重 × `8` 列激活。引入编译期参数 `int NB = 1`（`ncols <= 8` 取 `NB = 1`，`9 <= ncols <= 16` 取 `NB = 2`，定义 `MC = 8 * NB`）。

  * 在 `half_sb_terms<TYPE, NB>` 中，全部 9 种量化格式（`Q4_K`、`Q5_K`、`Q6_K`、`Q3_K`、`Q8_0`、`Q2_0`、`IQ3_S`、`IQ4_NL`、`IQ4_XS`）的共享内存读取、码表查表与 scale 解包**仅执行 1 次**，随后对同一组权重寄存器 `lo[2], hi[2]` 发射 `NB` 条 Tensor Core MMA 指令，累加至 `float acc[NB][4]`。

* **`sm_89` L1 容量保护与零栈帧收口（`patch/0040`）**：

  * 在无 TMA 的 `sm_80/sm_89`（单 SM `128 KiB` 统一 L1/smem，最大 `100 KiB` smem）上，`launch_tile` 在 `NB = 2` 时单 CTA 占 `~45 KiB` smem（`2 CTAs/SM = 90 KiB`），仅留 `~28 KiB` L1 无法容纳 `36 KiB` 的 16 列 `q8_1` 激活流。因此将 `sm_80/sm_89` 默认 `dense_tc_tile_max_smem()` 设为 `0`（保留 `BASALT_DTC_TILE=a|1` 供对照），统一路由至仅占 `12–15 KiB` smem 的 3 阶段分块流水 `launch_s`（`4–6 CTAs/SM` + `>= 64 KiB` L1），全范围 `T = 1..16` 反超 `launch_tile` `10%–20%` 且保持跨列逐位不变性。

  * 将 `dense_tc_pair_block` 中对 `24 B` 值参结构体的 `const PairMat&` 引用取址改为纯寄存器标量三目选择，彻底消除全部 10 个 `dense_tc_pair_kernel` 实例的 `48 B` 局部栈物化；配合 `dense_tc_kernel<13,3,1,1,1>` (`minBlocks = 5`) 与 `dense_tc_tile_kernel` (`minBlocks = 1`) 达成全系 `0 B` 栈帧。

### 3.2 Patch `0038`：`q6k_vhead` / `q6k_head_mmvq` 原生单拍 `9..16` 列词表头内核

* **`VScratch` 前缀兼容重排与单流 `+0 B` 显存隔离**：

  * 将 `VScratch` 布局调整为 `{ unsigned done_score; float thr[16]; unsigned hist[16][1024]; }`，单流 `T = 8` 申请 `32,836 B`（`256 B` 对齐后 `33,024 B`，与 `iter/v19` 一字节不差）；双槽 `T = 16` 申请完整 `16` 列直方图空间 `65,604 B`（对齐后 `65,792 B`）。

* **`q6k_vscore_kernel<BPR, NC>` (`NB = (NC + 7) / 8`) + `q6k_vrescore_kernel<BPR>`**：

  * 网格固定复用 `vscore_grid<BPR>(n_out)`，`NB = 2` 时每个持久化 warp 仅从 DRAM 读取一次 `~68 MiB` 2-bit 代理权重，`q6k_vrescore_kernel` 以 `((uint32_t) col << 18) | row` 统一扫描重评（动态共享内存 `80–96 KiB <= 99 KiB`）。

* **`q6k_head_mmvq` 与 `q6k_head_mmvq_rows_multi` 零溢出两段寄存器累加**：

  * 对 `NC = 9..16`，每个词表行仅调用一次 `q6_load` 将权重装入寄存器，随后在寄存器内分 `[0, 8)` 与 `[8, NC)` 两段复用 `float p[VT][8]`，实现单次 DRAM 读取且 `0 B` 栈帧。

### 3.3 Patch `0039` + `0040`：`fused_gr` / `hc8_gr_read_multi` 与 `native_bf16` 原生单拍 `1..16` 行内核

* **`hc8_gr_read_multi` 宽窗防 I-cache 抖动与双流配对（`patch/0039` + `0040`）**：

  * `TB = 1..8` 保持原有单趟高效核不变。

  * `TB = 9..16` 下投影采用单次启动双编译期子趟核 **`hc8_down_wide_kernel<TB, R=3>`**（87 个 CTA，较 `R=2` 的 130 个 CTA 削减 `1.5x` `xn` L2 重复读取，第二趟 `w_down` 全命中 `36 MiB` L2，双重 `__syncthreads()` 严格隔离 `s_part` 读写，`0 B` 栈帧）。

  * `TB = 9..16` 上投影采用 **`hc8_up_wide_kernel<TB>` / `hc8_up_q8_wide_kernel<TB, IEEE_Q8>`**：外层 `lo` 搬运与 `c` 循环使用 `#pragma unroll 1` 消除 `152 KiB` SASS 指令缓存抖动，并在 `lr == 256` (`ng == 8`) 热路径上将 `(c0, c0 + 1)` 双流配对共享每次 `slo4` `128-bit` 读取（权重只读一次、`LDS.128` 减半），使 `2048x256 T=16 cold+q8` 耗时降至 **`54.36 us`**（较初版 `87.15 us` 提速 `1.60x`，较 `v19` 两拍快 `20.1 us`）。

* **`bf16_f32_mmvf_multi_nr_kernel` 多输出行激活复用（`patch/0040`）**：

  * 保持 `n_tok <= 8` 原路径不变；`9..12` 行采用 `NR = 2`，`13..16` 行在 `n_out >= 184`（铺满 46 SMs）时采用 `NR = 4`（否则 `NR = 2`），在寄存器内跨 `NR` 个输出行复用每次 `float2` 激活读取，根治 `16 x 8 KiB = 128 KiB` 超出 SM L1 容量引发的 L2 重复冲刷（`2048x512 T=16`: `39.34 -> 24.62 us`），严格保留有序 `__fmaf_rn` 与归约树逐位等价。

## 4. 提交序列、补丁归档与四阶段验证矩阵

### 4.1 最终提交序列（`Basalt-Ada` `iter/v20@491bcf08aa09`）

| 补丁编号 | Commit Title | 核心变更范围 |
| ----- | ----- | ----- |
| `0037` | `perf(kernels,dense_tc): native single-beat 16-col sm_89 MMA kernels for dense_tc and dense_tc_pair` | `dense_tc.cu`（`NB=1/2` 单拍 `1..16` 列）+ `dense_tc_parity.cpp`（扩展 `TM=16` 全 53 组单矩阵与 16 组双矩阵逐位校验） |
| `0038` | `perf(kernels,q6k_head): native single-beat 16-col q6k_vhead and q6k_head_mmvq with zero solo arena delta` | `q6k_head.hpp/.cu`、`lifecycle.cpp`、`dflash2.cpp`（`VScratch` 单流 `+0 B`、`vscore NB=2` + `vrescore` 16 列 + `mmvq` 两段复用） |
| `0039` | `perf(kernels,hc8_gr,bf16): native single-beat 16-row hc8_gr, fused_gr, and bf16_mmvf_multi` | `fused_gr.hpp/.cu`、`hc8_gr.cu`、`native_bf16.cu`、`record_layer.cpp` + `hc8_parity.cpp`（`1..16` 行及内联 FTZ/IEEE `q8_1` 校验） |
| `0040` | `fix(kernels,cmake): eliminate sm_89 stack spills, fix gr_parity linkage, and optimize 16-row hc8_gr, bf16_mmvf, and dense_tc` | `CMakeLists.txt`（`gr_parity` 链接修复）、`hc8_gr.cu`（`wide` 核 `1.60x`）、`native_bf16.cu`（`NR=2/4` 核 `1.60x`）、`dense_tc.cu`（`sm_89 launch_s` + `PairMat 0 B`）、`route_window_parity.cpp` |

### 4.2 工作站四阶段验收结果摘要（`tests/test-iter20.sh`）

1. **Stage 0（静态契约与 40 补丁零字节重放）**：12 份 `configs/qwen4-*.json` `0` 字节改动、无 `.tgz` 归档、从 `620095845f86` `git am --3way patch/0001..0040-*.patch` 零冲突且 **`REPLAY_40_PATCH_DIFF_BYTES = 0`**。
2. **Stage 1（67 目标全编、`353` 核 `0 B` 栈审计与算子单测，`23/23` PASS）**：全局最大单卡栈帧 `280 B <= 288 B`，`353/353` 受检核 `STACK = 0 B`，全部 `1..16` 行逐位单测全绿。
3. **Stage 2A & 2B（`10/10` 双槽 `BATCH IDENTICAL` + 单流 `512K` `+0 B` 零回退）**：`GSQ-RCO` / `UD-IQ4_XS` / `UD-Q5_K_XL` 锁槽双流 `GPU-reach` 净降 `7.1%–10.3%`；单流 `512K` 严守 `7,549` / `5,057` 槽（`+0 B`）。
4. **Stage 3（实盘 HTTP 双并发、`ov_active` 与 `SLEEP/WAKE`）**：背靠背同场实测 `gsq-dual struct_warm` 达 **`652.4 / 720.1 tok/s`**（`code+code` **`413.2 / 477.1 tok/s` `+25.6%`**），`iq4-dual struct_warm` 达 **`567.0 / 631.8 tok/s`**，`q5-dual` 代码/对话双并发 HTTP **`+30.8% / +35.3%`**，`ov_active` 与双槽 `SLEEP -> WAKE` 全部 PASS。