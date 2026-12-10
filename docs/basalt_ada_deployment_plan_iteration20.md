# Basalt-Ada RTX 4070 (`sm_89`) 部署与架构演进规划 — Iteration 20 (`iter/v20`)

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

### 1.1 跨 `R > 8` 两拍切片的 `+6.90 ms` 开销构成

`iter/v19` Patch `0034` 为确保零栈帧风险，在 `ncols > 8` 时对稠密与词表路径采用了宿主端 `[0, 8) + [8, R)` 顺序两拍切片。当双槽合并窗口从 `R = 8` 跨入 `R = 9..16` 时，`GPU-reach` 从 `7.35 ms` 跳变至 `14.25 ms`（**`+6.90 ms`**），精确对应以下四大模块的第二拍重复权重读取与重复网格启动：

| 算子模块 | 单次前向读取权重规模（`Qwen4-35B-A3B`） | `iter/v19` (`R = 9..16`) 行为 | 二次读取带宽与启动开销拆解 | `iter/v20` 升级方案 | 
| ----- | ----- | ----- | ----- | ----- | 
| `dense_tc` + `dense_tc_pair` | `~1.05 GiB`（30 层 GDN `wqkv/wz/wo` + 10 层 QSA `wq/wk/wv/wo`） | 宿主 2 拍（每层额外 `+3..4` 次启动，全网 `+130..160` 次） | `~2.80 - 3.20 ms` | 编译期 `NB = 2` 双 8 列 MMA 块共享单次 `cp.async` 权重 tile 与解包寄存器 | 
| `q6k_vhead` + `q6k_head_mmvq` | `~400 MiB` `Q6_K`（`~80 MiB` 2-bit proxy + top 候选精确重评） | 宿主 2 拍（`vscore + vrescore` 各跑 2 次） | `~0.95 - 1.30 ms` | `q6k_vscore_kernel` `NB = 2` 双 MMA + `q6k_vrescore_kernel` 16 列单次扫描 | 
| `fused_gr` + `hc8_gr_read_multi` | `~324 MiB` INT8 HC 副本（全网 `40 x 2 + 1 = 81` 次 HC 读取） | `kFusedGrMaxT = 8` 宿主 2 拍（额外 `+243` 次内核启动） | `~1.85 - 2.30 ms` | `kFusedGrMaxT = 16`，`hc8_down` / `hc8_up` / `hc8_up_q8` 原生 `TB = 1..16` 单拍 | 
| `bf16_gemv_fp32_mmvf_multi` | `~185 MiB` BF16（10 层 QSA `wiq` `160 MiB` + `wik` + PLE + shexp gate） | `n_tok > 8` 宿主 2 拍（额外 `+62` 次内核启动） | `~0.50 - 0.70 ms` | 新增 `NT = 12` / `NT = 16` 编译期展开模板分支，单次读取 BF16 权重 | 
| **合计** | **`~1.96 GiB` 稠密/词表/HC 权重** | **额外 `~467` 次内核启动 + 重复 DRAM 读取** | **`~6.10 - 7.50 ms`（实测 `+6.90 ms`）** | **原生单拍 16 行，权重仅读 1 次，启动次数减半** | 

> 对 `UD-IQ4_XS` 的协同收益：在 `iq4-dual` `code+code`（`avg 9.93 rows`）中，`run = 18.34 ms` 由 `GPU-reach 10.81 ms` 与 `CPU 6.02 ms` 组成。由于 GPU 侧稠密投影、HC 读取与 LM Head 均处于主关键路径上，消除 `R >= 9` 窗口的二次权重读取可直接将 `iq4-dual` 的 `GPU-reach` 从 `10.81 ms` 压降至 `~6.8 ms`，窗口总耗时缩短 `~20%–24%`，推动 `UD-IQ4_XS` `code+code` 引擎吞吐从 `345.7 tok/s` 迈向 **`~430+ tok/s`**，`GSQ-RCO` `struct+struct`（`avg 15.1 rows`）从 `644.6 / 731.9 tok/s` 冲击 **`850+ tok/s`**。

## 2. 核心不变量与硬件红线契约

1. **严格无损与配置零篡改**：`relaxed-drafting = 0.0`，`"vision": "off"`，原生 `1M` RoPE，脚本仓全部 12 个 `configs/qwen4-*.json` 保持 **`0` 字节改动**，保留 `"ple-io": "direct"` + `4 MiB` `ple-row-cache` + 外部 `Q8_0` N-gram sidecar。

2. **单流 `T = 1..8` 编译期物理隔离（零回归铁律）**：

   * `o.batch <= 1` 继续维持 `kVerifyMaxT = 8`。

   * 所有 `1..8` 列的内核模板实例（`NB = 1`、`NC = 1..8`、`TB = 1..8`、`NT = 4/8`）保持**原指令流、原寄存器数、原共享内存占用与原网格尺寸**。

   * `q6k_vhead_scratch_bytes(int max_cols = 16)` 按 `max_cols <= 8 ? 8 : 16` 动态返回 `VScratch` 有效前缀字节数：单流 `T = 8` 时 `Bump` `256 B` 对齐后仍为 **`33,024 B`（`+0 B` 绝对零显存增量）**，`UD-IQ4_XS` 单流 `512K` 严守 `5,058` 驻留专家槽。

3. **CUDA 栈帧与共享内存硬红线**：

   * `cmake/check_kernel_stack.cmake` 对单卡构建强制执行 `kKernelStackLimitSingleGpuBytes = 288` B（当前全局最大单卡栈帧 `280 B`，生产红线 `<= 384 B`）。

   * 所有新增 `9..16` 列内核严禁出现运行期下标索引的局部数组（所有寄存器数组索引必须由 `#pragma unroll` 编译期常量完全展开），确保新增核函数 **`STACK = 0 B`**。

   * 所有动态共享内存严格控制在 `sm_89` `cudaDevAttrMaxSharedMemoryPerBlockOptin = 101,376 B`（`99 KiB`）以内，静态共享内存控制在 `<= 48 KiB`。

4. **跨列数逐位确定性契约（Bitwise Column Invariance）**：

   * 任意列 `j < T` 在 `T = 1..16` 任意窗口宽度下的输出浮点数必须与 `T = 1` 及 `T = 8` 单独计算时**逐位相等（`memcmp == 0`）**。

## 3. 内核级微架构设计

### 3.1 Patch `0037`：`dense_tc` / `dense_tc_pair` 原生单拍 `NB = 2`（`9..16` 列）`sm_89` MMA 内核

* **双 8 列块（`NB = 2`）单次权重解包复用**：

  * `mma.sync.aligned.m16n8k32` 与 `m16n8k16` 原生计算 `16` 行权重 × `8` 列激活。引入编译期参数 `int NB = 1`（`ncols <= 8` 取 `NB = 1`，`9 <= ncols <= 16` 取 `NB = 2`，定义 `MC = 8 * NB`）。

  * 在 `half_sb_terms<TYPE, NB>` 中，全部 9 种量化格式（`Q4_K`、`Q5_K`、`Q6_K`、`Q3_K`、`Q8_0`、`Q2_0`、`IQ3_S`、`IQ4_NL`、`IQ4_XS`）的共享内存读取（`ld32` / `ld32_b2`）、码表查表（`iq4_lookup` / `iq3s_signed`）与 scale 解包**仅执行 1 次**，随后通过 `#pragma unroll for (int b = 0; b < NB; ++b)` 对同一组权重寄存器 `lo[2], hi[2]` 发射 `NB` 条 Tensor Core MMA 指令，累加至 `float acc[NB][4]`（仅增加 `+4` 个累加器寄存器）。

* **路径选择与逐位不变性保护**：

  * `launch<TYPE>` 的 `launch_tile` vs `launch_s` 分支判定继续仅由矩阵形状 `(TYPE, n_in, n_out)` 决定（以基准 `kMaxCols = 8` 的 `tile_smem` 阈值判定，不随 `ncols` 切换归约树拓扑），保证 `T = 1..16` 跨列逐位严格一致。

  * 在 `n_in = 2048`（`Qwen4-35B-A3B`）下，`NB = 2` 的 `dense_tc_tile_kernel` 共享内存占用对 `IQ4_XS` 为 `43,136 B`、对 `Q4_K`/`IQ4_NL` 为 `45,184 B`（均 `<= 49 KiB`），在 `sm_89`（`100 KiB/SM`）上**继续保持 `2 CTAs/SM`（全卡 92 个常驻 CTA）满血并发**；同时 `NB = 2` 时固定 `XC = 0`（在 `dense_tc_pair` 中固定 `XR = false`），每次从 L1 只读缓存加载当前 chunk 的 `XFrag xf[2]`（`32` 寄存器），避免 `xs[4][2]`（`128` 寄存器）压低 SM 占用率或触发寄存器溢出。

  * `dense_tc_pair_supported` 最宽测试形状（`n_in = 2560, Q8_0 + Q8_0`）在 `NB = 2` 下共享内存为 `128 + 8192 + 2048 + 87040 = 97,408 B <= 99 KiB`，`100%` 兼容单拍双矩阵融合。

### 3.2 Patch `0038`：`q6k_vhead` / `q6k_head_mmvq` 原生单拍 `9..16` 列词表头内核

* **`VScratch` 前缀兼容重排与单流 `+0 B` 显存隔离**：

  * 将 `VScratch` 布局调整为 `{ unsigned done_score; float thr[16]; unsigned hist[16][1024]; }`，并提供 `q6k_vhead_scratch_bytes(int max_cols = 16)`。

  * `Verifier::carve` 按 `max_t` 申请 `q6k_vhead_scratch_bytes((int) T)`：单流 `T = 8` 申请 `32,836 B`（`256 B` 对齐后 `33,024 B`，与 `iter/v19` **一字节不差**）；双槽 `T = 16` 申请完整 `16` 列直方图空间 `65,604 B`（对齐后 `65,792 B`）。

* **`q6k_vscore_kernel<BPR, NC>` (`NB = (NC + 7) / 8`)**：

  * 网格固定复用 `vscore_grid<BPR>(n_out)`（所有列宽 `1..16` 共享同一网格步长与分块集合），确保每列直方图 `hist[c]` 与重评阈值 `thr[c]` 与 `NC = 1` 单独执行时逐位一致。

  * `NB = 2` 时，每个持久化 warp 仅从 DRAM 流式读取一次 `~68 MiB` 2-bit 代理权重 `cw[j], cs[j]`，在寄存器中持有 `bf[GPW][2][2]`，经两拍 `mma_s8` 写入 `__shared__ float red[4][16][17]`（静态共享内存仅 `14.25 KiB`），每线程并行维护 `b = 0, 1` 两列的局部最大值 `vmax[2]` 并归约更新直方图，同时原生支持 `col_from != nullptr` 跳过被丢弃前缀列。

* **`q6k_vrescore_kernel<BPR>` 16 列统一重评**：

  * `__shared__ float thr[16]`，`list` 编码 `((uint32_t) col << 18) | row`（`row < 262,144 = 2^18`，`col` 位于 `0..15` 无溢出）。

  * 动态共享内存 `vrescore_smem(BPR, 16)`：在 `BPR = 8`（`n_in = 2048`）下为 `81,920 B`（`80 KiB`），在 `BPR = 10`（`n_in = 2560`）下为 `98,304 B`（`96 KiB`），均满足 `sm_89` `99 KiB` 上限。

* **`q6k_head_mmvq` 与 `q6k_head_mmvq_rows_multi` 零溢出两段寄存器累加**：

  * 对 `NC = 9..16`，每个词表行从 DRAM **仅调用一次 `q6_load` 将权重 `cur[0..BPR-1]` 装入寄存器**，随后在寄存器内分 `[0, 8)` 与 `[8, NC)` 两段复用 `float p[VT][8]`（峰值累加器固定 `32` 个 float，避免 `p[4][16]` 叠加 `cur + nxt` 逼近 255 寄存器上限），实现单次 DRAM 读取且 `0 B` 栈帧。

### 3.3 Patch `0039`：`fused_gr` / `hc8_gr_read_multi` 与 `native_bf16` 原生单拍 `1..16` 行内核

* **`kFusedGrMaxT` 扩容至 `16`（`Hc8Gr = 1,256 B`、`GrMulti = 2,064 B <= 4,096 B`）**：

  * **在 `RTX 4070` (`46 SMs < 96 SMs`) 上，全网 `81` 次超连接读取默认全部走 `hc8_gr_read_multi`（带融合 `inline q8_1` 量化）**：

    * `hc8_norm_kernel` 原生按 `dim3(hc, n_tok)` 网格启动，`1..16` 行零改动。

    * `hc8_down_kernel<TB, R, FastXn>`：对 `TB <= 8` 保持原 `R = (TB >= 4 ? 3 : 2)`；对 `TB = 9..16` 取 `R = 2`（`acc[2][16] = 32` 个寄存器，`128` 线程/CTA 下 `< 76` 寄存器/线程，`0 B` 栈帧），权重 `qw/sr` 仅从 DRAM 读取并解包 1 次。

    * `hc8_up_kernel<TB>` 与 `hc8_up_q8_kernel<TB, IEEE_Q8>`：解除 `MT <= 8` 静态断言，引入 `NB = (TB + 7) / 8`（`TB <= 8` 为 `1`，`TB >= 9` 为 `2`）。8-lane 子束每条 `lane8` 在尾声处理 `tok = b * 8 + lane8`（最多 2 个 token），`hc8_up_q8_kernel` 的 8 个 warp 在共享内存 `smix[TB][33]` 上完成最多 2 轮无冲突行写出与内联 `block_q8_1`（FTZ / IEEE 双模）量化；`TB = 16, lr = 256` 时总共享内存仅 `20.5 KiB <= 48 KiB`，维持 `2 CTAs/SM` 高占用率。

  * **`fused_gr.cu` BF16 回退核加固**：移除宿主 2 拍循环；对 `gr_down_gen_kernel`、`gr_up_gen_kernel` 与 `hc8_up_generic_kernel` 的 token 循环补充 `#pragma unroll` 编译期展开，消除原本运行期下标访问导致的局部数组栈分配；`launch_multi` 对 `ct <= 8` 继续分发 `<8>` 模板实例以保护窄窗口寄存器占用。

* **`bf16_gemv_fp32_mmvf_multi` / `bf16_gemv_fp32_mmvf_cols` 单拍 `1..16` 行**：

  * 在保持 `n_tok <= 4` (`NT = 4`) 与 `5..8` (`NT = 8`) 分支不变的前提下，新增 `9..12` (`NT = 12`) 与 `13..16` (`NT = 16`) 模板实例（静态共享内存 `2 KiB`，`16` 个寄存器累加器），消除 10 层 QSA Indexer `wiq` (`160 MiB`) / `wik`、PLE 与共享专家门控的二次 BF16 权重读取。

## 4. 提交序列、补丁归档与五阶段验证矩阵

### 4.1 语义化提交规划（`Basalt-Ada` `iter/v20`）

| 补丁编号 | Commit Title | 核心变更范围 | 
| ----- | ----- | ----- | 
| `0037` | `perf(kernels,dense_tc): native single-beat 16-col sm_89 MMA kernels for dense_tc and dense_tc_pair` | `dense_tc.cu`（`NB=1/2` 单拍 `1..16` 列，移除宿主 2 拍切片）+ `dense_tc_parity.cpp`（扩展 `TM=16` 全 53 组单矩阵与 16 组双矩阵逐位不变性校验） | 
| `0038` | `perf(kernels,q6k_head): native single-beat 16-col q6k_vhead and q6k_head_mmvq with zero solo arena delta` | `q6k_head.hpp/.cu`、`lifecycle.cpp`、`dflash2.cpp`（`VScratch` 零单流增量、`vscore NB=2` + `vrescore` 16 列 + `mmvq` 两段寄存器复用）+ `q6k_vhead_parity.cpp` / `q6k_head_parity.cpp`（`1..16` 列全覆盖） | 
| `0039` | `perf(kernels,hc8_gr,bf16): native single-beat 16-row hc8_gr, fused_gr, and bf16_mmvf_multi` | `fused_gr.hpp/.cu`、`hc8_gr.cu`、`native_bf16.cu`、`record_layer.cpp` + `hc8_parity.cpp`（`1..16` 行及 `2048x256` 内联 FTZ/IEEE `q8_1` 逐位校验） | 

### 4.2 工作站五阶段验收矩阵（`tests/test-iter20.sh`）

1. **Stage 0（静态契约与 39 补丁零字节重放门禁）**：验证全部 12 个 `configs/qwen4-*.json` `0` 字节改动、无 `.tgz` 归档、从上游锚点 `620095845f86` 顺序执行 `git am --3way patch/0001..0039.patch` 与 `Basalt-Ada` `iter/v20` `HEAD` **零字节差异（`REPLAY_39_PATCH_DIFF_BYTES = 0`）**。

2. **Stage 1（构建、CUDA 栈帧门禁与 16 列算子逐位等价单测）**：构建 `./build-basalt.sh v20 --testing`（自动触发 `check_kernel_stack.cmake` 校验全体单卡核栈帧 `<= 288 B`），并顺序运行 `dense_tc_parity`、`q6k_vhead_parity`、`q6k_head_parity`、`hc8_parity`、`gr_parity`、`qsa_seg_parity` 与 `nvfp4_idx_fp8_host_test`。

3. **Stage 2A（锁槽双流贪心逐位等价与 `v19 vs v20` 同条件 A/B 提速核验）**：通过 `tools/batch_identity.py --slots 2 --tokens 256` 对比 `build-v19` 与 `build-v20` 在 `GSQ-RCO`（`7,000` 槽，`int8` & `nvfp4`）、`UD-IQ4_XS`（`4,000` 槽）与 `UD-Q5_K_XL`（`2,800` 槽）下的 `BATCH IDENTICAL` 契约及 `R = 9..16` 窗口的 `GPU-reach` 压降幅度。

4. **Stage 2B（单流 `512K` 零回退核验）**：在 `RUN_LIVE_SOLO=1` 下核验 `UD-IQ4_XS` (`512k-nvfp4`, `5,058` 槽 `+0 B`) 与 `GSQ-RCO` (`512k`, `7,373` 槽 `+0 B`) 的 `pp2048`、`pp16384` 与三类 `tg` 吞吐零回退。

5. **Stage 3（实盘双并发 HTTP 服务矩阵、`ov_active` 与生命周期门禁）**：在 `gsq-dual` 与 `iq4-dual` 上实测 `code+code`、`struct+struct`、`conv+conv`、`code+prose` 并发吞吐，验证 `24K+` 长上下文重叠解码（`ov > 0`）及 `/v1/vram` + `POST /v1/trim` 生命周期闭环。