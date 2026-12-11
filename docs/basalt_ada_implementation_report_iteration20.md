# Basalt-Ada Iteration 20 (`iter/v20`) 实施、缺陷排查与全量验收报告（`sm_89` 原生单拍 16 行验证核与微架构深调）

- **方案文档与结果账本**：[basalt_ada_deployment_plan_iteration20.md](./basalt_ada_deployment_plan_iteration20.md)、[basalt_ada_test_results_iteration20.md](./basalt_ada_test_results_iteration20.md)
- **硬件与工具链基线**：`NVIDIA GeForce RTX 4070 12 GB`（`sm_89`, 46 SMs, 解锁满血 2× `FP16/BF16/TF32 -> FP32` 累加 Tensor Core 管线, Driver `620.85.02`, `11,901 MHz` GDDR6X, `200.00 W`, 空闲显存 `11,922 MiB`）+ `AMD Ryzen 9 9950X` + `64 GB DDR5-6000` + `2x Samsung 990 Pro NVMe` + `CUDA 13.2`（`/opt/cuda`）+ `GCC 15.3`（`/usr/bin/g++-15`），`Linux 7.3.8-arch1-1 x86_64`，`ulimit -l = 8192`
- **生产无损不变量（全程锁死）**：`relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，单流 `kVerifyMaxT = 8` / 双槽 `kBatchVerifyMaxT = 16`，12 份生产 JSON 预设零改动（`CONFIGS_DIFF_BYTES = 0`），全线 `"ple-io": "direct"` + `"ple-row-cache": 4194304` + 独立共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`，`Seed = 42`
- **双仓代码与补丁基线**：
  - **初测基线（Run 1）**：`Basalt-Ada@314fcfeb8b57`（`patch/0001..0039`）· `Scripts@938e5ead39e5` —— 实机测试共暴露 **5 类关键缺陷与微架构回退**（1 处 `--testing` 链接阻断、19 处 CUDA 内核栈帧溢出 `8–48 B`、3 处 `T=9..16` 宽窗性能严重回退导致 `gsq-dual struct_warm` 不升反降 `-1.7%`，以及 4 处外层测试脚本缺陷）。
  - **修复收口终版（Run 2）**：`Basalt-Ada@491bcf08aa09`（在 `origin/iter/v20` 上顺延提交原子修复 [0040-fix-kernels-cmake-eliminate-sm_89-stack-spills-fix-g.patch](../patch/0040-fix-kernels-cmake-eliminate-sm_89-stack-spills-fix-g.patch)，共 **40 枚正交纯文本补丁** `patch/0001..0040`，`0` 个 `.tgz`，从 `kurryn/main@620095845f86` 全量 `git am --3way` 零冲突且与 `iter/v20` HEAD 差异 **`REPLAY_40_PATCH_DIFF_BYTES = 0`**）· `Scripts@768162518744` · `build-v20`（67 个目标全编通过，单卡线程栈实测 **`280 B / 288 B`** 限额、**`353/353` 被审计 `v17..v20` 内核严格 `0 B` 栈帧**，`basalt-device selftest OK`）· 完整非 `--quick` 四阶段验收（`/tmp/basalt-iter20-final`，耗时 `11m54s`）退出码 `0`。

---

## 0. 执行摘要与 Run 1 → Run 2 核心对比

`iter/v20` 的单一主题是将 `iter/v19` 中受限于 `8` 行的宿主两拍切片算子（`dense_tc` / `dense_tc_pair`、`q6k_vhead` / `q6k_head_mmvq`、`hc8_gr_read_multi` / `fused_gr_read_multi`、`bf16_gemv_fp32_mmvf_multi`）整体升级为 `sm_89` 原生单拍 `1..16` 行核函数，同时保持单流 `kVerifyMaxT = 8` 零字节显存隔离、逐列位级等价与严格 `0 B` 内核栈帧。

在原版 `iter/v20`（`patch/0037..0039`）上开展本地 `--testing` 全编、`cuobjdump` 栈帧审计、逐核微基准与实盘 `--profile` 剖析过程中，我们发现了极具价值的实机问题并完成彻底闭环：

1. **构建阻断：`gr_parity` 缺失 `model_qwen4exp_engine` 链接目标**：`./build-basalt.sh v20 --testing` 在链接 `gr_parity` 时报 `undefined reference to basalt::core::active_geometry()`，导致官方测试构建失败。
2. **`cuobjdump` 零栈帧红线失守（累计暴露 19 个非 `0 B` 内核）**：原版在 `hc8_up_q8_kernel<14>`（`32 B`）、`hc8_up_kernel<11>`（`16 B`）、`hc8_down_kernel<6/9/10/14>`（`8–16 B`）、`dense_tc_kernel<13,3,1,1,1>`（`8 B`）、`dense_tc_tile_kernel<11,0,*,2>`（`8 B`）以及长期潜伏在 `dense_tc_pair_kernel` 中的 `PairMat` 引用栈物化（10 个实例化均 **`48 B`**）上均未达到严格 `0 B` 栈帧红线。
3. **Run 1 实盘不升反降（`gsq-dual struct_warm` HTTP `565.3 -> 555.7 tok/s`, `GPU-reach 16.85 -> 17.34 ms`, `+0.49 ms` 倒退）**：
   - `--profile` 逐阶段剖析精确锁定了 **三大 `sm_89` 微架构陷阱**：
     - **`hc8_gr`（`+1.26 ms/win` 劣化）**：`hc8_down_kernel<16, R=2>` 的 `130` CTA 造成 `66.6 MB` `xn` L2 重复读取；`hc8_up_q8_kernel<16>` 对 `c=0..3` 与 `lo` 加载过度 `#pragma unroll` 膨胀出 **19,030 行 SASS（152 KiB 指令体）引发 L0/L1 I-cache 严重抖动**与 `4×` 冗余 `slo4` `LDS.128` 读取，使 `2048×256 T=16 cold+q8` 飙升至 **`87.15 us`**（反比 `v19` 两拍 `74.5 us` 慢 `12.6 us`）。
     - **`bf16_mmvf_multi`（QSA `wk/wv/wiq/wik` 劣化）**：单行单 CTA 核在 `T=16` 时每 CTA 读取 `16 × 8 KiB = 128 KiB` 激活向量，跨过 `sm_89` 116 KiB 可用 L1 悬崖导致 `512` 行反复击穿 L1（`65.5 MB` L2 流量，`39.34 us` vs 两拍 `29.11 us`）。
     - **`dense_tc` `launch_tile` 在 `sm_89` 饿死 L1**：`NB=2` 整块 `cp.async` 每 CTA 占 `45 KiB` 共享内存（2 CTA/SM = `90 KiB`），仅留 `28 KiB` L1 无法容纳 `36 KiB` 16 列 `q8_1` 激活；切回低 smem（`12–15 KiB`）三阶段流式 `launch_s` 后，全线 `T=1..16` 反超 `launch_tile` `10%–20%`。
4. **外层验收脚本 4 处收口**：修正 `tests/test-iter20.sh` `--build` 误调 `v19`、Stage 3 报告缺 `struct+struct` 列、Stage 1 补全 3 个核心测试与全部新核 `0 B` 审计，以及 Stage 0 同步为 40 枚补丁（`0001..0040`）。

| 关键指标（`RTX 4070 12 GB` · `seed=42, rd=0.0`） | `v19` 基线（两拍切片） | `v20` Run 1（原 `0037..0039`） | **`v20` Run 2（终版 `patch/0040`）** | Run 2 对比 `v19` / Run 1 净变化 |
| :--- | :---: | :---: | :---: | :--- |
| 构建与 Stage 0/1 确定性门禁 | `16/16` PASS | `gr_parity` 链接失败 / 栈审计失败 | **`23/23` PASS**（含 40 补丁 0B 重放） | 67/67 目标零告警全绿 |
| 单卡栈帧 & `v17..v20` 核函数 `0 B` 审计 | `280 B`（`pair` 48B） | `280 B`（**19 个核溢出 8–48 B**） | **`280 B <= 288 B` · `353/353` 严格 `0 B`** | 彻底零栈帧溢出 |
| `hc8_gr 2048×256 T=16` (`cold+q8`) | `~74.5 us`（两拍） | `87.15 us`（`53 GB/s`, 劣化） | **`54.36 us`（`86 GB/s`）** | 较 `v19` `-27.0%` · 较 Run 1 **`1.60×`** |
| `bf16_mmvf 2048×512 T=16` | `29.11 us`（两拍） | `39.34 us`（L1 抖动劣化） | **`24.62 us`（`NR=4`）** | 较 `v19` `-15.4%` · 较 Run 1 **`1.60×`** |
| `dense_tc Q4_K 2048×8192` (`T=8 / T=16`) | `35.82 / 71.6 us` | `35.82 / 50.12 us` | **`33.12 / 40.35 us`（`launch_s`）** | 较 `v19` `-43.6%` · 较 Run 1 `-19.5%` |
| `q6k_vhead 65536` (`2048` `T=8 / T=16`) | `143 / 286 us` | `143.3 / 200.1 us` | **`143.0 / 198.0 us`（`3.98×` vs head）** | 较两拍 `-30.8%` |
| Stage 2A `GSQ-RCO` 5000 槽（`int8` / `nvfp4`） | `248.8` / `254.8 tok/s` | `257.5 tok/s` (`int8`) | **`261.6` / `272.5 tok/s`**（`10/10 IDENTICAL`） | 较 `v19` **`+5.1%` / `+9.5%`**，`GPU -7.1%` |
| Stage 2A `UD-IQ4_XS`（4000 槽）/ `UD-Q5_K_XL`（2800 槽） | `183.5` / `130.9 tok/s` | — | **`189.9` / `135.6 tok/s`**（`IDENTICAL`） | 较 `v19` **`+3.5%` / `+3.6%`**，`GPU -10.3%/-10.0%` |
| Stage 2B 单流 `512K` 显存槽（`GSQ / IQ4`） | `7,549` / `5,057` | — | **`7,549` (`+0 B`) / `5,057` (`+0 B`)** | 严格零字节显存增量、单窗零回退 |
| **`gsq-dual` `struct_warm`（同场 `512t`, `--profile`）** | `22.92 ms` GPU | `23.47 ms` (**`+0.55 ms` 倒退**) | **`20.88 ms` GPU** | 较 `v19` **`-2.04 ms`** · 较 Run 1 **`-2.59 ms`** |
| **`gsq-dual` `struct_warm`（同场背靠背 `512t`）** | `596.0` / `642.4` (`17.44 ms`) | `555.7` / `614.3` (`17.34 ms`) | **`652.4` / `720.1 tok/s` (`14.91 ms`)** | HTTP **`+9.5%`**, 引擎 **`+12.1%`**, `GPU -2.53 ms` |
| **`gsq-dual` `code + code`（同场背靠背 `384t`）** | `328.9` / `391.2` (`11.05 ms`) | `385.0` / `439.0` (`10.91 ms`) | **`413.2` / `477.1 tok/s` (`10.38 ms`)** | HTTP **`+25.6%`**, 引擎 **`+22.0%`**, `rows/s +15.0%` |
| **`iq4-dual` `struct_warm`（同场背靠背 `512t`）** | `506.8` / `558.6` (`14.64 ms`) | — | **`567.0` / `631.8 tok/s` (`12.14 ms`)** | HTTP **`+11.9%`**, 引擎 **`+13.1%`**, `GPU -2.50 ms` |
| Stage 3 官测 `q5-dual` `code+code / conv+conv` | `136.5` / `114.3` (`v19`) | — | **`178.6` / `154.6 tok/s`**（`GPU 8.71/8.32 ms`） | HTTP **`+30.8%` / `+35.3%`** |
| Stage 3D/3F `ov_active` & 双槽 `SLEEP -> WAKE` | PASS | — | **`PASS`**（`gsq:81w/5c`, `iq4:121w/4c`, `SLEEP 5159 MiB -> WAKE 2.9s`） | 全链路稳定收口 |

---

## 1. 测试中发现的问题与根因修复明细（`patch/0040` + 外层脚本）

### 1.1 引擎核心修复（提交 `Basalt-Ada@491bcf08aa09` · [0040-fix-kernels-cmake-eliminate-sm_89-stack-spills-fix-g.patch](../patch/0040-fix-kernels-cmake-eliminate-sm_89-stack-spills-fix-g.patch)）

1. **缺陷 #1（构建阻断）：`gr_parity` 链接缺失 `model_qwen4exp_engine`**
   - **现象**：运行 `./build-basalt.sh v20 --testing` 在链接第 67 个目标 `gr_parity` 时失败，报错 `libmodel_qwen4exp_kernels.a(fused_gr.cu.o): undefined reference to 'basalt::core::active_geometry()'`。
   - **根因**：Patch `0039` 更新 `fused_gr.cu` 后，其目标文件引用了定义在 `model_qwen4exp_engine` 中的 `active_geometry()`，而 [CMakeLists.txt](file:///home/doot/repo/basalt-ada/Basalt-Ada/CMakeLists.txt#L1413-L1416) 仅将 `model_qwen4exp_kernels` 链接进 `gr_parity`。
   - **修复**：在 [CMakeLists.txt](file:///home/doot/repo/basalt-ada/Basalt-Ada/CMakeLists.txt#L1415) 为 `gr_parity` 增加 `model_qwen4exp_engine`。修复后 67/67 目标全编通过，`gr_parity --selftest` 含 `max-T=16` LDS 发射与动态 CUDA Graph 回放全部 PASS（`0 failures`）。

2. **缺陷 #2（严重性能回退 + 7 个核函数栈溢出）：`hc8_gr.cu` 9..16 行宽核 L2 放大、152 KiB SASS 指令缓存抖动与寄存器溢出**
   - **现象**：
     1. `cuobjdump -res-usage` 检出 7 个 `hc8_*` 实例化溢出 `8–32 B`（`hc8_up_q8_kernel<14, 0/1>` `32 B`、`hc8_up_kernel<11>` `16 B`、`hc8_down_kernel<9/10/14, 2, 0>` `8–16 B` 及既有 `hc8_down_kernel<6, 3, 1>` `8 B`）。
     2. `hc8_parity --bench` 显示 `2048×256` `cold+q8` 在 `T=8` 仅 `37.24 us`（两拍理论 `74.5 us`），到了原生 `T=16` 反暴增至 **`87.15 us`（`53 GB/s`，反慢于两拍 `12.6 us`！）**；反映到 `--profile` 中，GDN+QSA 全部 `hc-read0/1` 暴增 **`+1.26 ms/window`**，直接吃掉 `dense_tc` 与 `q6k_vhead` 的全部收益。
   - **根因（经独立 SASS 反汇编与微基准分解定位）**：
     - **`hc8_down`（`44.57 us`）**：原版 `TB=9..16` 将每 CTA 处理行数从 `R=3` 降至 `R=2`，CTA 数量由 `87` 激增至 `130`，导致 `130 CTA × 512 KiB (xn) = 66.6 MB` L2 重复读取，同时寄存器暴涨至 `REG=168`（仅 1 CTA/SM 驻留）。
     - **`hc8_up_q8`（`33.56 us`）**：原版对 `c=0..3` 四流与 `lo` 加载全部 `#pragma unroll`，生成了 **`19,030` 行 SASS（`152 KiB` 代码体！）** 彻底撑爆 SM L0/L1 指令缓存，同时每条流独立重读 4 遍 `slo4` `LDS.128` 共享内存。
   - **修复**（[hc8_gr.cu](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc8_gr.cu#L360-L966)）：
     - 保留 `TB = 1..8` 原有高效单趟核不变，仅对 `hc8_down_kernel<6, 3, true>` 固定 `kMinFast = 4`（[L925-L927](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc8_gr.cu#L925-L927)）消除 `8 B` 溢出。
     - 为 `TB = 9..16` 新增单发射两子趟核 **`hc8_down_wide_kernel<TB, R=3, FastXn, FastXn ? 3 : 2>`**（[L360](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc8_gr.cu#L360)）：在单次启动内将 16 列分为编译期 `<= 8` 列两趟执行，保持 `R = 3`（87 CTAs，削减 `xn` L2 流量 `1.5×`，第二趟 `w_down` 全命中 36 MiB L2），耗时由 `44.57 us` 降至 **`30.11 us`**、`STACK = 0 B`。
     - 为 `TB = 9..16` 新增 **`hc8_up_wide_kernel<TB>`**（[L818](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc8_gr.cu#L818)）与 **`hc8_up_q8_wide_kernel<TB, IEEE_Q8>`**（[L835](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc8_gr.cu#L835)）：移除外层过度展开（`#pragma unroll 1`）将 SASS 代码体压回指令缓存内，并在 `lr == 256`（`ng == 8`）热路径上按 `(c0, c0+1)` 双流配对加载 `slo4`（权重只读一次、`LDS.128` 减半，同时保留 `ng != 8` 与奇数 `hc` 通用回退分支），耗时由 `33.56 us` 降至 **`24.64 us`**、`STACK = 0 B`。
   - **验证**：`2048×256 T=16 cold+q8` 从 **`87.15 us -> 54.36 us`（`1.60×` 提速，反超 `v19` 两拍 `20.1 us`）**；`2560×320 T=16` 从 `119.5 -> 83.7 us`；全量 `hc8_parity`（含 `null-xn`、FTZ 与 IEEE inline `q8_1`）100% bitwise PASS。

3. **缺陷 #3（性能回退）：`bf16_f32_mmvf_multi_kernel` 16 行激活超 128 KiB 击穿 SM L1**
   - **现象**：`--profile` 显示 10 层 QSA `q8+kv-idx`（含 `wq` `dense_tc` + `wk/wv/wiq/wik` `bf16_mmvf_multi`）在 Run 1 中完全没有收益（`1.07 -> 1.10 ms`）。独立微基准测得 `2048×512 T=16` 高达 **`39.34 us`**，反慢于 `v19` 两拍 `29.11 us`（`+10.2 us/次`，40 次即 `+0.41 ms/win`）。
   - **根因**：单行单 CTA 核 `bf16_f32_mmvf_multi_kernel<256, 16>` 每个 CTA 遍历 `16 × 2048 × 4 B = 128 KiB` 激活向量 `x`，超过了 `sm_89` 128 KiB 统一缓存扣除 smem 后的有效 L1 容量（`~116 KiB`），512 个 CTA 彼此逐出 L1 造成 `65.5 MB` L2 重复搬运（而权重矩阵自身仅 `2 MB`）。
   - **修复**：在 [native_bf16.cu](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/kernels/cuda/native_bf16.cu#L127-L231) 中保持 `n_tok <= 8` 原核不动，为 `9..16` 行新增多输出行激活复用核 **`bf16_f32_mmvf_multi_nr_kernel<BLOCK_SIZE, NR, NT>`**（`9..12` 行用 `NR=2`；`13..16` 行在 `n_out >= 184` 时用 `NR=4`，否则 `NR=2`），在寄存器内将每次 `float2` 激活读取复用至 `NR` 行（严格保留 `BLOCK_SIZE` 步进、`__fmaf_rn` 顺序与归约树以保证逐位等价），将 `x` 缓存压力砍低 `4×`；同步在 [route_window_parity.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/tests/models/qwen4exp/kernels/route_window_parity.cpp#L31-L32) 将单元测试覆盖扩充至 `n_out ∈ {256, 512, 129, 1}`、`T ∈ {2..16}`。
   - **验证**：`2048×512 T=16` 从 **`39.34 us -> 24.62 us`（`1.60×` 提速）**，`T=12` 从 `22.52 -> 19.42 us`，QSA `q8+kv-idx` 实盘从 `1.10 -> 0.82 ms`（`-0.28 ms`），`STACK = 0 B`，`route_window_parity` 全量 bit-identical PASS。

4. **缺陷 #4（微架构 L1 饥饿 + 12 个 `dense_tc*` 内核栈溢出）：`dense_tc.cu` `sm_89` 策略与栈帧清零**
   - **现象**：
     1. 整块 `cp.async` 核 `launch_tile` 在 `sm_89`（100 KiB/SM、无 TMA）下 `NB=2` 时单 CTA 占用 `45 KiB` 共享内存（2 CTA/SM = `90 KiB`），仅留 `28 KiB` L1 无法容纳 `36 KiB` 的 16 列 `q8_1` 激活；反观 3 阶段分块流式核 `launch_s` 仅占 `12–15 KiB` 共享内存（4–6 CTA/SM + `>=64 KiB` L1），实测在 `T=1..16` 全范围均快于 `launch_tile`（如 `Q4_K 2048×8192`: `T=8 35.82 -> 33.12 us`, `T=16 50.12 -> 40.35 us`）。
     2. `cuobjdump` 全量核对暴露出 12 个 `dense_tc*` 栈溢出：`dense_tc_kernel<13,3,1,1,1>`（`Q5_K NB=1`, `8 B`）、`dense_tc_tile_kernel<11,0,*,2>`（`Q3_K NB=2`, `8 B`），以及长期潜伏在 `dense_tc_pair_block` 的 10 个 `dense_tc_pair_kernel` 实例化均含 **`48 B` 栈帧**（因 `const PairMat& m = second ? m1 : m0;` 对两个 24 B 值参结构体取引用，迫使 `nvcc` 将 `m0, m1` 物化到局部内存）。
   - **修复**（[dense_tc.cu](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/dense_tc.cu)）：
     - 将 `sm_80/sm_89` 分支的 `dense_tc_tile_max_smem()` 设为 `0`（[L1350-L1358](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/dense_tc.cu#L1350-L1358)），默认走高 L1 余量的 `launch_s`（保留 `BASALT_DTC_TILE=1` 环境变量供 A/B 对照），`sm_90+` TMA 路径保持原样。
     - 为 `dense_tc_kernel<13,3,1,1,1>` 指定 `__launch_bounds__(MT*KS*128, 5)`（[L558](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/dense_tc.cu#L558)）、为 `dense_tc_tile_kernel` 指定 `__launch_bounds__(256, 1)`（[L774](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/dense_tc.cu#L774)），消除两处 `8 B` 寄存器溢出。
     - 将 `dense_tc_pair_block` 中 3 处 `const PairMat& m = second ? m1 : m0;` 替换为纯标量三目选择（[L1019-L1169](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/dense_tc.cu#L1019-L1169)），彻底消除 10 个 `dense_tc_pair_kernel` 的 `48 B` 局部栈物化。
   - **验证**：`dense_tc_parity`（全部 53 个单矩阵 + 16 个成对矩阵 across `T=1..16`）100% bitwise PASS，全部 `dense_tc*` 内核严格 **`0 B` STACK**。

### 1.2 外层验收脚本修复（[tests/test-iter20.sh](../tests/test-iter20.sh)）

5. **缺陷 #5（验收脚本 4 处细节收口）**：
   - 修复 `--build` 选项误调用 `./build-basalt.sh v19` 为 `./build-basalt.sh v20 --testing`。
   - Stage 3 报告合成器 `synthesize_report` 补齐已采集的 `struct + struct` 聚合吞吐与 `dl/acc` 列。
   - Stage 1 补齐 `route_window_parity`、`qsa_seg_parity` 与 `nvfp4_idx_fp8_host_test` 门禁，并将 `dense_tc_kernel`、`dense_tc_pair_kernel`、`hc8_*_wide_kernel`、`bf16_f32_mmvf_multi_nr_kernel` 纳入 `cuobjdump` `0 B` 红线强制审计（覆盖内核数由原 ~150 扩展至 **`353`** 个）。
   - Stage 0 补丁门禁与注释同步更新为 `40` 枚正交纯文本补丁（`0001..0040`）。

---

## 2. Stage 0 & Stage 1 正确性、栈帧与 40 补丁重放审计（`23/23` PASS）

在终版提交 `Basalt-Ada@491bcf08aa09` + `build-v20`（67 目标全编通过）上运行完整四阶段验收（`/tmp/basalt-iter20-final`），全部 **`23/23` 门禁 100% PASS**：

- **40 枚补丁零冲突、零字节重放证明**：在纯净临时克隆 `/tmp/basalt-replay-v20`（检出上游锚点 `620095845f86`）上顺序执行 `git am --3way patch/0001..0040-*.patch`，零冲突全部应用，且 `git diff 491bcf08aa09 | wc -c` 严格为 **`REPLAY_40_PATCH_DIFF_BYTES = 0`**；`patch/` 目录 `0` 个 `.tgz` 归档，全部 12 份生产 JSON 预设 **`CONFIGS_DIFF_BYTES = 0`**。
- **原生单拍 16 行算子逐位对齐**：
  - `dense_tc_parity`：9 种量化格式（`Q4_K / Q5_K / Q6_K / Q3_K / Q2_0 / Q8_0 / IQ4_XS / IQ4_NL / IQ3_S`）单矩阵 + `dense_tc_pair` 全形状 `T=1..16` 逐列 bitwise PASS。
  - `q6k_vhead_parity 65536 5` & `q6k_head_parity 8192 5`：`n_in=2048/2560` 全范围 `1..16` 列 `vscore/vrescore`（含 `col_from` 不变性与 `argmax` 零差异，`n_in=2048 T=16` 较 `q6k_head` 达 **`3.98×`**）与 `q6k_head_mmvq` / `q6k_head_mmvq_rows_multi`（含 `-inf` 掩码）100% bitwise PASS。
  - `hc8_parity --bench`、`gr_parity --selftest`、`route_window_parity`：`hc8_gr` 1..16 行（含 `null-xn`、FTZ/IEEE inline `q8_1`）、`kFusedGrMaxT=16` 动态图回放及 `bf16_mmvf_multi` `NR=2/4` 全部 bitwise PASS。
  - 既有回归门禁：`dual_dflash2_plan_test`、`qsa_scores_parity 20`、`qsa_seg_parity (G=8 & G=12)`、`nvfp4_idx_fp8_host_test`、`kv_stream_parity`、`sampler_parity (--selftest/--split/--drawn)`、`iq_multi_parity`、`dec_moe_parity (--kq --35b` 及 40 层 `GSQ-RCO` 真实权重) 全部 PASS。
- **`cuobjdump sm_89` 零栈帧红线审计**：`build-v20/basalt` 中 `qwen4exp` 最大单卡核线程栈维持 **`280 B <= 288 B`**（`native_gu2_kernel<18,18,160>`），**全部 `353/353` 个被审计 `v17..v20` 核函数严格 `STACK = 0 B`**。

---

## 3. Stage 2 双槽贪心逐位等价（`10/10`）与单流 `512K` 零回退核验

### 3.1 Stage 2A `tools/batch_identity.py --slots 2 --tokens 256`（三档 10 组全覆盖）

全部 **10/10** 组（`GSQ-RCO` × 4、`UD-IQ4_XS` × 3、`UD-Q5_K_XL` × 3）均实现严格贪心逐位等价 **`BATCH IDENTICAL`（`batch=1 == alone == together`）**，且覆盖 `int8+fp32` 与 `nvfp4+fp32` 双 KV 路径：

| 档位与对比组合 | 固定槽位 | 贪心逐位 | 墙钟聚合 `tok/s`（引擎 `tok/s`） | 较 `v19 DFlash2` 增幅 | `CUDA0 GPU-reach`（`v19 -> v20`） |
| :--- | ---: | :---: | ---: | :---: | :---: |
| `GSQ-RCO` `v19 DFlash2` (`int8`) | `5000` | **IDENTICAL** | `248.8` (`258.9`) | 基线 | `6.95 ms` |
| **`GSQ-RCO` `v20 DFlash2` (`int8`)** | `5000` | **IDENTICAL** | **`261.6`** (**`273.1`**) | **`+5.1%` / `+5.5%`** | **`6.46 ms` (`-0.49 ms` / `-7.1%`)** |
| **`GSQ-RCO` `v20 DFlash2` (`nvfp4`)** | `5000` | **IDENTICAL** | **`272.5`** (**`284.8`**) | **`+9.5%` / `+10.0%`** | **`6.43 ms` (`-0.52 ms` / `-7.5%`)** |
| `UD-IQ4_XS` `v19 ->` **`v20 DFlash2`** (`int8`) | `4000` | **IDENTICAL** | `183.5 ->` **`189.9`** (`191.2 -> 198.5`) | **`+3.5%` / `+3.8%`** | `7.69 ->` **`6.90 ms` (`-0.79 ms` / `-10.3%`)** |
| `UD-Q5_K_XL` `v19 ->` **`v20 DFlash2`** (`int8`) | `2800` | **IDENTICAL** | `130.9 ->` **`135.6`** (`136.7 -> 141.7`) | **`+3.6%` / `+3.7%`** | `7.91 ->` **`7.12 ms` (`-0.79 ms` / `-10.0%`)** |

*(注：三档同二进制 `--drafter mtp` 对照分别为 `180.4 / 140.9 / 98.9 tok/s`，`v20 DFlash2` 领先 `1.35×–1.51×`。)*

### 3.2 Stage 2B 单流（`batch=1`, `kVerifyMaxT=8`）`512K` 物理隔离零回退核验

在 `seed=42, rd=0.0, reps=2` 下同场对比 `build-v19` 与 `build-v20`：

| 主干与版本 | VRAM 专家槽 & 验证显存 | `pp2048`（mean / warm） | `pp16384`（mean / warm） | `tg struct`（warm · 单窗耗时） | `tg conv`（warm） | `tg prose`（warm） |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `GSQ-RCO` `v19` (`512k-nvfp4`) | `7,549`（`8.25 GiB`, `58.0 MiB`） | `5,937` / `6,233` | `7,122` / `7,166` | `527.1`（`14.14 ms/win`） | `265.1` | `222.3` |
| **`GSQ-RCO` `v20` (`512k-nvfp4`)** | **`7,549`（`+0 B`, `58.0 MiB`）** | **`5,990`** / **`6,246`** | **`7,137`** / `7,161` | **`529.2`（`14.01 ms/win`）** | **`277.4`** | **`225.8`** |
| `UD-IQ4_XS` `v19` (`512k-nvfp4`) | `5,057`（`8.03 GiB`, `63.4 MiB`） | `4,494` / `4,858` | `6,886` / `6,886` | `476.8`（`15.73 ms/win`） | `241.2` | `196.5` |
| **`UD-IQ4_XS` `v20` (`512k-nvfp4`)** | **`5,057`（`+0 B`, `63.4 MiB`）** | **`4,578`** / `4,843` | `6,883` / `6,882` | `459.6`（`15.91 ms/win`, 见下） | `223.2` | **`202.7`** |

- **隔离验证结论**：两档单流 `512K` 的显存专家槽（`7,549` / `5,057`）与单流验证设备缓冲（`58.0 MiB` / `63.4 MiB`）均**绝对精确相等（`+0 B`）**；`GSQ-RCO` 全线微幅提速（`+0.4% ~ +4.6%`）；`UD-IQ4_XS` 的单窗验证耗时完全持平（`tg struct` rep1/rep2: `v19 15.92/15.73 ms` vs `v20 15.87/15.91 ms`，`tg conv`: `12.68/12.05 -> 12.40/11.35 ms`），`tok/s` 差异完全来自 `T=0.6` 采样下 `tokens_per_window` 的随机起伏（`7.51 -> 7.32`）。

---

## 4. Stage 3 实盘 `*-dual` 并发矩阵、背靠背 `v19 vs v20` 对照与生命周期验收

### 4.1 背靠背 `v19` vs `v20@491bcf08aa09` 实盘 HTTP AB 对照（`gsq-dual` & `iq4-dual`）

在同机同配置下背靠背对比 `build-v19` 与 `build-v20`（`/tmp/basalt-iter20-final/ab_http/summary.json`）：

- **`gsq-dual`（`GSQ-RCO`, 7090 槽）**：
  - 高接受率满载 **`struct_warm`（512t/槽, `~15.0` 行）**：HTTP **`596.0 -> 652.4 tok/s`（`+9.5%`，独立探针峰值 `653.2 tok/s`）**、引擎 **`642.4 -> 720.1 tok/s`（`+12.1%`）**，`CUDA0 GPU-reach` 由 **`17.44 -> 14.91 ms`（`-2.53 ms` / `-14.5%`）**；冷态 `struct_cold` `GPU-reach` 由 `17.24 -> 13.46 ms`（`-3.78 ms`），引擎 **`632.7 -> 689.6 tok/s`（`+9.0%`）**。
  - 自由 C++20 代码并发 **`code+code`（384t/槽, `9.5 -> 10.5` 行）**：HTTP **`328.9 -> 413.2 tok/s`（`+25.6%`）**、引擎 **`391.2 -> 477.1 tok/s`（`+22.0%`）**，在平均行数增加 `+1.02` 行的同时 `GPU-reach` 反降 `0.67 ms`（`11.05 -> 10.38 ms`），直接证明 `R = 9..11` 边界的“两拍拐点”被成功抹平。
  - 混合 **`code+prose`**：HTTP `278.6 -> 305.6 tok/s`（`+9.7%`）、引擎 `342.7 -> 365.5 tok/s`（`+6.7%`），`GPU-reach 10.14 -> 9.56 ms`。
  - 对话 **`conv+conv`**（`~5.85` 行，大多 `<= 8`）：HTTP `262.8 -> 264.6 tok/s`、`GPU-reach 8.58 -> 8.49 ms` 零回退。
- **`iq4-dual`（`UD-IQ4_XS`, 4770 槽）**：
  - **`struct_warm`（512t/槽, `~15.1` 行）**：HTTP **`506.8 -> 567.0 tok/s`（`+11.9%`）**、引擎 **`558.6 -> 631.8 tok/s`（`+13.1%`）**，`CUDA0 GPU-reach` 由 **`14.64 -> 12.14 ms`（`-2.50 ms` / `-17.1%`）**；冷态 `struct_cold` `GPU-reach` 由 `14.14 -> 11.62 ms`（`-2.52 ms` / `-17.8%`）。
  - **`code+code`** / **`code+prose`** / **`conv+conv`**：`GPU-reach` 全线大幅压降（`10.28 -> 8.80 ms` `-14.4%`、`9.34 -> 8.05 ms` `-13.8%`、`9.10 -> 8.74 ms` `-4.0%`），引擎聚合全部正增益（`317.8 -> 330.9`、`278.6 -> 281.1`、`237.0 -> 253.2 tok/s`）。

### 4.2 Stage 3 官测三档矩阵、`ov_active` 与独立 Stage 3F `SLEEP -> WAKE`

- **三档官测（`/tmp/basalt-iter20-final`）**：
  - `gsq-dual`（`7,090` 槽）：`struct+struct` **`558.1` / `697.7`**（`GPU 13.19 ms`）、`code+code` **`365.9` / `408.8`**、`conv+conv` **`276.4` / `299.1`**、`code+prose` **`294.2` / `373.7`**，`ov_active` **PASS（`ov=81w/5c`, `pp 5,634 tok/s`）**。
  - `iq4-dual`（`4,770` 槽）：`struct+struct` **`436.7` / `543.5`**（`GPU 11.33 ms`）、`code+code` **`297.0` / `372.4`**、`conv+conv` **`236.4` / `262.0`**、`code+prose` **`260.4` / `295.0`**，`ov_active` **PASS（`ov=121w/4c`, `pp 4,864 tok/s`）**。
  - `q5-dual`（`3,336` 槽）：`struct+struct` **`207.2` / `274.8`**（`GPU 10.27 ms`）、`code+code` **`178.6` / `221.4`**（较 `v19` HTTP `+30.8%`）、`conv+conv` **`154.6` / `163.4`**（`+35.3%`）、`code+prose` **`157.2` / `182.1`**（`+26.0%`），`27.3K` 预填充触发安全独占读（`4,600 tok/s`）后无缝恢复双并发（`176.7 tok/s`）。
- **Stage 3E & 3F 生命周期**：三档均通过弹性 KV 下 `/v1/vram` HTTP `400` 互斥校验与 `/v1/trim`；独立 Stage 3F 双槽 16 行 DFlash2（`--mmap-experts --idle-sleep 3`）静置 3s 后在 **`0.7 s`** 内平稳入睡（显存降至 **`5,159.0 MiB`**），随后 2 条并发请求触发 **`2.9 s`** 自动唤醒（驱动恢复 `0.3 s`）并完成双槽并发解码（`s1 64t @ 107.1 tok/s, acc=72%, dl=3.8`、`s2 21t, acc=76%, dl=3.0`，全程 `pcie=0.0%`）。

---

## 5. `sm_89` 微架构深度归因（从 Run 1 倒退到 Run 2 全面反超的关键教训）

本轮实测在消费级 `RTX 4070 12 GB`（46 SMs、36 MiB L2、每 SM 128 KiB 共享 L1/smem、64K 寄存器）上验证了 4 条极具通用价值的 `sm_89` 内核设计铁律：

1. **“单次启动”不等于“一次展开 16 列”——I-cache 与 L2 容量悬崖**：
   - 在 `hc8_gr.cu` 中，朴素将模板参数扩展到 `TB=16` 并沿用 `#pragma unroll` 会同时撞上两堵墙：① `hc8_down` 因寄存器飙升被迫缩减 `R=3 -> 2`，使 CTA 数增加 `1.5×` 并线性放大 `xn`（`512 KiB`）的 L2 读流量至 `66.6 MB`；② `hc8_up_q8` 展开 4 流生成 `152 KiB` SASS 引发严重的 I-cache 抖动。
   - **正解**：`hc8_down_wide_kernel` 保持高 `R=3` 并用编译期两趟 `<=8` 令牌在单发射内消化 16 行（`w_down` 稳坐 36 MiB L2），`hc8_up_q8_wide_kernel` 用 `#pragma unroll 1` + `(c0, c0+1)` 双流配对同时压住指令体积、寄存器（`0 B` 栈）与共享内存 `LDS.128` 带宽，一举将 `2048×256 T=16` 从 `87.15` 压到 **`54.36 us`**。
2. **激活矩阵跨过 `128 KiB` L1 悬崖时的行内复用法则**：
   - `bf16_mmvf_multi` 在 `T=8` 时输入激活仅 `64 KiB`（轻松驻留 116 KiB L1），但扩至 `T=16` 达到 `128 KiB` 后即刻发生全量 L1 驱逐，退化为按行数 `512×` 重复读 L2（`39.34 us`）。改为每 CTA 计算 `NR=4` 行并在寄存器中复用同一 `float2` 激活后，立即削减 4× 缓存流量至 **`24.62 us`**，且不引入额外共享内存或栈帧。
3. **`sm_89`（无 TMA）下 `launch_s` vs `launch_tile` 的共享内存/L1 博弈**：
   - Hopper `sm_90` 的 TMA 异步整块拷贝（228 KiB smem/SM）使 `launch_tile` 占优；但在仅有 `100 KiB` 最大 smem 且无 TMA 的 `sm_89` 上，`launch_tile` 在 `NB=2` 占去 `90 KiB`（2 CTA/SM）直接把 L1 挤压到 `28 KiB`（小于 16 列 `q8_1` 激活体量）。退回 `12–15 KiB` smem 的 3 阶段 `launch_s` 反而留出 `>=64 KiB` L1 与更高并发度，在 `T=1..16` 全范围反超 `launch_tile` `10%–20%`。
4. **结构性下限实证：为什么 `R=15` 的 `GPU-reach` 为 `14.91 ms`（`GSQ`）/ `12.14 ms`（`IQ4`）而非 `11.5 ms`**：
   - 规划阶段曾基于 `v19` `R=8 -> 15` 差值 `+6.90 ms` 估算稠密/HC/Head 核可回收 `4–5 ms`。实盘 `--profile` 揭示了真实物理构成：在 `GSQ-RCO` `15.0` 行窗口中，**`VRAM hits`（路由 MoE 专家组算子）独占 `8.39 ms`（6.22 GDN + 2.17 QSA）**，因 15 行触发的去重 VRAM 专家命中数高达 **`~118` 次/层窗**（几乎是 8 行 `~64` 次的 `2×`）；非 MoE 的全部稠密/HC/BF16/Head 合计由 `14.70 ms` 压缩至 **`12.49 ms`（实降 `2.21 ms`）**。
   - 这也完美解释了为何 `UD-IQ4_XS` 的 `GPU-reach` 能压低至 **`12.14 ms`**（甚至比 `GSQ-RCO` 的 `14.91 ms` 更低）：`IQ4` 稠密权重更大（`Q5_K/Q8_0`），单拍 `dense_tc` 省下的带宽绝对值更大，且其 4770 槽下每层 VRAM 命中专家数略少（`~113` vs `120`）。

---

## 6. 放行红线核对与下一阶段演进（`iter/v21` 展望）

对照 [basalt_ada_deployment_plan_iteration20.md](./basalt_ada_deployment_plan_iteration20.md) 全部放行红线：

1. **构建、补丁与配置红线**：`build-v20` **67/67 目标零告警通过**；40 枚正交纯文本补丁（`0001..0040`，`0` 个 `.tgz`）从 `620095845f86` `git am --3way` 重放差异 **`0 bytes`**；全部 12 份 `configs/qwen4-*.json` **`0 bytes` 改动**；全线 `rd=0.0` / `vision="off"` / `ple-io="direct"`。
2. **栈帧与逐位正确性红线**：Stage 0/1 **`23/23` PASS**；单卡 `sm_89` 最大线程栈 **`280 B <= 288 B`**，**`353/353` 被审计 `v17..v20` 核函数严格 `0 B` 栈帧**；Stage 2A 三档 10 组（含 `nvfp4+fp32`）**`10/10 BATCH IDENTICAL`**。
3. **单流物理隔离红线**：Stage 2B 单流 `512K`（`kVerifyMaxT = 8`）显存专家槽与验证缓冲（`GSQ 7,549 / 58.0 MiB`、`IQ4 5,057 / 63.4 MiB`）**严格 `+0 B`**，单窗延迟零回退。
4. **实盘双并发收益与生命周期红线**：背靠背同场实测 `gsq-dual` `struct_warm` 达 HTTP **`652.4` / 引擎 `720.1 tok/s`（`+9.5% / +12.1%`，`GPU-reach -2.53 ms`）**、`code+code` 达 **`413.2` / `477.1 tok/s`（`+25.6% / +22.0%`）**；`iq4-dual` `struct_warm` 达 HTTP **`567.0` / 引擎 `631.8 tok/s`（`+11.9% / +13.1%`，`GPU-reach -2.50 ms`）**；`q5-dual` 常规双并发 HTTP **`+26% ~ +35%`**；`ov_active`、`/v1/vram` 400 互斥、`/v1/trim` 及双槽 `SLEEP (5159 MiB) -> WAKE -> 2-slot decode` 100% PASS。
5. **`iter/v21` 最高 ROI 演进方向**：
   - 本轮 `--profile` 明确标出下一个最大单点瓶颈已是 **`VRAM hits`（`8.39 ms/window` = `GSQ-RCO` 15 行总 GPU 时间的 40%！）**。在 `iter/v21` 中，针对 `native_expert_grouped`（`IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS / Q4_K`）探索 **16 行批量多令牌共享专家权重读取（Multi-Token Grouped Expert MMA / 跨令牌去重合并发射）**——当同层 15 行命中同一热点专家 3–6 次时，将当前逐项/低复用读取合并为单次权重复用，预计可再削减 **`2.5–3.5 ms/window`**，将 `gsq-dual struct+struct` 从 `720 tok/s` 推向 **`850–900+ tok/s`**。


---

## 3. 代码审查收口补丁（`patch/0041..0044`，`Basalt-Ada@18e9069ecac7`）

在 `patch/0040` 完成微架构调优后，针对 `iter/v20` 最近提交开展全量功能、性能与精度审查并顺延归档 `patch/0041..0044`（从 `kurryn/main@620095845f86` 顺序应用 `patch/0001..0044-*.patch` 零冲突且 **`REPLAY_44_PATCH_DIFF_BYTES = 0`**，全套 **`26/26`** Stage 0/1 门禁与三档模型包全量四阶段实测通过）：

1. **`0041` (`ca2f2da0eff6`) & `0042` (`f3686c51c5f9`) — 服务功能、折叠窗口草稿对齐、QSA 深上下文与宽采样器修复**：
   - 修复折叠提示尾窗 `BGEN 0` 中 `QfnRequest::admit_draft()` 仅提交单行导致 `df_early_` 下第 0 行覆写 `p - 1`、非 `df_early_` 清空前缀窗口及 MTP 多行残差错配的缺陷；
   - 修复 `POST /v1/trim` 在双槽 `DFlash2`（`batch_spec && !mtp_on`）下漏刷 `.bcs` 会话快照与 `ConversationStore` 后台写线程竞态，在 `Runtime::trim` 返回前同步 `flush_conversations()`；
   - 允许 `--parallel >= 2` 服务在单请求空闲运行期（`!batch_on()`）启用异步 TTFT 专家借调归还；
   - 为全评分器（BF16 MMA / 3xTF32 / FP8）解锁按实际可达深度缩放的 QSA 预填充查询窗口与 `!tp_ok` 分区基数 Top-K（`qsa_block_topk_part`），并在 `--qsa-idx fp32` 深度 `>= 256K`（`4,096` 块，可通过 `BASALT_QSA_PREFILL_FP32` 覆盖）时自动升级至 3xTF32 保护长尾召回；
   - 修复宽词表投机拒绝残差采样（`sampler_wide_out_kernel`）在末尾分块全零残差时的回退夹紧，与窄路径 `drawn_pick()` 严格一致。
2. **`0043` (`4467e8c5e38c`) — 零告警构建清理**：消除 `NVCC 13.2`、`ptxas`（`route_warps` launch bounds）与 `GCC 15.3` `-Wall -Wextra` 全部编译警告，保持 `sm_89` `0 B` 栈帧不变量。
3. **`0044` (`18e9069ecac7`) — `DraftPolicy` 成本曲线继承、1M QSA L2 窗口下探与防御加固**：
   - 新增 `DraftPolicy::has_cost_samples()` 与 `inherit_costs()`，消除 `init_batch()` 启动期 0 样本冷 `rt_.policy` 抢占，并在 `/v1/vram` 弹性调整导致 `off_card` 漂移 `> 0.15` 时自动刷新；
   - 允许 `plan_qsa_prefill_select()` 在 `layout.cpp` 放大 `sel_batch`（如 `T=2048` 时 `2048`）遇上 512K–1M 深上下文时向下收缩至 `256` 行，严格锁在 `24 MiB` L2 分数窗口与 `two_pass` `m.attn_bytes` 上限内；
   - `spill_to_disk()` 拦截流同步异常、`ProcessEngine` 引入类型化 `EngineBusy(ValueError)`、快照单 token 思考循环计数防止 `soft.set()` 排空期跳变误报，并同步加固外层 `run-qwen4.sh` 退出码/信号转发与 `test-iter20.sh` `tmpfs` `.bcs` 回收。
