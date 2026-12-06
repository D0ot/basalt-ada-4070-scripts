# Basalt-Ada Iteration 10 实施报告（上游双源同步 + `DFlash2` CUDA Graph / 尾融合 / `LM Head` 并发早提交 + `sm_89` 零溢出多行 `hc8_gr` 重构）

* **实施日期**：2026-12-07

* **参考方案与测试脚本**：`docs/basalt_ada_deployment_plan_iteration10.md`、`tests/test-iter10.sh`、原始自动化实测报告 `docs/basalt_ada_test_results_iteration10.md`（归档目录 `/tmp/basalt-iter10-results-20261207-065135`）

* **双仓版本对齐**：外层脚本仓 `D0ot/basalt-ada-4070-scripts` (`iter/v10`) <-> 内层引擎仓 `D0ot/Basalt-Ada` (`iter/v10` @ `e39cb2166704`，基于 `iter/v9@495ff3f9daf0` 新增 19 笔线性可 `git bisect` 原子提交 `patch/0014..0032-*.patch`，零 CMake 侵入修改；同场对照组 `iter/v9` @ `495ff3f9daf0` / `Basalt-Ada/build-v9/`)

* **硬件基线**：NVIDIA GeForce RTX 4070 12 GB（`sm_89`, 46 SMs, Driver `620.73.04`, `clocks.max.memory = 11,901 MHz` / `200.00 W`）+ AMD Ryzen 9 9950X（16C/32T, AVX-512/AVX-VNNI）+ 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ NVMe SSD

* **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，`basalt-bench -o json` 校验 `lossy = []`，固定随机种子 `seed = 42`，触发主体 `agent`）

## 1. 核心成果概览

1. **完整落地上游双源优化与 `iter/v10` 17 笔基础原子提交（`d23c626de..56faff009`）**：
   * **同步 `KurrynDev13/Basalt-Ada` 8 笔上游提交（`0014`–`0021`）**：融合 `DFlash2` 5 层草稿 CUDA Graph、`commit_stream_` 按层事件重叠、双缓冲 FP16 滑窗注意力加载与掩码缓存（无损兼容本地 `Q6_K` / `q80p` `Listed` `42,304` 行草稿头）；`PLE` 移出解码互斥锁 + `--ple-io auto`；Zen 5 AVX-512/AVX-VNNI MoE IQ 专家内核；语法守卫草稿剪枝与 `--loop` 侧挂旁路。
   * **定向移植 `jesdga95/basalt` 5 组核心优化（`0022`–`0029`）**：单卡主机流式预填充块上限抬升至 `65,536`（本机实测自动落于 `30,720 tokens`，13.8K 提示词单块吞吐）；会话缓存前缀保留与 `--conversation-cache-eviction value` 价值淘汰（6 套 JSON 配置全部生效，`build-v9` 自动优雅跳过）；分段 GDN 递推零溢出拆分（`seg_conv_kernel` + `rec_split_seg_kernel`）及双槽位批验证融合；`DFlash2` BF16 算子尾融合（`swiglu_bf16` / `dyn_conv2_bf16` / `dyn_conv2_add` / `gqa_window_attn out16`）；单流验证窗口 `df_taps_ev_` 在 `LM Head` 投影期间并发执行 `DFlash2` `T` 行 `fc_` 与 5 层 `K/V` 早提交。

2. **实测闭环中定位并修复 2 项 `sm_89` 关键问题（新增 `0031`–`0032` 原子提交）**：
   * **`0031` (`bfda405efdad`) 修复 `dense_ops_parity` 在 `sm_89` 触发 `SIGABRT`**：首次全栈门禁运行发现 `tests/kernels/dense_ops_parity.cpp` 无条件调用仅支持 `sm_90+` thread-block clusters 的 `gdn_gating_proj`（`dense_ops.cu` 在 `BASALT_CUDA_CC < 90` 下主动 `abort()`）。参照 `gdn_seg_split_parity.cpp` 补齐 `BASALT_CUDA_CC < 90` cluster 守卫，保留 `bf16_rows_dot + gdn_gates` 与新增 `DFlash2` BF16 融合尾写（`swiglu_bf16` / `dyn_conv2_bf16` / `dyn_conv2_add`）逐比特门禁。
   * **`0032` (`e39cb2166704`) 重构 `hc8_gr.cu` 以兑现 `sm_89` 带宽上限与门禁指标**：对 `56faff009` 实测微基准拆解发现其存在两处明显瓶颈——`hc8_down` 仅 `65` CTA（在 46 SM 上 19 vs 27 SM 波次失衡）且 `93` 寄存器/线程，`hc8_up` 存在 `i / lr` 软件整数除法、32 个并发累加寄存器及 `T=8` 下 `43.09 us` 热点，导致 `N=2048` 在 `T=1/2` 较 Iter 9 反退化（`42.02 / 47.53 us`）且 `T=8` 停留在 `71.44 us`（未达 `18 ~ 38 us` 门禁）。经三项重构并消零栈溢出（`STACK: 0, LOCAL: 0`）：
     1. `hc8_norm`：`128` 线程 `float4` 向量化单遍寄存器驻留；
     2. `hc8_down`：`4` warps/row 确定性分段归约 + `128-bit uint4` 权重量化组加载（16 个 int8 + 1 个 f16 scale）+ 编译期 `FastXn` 特化 + 循环外提 `s8 * sc` 预乘解包 + 寄存器多行复用 `xn`（`T<=3` 为 2 行/CTA、`T>=4` 为 3 行/CTA，在 46 SM 上波次均衡率 `94.2%~94.6%`）；
     3. `hc8_up`：`8` lanes/行（1 lane = 1 完整 `G8=32` 缩放组 = 2 次 `uint4` 加载，4 连续列/warp 实现 1024B 合并读取）+ 步长 `9 float4/组` 零共享内存 Bank 冲突布局 + `3` 步 sub-warp XOR 归约。
     重构后 `N=2048, HC=4, LR=256` 冷 L2 耗时全宽度大幅刷新记录：**`T=1: 24.19 us`（1.57x）、`T=2: 24.71 us`（1.62x）、`T=4: 27.49 us`（2.24x）、`T=8: 36.74 us`（2.45x，热 L2 `30.32 us`，稳落 `18 ~ 38 us` 验收区间）**；`N=2560, HC=4, LR=320` `T=8` 降至 **`49.9 us`**（较 `1.86x` 体积的 BF16 `86.6 us` 快 **1.74x**），且全部 `token/column & null-xn independence` 保持 **100% 逐比特一致**。

3. **全无损基准全面突破历史新高（`+10.7% ~ +20.1%`，单卡 4070 首次突破 `420 tok/s` 无损大关）**：
   * **`UD-IQ4_XS`（`basalt-bench`, `seed=42, rd=0.0`）**：
     * `tg struct` 由同场 `v9` 的 `351.5` 跃升至 **`420.5 tok/s`（热 `420.8 tok/s`，`+19.6%`）**；
     * `tg conv` 由 `186.1`（热 `188.5`）跃升至 **`215.8 tok/s`（热 `226.4 tok/s`，均值 `+16.0%` / 热态 `+20.1%`）**；
     * `tg prose` 由 `156.7`（热 `157.2`）跃升至 **`187.9 tok/s`（热 `188.5 tok/s`，`+19.9%`）**；
     * `verify_ms_by_t` 在 `tg conv` 全宽度大幅缩短 **`1.45 ~ 3.79 ms/窗`**（`T=8` 由 `19.39 ms` 压至 **`15.60 ms`**，`-19.5%`；总均 `14.52 -> 12.40 ms`）；`tg struct` `T=8` 由 `19.78 ms` 压至 **`16.39 ms`**（`-17.1%`）。
   * **`UD-Q5_K_XL`（`basalt-bench`, `seed=42, rd=0.0`）**：
     * `tg struct` 由 `278.1`（热 `280.7`）跃升至 **`328.6 tok/s`（热 `329.2 tok/s`，`+18.2%`）**；
     * `tg conv` 由 `148.1`（热 `153.5`）升至 **`163.9 tok/s`（热 `167.6 tok/s`，`+10.7%`）**；
     * `tg prose` 由 `125.5`（热 `126.9`）升至 **`145.6 tok/s`（热 `146.7 tok/s`，`+16.0%`）**；
     * `verify_ms_by_t` `tg conv` `T=8` 由 `25.76 ms` 压至 **`20.81 ms`**（`-4.95 ms`, `-19.2%`）。
   * **真实 ~13.8K 上下文英文 `<think>` + C++20 服务态**：
     * 65K 预填充块上限（实测自动 `30,720 tokens`）叠加早提交/草稿优化使冷首 token 延迟（TTFT）双双**减半**：`UD-IQ4_XS` `15.45s -> 7.96s`（`-48.5%`）、`UD-Q5_K_XL` `20.92s -> 10.54s`（`-49.6%`）；
     * `UD-IQ4_XS` `T=0.6` 回答段解码达 **引擎 `200.3 tok/s` / SSE 端到端 `193.9 tok/s`**（相对 `v9` `162.0 / 147.6 tok/s` 分别提升 **`+23.6%` / `+31.4%`**；`<think>` 阶段 `140.6 -> 189.8 tok/s`，`+35.0%`）；`UD-Q5_K_XL` `T=0.6` 达 **引擎 `151.6 tok/s` / SSE `144.7 tok/s`**（`+9.1%` / `+15.6%`；`<think>` 阶段 `118.7 -> 140.7 tok/s`，`+18.5%`）。

## 2. 配置校验与全部 22 项算子 / 单元测试门禁（`0 FAIL`）

* **Stage 0**：全部 6 套正交 v2 JSON 配置（`qwen4-{iq4,q5}-{256k,512k,dual}.json`）离线强校验通过，`--conversation-cache-eviction` 识别正常，零有损参数；`build-v9` 同场启动时通过 `flag_refused` 优雅跳过该新参数。

| 测试目标 | 退出码 | 耗时 | 结果摘要 |
| :--- | :---: | ---: | :--- |
| `basalt-device --selftest` | **`0`** | 0.22s | `basalt-device selftest OK` |
| **`conversation_cache_test`** | **`0`** | 0.03s | `conversation_cache_test: 15337 checks passed` |
| **`qwen4exp_ple_io_test`** | **`0`** | 0.00s | `all passed` |
| **`qwen4exp_pin_plan_test`** | **`0`** | 0.00s | `pin_plan_test: OK` |
| **`grammar_guard_test`** | **`0`** | 0.00s | `grammar_guard_test: ok` |
| **`iq1_avx2_test`** | **`0`** | 0.01s | `iq1_avx2_test: 0 failures` |
| `draft_policy_test` | **`0`** | 0.01s | `PASS` |
| `platform_system_test` | **`0`** | 0.00s | `system open_app: the C runtime loads and path() names its file -> ok` |
| `tokenizer_test` | **`0`** | 0.00s | `tokenizer_test: synthetic checks passed` |
| `prefill_mmq_kq_test` | **`0`** | 17.62s | `prefill K-quant MMQ parity passed` |
| **`gdn_seg_split_parity`** | **`0`** | 0.63s | `PASS` |
| **`dense_ops_parity`**（含 `0031` `sm_89` 守卫） | **`0`** | 1.04s | `PASS`（`swiglu_bf16` / `dyn_conv2_bf16/add` 均为 `bitwise`） |
| `dec_gdn_parity --bench` | **`0`** | 13.63s | `T=8 whole ref 136.15 us (184 GB/s) -> gdnf3 130.81 us (191 GB/s)` |
| **`hc8_parity --bench`**（含 `0032` `sm_89` 重构） | **`0`** | 0.92s | `hc8_parity: ok`（`2048x256` & `2560x320` 均 `bitwise`） |
| `route_window_parity` | **`0`** | 0.26s | `route_window_parity OK` |
| `q6k_head_parity` | **`0`** | 6.87s | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity` | **`0`** | 17.07s | `q80_vhead_parity: OK` |
| `native_grouped_parity --glue` | **`0`** | 47.08s | `native_grouped_parity: 0 failures` |
| `qsa_dec_attn_parity 5` | **`0`** | 3.09s | `qsa_dec_attn_parity: OK (bitwise)` |
| `ple_q5_1_parity` | **`0`** | 0.01s | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `dec_moe_parity_iq4` | **`0`** | 3.23s | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity_q5` | **`0`** | 4.52s | `dec_moe_parity: all bitwise equal` |

### 2.1 `hc8_parity --bench` 演进对照（`N=2048, HC=4, LR=256`，每窗调用 81 次）

| 窗口宽度 `T` | Iter 9 冷 L2 | Iter 10 初版 `56faff009` | **Iter 10 终版 `e39cb216` 冷 L2** | **热 L2** | 有效权重带宽 | 相对 Iter 9 加速 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T=1` | `37.94 us` | `42.02 us` *(退化)* | **`24.19 us`** | `14.22 us` | `186 GB/s` (`4.49 MB`) | **1.57x** (`-13.75 us`) |
| `T=2` | `40.02 us` | `47.53 us` *(退化)* | **`24.71 us`** | `16.41 us` | `182 GB/s` (`4.49 MB`) | **1.62x** (`-15.31 us`) |
| `T=4` | `61.46 us` | `53.09 us` | **`27.49 us`** | `20.67 us` | `163 GB/s` (`4.49 MB`) | **2.24x** (`-33.97 us`) |
| `T=8` | `90.17 us` | `71.44 us` *(未达标)* | **`36.74 us`** | `30.32 us` | `122 GB/s` (`4.49 MB`) | **2.45x** (`-53.43 us`) |

### 2.2 `hc8_parity --bench` 2560 维超连接冷 L2 对比（`N=2560, HC=4, LR=320`）

| 窗口宽度 `T` | Iter 9 `hc8` (`7.1 MB`) | `56faff009` `hc8` | **终版 `e39cb216` `hc8` (`7.1 MB`)** | `bf16 fused_gr` (`13.2 MB`) | `hc8` 相对 `bf16` |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `T=1` | `47.7 us` | `54.6 us` | **`33.0 us`** (`216 GB/s`) | `53.2 us` (`248 GB/s`) | **1.61x** |
| `T=3` | `61.8 us` | `65.9 us` | **`35.1 us`** (`203 GB/s`) | `59.8 us` (`220 GB/s`) | **1.70x** |
| `T=8` | `99.0 us` | `87.0 us` | **`49.9 us`** (`143 GB/s`) | `86.6 us` (`152 GB/s`) | **1.74x** |

### 2.3 `dec_gdn_parity --bench` 单层 GDN 全链路微基准（`N=2048, HK=16, HV=32`，CUDA Graph）

| 窗口宽度 `T` | `ref` (`gdnf=0`) | `gdnf=2` | 默认 `gdnf=3` 融合+侧流 `z` | 30 层累计节省 |
| :---: | ---: | ---: | ---: | ---: |
| `T=1` | 61.81 us (`405 GB/s`) | 60.97 us | **59.74 us** (`419 GB/s`) | `+0.06 ms` |
| `T=2` | 65.25 us (`383 GB/s`) | 63.07 us | **61.38 us** (`407 GB/s`) | `+0.12 ms` |
| `T=3` | 70.90 us (`353 GB/s`) | 69.47 us | **67.87 us** (`368 GB/s`) | `+0.09 ms` |
| `T=4` | 81.71 us (`306 GB/s`) | 80.43 us | **78.46 us** (`319 GB/s`) | `+0.10 ms` |
| `T=6` | 109.40 us (`229 GB/s`) | 107.72 us | **105.48 us** (`237 GB/s`) | `+0.12 ms` |
| `T=8` | 136.15 us (`184 GB/s`) | 133.10 us | **130.81 us** (`191 GB/s`) | `+0.16 ms` |

## 3. 同机同频 `build-v9` vs `build-v10` 严格无损 A/B 对标矩阵

### 3.1 标准 `basalt-bench` 结果对比（`seed = 42, reps = 2, relaxed-drafting = 0.0, lossy = none`）

| 实验组 | `DFlash2` 草稿头与槽位 | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **UD-IQ4_XS · v9 基线** | `listed` / `4941 slots` | 4031 (热 `4076`) | 5256 (热 `5241`) | 186.1 (热 `188.5`) · 59.2% · 2.88 | 351.5 (热 `351.2`) · 94.8% · 6.81 | 156.7 (热 `157.2`) · 49.7% · 2.05 |
| **UD-IQ4_XS · v10 优化栈** | `listed` / `4921 slots` | **4049** (热 `4058`) | 5250 (热 `5244`) | **215.8** (热 **`226.4`**) · 55.8% · 2.99 | **420.5** (热 **`420.8`**) · 94.2% · 6.81 | **187.9** (热 **`188.5`**) · 50.6% · 2.13 |
| **IQ4 净增幅 (`v10` vs `v9`)** | `-20 slots` *(精确记账)* | `+0.4%` | `-0.1%` | **`+16.0%`** (热 **`+20.1%`**) | **`+19.6%`** (热 **`+19.8%`**) | **`+19.9%`** (热 **`+19.9%`**) |
| **UD-Q5_K_XL · v9 基线** | `listed` / `3476 slots` | 2940 (热 `2954`) | 5026 (热 `5012`) | 148.1 (热 `153.5`) · 61.2% · 2.74 | 278.1 (热 `280.7`) · 92.8% · 6.80 | 125.5 (热 `126.9`) · 50.3% · 2.01 |
| **UD-Q5_K_XL · v10 优化栈** | `listed` / `3456 slots` | **2956** (热 **`2961`**) | 5018 (热 **`5017`**) | **163.9** (热 **`167.6`**) · 55.7% · 3.05 | **328.6** (热 **`329.2`**) · 94.4% · 6.79 | **145.6** (热 **`146.7`**) · 48.9% · 2.25 |
| **Q5 净增幅 (`v10` vs `v9`)** | `-20 slots` *(精确记账)* | `+0.5%` | `-0.2%` | **`+10.7%`** (热 **`+9.2%`**) | **`+18.2%`** (热 **`+17.3%`**) | **`+16.0%`** (热 **`+15.6%`**) |

> 注：`tg conv` 中 `DraftCumAdapt`（提交 `00ed39db6`）允许草稿长度上调（`dl: 2.88 -> 2.99`、`2.74 -> 3.05`），每窗实际净接受 token 数保持稳定（`1 + acc*dl`：IQ4 `2.70 -> 2.67`，Q5 `2.68 -> 2.70`），同时单窗耗时骤降 `14.52 -> 12.40 ms` / `18.13 -> 16.39 ms`，带来显著净吞吐提升。

### 3.2 单窗验证耗时按窗口宽度 `T` 分解（`verify_ms_by_t` 热态中位数）

| 实验组 | 场景 | 总均 `ms/win` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` | `T=8` 降幅 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **UD-IQ4_XS · v9** | `tg conv` | 14.52 ms | 9.96 | 11.41 | 12.93 | 16.02 | 19.39 | — |
| **UD-IQ4_XS · v10** | `tg conv` | **12.40 ms** | **8.51** | **9.70** | **10.79** | **13.09** | **15.60** | **`-3.79 ms` (`-19.5%`)** |
| **UD-IQ4_XS · v9** | `tg struct` | 21.16 ms | — | — | 13.38 | 16.74 | 19.78 | — |
| **UD-IQ4_XS · v10** | `tg struct` | **17.60 ms** | — | — | 17.18* | **14.11** | **16.39** | **`-3.39 ms` (`-17.1%`)** |
| **UD-IQ4_XS · v9** | `tg prose` | 12.72 ms | 9.61 | 11.10 | 12.48 | 15.47 | 18.84 | — |
| **UD-IQ4_XS · v10** | `tg prose` | **10.94 ms** | **8.39** | **9.46** | **10.44** | **12.81** | **15.12** | **`-3.72 ms` (`-19.7%`)** |
| **UD-Q5_K_XL · v9** | `tg conv` | 18.13 ms | 12.45 | 14.53 | 16.45 | 20.75 | 25.76 | — |
| **UD-Q5_K_XL · v10** | `tg conv` | **16.39 ms** | **11.21** | **12.86** | **14.45** | **17.51** | **20.81** | **`-4.95 ms` (`-19.2%`)** |
| **UD-Q5_K_XL · v9** | `tg struct` | 26.23 ms | — | — | 17.58 | 21.34 | 24.53 | — |
| **UD-Q5_K_XL · v10** | `tg struct` | **22.57 ms** | — | — | 24.95* | **17.97** | **21.18** | **`-3.35 ms` (`-13.7%`)** |
| **UD-Q5_K_XL · v9** | `tg prose` | 16.00 ms | 12.17 | 14.21 | 15.91 | 19.62 | 23.29 | — |
| **UD-Q5_K_XL · v10** | `tg prose` | **14.65 ms** | **10.88** | **12.47** | **13.76** | **16.64** | **20.32** | **`-2.97 ms` (`-12.8%`)** |

> *注：`tg struct` 几乎全部窗口处于 `T=6..8`（`dl=6.81`），`T=4` 在 rep 2 仅出现极少孤立窗口（含冷专家未命中）；rep 1 实测 `UD-IQ4_XS v10` `tg struct T=4` 为 `11.46 ms`（对比 `v9` `13.38 ms`）。

### 3.3 真实 ~13.8K 上下文英文 `<think>` + C++20 服务态 A/B 实测（`max_tokens = 1536, seed = 42`）

| 实验组 | 温度 `T` | Prompt / TTFT | `<think>` 阶段解码 | 回答段解码 (引擎 / SSE端到端) | `acc%` · `dl` · `hit%` | 宿主机 `MemAvailable` |
| :--- | :---: | :--- | ---: | ---: | :--- | ---: |
| **UD-IQ4_XS · v9** | `0.6` | `13794` tok (TTFT `15.45s`) | `140.6 tok/s` | 162.0 / `147.6 tok/s` | 56.4% · 2.27 · 93.3% | `24.72 GiB` |
| **UD-IQ4_XS · v10** | `0.6` | `13795` tok (TTFT **`7.96s`**, `-48.5%`) | **`189.8 tok/s`** (`+35.0%`) | **200.3** / **`193.9 tok/s`** (`+23.6%` / `+31.4%`) | 52.1% · 3.16 · 92.7% | `25.33 GiB` |
| **UD-IQ4_XS · v9** | `1.0` | `13794` tok (TTFT `0.05s`) | `145.5 tok/s` | 134.8 / `142.2 tok/s` | 44.1% · 1.64 · 96.6% | `24.57 GiB` |
| **UD-IQ4_XS · v10** | `1.0` | `13794` tok (TTFT `0.05s`) | **`160.6 tok/s`** (`+10.4%`) | **167.2** / **`163.2 tok/s`** (`+24.0%` / `+14.8%`) | 46.1% · 2.01 · 95.1% | `25.21 GiB` |
| **UD-Q5_K_XL · v9** | `0.6` | `13795` tok (TTFT `20.92s`) | `118.7 tok/s` | 139.0 / `125.2 tok/s` | 64.2% · 2.21 · 86.0% | `20.86 GiB` |
| **UD-Q5_K_XL · v10** | `0.6` | `13795` tok (TTFT **`10.54s`**, `-49.6%`) | **`140.7 tok/s`** (`+18.5%`) | **151.6** / **`144.7 tok/s`** (`+9.1%` / `+15.6%`) | 55.5% · 2.62 · 85.4% | `20.07 GiB` |
| **UD-Q5_K_XL · v9** | `1.0` | `13794` tok (TTFT `0.05s`) | `111.8 tok/s` | 126.9 / `116.8 tok/s` | 59.5% · 1.74 · 88.9% | `20.28 GiB` |
| **UD-Q5_K_XL · v10** | `1.0` | `13794` tok (TTFT `0.05s`) | **`129.5 tok/s`** (`+15.8%`) | **130.4** / **`130.2 tok/s`** (`+2.8%` / `+11.5%`) | 50.7% · 1.58 · 90.9% | `19.83 GiB` |

## 4. 工程复盘与后续演进方向

* **微基准驱动的算子闭环收益显著**：Iteration 10 证明仅看 Parity `PASS (0)` 并不足够——初版 `hc8_gr.cu`（`56faff009`）虽然数值通过，但在 RTX 4070 上 `T=1/2` 出现退化且 `T=8` 未达目标；通过拆解三阶段内核并结合 `cuobjdump` 资源分析消除波次失衡、Bank 冲突与局部栈溢出，将每窗 81 次超连接读取总耗时进一步压低 `~2.8 ms/窗`（相对 Iter 9 压低 `~4.3 ms/窗`），直接推动 `UD-IQ4_XS` 与 `UD-Q5_K_XL` 全场景无损吞吐大涨 `11% ~ 20%`。
* **后续（Iteration 11）探索方向**：
  1. **双槽位并发（`parallel=2` / `hermes` / `q5-dual`）专项压测**：建立面向 `batch_rec_` 分段 GDN 递推与 `--conversation-cache-eviction value` 价值淘汰的双并发自动化对标脚本；
  2. **超长上下文（`>= 32K~64K`）端到端 `prefill` 与弹性 KV 实测**：充分利用本轮抬升至 `30,720 tokens` 的自动预填充块上限，对比大仓库上下文首次冷入库耗时与内存峰谷。
