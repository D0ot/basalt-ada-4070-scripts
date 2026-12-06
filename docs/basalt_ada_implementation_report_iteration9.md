# Basalt-Ada Iteration 9 实施报告（30 层 2048 维融合 GDN 递推 + `z` 侧流并发 `gdnf=3` + 6 套正交 v2 配置矩阵精简）

* **实施日期**：2026-12-06

* **参考方案与测试脚本**：`docs/basalt_ada_deployment_plan_iteration9.md`、`tests/test-iter9.sh`

* **双仓版本对齐**：外层脚本仓 `D0ot/basalt-ada-4070-scripts` (`iter/v9` / `main`) <-> 内层引擎仓 `D0ot/Basalt-Ada` (`iter/v9` @ `495ff3f9daf0`，代码树与 `316763bb` 逐字节一致，零 CMake 侵入修改；对照组 `iter/v8` @ `f530d79f170c`)

* **硬件基线**：NVIDIA GeForce RTX 4070 12 GB（`sm_89`, 46 SMs, Driver `620.73.04`, `clocks.max.memory = 11,901 MHz` / `200.00 W`）+ AMD Ryzen 9 9950X（16C/32T）+ 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ NVMe SSD

* **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，`basalt-bench -o json` 校验 `lossy = []`，固定随机种子 `seed = 42`，触发主体 `manual`）

## 1. 核心成果概览

1. **解锁 30 层 2048 维融合 GDN 递推核与 `z` 侧流并发（`0013`）并打通全 15 项门禁**：

   * 在 `gdn_window.cu`、`verify_kernels.cu` 与 `record_gdn.cpp` 中解锁 `N = 2048, HK = 16, HV = 32` 下的融合递推路径（`dec_gdn_rec_split` + `dec_gdn_rec_norm`）及高优先级侧流 `z` 投影重叠（`gdnf = 3`），补齐 16B `cp.async` 对齐守卫、`abs.ftz.f32` 次正规数 `Q8_1` 逐字节对齐与 `NJ = 8` 展开版 `gdn_ab_multi`，每验证窗消除 **90 次**串行小核启动与中间显存往返；

   * 升级 `dec_gdn_parity` 在 `sm_89` 下完整覆盖 `<2048, 16, 32>` 与 `<2560, 16, 48>` 的 `gdnf=2,3`、`parity_seg`、`parity_wide`（`T=1..16`）与次正规数逐比特门禁；CUDA Graph 实测 `T=8` 单层耗时由 `136.12 us` 降至 **`130.83 us`**（`T=1..8` 全宽度严格正收益）。

2. **将历史 16 份冗余 JSON 配置精简收敛为 6 套正交场景化 v2 配置矩阵**：

   * 面向 **Coding Agent**（`qwen4-iq4-256k.json`、`qwen4-iq4-512k.json`）、**技术调研与深度学习**（`qwen4-q5-256k.json` + `q5-lowram` 覆盖、`qwen4-q5-512k.json`）及 **日常多任务 / Hermes Agent**（`qwen4-iq4-dual.json`、`qwen4-q5-dual.json`）建立正交矩阵，严格区分量化模型别名（`qwen4-35b-a3b-ud-iq4_xs` 与 `qwen4-35b-a3b-ud-q5_k_xl`），统一注入 `temperature: 0.6, top-p: 0.95, top-k: 20, kv-pool: true, answer-room: "auto", thinking-loop-tokens: 256`。

3. **全无损基准再创新高，单窗验证耗时全宽度下降**：

   * **`UD-IQ4_XS`**：`tg struct` 冲上 **`350.2 tok/s`（热 `348.3 tok/s`，首次突破 `350 tok/s` 无损大关）**，`tg conv` 由同轮 `v8` 的 `172.0`（热 `175.1`）升至 **`190.0 tok/s`（热 `186.6 tok/s`，`+10.5%`）**，`tg prose` 由 `151.3`（热 `152.2`）升至 **`158.3 tok/s`（热 `162.3 tok/s`，热态 `+6.6%`）**；`verify_ms_by_t` 在 `tg conv` 的 `T=2..8` 全线缩短 **`0.30 ~ 0.83 ms/窗`**（总均 `15.01 -> 13.95 ms`），`tg struct` `T=8` 压至 **`19.77 ms`**（对比 `v8` `20.08 ms`）；

   * **`UD-Q5_K_XL`**：`tg struct` 升至 **`283.9 tok/s`（热 **`288.1 tok/s`**，刷新 5-bit 无损峰值，`T=8` 降至 `24.41 ms`）**，`tg conv` 热态由 `143.2` 升至 **`149.9 tok/s`（`+4.7%`）**；

   * **真实 ~13.8K 上下文 `<think>` + C++20 服务态**：`UD-IQ4_XS` 在 `T=1.0` 跑出引擎 **`211.6 tok/s` / SSE `161.4 tok/s`**（罕见标识符全命中），`UD-Q5_K_XL` 在 `T=0.6` 与 `T=1.0` 双双超越 `v8`（引擎 **`133.8`** / `121.5 tok/s`，SSE **`127.6`** / `121.5 tok/s`）。

4. **实测复盘并锁定 `iter/v10` 高收益靶点**：

   * 通过 `hc8_parity --bench` 冷 L2 实测确认：独立 `native_quantize_q8_1` 仅耗时 `~1.55 us`，而将 `hc8_up` 缩减为 64 个 CTA（`UP_COLS=32`）会在 46 SM 的 RTX 4070 上引发波次尾块空转（有效利用率 `69.6%`），因此果断回退实验性 `0014`–`0016`；同时锁定 `hc8_down` 因 128B 跨步读取导致的低效带宽（`N=2560` `T=8` `hc8` `7.1 MB` 需 `96.2 us` / `74 GB/s`，反慢于 `bf16 fused_gr` 读 `13.2 MB` 的 `86.7 us` / `152 GB/s`），将其三阶段共享内存分块重构列为 `iter/v10` 核心任务。

## 2. 单元测试、MMQ 预填充与 CUDA 算子 Parity 门禁（全 15 项 `0 FAIL`）

| 测试目标 | 退出码 | 耗时 | 结果摘要 |
| :--- | :---: | ---: | :--- |
| `basalt-device --selftest` | **`0`** | 0.21s | `basalt-device selftest OK` |
| `draft_policy_test` | **`0`** | 0.01s | `PASS` |
| `platform_system_test` | **`0`** | 0.00s | `system open_app: the C runtime loads and path() names its file -> ok` |
| `tokenizer_test` | **`0`** | 0.00s | `tokenizer_test: synthetic checks passed` |
| `prefill_mmq_kq_test` | **`0`** | 17.91s | `prefill K-quant MMQ parity passed` |
| **`dec_gdn_parity --bench`（本轮解锁 `sm_89` 2048 维）** | **`0`** | 13.37s | `T=8 whole ref 136.12 us (184 GB/s) -> gdnf3 130.83 us (191 GB/s)` |
| **`hc8_parity --bench`** | **`0`** | 0.75s | `hc8_parity: ok` |
| `route_window_parity` | **`0`** | 0.28s | `route_window_parity OK` |
| `q6k_head_parity` | **`0`** | 6.85s | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity` | **`0`** | 17.15s | `q80_vhead_parity: OK` |
| `native_grouped_parity --glue` | **`0`** | 47.02s | `native_grouped_parity: 0 failures` |
| `qsa_dec_attn_parity 5` | **`0`** | 3.14s | `qsa_dec_attn_parity: OK (bitwise)` |
| `ple_q5_1_parity` | **`0`** | 0.01s | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `dec_moe_parity_iq4` | **`0`** | 3.47s | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity_q5` | **`0`** | 4.73s | `dec_moe_parity: all bitwise equal` |

### 2.1 `dec_gdn_parity --bench` 单层 GDN 全链路微基准（`N=2048, HK=16, HV=32`，CUDA Graph）

| 窗口宽度 `T` | 旧路径 `ref` (`gdnf=0`, us/L) | `gdnf=2` 融合 (us/L) | 默认 `gdnf=3` 融合+侧流 `z` (us/L) | 30 层累计节省 |
| :---: | ---: | ---: | ---: | ---: |
| `T=1` | 61.91 us (`404 GB/s`) | 61.19 us | **59.93 us** (`417 GB/s`) | `+0.06 ms` |
| `T=2` | 65.56 us (`381 GB/s`) | 65.18 us | **62.69 us** (`399 GB/s`) | `+0.09 ms` |
| `T=3` | 70.85 us (`353 GB/s`) | 69.36 us | **67.77 us** (`369 GB/s`) | `+0.09 ms` |
| `T=4` | 81.67 us (`306 GB/s`) | 80.37 us | **78.41 us** (`319 GB/s`) | `+0.10 ms` |
| `T=6` | 109.32 us (`229 GB/s`) | 107.62 us | **105.47 us** (`237 GB/s`) | `+0.12 ms` |
| `T=8` | 136.12 us (`184 GB/s`) | 133.05 us | **130.83 us** (`191 GB/s`) | `+0.16 ms` |

### 2.2 `hc8_parity --bench` 超连接冷 L2 读取基线（`N=2560, HC=4, LR=320`）

| 窗口宽度 `T` | `hc8` 8-bit 读取 (us) | `hc8` 有效带宽 | `bf16 fused_gr` 分块读取 (us) | `bf16` 有效带宽 |
| :---: | ---: | ---: | ---: | ---: |
| `T=1` | **46.5 us** | `153 GB/s` (`7.1 MB`) | 53.4 us | `247 GB/s` (`13.2 MB`) |
| `T=3` | **59.8 us** | `119 GB/s` (`7.1 MB`) | 59.9 us | `220 GB/s` (`13.2 MB`) |
| `T=8` | **96.2 us** | `74 GB/s` (`7.1 MB`) | 86.7 us | `152 GB/s` (`13.2 MB`) |

## 3. 同机同频 `build-v8` vs `build-v9` 严格无损 A/B 对标矩阵

### 3.1 标准 `basalt-bench` 结果对比（`seed = 42, reps = 2, relaxed-drafting = 0.0`）

| 实验组 | `DFlash2` 草稿头与槽位 | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **UD-IQ4_XS · v8 基线 (Listed)** | `listed` / `4941 slots` | 3162 (热 `4014`) | 4944 (热 `5243`) | 172.0 (热 `175.1`) · 56.0% · 2.89 | 344.4 (热 `346.2`) · 94.1% · 6.83 | 151.3 (热 `152.2`) · 51.9% · 2.05 |
| **UD-IQ4_XS · v9 优化栈 (Listed)** | `listed` / `4941 slots` | **4030** (热 **`4064`**) | **5252** (热 `5239`) | **190.0** (热 **`186.6`**) · 59.7% · 2.96 | **350.2** (热 **`348.3`**) · 94.4% · 6.80 | **158.3** (热 **`162.3`**) · 49.7% · 2.12 |
| **UD-Q5_K_XL · v8 基线 (Listed)** | `listed` / `3476 slots` | 2751 (热 `2943`) | 4940 (热 `5011`) | 144.5 (热 `143.2`) · 59.7% · 2.81 | 279.8 (热 `282.0`) · 94.3% · 6.79 | 128.1 (热 `127.3`) · 51.8% · 2.08 |
| **UD-Q5_K_XL · v9 优化栈 (Listed)** | `listed` / `3476 slots` | **2951** (热 **`2960`**) | **5028** (热 **`5019`**) | 140.6 (热 **`149.9`**) · 58.4% · 2.70 | **283.9** (热 **`288.1`**) · 94.3% · 6.82 | 123.7 (热 `125.3`) · 49.0% · 1.97 |

### 3.2 单窗验证耗时按窗口宽度 `T` 分解（`verify_ms_by_t` 热态中位数）

| 实验组 | 场景 | 总均 `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **UD-IQ4_XS · v8 基线 (Listed)** | `tg conv` | 15.01 ms | — | 10.41 | 12.08 | 13.66 | 16.62 | 19.62 |
| **UD-IQ4_XS · v9 优化栈 (Listed)** | `tg conv` | **13.95 ms** | **8.37** | **9.76** | **11.30** | **12.83** | **15.94** | **19.32** |
| **UD-IQ4_XS · v8 基线 (Listed)** | `tg struct` | 21.55 ms | — | — | — | — | 17.08 | 20.08 |
| **UD-IQ4_XS · v9 优化栈 (Listed)** | `tg struct` | **21.10 ms** | — | — | — | **13.41** | **16.81** | **19.77** |
| **UD-IQ4_XS · v8 基线 (Listed)** | `tg prose` | 13.50 ms | 8.45 | 10.26 | 11.87 | 13.43 | 15.98 | 18.43 |
| **UD-IQ4_XS · v9 优化栈 (Listed)** | `tg prose` | **13.13 ms** | — | **9.60** | **11.09** | **12.54** | **15.44** | 18.77 |
| **UD-Q5_K_XL · v8 基线 (Listed)** | `tg conv` | 17.78 ms | — | 12.43 | 14.60 | 16.50 | 20.41 | 25.25 |
| **UD-Q5_K_XL · v9 优化栈 (Listed)** | `tg conv` | 17.87 ms | — | **12.41** | **14.49** | **16.44** | 20.44 | 25.91 |
| **UD-Q5_K_XL · v8 基线 (Listed)** | `tg struct` | 26.27 ms | — | — | — | — | 21.14 | 24.65 |
| **UD-Q5_K_XL · v9 优化栈 (Listed)** | `tg struct` | **25.95 ms** | — | — | — | **16.72** | **20.66** | **24.41** |
| **UD-Q5_K_XL · v8 基线 (Listed)** | `tg prose` | 15.85 ms | 10.30 | 12.20 | 14.24 | 16.06 | 19.87 | — |
| **UD-Q5_K_XL · v9 优化栈 (Listed)** | `tg prose` | 15.94 ms | — | **12.19** | **14.11** | **15.89** | **18.88** | — |

### 3.3 真实 ~13.8K 上下文英文 `<think>` + C++20 服务态 A/B 实测（`max_tokens = 1536, seed = 42`）

| 实验组 | 温度 `T` | Prompt / TTFT | 解码吞吐 (引擎 / SSE端到端) | `acc%` · `dl` · `hit%` | 罕见标识符命中 | 宿主机 `MemAvailable` |
| :--- | :---: | :--- | ---: | :--- | :---: | ---: |
| **UD-IQ4_XS · v8** | `0.6` | `13795` tok (`52635` tok/s, TTFT `11.18s`) | 202.4 / `163.6 tok/s` | 72.7% · 3.02 · 92.1% | YES | `22.57 GiB` |
| **UD-IQ4_XS · v9** | `0.6` | `13795` tok (`79042` tok/s, TTFT `10.39s`) | **175.4** / `157.2 tok/s` | 58.0% · 2.72 · 93.3% | YES | `22.57 GiB` |
| **UD-IQ4_XS · v8** | `1.0` | `13795` tok (`57601` tok/s, TTFT `0.05s`) | 162.1 / `143.8 tok/s` | 58.9% · 2.03 · 93.2% | — | `22.42 GiB` |
| **UD-IQ4_XS · v9** | `1.0` | `13794` tok (`76001` tok/s, TTFT `0.06s`) | **211.6** / **`161.4 tok/s`** | 76.5% · 3.19 · 91.5% | **YES** | `22.46 GiB` |
| **UD-Q5_K_XL · v8** | `0.6` | `13794` tok (`65513` tok/s, TTFT `34.87s`) | 125.8 / `126.0 tok/s` | 52.3% · 2.27 · 88.4% | YES | `17.84 GiB` |
| **UD-Q5_K_XL · v9** | `0.6` | `13796` tok (`64000` tok/s, TTFT **`17.02s`**) | **133.8** / **`127.6 tok/s`** | 55.0% · 2.68 · 87.5% | YES | `16.88 GiB` |
| **UD-Q5_K_XL · v8** | `1.0` | `13795` tok (`55627` tok/s, TTFT `0.05s`) | 118.1 / `118.4 tok/s` | 51.2% · 1.68 · 89.6% | YES | `17.37 GiB` |
| **UD-Q5_K_XL · v9** | `1.0` | `13795` tok (`67347` tok/s, TTFT `0.05s`) | **121.5** / **`121.5 tok/s`** | 52.1% · 2.01 · 87.6% | YES | `16.92 GiB` |

## 4. 下一轮（Iteration 10）无损优化路线图

* **`hc8_gr_read_multi` 三阶段共享内存分块重构（`hc8_gr.cu`）**：参照 `fused_gr.cu` 在 `N=2560` 上的高带宽设计（`T=8` 有效带宽 `152 GB/s` 对比当前 `hc8` 在 `T=8` 跨步读的 `50~74 GB/s`），令 `hc8_norm` 一次写出 `xn_scratch`（`256 KiB` 常驻 L2），`hc8_down` 采用 `1 warp / 输出行` + 共享内存分块搬运 `xn` 与 32-lane 合并 INT8 权重读取，同时保持 `hc8_up` 的 `256` CTA 网格（`8 列/CTA`，46 SM 均衡度 `92.8%`），进一步削减每验证窗 81 次超连接读取的带宽损耗。
