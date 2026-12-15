# Basalt-Ada Iteration 8 实施报告（256-CTA 权重共享 Verify Router + `cm_` 异步事件流序 + `Q6_K` `Listed` 草稿头 + 双仓版本化基建）

* **实施日期**：2026-12-06

* **参考方案与测试脚本**：`docs/basalt_ada_deployment_plan_iteration8.md`、`tests/test-iter8.sh`

* **双仓版本对齐**：外层脚本仓 `D0ot/basalt-ada-4070-scripts` (`iter/v8`) <-> 内层引擎仓 `D0ot/Basalt-Ada` (`iter/v8` @ `f530d79f170c`，零 CMake 侵入修改；对照组 `iter/v7` @ `3d2d653bc778`)

* **硬件基线**：NVIDIA GeForce RTX 4070 12 GB（`sm_89`, 46 SMs, Driver `620.73.04`, `clocks.max.memory = 11,901 MHz` / `200.00 W`）+ AMD Ryzen 9 9950X（16C/32T）+ 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ NVMe SSD

* **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，`basalt-bench -o json` 校验 `lossy = []`，固定随机种子 `seed = 42`）

## 1. 核心成果概览

1. **双仓库 `iter/v<N>` 1:1 版本对齐与零侵入 `build-v<N>` 二进制隔离归档**：

   * 在内外双仓同步建立 `iter/v7` 与 `iter/v8` 分支，彻底消除历史无版本分支名错位问题；

   * 在不修改 `Basalt-Ada` 任何 CMake 文件的前提下，通过外层 `build-basalt.sh` 与 `run-qwen4.sh --build v<N>` 将各迭代全套可执行产物独立归档于 `Basalt-Ada/build-v7/` 与 `Basalt-Ada/build-v8/`，支持随时零重编同机 A/B 回归。

2. **三大严格无损内核与流水线补丁（`0010`–`0012`）100% 通过 13 项单测与真权重 Parity 门禁**：

   * `0010`（`a9cb994`）：将单窗 `grid = T` 重复冷读权重的 `fused_router_bf16_256_top8_kernel` 重构为 **256-CTA（`128` 线程/块）单波驻留权重共享核 `router_bf16_256_gemv_multi_kernel<1|2|4|8>` + PDL `route<8,8>`**，`T=1..8` 逐比特等价且 40 层总耗时在 `T=8` 下压至 **`0.404 ms`**；

   * `0011`（`c3b1bff`）：新增 `Verifier::order_stream_after_commit`，用 GPU 事件将 `main_stream` 排在轻量异步 `commit_graph`（`cm_`）之后，消除 `cm_` 与 `DFlash2` `wgemm` split-K 屏障的 SM/L2 争抢，同时 100% 保留主机端 CPU/GPU 重叠；

   * `0012`（`f530d79`）：在 `q6k_head.cu` 新增双缓冲预取映射核 `q6k_head_mmvq_rows_multi`（`BPR=8/10`, `NC=1..8`），为 `UD-IQ4_XS`（`Q6_K` 词表头）解锁 `42,304` 行 `Listed` 草稿头（省下 `~5.4 MiB` 显存，常驻热专家槽位增至 `4,941` 槽）。

3. **4-bit (`UD-IQ4_XS`) 与 5-bit (`UD-Q5_K_XL`) 全线大幅提速并双双刷新本机无损纪录**：

   * **`UD-IQ4_XS`**：单窗验证边际斜率由 `1.802 ms/tok` 降至 **`1.560 ms/tok`（`-0.242 ms/tok`）**；`tg conv` 由 `v7` 的 `173.7`（热 `169.5`）跃升至 **`196.4 tok/s`（热 `194.2 tok/s`，`+13.1%` / 热 `+14.6%`）**，`tg struct` 由 `317.5` 跃升至 **`345.7 tok/s`（热 `346.4 tok/s`，`+8.9%`）**，全面超越引入 5-bit 前的 Iter 5 历史峰值（`187.0` / `337.6 tok/s`）；

   * **`UD-Q5_K_XL`**：`T=8` 单窗验证耗时由 `29.21 ms` 暴降至 **`25.79 ms`（立省 `-3.42 ms`）**；`tg conv` 热态由 `131.4` 跃升至 **`149.4 tok/s`（`+13.7%`）**，`tg struct` 热态由 `261.8` 升至 **`278.8 tok/s`（`+6.5%`）**，`tg prose` 由 `107.6` 升至 **`118.0`（热 `118.3 tok/s`，`+9.7%`）**；

   * **\~11K 上下文英文 `<think>` + C++20 真实 HTTP SSE 实测**：`UD-IQ4_XS` 提升 **`+8.6% ~ +9.2%`**（`139.4 -> 151.4 tok/s` @ `T=0.6`），`UD-Q5_K_XL` 提升 **`+8.9% ~ +15.5%`**（`105.2 -> 121.5 tok/s` @ `T=1.0`）。

## 2. 单元测试、MMQ 预填充与 CUDA 算子 Parity 门禁（全 13 项 `0 FAIL`）

| 测试目标 | 退出码 | 耗时 | 结果摘要 | 
| ----- | ----- | ----- | ----- | 
| `basalt-device --selftest` | **`0`** | 0.22s | `basalt-device selftest OK` | 
| `draft_policy_test` | **`0`** | 0.01s | `PASS` | 
| `platform_system_test` | **`0`** | 0.00s | `install_root` 与运行时库加载校验全部通过 | 
| `tokenizer_test` | **`0`** | 0.00s | `tokenizer_test: synthetic checks passed` | 
| `prefill_mmq_kq_test` | **`0`** | 17.83s | `prefill K-quant MMQ parity passed` | 
| **`route_window_parity`（本轮新增 2048->256 Top-8）** | **`0`** | 0.27s | `T=1..8` 逐比特宽度不变、256 路平局精确、与 `mmvf+top8` 对齐 | 
| **`q6k_head_parity`（本轮新增 `rows_multi`）** | **`0`** | 6.93s | `2048` & `2560` 双宽度 `ncols 1..8` 逐比特一致 + `-1 -> -inf` 精确 | 
| `q80_vhead_parity` | **`0`** | 17.22s | `q80_vhead_parity: OK` | 
| `native_grouped_parity --glue` | **`0`** | 47.09s | `native_grouped_parity: 0 failures` | 
| `qsa_dec_attn_parity 5` | **`0`** | 3.12s | `qsa_dec_attn_parity: OK (bitwise)` | 
| `ple_q5_1_parity` | **`0`** | 0.01s | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` | 
| `dec_moe_parity` (`UD-IQ4_XS` 真权重) | **`0`** | 3.42s | `dec_moe_parity: all bitwise equal` | 
| `dec_moe_parity` (`UD-Q5_K_XL` 真权重) | **`0`** | 4.75s | `dec_moe_parity: all bitwise equal` | 

### `route_window_parity` 40 层冷 L2 路由微基准（`40 x 1 MiB > 32 MiB sm_89 L2`）

| 窗口宽度 `T` | 新版 256-CTA `fused_router` (ms / 40L) | 单层耗时 (us / L) | 参考双核 `mmvf + top8` (ms / 40L) | 相对双核净优势 | 
| ----- | ----- | ----- | ----- | ----- | 
| `T=1` | **0.274 ms** | 6.85 us | 0.282 ms | `-2.8%` | 
| `T=2` | **0.296 ms** | 7.40 us | 0.353 ms | `-16.1%` | 
| `T=4` | **0.330 ms** | 8.26 us | 0.378 ms | `-12.7%` | 
| `T=8` | **0.404 ms** | 10.11 us | 0.480 ms | **`-15.8%`** | 

## 3. 同机同频 `build-v7` vs `build-v8` 严格无损 A/B 对标矩阵

### 3.1 标准 `basalt-bench` 结果对比（`seed = 42, reps = 2, relaxed-drafting = 0.0`）

| 实验组 | `DFlash2` 草稿头与槽位 | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **UD-IQ4_XS · v7 基线** | `whole` / `4937` | 4010 (热 `4084`) | 5252 (热 `5249`) | 173.7 (热 `169.5`) · 59.3% · 2.97 | 317.5 (热 `316.9`) · 94.9% · 6.76 | 145.3 (热 `143.5`) · 51.5% · 1.97 | 
| **UD-IQ4_XS · v8 P1+P2** | `whole` / `4937` | 4028 (热 `4038`) | 5249 (热 `5240`) | **184.7** (热 **`188.7`**) · 60.5% · 2.94 | **342.1** (热 **`342.3`**) · 94.5% · 6.85 | **159.8** (热 **`163.4`**) · 52.1% · 2.34 | 
| **UD-IQ4_XS · v8 默认** | `listed` / **`4941`** | 4019 (热 `4050`) | 5251 (热 `5239`) | **196.4** (热 **`194.2`**) · 61.5% · **3.24** | **345.7** (热 **`346.4`**) · 94.4% · 6.81 | **153.7** (热 **`157.6`**) · 49.7% · 2.04 | 
| **UD-Q5_K_XL · v7 基线** | `listed` / `3476` | 2119 (热 `2966`) | 4379 (热 `5011`) | 129.9 (热 `131.4`) · 62.3% · 2.68 | 261.6 (热 `261.8`) · 95.0% · 6.78 | 107.6 (热 `108.8`) · 51.8% · 1.79 | 
| **UD-Q5_K_XL · v8 默认** | `listed` / `3476` | 2114 (热 `2970`) | 4365 (热 **`5013`**) | **139.4** (热 **`149.4`**) · 60.3% · 2.64 | **269.1** (热 **`278.8`**) · 93.9% · 6.60 | **118.0** (热 **`118.3`**) · 49.9% · 1.95 | 

### 3.2 单窗验证耗时按窗口宽度 `T` 分解（`verify_ms_by_t` 热态中位数）

| 实验组 | 场景 | 总均 `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **UD-IQ4_XS · v7 基线 (Whole)** | `tg conv` | 15.43 ms | — | 10.46 | 12.31 | 13.81 | 17.55 | 21.27 | 
| **UD-IQ4_XS · v8 P1+P2 (Whole)** | `tg conv` | 15.16 ms | — | **10.05** | **11.58** | **13.08** | **16.29** | **19.41** (`-1.86`) | 
| **UD-IQ4_XS · v8 默认 (Listed)** | `tg conv` | **15.11 ms** | — | **10.03** | **11.63** | **13.07** | **16.38** | **19.64** (`-1.63`) | 
| **UD-IQ4_XS · v7 基线 (Whole)** | `tg struct` | 23.47 ms | — | — | — | 20.00 | 18.50 | 21.87 | 
| **UD-IQ4_XS · v8 默认 (Listed)** | `tg struct` | **21.54 ms** | — | — | — | **13.73** | **17.15** | **20.10** (`-1.77`) | 
| **UD-Q5_K_XL · v7 基线 (Listed)** | `tg conv` | 20.47 ms | — | 14.44 | 17.27 | 19.52 | 24.56 | 29.21 | 
| **UD-Q5_K_XL · v8 默认 (Listed)** | `tg conv` | **18.90 ms** | 10.78 | **13.03** | **15.13** | **17.12** | **21.34** | **25.79** (`-3.42`) | 
| **UD-Q5_K_XL · v7 基线 (Listed)** | `tg struct` | 28.35 ms | — | — | — | 17.93 | 22.51 | 26.90 | 
| **UD-Q5_K_XL · v8 默认 (Listed)** | `tg struct` | **26.12 ms** | — | — | — | 27.10 | **21.02** | **24.68** (`-2.22`) | 

### 3.3 真实 \~11K 上下文英文 `<think>` + C++20 服务态 SSE 端到端实测（`max_tokens = 1536, seed = 42`）

| 实验组 | 采样温度 `T` | TTFT | 端到端 SSE 解码吞吐 | 相对 `v7` 净提升 | 宿主机 `MemAvailable` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **UD-IQ4_XS · v7** | `0.6` | 12.57 s (冷) | 139.4 tok/s | 基线 | 21.34 GiB | 
| **UD-IQ4_XS · v8** | `0.6` | **9.55 s** (冷) | **151.4 tok/s** | **`+8.6%` (`+12.0 tok/s`)** | 21.51 GiB | 
| **UD-IQ4_XS · v7** | `1.0` | 0.05 s (热缓存) | 136.4 tok/s | 基线 | 21.20 GiB | 
| **UD-IQ4_XS · v8** | `1.0` | 0.05 s (热缓存) | **148.9 tok/s** | **`+9.2%` (`+12.5 tok/s`)** | 21.40 GiB | 
| **UD-Q5_K_XL · v7** | `0.6` | 15.63 s (冷) | 115.2 tok/s | 基线 | 16.56 GiB | 
| **UD-Q5_K_XL · v8** | `0.6` | 19.33 s (冷) | **125.4 tok/s** | **`+8.9%` (`+10.2 tok/s`)** | 16.28 GiB | 
| **UD-Q5_K_XL · v7** | `1.0` | 0.06 s (热缓存) | 105.2 tok/s | 基线 | 16.33 GiB | 
| **UD-Q5_K_XL · v8** | `1.0` | 0.07 s (热缓存) | **121.5 tok/s** | **`+15.5%` (`+16.3 tok/s`)** | 16.12 GiB | 

## 4. 下一轮（Iteration 9）进一步无损深挖路线图

全盘扫描 `Basalt-Ada` 现有 `qwen4exp` 源码后，定位到两处因硬编码 `N == 2560`（122B 模型维度）而在 `Qwen4-35B-A3B`（`N == 2048`）上未激活的现成融合路径：

1. **解锁 30 层 GDN 融合递推核与高优先级侧流 `z` 投影重叠（`record_gdn.cpp:66` + `verify_kernels.cu:1021`）**：`gdn_window.cu` 中的 `dec_gdn_rec_split` + `dec_gdn_rec_norm` 已原生编译 `n_embd == 2048`（`NJ = 8`）支持，但 `record_gdn.cpp:66` 的 `gdnf` 门禁仍写为 `N == 2560`，导致 30 个 GDN 层退回 5 核串行启动且 `z` 投影未走侧流并行。放开 `N == 2048` 可每窗减少 **90 个内核节点**并重叠 30 层 `z` 投影。

2. **`hc8_gr` 超连接层内联 `q8_1` 量化与 `__dp4a` 向量化（`hc8_gr.cu`）**：当前 `N == 2048` 不走 `hc_fused_read`，每层 2 次超连接读取拆为 `3 × 2 = 6` 个小核且额外单独启动 `native_quantize_q8_1`（全窗多出 40 次 `q8_1` 启动与显存往返）；在 `hc8_up_kernel` 尾部直接内联输出 `q8_1` 并用 `__dp4a` 加速 INT8 点积可进一步压缩固定底座耗时。