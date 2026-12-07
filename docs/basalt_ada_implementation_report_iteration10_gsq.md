# Basalt-Ada Iteration 10-GSQ 实施报告（`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + 本地 `INT8/Q8_0` Engram + `DFlash2` + `vision/mmproj` 全栈部署、问题修复与严格无损基准）

* **实施日期**：2026-12-07
* **参考方案与自动化脚本**：`docs/basalt_ada_deployment_plan_iteration10_gsq.md`、`scripts/pack-gsq-rco.sh`、`tests/test-iter10-gsq.sh`、`build-basalt.sh`
* **原始审计与实测证据**：
  * 模型打包与 8 项不变量审计清单：`docs/basalt_ada_gsq_model_prep_manifest.json`、`docs/basalt_ada_gsq_model_prep_report.md`
  * Stage 0–4 全量门禁与基准自动报告：`docs/basalt_ada_test_results_iteration10_gsq.md`（原始日志 `/tmp/basalt-iter10-gsq-results-20261207-101147`）
* **双仓版本对齐**：外层脚本仓 `D0ot/basalt-ada-4070-scripts` (`iter/v10-gsq`) <-> 内层引擎仓 `D0ot/Basalt-Ada` (`iter/v10-gsq` @ `83a056cd8998`，基于 `iter/v10@e39cb2166704` 新增 5 笔线性原子提交 `patch/0033..0037-*.patch`，同步归档 `iteration10_gsq_patches.tgz`，零 CMake 侵入修改；隔离构建 `Basalt-Ada/build-v10-gsq/`，已激活至 `Basalt-Ada/bin/`)
* **硬件基线**：NVIDIA GeForce RTX 4070 12 GB（`sm_89`, 46 SMs, Driver `620.73.04`, CUDA `13.2.51`, `clocks.max.memory = 11,901 MHz` / `200.00 W`, 基准前空闲显存 `11,922 MiB`）+ AMD Ryzen 9 9950X（16C/32T, AVX-512/AVX-VNNI）+ 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ Samsung 990 Pro NVMe SSD（`Linux 7.3.6-arch1-1`, `ulimit -l = 8192`）
* **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，`basalt-bench -o json` 校验 `lossy = []`，固定随机种子 `seed = 42`，触发主体 `agent`）

---

## 1. 核心成果概览

1. **完成 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `INT8 (Q8_0)` Engram + `DFlash2` + `vision/mmproj` 单包打包与密码学验证（`INV-1..INV-8` 全 PASS）**：
   * 源权重（全部只读未改）：主干 GGUF `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`（`14.471 GiB`, 911 张量, 40 主干层 + `blk.40` MTP）、独立 Engram 边车 `Qwen4-35B-A3B-ngram-Q8_0.gguf`（`20.266 GiB`, `per_layer_token_embd.weight` `Q8_0 [128, 160003584]` = `21,760,487,424 B`）、视觉投影器 `mmproj-Qwen4-35B-A3B-BF16.gguf`（`861.0 MiB`）及草稿源 `Qwen4-35B-A3B-UD-IQ4_XS.basalt`（其 `dflash2/data` 经验证与本地 `RadixArk/Qwen4-35B-A3B-Dflash2` 逐字节一致）。
   * 输出单包 `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`：**`40,833,443,658 B`（`38.029 GiB`），17 个 Section 全部严格 2 MiB 对齐**，含 `dflash2/data`（`514.88 MiB`）、`hc8`（`250` 矩阵, `359.76 MiB`）、`vision/mmproj`（`861.00 MiB`）；`--compat-bf16` 转换 `F32->BF16: 80`、`Q8_0->BF16: 240`、`BF16->F16: 1`（最大绝对误差 `0.015625`）；`convert.py --verify` 耗时 `44 s` 全量回读校验 **`1022 checked, 0 differ`，exit 0**。
   * 已向用户确认 `Basalt-Ada` 当前不支持启动时外挂 `--mmproj`（所有运行时视觉路径均直接从 `.basalt` 包内读取 `vision/mmproj` Section），因此将 `mmproj` 随包合入 `vision/mmproj` 并在 `pack-gsq-rco.sh` 中补齐 `--mmproj` 原生支持。

2. **全栈实测中定位并修复 1 项严重引擎死锁 Bug、1 项日志显示 Bug 与 4 项脚本/文档偏差**：
   * **严重引擎 Bug 修复（`patch/0036` @ `af9229032f67`）**：在 Stage 3 `gsq-lowram` 实测中捕获到 **100% 必现的 60 秒循环死锁**。通过 `gdb` 采集完整线程堆栈，精准定位根因——**并非 `--ple-io direct` 问题**，而是单路服务模式默认启用 `CUDA_MODULE_LOADING=LAZY` 时，新启动的引擎进程在首个请求直接命中磁盘对话缓存（`conv_cache_gsq` 恢复 12,763 token）并跳过 prefill 后，剩余 4 个尾部 token 通过 `fold_p0` 直接进入 `Verifier::run_begin`；验证图 `exec_[4]` 在 GPU 端触发 Layer 0 门铃并在 `wait_flag_ge` 自旋等待主机进入 `serve_poll()`，而主线程在进入 `serve_poll()` 之前执行 `taps_hook_` → `QfnDflash2::commit_verify_early()` → `attn_qk_prepare()`（位于尚未加载的 `dense_ops.cu` 模块），`cuLaunchKernel` 触发驱动懒加载同步排空整个 GPU 上下文，形成主机与 GPU 的循环死锁。通过在 `QfnDflash2::finish()` 中新增 `prewarm_commit()` 在 GPU 空闲期预热 `commit_verify_early()` 可达的全部 CUDA 模块与核函数（`wgemm::pack`、`wgemm::gemm`、`wgemm::norm_pack`、`attn_qk_prepare`）并随即 `invalidate()`，彻底消除死锁（不增加额外显存槽位消耗，空闲显存保持 `485 MiB`）。
   * **GGUF 类型名补齐（`patch/0037` @ `83a056cd8998`）**：在 `gguf_reader.hpp` `ggml_type_name()` 中补充 `case 29: return "IQ1_M"`，修复引擎启动日志中 Layer 1 显示 `experts ?/IQ2_XXS` 的异常（修复后正确打印 `experts IQ1_M/IQ2_XXS, layers 1-1`）。
   * **脚本与方案文档同步修正**：修复 `pack-gsq-rco.sh` 手写 `DM_PAIRS` 缺失 3 组配对导致 Preflight 误报、PLE 白名单不匹配及缺失 `--mmproj` 注入问题；修复 `build-basalt.sh` 漏编 `iq_avx512_test` / `prefill_mmq_iq1s_test`；修复 `test-iter10-gsq.sh` JSON 字段解析错误、不存在的测试目标静默跳过、Stage 3 吞错误及 `<think>` 多轮汇总/TTFT 统计失真问题；并同步修正方案文档中 78 个 BF16 稠密张量核对、基线 PLE 格式/尺寸、专家体积、Layer 1 N-gram 行数（`16` 行 = `2.13 KiB`）、`hc8` 矩阵数（`250`）与 `DFlash2` 内置 42,304 行默认词表回退说明。

3. **显存热专家槽位暴增 `+49.6%`（`7,360` 槽 / `71.9%` 全模型专家常驻 RTX 4070），自由文本与短预填充全面反超 `UD-IQ4_XS`，`Q8_0` Direct NVMe 实现与 RAM 持平的吞吐**：
   * 40 层路由专家总占用仅 **`11.277 GiB`**（均 `1.128 MiB/槽`），RTX 4070 12 GB 单卡可常驻 **`7,360` 个热专家槽位（`8.03 GiB`）**，较 `UD-IQ4_XS`（`4,921` 槽）提升 **`+49.6%`**，较 `UD-Q5_K_XL`（`3,456` 槽）翻倍（**`+113.0%`**）。
   * 解码阶段热缓存命中率飙升至 **`98.1% ~ 99.3%`**（`basalt-bench` 热态）与 **`97.9% ~ 99.3%`**（13.8K HTTP 服务态），动态专家换入次数较 `UD-IQ4_XS` 锐减 **4.4 倍**（`1,822` vs `8,735`）。
   * 主机锁页常驻专家池仅需 **`11.71 GiB`**（较 `UD-IQ4_XS` 的 `16.86 GiB` 省 **`5.15 GiB`**，较 `UD-Q5_K_XL` 的 `23.33 GiB` 省 **`11.62 GiB`**）。
   * 严格无损 `basalt-bench`（`seed=42, rd=0.0`）实测：
     * **`tg prose`**：GSQ-RCO 达 **`196.6 tok/s`（PLE RAM）/ `192.0 tok/s`（PLE Direct）**，反超 `UD-IQ4_XS`（`185.2 tok/s`）**`+6.2%`**，领先 `UD-Q5_K_XL`（`145.9 tok/s`）**`+34.7%`**；
     * **`pp2048`**：GSQ-RCO 达 **`4,179 tok/s`（RAM）/ `4,195 tok/s`（Direct）**，反超 `UD-IQ4_XS`（`4,080`）**`+2.4% ~ +2.8%`**，领先 `UD-Q5_K_XL`（`2,974`）**`+40.5%`**；
     * **`tg conv`**：GSQ-RCO 达 **`219.0 tok/s`（RAM）/ `221.9 tok/s`（Direct）**，与 `UD-IQ4_XS`（`227.1`）处于同一梯队（`-2.3% ~ -3.6%`），大幅领先 `UD-Q5_K_XL`（`165.1`）**`+32.6% ~ +34.4%`**；
     * **`tg struct`**：GSQ-RCO 达 **`404.4 tok/s`（RAM）/ `403.5 tok/s`（Direct）**，略低于 `UD-IQ4_XS`（`421.9`，`-4.1%`），领先 `UD-Q5_K_XL`（`330.4`）**`+22.4%`**；
     * **`UD-IQ4_XS` 与 `UD-Q5_K_XL` 回归零退化**：与 `iter/v10` 已验证基线逐项吻合。

---

## 2. 模型打包与 8 项不变量审计摘要

由 `scripts/pack-gsq-rco.sh` 生成并归档至 `docs/basalt_ada_gsq_model_prep_manifest.json` 与 `docs/basalt_ada_gsq_model_prep_report.md`：

| 不变量 | 审计内容 | 结论 | 关键实测值 |
| :---: | :--- | :---: | :--- |
| `INV-1` | GSQ-RCO 主干几何与 `DEC_MOE` 专家配对完备性 | **PASS** | 40 主干层（14 种唯一量化组合）全部覆盖于 `dec_moe.cuh` 69 对 `DM_PAIRS` |
| `INV-2` | QSA `BF16` K/V 投影与 `Q6_K` 输出头识别 | **PASS** | `output.weight=Q6_K`, `token_embd.weight=BF16`, QSA `BF16` K/V `10/10` 层 |
| `INV-3` | `INT8 (Q8_0)` Engram / PLE 词表几何与完整性 | **PASS** | `Q8_0 [128, 160003584]`, `21,760,487,424 B`（`20.266 GiB`） |
| `INV-4` | Base `.basalt` 词表一致性与 DFlash2 源节完备性 | **PASS** | `vocab_match=True`, `dflash2/data=514.88 MiB`, 走引擎默认 BPE+special+ctx `42,304` 行回退 |
| `INV-5` | 输出 `.basalt` 全部 Section 2 MiB 对齐与 SHA-256 自洽 | **PASS** | `17` 个 Section 全 2 MiB 对齐，总计 `38.029 GiB` |
| `INV-6` | `Q8_0` Engram 未被 `--sections-from` 覆盖且落盘一致 | **PASS** | `per_layer_token_embd.weight` 保持 `Q8_0`（`type_id=8`, `offset=2931802112`） |
| `INV-7` | `DFlash2`、`vision/mmproj` 与 `hc8` 8-bit 超连接表就位 | **PASS** | `dflash2=True`, `vision/mmproj=861.00 MiB`, `hc8=250` 矩阵 (`359.76 MiB`) |
| `INV-8` | `convert.py --verify` 全量密码学回读校验 | **PASS** | `1022 checked, 0 differ`，`44 s`，`exit 0` |

---

## 3. 配置校验与全部 23 项算子 / 单元测试门禁（`0 FAIL`）

* **Stage 0**：全部 9 套正交 v2 JSON 配置（`qwen4-{gsq,iq4,q5}-{256k,512k,dual}.json`）离线强校验通过，`relaxed-drafting` 均缺失；`python -m unittest discover -s tests/artifact -p 'test_convert.py'` **48/48 PASS**。
* **Stage 1（`Basalt-Ada/build-v10-gsq/` @ `83a056cd8998`）**：全部 **23 项** CUDA/CPU 逐比特等价与单元测试门禁 `0 FAIL`：

| 门禁类别 | 核心测试项 | 结果 | 摘要 |
| :--- | :--- | :---: | :--- |
| **GSQ-RCO 专项 DEC_MOE** | `dec_moe_parity --gsq`（27 对全矩阵） | **PASS (`0`)** | `all bitwise equal` (`10s`) |
| **真实权重 40 层 DEC_MOE** | `dec_moe_parity <GSQ_GGUF> 0..39` | **PASS (`0`)** | 全部 40 个主干层 `all bitwise equal` (`14s`) |
| **真实权重冷 L2 基准** | `dec_moe_parity <GSQ_GGUF> --bench`（14 唯一对） | **PASS (`0`)** | 14 种真实配对全部 `all bitwise equal` (`22s`) |
| **通用 KQ / NVFP4 回归** | `dec_moe_parity --kq` / `--nvfp4` / `--gsq 0,13,23 --bench` | **PASS (`0`)** | 全部 `all bitwise equal` |
| **Decode 核心算子群** | `hc8_parity --bench`、`gdn_seg_split_parity`、`dense_ops_parity`、`dec_gdn_parity --bench`、`route_window_parity`、`q6k_head_parity`、`q80_vhead_parity`、`native_grouped_parity --glue`、`qsa_dec_attn_parity`、`ple_q5_1_parity` | **PASS (`0`)** | 10/10 全过，其中 `dec_gdn_parity` `T=8 gdnf3 = 130.87 us (191 GB/s)` |
| **CPU AVX-512/AVX2 与 MMQ** | `iq_avx512_test`、`iq1_avx2_test`、`prefill_mmq_kq_test`、`prefill_mmq_iq1s_test` | **PASS (`0`)** | 覆盖 `IQ1_M`/`IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` 与 K-quant |
| **系统与内存规划单测** | `conversation_cache_test`（15,337 项）、`qwen4exp_ple_io_test`、`qwen4exp_pin_plan_test` | **PASS (`0`)** | 3/3 全过 |

### 真实 GSQ-RCO 权重 14 种唯一层配对 `sm_89` 冷 L2 `T=8` 吞吐实测（`dec_moe_parity <GSQ_GGUF> --bench`）

| 代表层 | Gate/Up → Down 量化组合 | 单专家体积 | `T=8` 常规 `route+grouped` | `T=8` 融合 `glue` (landed) | 有效显存带宽 (`glue`) |
| :---: | :--- | ---: | ---: | ---: | ---: |
| Layer 1 | `IQ1_M (29) / IQ2_XXS (16)` | `0.73 MB` | `166.48 us` | `172.15 us` | `157 GB/s` |
| Layer 2 | `IQ2_XXS (16) / IQ2_XS (17)` | `0.84 MB` | `174.97 us` | `154.57 us` | `207 GB/s` |
| Layer 12 | `IQ2_XS (17) / IQ2_S (22)` | `0.94 MB` | `139.39 us` | `118.93 us` | `222 GB/s` |
| Layer 0 | `IQ2_XXS (16) / IQ3_S (21)` | `0.99 MB` | `150.74 us` | `132.27 us` | `232 GB/s` |
| Layer 3 | `IQ2_S (22) / IQ2_S (22)` | `1.01 MB` | `156.74 us` | `134.87 us` | `238 GB/s` |
| Layer 26 | `IQ2_XS (17) / IQ3_XXS (18)` | `1.01 MB` | `159.74 us` | `138.09 us` | `241 GB/s` |
| Layer 5 | `IQ2_XS (17) / IQ3_S (21)` | `1.06 MB` | `168.76 us` | `146.49 us` | `245 GB/s` |
| Layer 8 | `IQ2_S (22) / IQ3_XXS (18)` | `1.07 MB` | `157.95 us` | `135.51 us` | `252 GB/s` |
| Layer 6 | `IQ2_S (22) / IQ3_S (21)` | `1.12 MB` | `188.36 us` | `164.04 us` | `253 GB/s` |
| Layer 37 | `IQ3_XXS (18) / IQ3_XXS (18)` | `1.20 MB` | `161.07 us` | `139.55 us` | `283 GB/s` |
| Layer 35 | `IQ3_S (21) / IQ2_S (22)` | `1.24 MB` | `194.17 us` | `168.22 us` | `287 GB/s` |
| Layer 13 | `IQ3_XXS (18) / IQ3_S (21)` | `1.25 MB` | `151.35 us` | `132.17 us` | `275 GB/s` |
| Layer 7 | `IQ3_S (21) / IQ3_S (21)` | `1.35 MB` | `194.18 us` | `167.09 us` | `299 GB/s` |
| Layer 40 (MTP) | `Q4_K (12) / Q4_K (12)` | `1.77 MB` | `151.11 us` | `149.37 us` | `379 GB/s` |

---

## 4. 三路严格无损 `basalt-bench` 深度对比（`seed=42, rd=0.0, int8 KV 256K, DFlash2 Listed spec=8`）

### 4.1 端到端吞吐、显存槽位与主机锁页内存对比

| 组别（均运行于 `build-v10-gsq@83a056cd`） | 显存槽位（占总专家%） | 锁页专家 RAM / 启动后 Free RAM | `pp2048` 均 / 热 | `pp16384` 均 / 热 | `tg conv` 冷 / 热 · acc · dl | `tg struct` 冷 / 热 · acc · dl | `tg prose` 冷 / 热 · acc · dl |
| :--- | :---: | :---: | ---: | ---: | :--- | :--- | :--- |
| **GSQ-RCO-IQ3_XXS + Q8_0 (PLE RAM)** | **`7,360` (`71.9%`)** | **`11.71 GiB` / `31.77 GiB`** | **4,167** / `4,179` | **5,153** / `5,161` | 189.0 / **219.0** · 55.5% · 2.65 | 400.4 / **404.4** · 93.4% · 6.83 | 180.9 / **196.6** · 50.8% · 2.21 |
| **GSQ-RCO-IQ3_XXS + Q8_0 (PLE Direct)** | **`7,360` (`71.9%`)** | **`11.71 GiB` / `31.34 GiB`** | **4,018** / `4,195` | **5,144** / `5,168` | 190.3 / **221.9** · 55.4% · 2.75 | 403.6 / **403.5** · 93.6% · 6.85 | 193.8 / **192.0** · 53.0% · 2.22 |
| **UD-IQ4_XS (IQ4_NL PLE RAM)** | `4,921` (`48.1%`) | `16.86 GiB` / `27.28 GiB` | **4,035** / `4,080` | **5,253** / `5,250` | 210.1 / **227.1** · 56.5% · 3.06 | 417.9 / **421.9** · 93.8% · 6.81 | 175.1 / **185.2** · 45.9% · 2.17 |
| **UD-Q5_K_XL (Q5_1 PLE RAM)** | `3,456` (`33.7%`) | `23.33 GiB` / `20.61 GiB` | **2,967** / `2,974` | **5,023** / `5,016` | 157.1 / **165.1** · 56.5% · 2.86 | 325.2 / **330.4** · 94.1% · 6.81 | 139.7 / **145.9** · 49.3% · 2.04 |

### 4.2 解码热缓存命中率、动态换入频次与单窗验证耗时（`verify_ms_by_t`）机理分析

| 组别 | `tg conv` 命中率 (换入次数) | `tg struct` 命中率 (换入次数) | `tg prose` 命中率 (换入次数) | `tg conv` `T=2 / T=4 / T=8` (ms) | `tg struct` `T=4 / T=6 / T=8` (ms) | `tg prose` `T=2 / T=4 / T=8` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSQ-RCO (PLE RAM)** | **98.1%** (`1,976`) | **99.3%** (`2,380`) | **98.4%** (`1,430`) | `8.64 / 11.09 / 16.62` | `11.76 / 14.56 / 17.10` | `8.39 / 10.72 / 16.33` |
| **GSQ-RCO (PLE Direct)** | **98.3%** (`1,822`) | **99.3%** (`2,355`) | **98.6%** (`1,490`) | `8.76 / 11.10 / 16.48` | `11.67 / 14.74 / 17.15` | `8.46 / 10.74 / 19.45` |
| **UD-IQ4_XS (RAM)** | `94.1%` (`8,735`) | `98.5%` (`9,547`) | `96.3%` (`5,395`) | `8.56 / 10.85 / 15.75` | `11.74 / 14.02 / 16.39` | `8.41 / 10.52 / 14.95` |
| **UD-Q5_K_XL (RAM)** | `86.7%` (`7,773`) | `93.2%` (`11,261`) | `91.7%` (`7,407`) | `11.13 / 14.57 / 21.47` | `14.52 / 17.94 / 21.14` | `10.93 / 13.84 / 20.06` |

* **为什么 GSQ-RCO 在 `tg prose` / `pp2048` 胜过 `UD-IQ4_XS`，而在 `tg struct` 略落后 `4.1%`？**
  1. **槽位与命中率红利（低/中 `T` 与高专家熵场景决定性胜出）**：`7,360` 槽位将 `tg prose` 命中率从 `96.3%` 推升至 `98.4%~98.6%`、`tg conv` 从 `94.1%` 推升至 `98.1%~98.3%`，动态换入减少 **4.4×**，且搭配 `Q8_0` Engram 在 `tg prose` 上草稿接受率提升至 `50.8%~53.0%`（vs `UD-IQ4_XS` `45.9%`），因此 `tg prose` 实测领先 **`+6.2%`**、`pp2048` 领先 **`+2.4% ~ +2.8%`**。
  2. **极窄格点 LUT 反量化计算开销（高 `T=8` 满窗场景存在 `~0.7 ms/窗` 边际开销）**：在 `tg struct`（`dl ≈ 6.83` 几乎满窗 `T=8`）中，`UD-IQ4_XS` 命中率已达 `98.5%`，此时 GPU 端计算占主导；GSQ-RCO 的 2/3-bit 查表解码（`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_S` `glue` 有效带宽 `157~299 GB/s`）相比 `IQ4_XS`/`Q4_K`（`~350~379 GB/s`）每窗多出约 `0.71 ms`（`17.10` vs `16.39 ms`），恰好对应 `404.4` vs `421.9 tok/s`（`-4.1%`）的差异。
* **`Q8_0` Engram：`PLE RAM` vs `PLE Direct NVMe` 权衡**：
  * 由于 Layer 1 每次仅查 `16` 行（`2.13 KiB/token`）且 `Q8_0` 行宽 `136 B` 被 `PleReader` 的 8-way 行缓存与后台预取完美隐藏，**Direct NVMe 与 RAM 模式在所有场景吞吐几乎完全持平**（`tg conv` `221.9` vs `219.0`、`tg struct` `403.5` vs `404.4`、`tg prose` `192.0` vs `196.6`、`pp16384` `5,168` vs `5,161`）。
  * 在本机（64 GiB DDR5, `ulimit -l = 8192`）下，`--ple-io ram` 自动退化为可回收 Linux Page Cache（3.6 s 预热完 20.3 GiB @ `6,046 MB/s`），因此日常 64 GiB 单路推荐默认 `gsq`（`--ple-io ram`），多任务/大上下文并发或低内存场景推荐 `gsq-lowram` / `gsq-dual`（`--ple-io direct`，零 Page Cache 污染且速度无损）。

---

## 5. ~13.8K 上下文 `<think>` + C++20 真实 HTTP 流式与双路并发验证

| 场景 | 温度 | 草稿头 | 显存槽位 | 服务侧 TTFT (s) | Prefill | 引擎总 Decode (tok/s) | 客户端 SSE (tok/s) | 接受率 / 窗口 | 热命中率 | 空闲 RAM (GiB) | 稀有标识符保真 |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `gsq` (PLE RAM) | `0.6` | `listed (42,304 rows)` | `7,333` (`8.03 GiB`) | `2.5` | `5,079.3 tok/s` | **184.7** | `185.3` | `52.5% / 2.22` | `98.8%` | `31.85` | **PASS** |
| `gsq` (PLE RAM) | `1.0` | `listed (42,304 rows)` | `7,333` (`8.03 GiB`) | `0.1` | `cached (39 ms)` | **173.0** | `173.5` | `50.7% / 1.97` | `98.4%` | `31.67` | **PASS** |
| `gsq-lowram` (Direct NVMe · 磁盘缓存冷恢复) | `0.6` | `listed (42,304 rows)` | `7,333` (`8.03 GiB`) | `0.1` | `cached (48 ms)` | **172.1** | `172.7` | `46.9% / 2.03` | `99.3%` | `31.39` | **PASS** |
| `gsq-lowram` (Direct NVMe) | `1.0` | `listed (42,304 rows)` | `7,333` (`8.03 GiB`) | `0.0` | `cached (13 ms)` | **185.8** | `186.4` | `55.4% / 2.14` | `97.9%` | `31.42` | **PASS** |

* **关键验证点**：
  * `gsq-lowram` `T=0.6` 在全新进程启动后直接从磁盘 `/mnt/storage/doot/models/basalt/conv_cache_gsq` 恢复 `12,763` token，通过 `fold_p0` 在 `48 ms` 内完成尾窗进入解码，全程 `1,536` token 生成速率 **`172.1 tok/s`**（热命中率 **`99.3%`**），实证 `patch/0036` 彻底根治了 `CUDA_MODULE_LOADING=LAZY` 死锁；
  * `gsq-lowram` `T=1.0` 达到 **`185.8 tok/s`**（回答段达 `242.4 tok/s`）；
  * 全部 4 组长上下文请求均完整回显稀有标识符 `BasaltSm89VerifyRouterWindowState`（`4/4 PASS`）。
* **`gsq-dual`（`parallel=2`, 共享 256K KV 池 + Direct `Q8_0` PLE）并发校验**：
  * **PASS** — 双路并发请求在 **`24.63 s`** 墙钟时间内同时完成（Slot A `384 tok` @ `129.7 tok/s`, `hit=94.4%`；Slot B `384 tok` @ `133.1 tok/s`；并发峰值合速 **`201 tok/s`**，空闲 RAM `28.72 GiB`，0 错码/0 停滞）。

---

## 6. 交付物与部署模式建议

| 场景 | 推荐启动命令 | 特点 |
| :--- | :--- | :--- |
| **日常单路主力（256K，64 GiB RAM）** | `./run-qwen4.sh --build v10-gsq gsq` | `7,333` 槽位，`Q8_0` PLE 常驻 Page Cache，冷预填充 `5,079 tok/s`，13.8K 解码 `173~185 tok/s`，含 `vision/mmproj` 视觉支持 |
| **低内存占用 / 多任务并行（256K）** | `./run-qwen4.sh --build v10-gsq gsq-lowram` | `--ple-io direct` 省去 20.3 GiB Page Cache 占用，解码速度与 RAM 模式基本无损持平 |
| **双路并发（`parallel=2`, 256K 共享 KV 池）** | `./run-qwen4.sh --build v10-gsq gsq-dual` | `CUDA_MODULE_LOADING=EAGER` + Direct `Q8_0` PLE，双路并发合速 `> 200 tok/s` |
| **超长上下文（512K `int8` KV）** | `./run-qwen4.sh --build v10-gsq gsq-512k` | 弹性 KV 池自动伸缩，充分利用 `GSQ-RCO` 额外的显存余量 |
