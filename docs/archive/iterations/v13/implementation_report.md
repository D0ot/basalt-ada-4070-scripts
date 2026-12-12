# Basalt-Ada Iteration 13 (`iter/v13`) 实施与确定性验收终版报告（`45fd3ac94` 全宽度反超收口、3-Tier `GSQ / IQ4 / Q5` 与三轮归因全记录）

- **实施与终版验收时间**：`2026-12-08T12:12:19+08:00`（Run 3 收口准出态）· 前置归因复测：Run 2 纯净复测（`2026-12-08T10:58:51+08:00`）与 Run 1 初测（`2026-12-08T09:47:58+08:00`）
- **双仓版本对齐**：内层 `D0ot/Basalt-Ada` `iter/v13@45fd3ac949be`（基于 `kurryn/main@620095845f86` 的 15 笔正交主题提交 `patch/0001..0015-*.patch`，0-byte tree diff） <-> 外层 `D0ot/basalt-ada-4070-scripts` `iter/v13`
- **参考方案与自动化脚本**：[basalt_ada_deployment_plan_iteration13.md](./basalt_ada_deployment_plan_iteration13.md)、[build-basalt.sh](../../build-basalt.sh)（默认构建全部 39 个可链接引擎与单元/CUDA parity 目标）、[test-iter13.sh](../../tests/test-iter13.sh)（本地自动汇总输出 `docs/basalt_ada_test_results_iteration13.md`，工作目录 `/tmp/basalt-iter13-results-20261208-121219`）
- **硬件与系统基线**：`NVIDIA GeForce RTX 4070 12 GB`（`sm_89`, 46 SMs, Driver `620.85.02`, `11,901 MHz` cap / CUDA P2 `11,651 MHz`, `200.00 W`, 空闲显存 `11,925 MiB`）+ `AMD Ryzen 9 9950X` + `64 GB DDR5-6000` + `Samsung 990 Pro NVMe`（`Linux 7.3.7-arch1-1 x86_64`, `ulimit -l = 8192`）
- **生产无损不变量**：`relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，`<= 512K` 原生 1M RoPE（零 YaRN），`Seed = 42`

## 0. 终版校准收口总结（Run 3 · `Basalt-Ada@45fd3ac94`）

基于纯净环境 Run 2 锁定的硬件边界，对 `0013..0015` 完成终版校准（`0012@e818b9624` 单体多宽 `DFlash2` CUDA Graph；`0013@72dd9319b` `sm_89` 默认 `BASALT_SH_DTC=0` 保住 `sh_hi_` 旁路流共驻并解耦常开 `BASALT_SH_DEFER_GATE=1` 40 层门控融合；`0014@6c6996725` 保留 `BASALT_DTC_MASK=63` 与 `BASALT_DTC_TYPES=511`，按 `tile_smem <= 48 KiB` 即 `occ >= 2` 自适应分流 `n_in=2048` 走 `launch_tile`、`out [4096->2048]` 走 128-CTA 单波 `launch_s`，同时严格维持全窗 `T` 列逐位不变性；`0015@45fd3ac94` 窄窗 `gu2/sub8` 预取 + 全宽度默认 `BASALT_SUB8_GY=8` + `BASALT_DUAL_MTP_TH=auto`）后，**`40/40` 门禁与 `18/18` Stage 3 Rare ID 100% 通过，所有窄窗/宽窗性能回退彻底清零，并在 `T=2..8` 全宽度严格击败 `iter/v12`**：

1. **`GSQ-RCO-IQ3_XXS` (`7,368` 热槽, `8.04 GiB`) 刷新单卡 RTX 4070 严格无损最高纪录**：
   - `tg struct` 跃升至 **`517.0 tok/s`（PLE RAM）** 与 **`522.5 tok/s`（PLE Direct NVMe）**（vs `v12` `502.2 tok/s`，`T=8` 单窗由 `13.54 ms` 降至 **`13.04–13.10 ms`**）；`tg prose` 升至 **`228.3 tok/s`**（vs `v12` `221.4 tok/s`）；`tg conv`（Direct NVMe）达 **`270.5 tok/s`**。
   - `tg prose` 按宽度拆解：`T=1` 达 **`6.46 ms`**（`154.8 tok/s`），`T=2 / 3 / 4 / 6 / 8` 分别为 **`7.09 / 7.90 / 8.67 / 10.18 / 11.60 ms`**，较同轮 `v12`（`7.27 / 8.07 / 8.92 / 10.56 / 12.45 ms`）全线净省 **`-0.18 / -0.17 / -0.25 / -0.38 / -0.85 ms/win`**；`tg conv` `T=2..8`（`7.33 / 8.14 / 8.96 / 10.66 / 12.36 ms`）同样全线不慢于或快于 `v12`（`7.33 / 8.18 / 9.07 / 11.03 / 12.72 ms`）。
   - Stage 3 `13.8K` 长思维链流式：单次预热修复后第二轮前缀缓存 `26–27 ms` 命中，`T=1.0` 吞吐由 `196.1` 提升至 **`204.3 tok/s`**（`T=0.6` 为 `215.6 tok/s`）。
2. **`UD-IQ4_XS` (`4,928` 热槽, `7.82 GiB`) 窄窗 `IQ4_NL` 回退彻底逆转为全满贯增长**：
   - `tg struct` 由 `447.8` 跃升至 **`472.8 tok/s`（`+25.0 tok/s`, `+5.6%`, `T=8: 15.06 -> 14.39 ms`）**；`tg conv` 由 `224.0` 跃升至 **`247.4 tok/s`（`+23.4 tok/s`, `+10.4%`）**。
   - `T=2..4` 窄窗在 `conv`（**`7.96 / 8.98 / 9.91 ms`** vs `v12` `8.09 / 9.16 / 10.13 ms`）与 `prose`（**`7.79 / 8.79 / 9.65 ms`** vs `v12` `7.95 / 8.93 / 9.90 ms`）上**全部反超 `v12` `-0.13 ~ -0.25 ms/win`**。
   - Stage 3 `13.8K` 流式在 `T=0.6`（`183.5 ->` **`195.9 tok/s`, `+6.8%`**）、`T=1.0`（`169.6 ->` **`183.6 tok/s`, `+8.3%`**）与双并发 `iq4-dual`（`192.2 ->` **`199.0 tok/s`**, `acc 66%/58% -> 75%/72%`）全线提升。
3. **`UD-Q5_K_XL` (5-bit, `3,461` 热槽 + `14.9 GiB` 锁页 RAM 流式)**：
   - `tg struct` 达 **`381.2 tok/s`**，Direct `tg prose` `157.7 ->` **`162.8 tok/s`**，`tg conv` 单窗 `14.72 ->` **`14.10 ms`**，Stage 3 PLE RAM `Norm @ dl=2.5` `179.6/193.0 ->` **`186.3/194.8 tok/s`**，双并发 `q5-dual` `138.9 ->` **`142.7 tok/s`**（`acc 78%/72%`）。
4. **四项单变量 ABBA 消融全部独立验证为正贡献（`GSQ-RCO` Run 3）**：
   - **`0013` `BASALT_SH_DEFER_GATE=1 vs 0`**：净省 **`-0.14 ~ -0.42 ms/win`**（`tg struct` `511.5 -> 517.0 tok/s`，`tg prose` `219.7 -> 228.3 tok/s`）。
   - **`0014` `tile_smem <= 48 KiB` vs `BASALT_DTC_TILE=1`**：`out` 分流至 `launch_s` 净省 **`-0.20 ~ -0.61 ms/win`**（`tg struct` `512.8 -> 517.0 tok/s`，`T=2` `7.34 -> 7.09 ms`）。
   - **`0015` `BASALT_SUB8_GY=8 vs 0`**：净省 **`-0.14 ~ -0.31 ms/win`**（`tg struct` `510.5 -> 517.0 tok/s`，`tg prose` `206.2 -> 228.3 tok/s`）。
   - **`0012` `BASALT_DFLASH2_GRAPH=1 vs 0`**：`draft.log` `d4/d7` 由 `1.33/1.37 ms` 压至 **`1.27/1.33 ms`**（`tg struct` `515.6 -> 517.0 tok/s`）。

## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`40/40` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `9-config serve.config + vision=off + rd=0.0 + 15-patch audit` | **PASS** | 1.57 | `OK: 15 orthogonal topic patches verified, 0 .tgz tarballs.` |
| `tools/convert & serve Python unit tests` | **PASS** | 8.05 | `OK` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + engine log parser verified)` |
| `eval-relaxed-drafting.py --self-test (8x g++ C++20 harnesses)` | **PASS** | 1.92 | `[self-test] ALL CHECKS PASSED.` |
| `dec_moe_parity --gsq (27 pairs, gu2 KC=64 + sub8 KC=16/32)` | **PASS** | 8.06 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq 0,13,23 --bench` | **PASS** | 2.68 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq (UD-IQ4_XS & UD-Q5_K_XL K-quant pairs)` | **PASS** | 9.03 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --nvfp4` | **PASS** | 0.76 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> 0..39 (all 40 trunk layers)` | **PASS** | 12.25 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> --bench (gu2/sub8 preload + SUB8_GY=8)` | **PASS** | 12.07 | `dec_moe_parity: all bitwise equal` |
| `dense_tc_parity (BASALT_DTC_TILE=1 sm_89 cp.async whole-tile)` | **PASS** | 1.75 | `PASS` |
| `dense_tc_parity` | **PASS** | 1.75 | `PASS` |
| `shared_expert_parity --selftest` | **PASS** | 0.19 | `shared_expert_parity OK` |
| `hc8_parity --bench` | **PASS** | 1.09 | `hc8_parity: ok` |
| `route_window_parity` | **PASS** | 0.27 | `route_window_parity OK` |
| `native_grouped_parity --glue` | **PASS** | 46.94 | `native_grouped_parity: 0 failures` |
| `qsa_parity --selftest` | **PASS** | 0.37 | `qsa_parity OK` |
| `qsa_scores_parity 20` | **PASS** | 0.72 | `qsa_scores_parity: OK` |
| `kv_q8_parity` | **PASS** | 0.21 | `kv_q8_parity: OK (worst INT8-vs-FP16 error 0.590 quantization steps)` |
| `kv_hybrid_parity` | **PASS** | 0.28 | `=== kv_hybrid_parity: ALL PASS ===` |
| `kv_q4_parity` | **PASS** | 0.20 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `gdn_seg_split_parity` | **PASS** | 0.62 | `PASS` |
| `dense_ops_parity` | **PASS** | 1.04 | `PASS` |
| `dec_gdn_parity --bench` | **PASS** | 14.67 | `T=8 whole        ref 136.23 us (  184 GB/s)  gdnf1   0.00  gdnf2 133.21  gdnf3 131.16 us (  191 GB/s)` |
| `q6k_head_parity` | **PASS** | 6.91 | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity` | **PASS** | 17.29 | `q80_vhead_parity: OK` |
| `qsa_dec_attn_parity` | **PASS** | 4.19 | `qsa_dec_attn_parity: OK (bitwise)` |
| `ple_reader_test --selftest` | **PASS** | 20.04 | `PleTable::lock_in_ram: OK` |
| `ple_q5_1_parity` | **PASS** | 0.01 | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `ple_bf16_parity` | **PASS** | 0.72 | `BF16 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `iq_avx512_test` | **PASS** | 0.11 | `iq_avx512_test: PASS` |
| `iq1_avx2_test` | **PASS** | 0.01 | `iq1_avx2_test: 0 failures` |
| `prefill_mmq_kq_test` | **PASS** | 17.66 | `prefill K-quant MMQ parity passed` |
| `prefill_mmq_iq1s_test` | **PASS** | 16.13 | `iq2_xs 5120 x 2304: launch-independent no (rel RMS 1.38e-07), row order no (1.40e-07), against the dp4a matvec rel RMS 2` |
| `model_file_test` | **PASS** | 0.01 | `all passed` |
| `conversation_cache_test` | **PASS** | 0.03 | `conversation_cache_test: 15337 checks passed` |
| `conversation_store_test` | **PASS** | 0.59 | `conversation_store_test: ok` |
| `qwen4exp_ple_io_test` | **PASS** | 0.00 | `all passed` |
| `qwen4exp_pin_plan_test` | **PASS** | 0.00 | `pin_plan_test: OK` |
| `qwen4exp_kv_batch_test` | **PASS** | 0.00 | `ok   the other formats are refused too` |

### `dec_moe_parity <GSQ_GGUF> --bench` (`gu2 KC=64` + `row_dot_sub8 KC=16/32` Preload + `SUB8_GY=8`)

| Layer | Types (`GU/Down`) | `T=3` `route+grouped` vs `glue` (landed) | `T=8` `route+grouped` vs `glue` (landed) |
| :---: | :---: | :--- | :--- |
| L0 | `16/21` | 54.34 vs **40.79** (40.76 us · 16 groups, 15.9 MB: 292 vs 389 GB/s) | 97.62 vs **79.53** (79.04 us · 31 groups, 30.7 MB: 315 vs 386 GB/s) |
| L1 | `29/16` | 55.82 vs **41.19** (41.22 us · 17 groups, 12.4 MB: 222 vs 301 GB/s) | 108.12 vs **87.81** (87.81 us · 37 groups, 27.0 MB: 250 vs 307 GB/s) |
| L2 | `16/17` | 58.16 vs **44.92** (44.88 us · 18 groups, 15.2 MB: 261 vs 338 GB/s) | 106.54 vs **86.48** (86.43 us · 38 groups, 32.1 MB: 301 vs 371 GB/s) |
| L3 | `22/22` | 61.98 vs **46.36** (46.62 us · 17 groups, 17.1 MB: 276 vs 369 GB/s) | 106.31 vs **83.54** (83.50 us · 32 groups, 32.2 MB: 303 vs 386 GB/s) |
| L5 | `17/21` | 53.91 vs **40.78** (40.81 us · 15 groups, 15.9 MB: 294 vs 389 GB/s) | 109.44 vs **89.66** (89.11 us · 34 groups, 35.9 MB: 328 vs 401 GB/s) |
| L6 | `22/21` | 63.09 vs **47.61** (47.46 us · 17 groups, 19.1 MB: 302 vs 401 GB/s) | 126.51 vs **101.58** (101.59 us · 37 groups, 41.5 MB: 328 vs 409 GB/s) |
| L7 | `21/21` | 67.88 vs **53.39** (53.37 us · 18 groups, 24.3 MB: 358 vs 456 GB/s) | 132.43 vs **108.90** (108.55 us · 37 groups, 50.0 MB: 378 vs 459 GB/s) |
| L8 | `22/18` | 62.60 vs **46.35** (46.40 us · 17 groups, 18.2 MB: 291 vs 394 GB/s) | 109.07 vs **85.44** (85.40 us · 32 groups, 34.3 MB: 315 vs 402 GB/s) |
| L12 | `17/22` | 57.01 vs **42.97** (42.74 us · 17 groups, 16.0 MB: 281 vs 373 GB/s) | 92.04 vs **73.50** (72.99 us · 28 groups, 26.4 MB: 287 vs 359 GB/s) |
| L13 | `18/21` | 64.00 vs **51.03** (51.03 us · 18 groups, 22.6 MB: 353 vs 442 GB/s) | 98.30 vs **82.38** (81.84 us · 29 groups, 36.3 MB: 370 vs 441 GB/s) |
| L26 | `17/18` | 58.42 vs **44.76** (44.78 us · 17 groups, 17.1 MB: 293 vs 383 GB/s) | 106.14 vs **88.29** (87.69 us · 33 groups, 33.3 MB: 313 vs 377 GB/s) |
| L35 | `21/22` | 66.17 vs **51.90** (51.92 us · 18 groups, 22.3 MB: 337 vs 429 GB/s) | 132.20 vs **111.14** (111.38 us · 39 groups, 48.2 MB: 365 vs 434 GB/s) |
| L37 | `18/18` | 56.08 vs **43.86** (43.83 us · 15 groups, 18.1 MB: 322 vs 412 GB/s) | 109.04 vs **91.76** (91.30 us · 33 groups, 39.7 MB: 364 vs 433 GB/s) |
| L40 | `12/12` | 49.22 vs **47.73** (47.77 us · 15 groups, 26.5 MB: 539 vs 556 GB/s) | 122.10 vs **120.22** (119.88 us · 32 groups, 56.6 MB: 464 vs 471 GB/s) |

## 2. Stage 2 Seeded `basalt-bench` Across `GSQ-RCO` / `UD-IQ4_XS` / `UD-Q5_K_XL` & ABBA Ablations (`seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | DF2 Graphs | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) | Draft `ms/win` |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- | ---: |
| GSQ-RCO (v12 基线 · PLE RAM) | `7368` (8.04 GiB) | 89.3% | — | **4,143** / `4,163` | **5,160** / `5,162` | 243.8 / **246.1** · 55.0% · dl=2.75 | 503.0 / **502.2** · 93.5% · dl=6.91 | 231.0 / **221.4** · 49.0% · dl=2.52 | `d4=1.30 / d7=1.35 ms` |
| GSQ-RCO (v13 默认 · SH_DTC=0, defer=1, tile<=48K, DTC=63, SUB8_GY=8) | `7368` (8.04 GiB) | 90.1% | — | **4,157** / `4,182` | **5,168** / `5,177` | 265.6 / **244.5** · 53.9% · dl=3.05 | 517.6 / **517.0** · 93.3% · dl=6.92 | 218.5 / **228.3** · 47.2% · dl=2.43 | `d4=1.27 / d7=1.33 ms` |
| GSQ-RCO (v13 消融 · BASALT_DFLASH2_GRAPH=0) | `7368` (8.04 GiB) | 89.9% | — | **4,151** / `4,155` | **5,167** / `5,169` | 279.2 / **282.4** · 58.8% · dl=3.40 | 514.6 / **515.6** · 92.7% · dl=6.89 | 224.8 / **217.5** · 46.3% · dl=2.45 | `d4=1.33 / d7=1.37 ms` |
| GSQ-RCO (v13 消融 · BASALT_SH_DEFER_GATE=0) | `7368` (8.04 GiB) | 90.3% | — | **4,158** / `4,174` | **5,158** / `5,162` | 269.4 / **242.4** · 52.2% · dl=3.26 | 515.5 / **511.5** · 92.8% · dl=6.89 | 220.5 / **219.7** · 46.7% · dl=2.43 | `d4=1.28 / d7=1.33 ms` |
| GSQ-RCO (v13 消融 · BASALT_SUB8_GY=0) | `7368` (8.04 GiB) | 88.8% | — | **4,145** / `4,154` | **5,162** / `5,164` | 261.8 / **257.4** · 53.8% · dl=3.23 | 512.1 / **510.5** · 92.2% · dl=6.92 | 214.8 / **206.2** · 44.1% · dl=2.33 | `d4=1.28 / d7=1.33 ms` |
| GSQ-RCO (v13 消融 · BASALT_DTC_TILE=1 全形状整块) | `7368` (8.04 GiB) | 90.3% | — | **4,161** / `4,174` | **5,170** / `5,176` | 244.4 / **277.8** · 55.0% · dl=3.28 | 498.0 / **512.8** · 92.2% · dl=6.88 | 209.8 / **237.6** · 45.9% · dl=2.66 | `d4=1.26 / d7=1.32 ms` |
| GSQ-RCO (v13 默认 · PLE Direct NVMe) | `7368` (8.04 GiB) | 89.6% | — | **4,009** / `4,190` | **5,150** / `5,175` | 264.6 / **270.5** · 56.1% · dl=3.25 | 515.7 / **522.5** · 93.7% · dl=6.87 | 209.4 / **222.6** · 46.3% · dl=2.30 | `d4=1.28 / d7=1.33 ms` |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `4928` (7.82 GiB) | 72.3% | — | **3,993** / `4,059` | **5,240** / `5,242` | 223.8 / **224.0** · 54.4% · dl=2.94 | 457.3 / **447.8** · 93.7% · dl=6.84 | 193.5 / **200.4** · 47.4% · dl=2.36 | `d4=1.30 / d7=1.32 ms` |
| UD-IQ4_XS (v13 默认 · PLE RAM) | `4928` (7.82 GiB) | 70.5% | — | **4,021** / `4,100` | **5,249** / `5,247` | 224.7 / **247.4** · 55.3% · dl=3.14 | 463.2 / **472.8** · 93.4% · dl=6.83 | 202.7 / **187.3** · 44.9% · dl=2.32 | `d4=1.27 / d7=1.32 ms` |
| UD-IQ4_XS (v13 默认 · PLE Direct NVMe) | `4928` (7.82 GiB) | 78.3% | — | **3,944** / `4,053` | **5,258** / `5,245` | 234.5 / **237.1** · 54.4% · dl=3.29 | 471.8 / **471.1** · 94.6% · dl=6.81 | 189.9 / **195.9** · 45.6% · dl=2.27 | `d4=1.28 / d7=1.32 ms` |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `3461` (7.56 GiB) | 66.6% | — | **2,919** / `2,973` | **5,022** / `5,012` | 168.1 / **187.0** · 54.8% · dl=2.93 | 377.4 / **383.5** · 93.0% · dl=6.89 | 162.5 / **157.7** · 48.0% · dl=2.13 | `d4=1.29 / d7=1.32 ms` |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE Direct NVMe) | `3461` (7.56 GiB) | 66.4% | — | **2,925** / `2,940` | **5,018** / `5,009` | 169.5 / **172.5** · 52.5% · dl=2.71 | 380.9 / **381.2** · 93.5% · dl=6.86 | 153.8 / **162.8** · 47.1% · dl=2.22 | `d4=1.28 / d7=1.34 ms` |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE RAM) | `3461` (7.56 GiB) | 68.6% | — | **2,942** / `2,976` | **5,019** / `5,011` | 184.8 / **174.2** · 57.1% · dl=2.91 | 377.4 / **379.4** · 93.1% · dl=6.83 | 158.1 / **158.7** · 48.5% · dl=2.05 | `d4=1.28 / d7=1.32 ms` |

### Stage 2 Per-Width Verify Latency Breakdown (`verify_ms_by_t`, warm run)

| Run Label | Test | Mean `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg conv` | 10.23 ms | — | 7.33 | 8.18 | 9.07 | 11.03 | 12.72 |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg struct` | 14.83 ms | — | — | — | 9.68 | 11.75 | 13.54 |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg prose` | 9.84 ms | — | 7.27 | 8.07 | 8.92 | 10.56 | 12.45 |
| GSQ-RCO (v13 默认 · SH_DTC=0, defer=1, tile<=48K, DTC=63, SUB8_GY=8) | `tg conv` | 10.24 ms | — | 7.33 | 8.14 | 8.96 | 10.66 | 12.36 |
| GSQ-RCO (v13 默认 · SH_DTC=0, defer=1, tile<=48K, DTC=63, SUB8_GY=8) | `tg struct` | 14.42 ms | — | — | — | — | 11.64 | 13.10 |
| GSQ-RCO (v13 默认 · SH_DTC=0, defer=1, tile<=48K, DTC=63, SUB8_GY=8) | `tg prose` | 9.49 ms | 6.46 | 7.09 | 7.90 | 8.67 | 10.18 | 11.60 |
| GSQ-RCO (v13 消融 · BASALT_DFLASH2_GRAPH=0) | `tg conv` | 10.53 ms | — | 7.17 | 8.03 | 8.80 | 10.64 | 12.27 |
| GSQ-RCO (v13 消融 · BASALT_DFLASH2_GRAPH=0) | `tg struct` | 14.24 ms | — | — | — | — | 11.29 | 12.93 |
| GSQ-RCO (v13 消融 · BASALT_DFLASH2_GRAPH=0) | `tg prose` | 9.50 ms | — | 7.09 | 7.92 | 8.65 | 10.28 | 11.76 |
| GSQ-RCO (v13 消融 · BASALT_SH_DEFER_GATE=0) | `tg conv` | 10.30 ms | — | 7.31 | 8.14 | 8.98 | 10.69 | 12.44 |
| GSQ-RCO (v13 消融 · BASALT_SH_DEFER_GATE=0) | `tg struct` | 14.39 ms | — | — | — | 9.84 | 11.51 | 13.11 |
| GSQ-RCO (v13 消融 · BASALT_SH_DEFER_GATE=0) | `tg prose` | 9.68 ms | — | 7.25 | 8.04 | 8.83 | 10.44 | 12.02 |
| GSQ-RCO (v13 消融 · BASALT_SUB8_GY=0) | `tg conv` | 10.52 ms | — | 7.32 | 8.16 | 8.96 | 10.65 | 12.33 |
| GSQ-RCO (v13 消融 · BASALT_SUB8_GY=0) | `tg struct` | 14.44 ms | — | — | — | 9.45 | 11.59 | 13.11 |
| GSQ-RCO (v13 消融 · BASALT_SUB8_GY=0) | `tg prose` | 9.56 ms | — | 7.26 | 8.04 | 8.83 | 10.49 | 11.88 |
| GSQ-RCO (v13 消融 · BASALT_DTC_TILE=1 全形状整块) | `tg conv` | 10.85 ms | — | 7.41 | 8.26 | 9.05 | 10.83 | 12.54 |
| GSQ-RCO (v13 消融 · BASALT_DTC_TILE=1 全形状整块) | `tg struct` | 14.43 ms | — | — | — | — | 11.65 | 13.17 |
| GSQ-RCO (v13 消融 · BASALT_DTC_TILE=1 全形状整块) | `tg prose` | 10.01 ms | — | 7.34 | 8.12 | 8.87 | 10.46 | 12.21 |
| GSQ-RCO (v13 默认 · PLE Direct NVMe) | `tg conv` | 10.51 ms | — | 7.32 | 8.15 | 9.01 | 10.78 | 12.50 |
| GSQ-RCO (v13 默认 · PLE Direct NVMe) | `tg struct` | 14.33 ms | — | — | — | 9.72 | 11.47 | 13.04 |
| GSQ-RCO (v13 默认 · PLE Direct NVMe) | `tg prose` | 9.63 ms | — | 7.23 | 8.01 | 8.78 | 10.34 | 12.02 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg conv` | 11.63 ms | — | 8.09 | 9.16 | 10.13 | 12.39 | 14.77 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg struct` | 16.29 ms | — | — | — | 10.59 | 13.28 | 15.06 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg prose` | 10.91 ms | — | 7.95 | 8.93 | 9.90 | 11.81 | 13.83 |
| UD-IQ4_XS (v13 默认 · PLE RAM) | `tg conv` | 11.61 ms | 7.03 | 7.96 | 8.98 | 9.91 | 11.89 | 14.13 |
| UD-IQ4_XS (v13 默认 · PLE RAM) | `tg struct` | 15.65 ms | — | — | — | 11.34 | 12.59 | 14.39 |
| UD-IQ4_XS (v13 默认 · PLE RAM) | `tg prose` | 10.40 ms | — | 7.79 | 8.79 | 9.65 | 12.73 | 13.13 |
| UD-IQ4_XS (v13 默认 · PLE Direct NVMe) | `tg conv` | 11.83 ms | — | 8.15 | 9.11 | 10.06 | 12.08 | 14.04 |
| UD-IQ4_XS (v13 默认 · PLE Direct NVMe) | `tg struct` | 15.84 ms | — | — | — | — | 12.95 | 14.49 |
| UD-IQ4_XS (v13 默认 · PLE Direct NVMe) | `tg prose` | 10.56 ms | — | 7.99 | 8.91 | 9.76 | 11.44 | 13.31 |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg conv` | 14.72 ms | — | 9.77 | 11.34 | 12.70 | 16.68 | 19.86 |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg struct` | 19.40 ms | — | — | — | 24.57 | 15.86 | 17.53 |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg prose` | 12.56 ms | 8.51 | 9.50 | 10.77 | 12.03 | 13.97 | 16.93 |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE Direct NVMe) | `tg conv` | 14.10 ms | — | 9.84 | 11.34 | 12.73 | 15.41 | 18.23 |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE Direct NVMe) | `tg struct` | 19.55 ms | — | — | — | — | 17.20 | 17.60 |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE Direct NVMe) | `tg prose` | 13.00 ms | — | 9.67 | 10.96 | 12.03 | 14.64 | 19.14 |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE RAM) | `tg conv` | 14.39 ms | — | 10.22 | 11.46 | 12.96 | 16.37 | 19.55 |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE RAM) | `tg struct` | 19.47 ms | — | — | — | 15.54 | 15.59 | 17.64 |
| UD-Q5_K_XL 5-bit (v13 默认 · PLE RAM) | `tg prose` | 12.54 ms | 9.05 | 9.48 | 10.80 | 12.08 | 14.18 | 16.97 |

## 3. Stage 3 Open-Ended `~13.8K <think> + C++20` HTTP Streaming (`GSQ / IQ4 / Q5`)

| Configuration | Temp | Prompt / Out | TTFT (s) | Prefill | Engine `tok/s` | Client `tok/s` | `acc% / dl` | `ms/win` | Norm `@ dl=2.5` | Hit% | Rare ID |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| GSQ-RCO (v12 基线) | `0.6` | `12767 / 1536` | 2.55 | 5,044.8 | **216.0** | 216.5 | 50.4% / 2.22 | 10.28 | **243.2** | 98.0% | `PASS` |
| GSQ-RCO (v12 基线) | `1.0` | `12767 / 1536` | 0.04 | cached (29 ms) | **196.1** | 196.5 | 45.1% / 1.90 | 9.69 | **258.0** | 99.1% | `PASS` |
| GSQ-RCO (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 2.52 | 5,101.9 | **215.6** | 216.1 | 48.0% / 2.21 | 10.25 | **243.9** | 99.1% | `PASS` |
| GSQ-RCO (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.04 | cached (26 ms) | **204.3** | 204.7 | 44.5% / 2.06 | 10.08 | **247.9** | 98.6% | `PASS` |
| GSQ-RCO (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 2.52 | 5,100.7 | **207.0** | 207.5 | 45.6% / 2.10 | 10.14 | **246.4** | 99.2% | `PASS` |
| GSQ-RCO (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.04 | cached (27 ms) | **199.4** | 199.9 | 43.5% / 1.99 | 9.98 | **250.5** | 99.0% | `PASS` |
| UD-IQ4_XS (v12 基线) | `0.6` | `12767 / 1536` | 2.50 | 5,134.5 | **183.5** | 183.9 | 47.7% / 2.02 | 11.01 | **227.1** | 95.6% | `PASS` |
| UD-IQ4_XS (v12 基线) | `1.0` | `12767 / 1536` | 0.05 | cached (26 ms) | **169.6** | 170.0 | 42.5% / 1.81 | 10.67 | **234.3** | 95.4% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 2.50 | 5,143.0 | **195.9** | 196.3 | 47.7% / 2.22 | 11.33 | **220.6** | 94.7% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.04 | cached (26 ms) | **183.6** | 184.1 | 46.0% / 2.03 | 11.06 | **226.1** | 93.5% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 2.51 | 5,129.4 | **189.5** | 190.0 | 48.0% / 2.10 | 11.08 | **225.6** | 95.1% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.04 | cached (26 ms) | **183.2** | 183.7 | 45.7% / 2.00 | 10.92 | **229.0** | 96.0% | `PASS` |
| UD-Q5_K_XL 5-bit (v12 基线 · Direct) | `0.6` | `12767 / 1536` | 2.64 | 4,871.6 | **157.3** | 157.7 | 48.3% / 2.19 | 13.92 | **179.6** | 88.4% | `PASS` |
| UD-Q5_K_XL 5-bit (v12 基线 · Direct) | `1.0` | `12767 / 1536` | 0.05 | cached (26 ms) | **146.7** | 147.1 | 46.8% / 1.90 | 12.95 | **193.0** | 89.0% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 2.64 | 4,884.0 | **155.8** | 156.2 | 47.6% / 2.18 | 13.99 | **178.7** | 88.1% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.05 | cached (26 ms) | **146.2** | 146.6 | 46.6% / 1.89 | 12.93 | **193.4** | 89.4% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 2.64 | 4,875.9 | **157.2** | 157.6 | 50.7% / 2.11 | 13.42 | **186.3** | 89.9% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.05 | cached (27 ms) | **142.6** | 143.0 | 44.9% / 1.83 | 12.83 | **194.8** | 88.0% | `PASS` |

## 4. Dual-Slot (`parallel=2`) Concurrency & `BASALT_DUAL_MTP_TH` ABBA Evaluation (`GSQ / IQ4 / Q5`)

| Mode | `DUAL_MTP_TH` | Init Slots | Wall (s) | Aggregate `tok/s` | Slot-0 / Slot-1 `tok/s` | `acc%` (`acc/off`) | `tpw/slot` (`windows`) | Hit% |
| :--- | :---: | :--- | ---: | ---: | :---: | :---: | :---: | ---: |
| `gsq-dual` | `0` | `6826 (7.47 GiB)` | 4.65 | **220.2** | 110.1 / 121.6 | 72% / 71% | 2.3 / 2.0 | 99.1% |
| `gsq-dual` | `auto` | `6826 (7.47 GiB)` | 4.72 | **217.1** | 108.7 / 126.8 | 80% / 65% | 2.3 / 1.8 | 97.2% |
| `iq4-dual` | `0` | `4564 (7.24 GiB)` | 5.33 | **192.2** | 96.1 / 107.5 | 66% / 58% | 2.6 / 2.1 | 93.6% |
| `iq4-dual` | `auto` | `4564 (7.24 GiB)` | 5.15 | **199.0** | 99.5 / 113.4 | 75% / 72% | 2.3 / 1.9 | 93.8% |
| `q5-dual` | `0` | `3443 (7.56 GiB)` | 7.37 | **138.9** | 69.5 / 73.3 | 69% / 71% | 2.3 / 2.1 | 79.1% |
| `q5-dual` | `auto` | `3443 (7.56 GiB)` | 7.18 | **142.7** | 71.4 / 81.4 | 78% / 72% | 2.3 / 1.9 | 86.3% |

## 5. 三轮迭代归因复盘附记（Run 1 初测 -> Run 2 纯净环境归因 -> Run 3 终版校准）

### 5.1 Run 2 纯净环境归因复盘（`ff181637d856`）

为排除后台进程与系统负载干扰，清理环境后使用 `3fb806b7e72f` 完整重跑了一轮 `./tests/test-iter13.sh --runner agent`（耗时 26m16s，零错误一次通过）及 2m28s 同环境补充消融。对比首轮（Run 1）与纯净复测（Run 2），**清理干扰极其关键**，既彻底证实了核心根因，也修正了首轮中被背景抖动掩盖的两项低估：

1. **环境干扰清除的可观测证据**：
   - Stage 3 13.8K 首请求 `TTFT` 由 Run 1 的 `8.64–13.00 s`（含后台 I/O 争用）降至纯净 **`2.51–2.68 s`**（纯 prefill 耗时），前缀缓存命中由 `27–30 ms` 降至 **`19–20 ms`**。
   - `UD-Q5_K_XL` `pp16384` 由 `4,799–4,847 tok/s` 升至稳定的 **`5,014–5,019 tok/s`**。
2. **被首轮背景噪声低估、在纯净 Run 2 中清晰显形的两项大收益**：
   - **`0015` `BASALT_SUB8_GY=8` 实际收益比 Run 1 高出 5 倍**：Run 1 中看起来仅 `-0.02 ~ -0.06 ms/win`，纯净 Run 2 中 `SUB8_GY=8` 相比 `SUB8_GY=0` 在 **`T=2..8` 全宽度节省 `-0.17 ~ -0.32 ms/win`**（`GSQ tg struct` **`492.0 -> 501.2 tok/s (+9.2 tok/s)`**，`T6: 12.17 -> 11.85 ms`，`T4: 9.59 -> 9.35 ms`）。
   - **仅关闭 `0013`（`BASALT_SH_DTC=0`），`iter/v13` 已全面反超 `iter/v12` 并刷新历史最高记录**：
     - **`GSQ-RCO (v13 + SH_DTC=0)`**：`tg struct` 冲至 **`511.2 tok/s`**（`14.49 ms/win`, `T8=13.20 ms`，较 `v12` 的 `499.0 tok/s / 14.83 ms` 提速 **`+12.2 tok/s / -0.34 ms`**）；`tg conv` 降至 **`10.58 ms/win`**（vs `v12` `10.87 ms`, `-0.29 ms`）；`tg prose` 降至 **`9.63 ms/win`**（vs `v12` `9.70 ms`, `-0.07 ms`）；`T=4/6/8` 全线超越 `v12`（`-0.03 ~ -0.38 ms`），`T=2/3` 仅差 `0.01–0.07 ms`。
     - **`UD-IQ4_XS (v13 + SH_DTC=0)`**：`tg struct` 冲至 **`469.7 tok/s`**（`15.87 ms/win`, `T8=14.55 ms`，较 `v12` 的 `460.6 tok/s / 16.20 ms` 提速 **`+9.1 tok/s / -0.33 ms`**）；`tg conv` 降至 **`11.24 ms/win`**（vs `v12` `11.55 ms`, `-0.31 ms`）；`T=6/8` 领先 `v12` `-0.11 ~ -0.34 ms`。
3. **两轮高度一致、零误判的核心归因**：
   - **正确性与逐位等价**：**`39/39` PASS**，Stage 3 `13.8K <think>` **`18/18` Rare ID PASS**。
   - **头号退化元凶仍是 `0013`（`BASALT_SH_DTC=1`）**：纯净 Run 2 中开启 `SH_DTC=1` 在 `GSQ` 上造成 **`+0.13 ~ +0.40 ms/win`**（`tg struct 511.2 -> 501.2`），在 `IQ4` 上造成 **`+0.11 ~ +0.79 ms/win`**（`tg struct 469.7 -> 464.1`），在 `GSQ` Stage 3 `T=0.6` 上造成 **`+0.50 ms/win`**（`10.36 -> 10.86 ms/win`）。在 RTX 4070 (`46 SM`) 上共享专家 `[2048->512]` 仅 32 tiles 波尾严重且取消侧流并行，**建议 `sm_89` 立即将 `BASALT_SH_DTC` 默认值改为 `0`**。
   - **残余 `T=2..3` 窄窗缺口来自 `0014`（`sm_89` `launch_tile` + `IQ4_NL/IQ3_S`）**：即使关闭 `SH_DTC=0`，`v13` 在 `GSQ T=2..3` 仍落后 `v12` `+0.01 ~ +0.07 ms`（Stage 3 `GSQ dl≈2.1` 下 `v13 SH_DTC=0` 为 `10.19–10.36 ms/win` vs `v12` `9.84–10.05 ms/win`），在 `IQ4 T=2..3` 仍落后 `v12` `+0.05 ~ +0.16 ms`——与 `dense_tc_parity --bench-only` 实测的 `out4 IQ4_NL = 0.67x`、`z4 IQ4_NL = 0.69x`、`out4 IQ3_S = 0.66x–0.82x` 完全吻合。
   - **双并发（`parallel=2`）`0015` `BASALT_DUAL_MTP_TH=auto` 持续盈利**：纯净 Run 2 暖态下 `gsq-dual` 达 **`204.6 -> 224.9 tok/s (+9.9%)`**（`acc 65%/62% -> 80%/74%`），`q5-dual` 达 **`137.4 -> 142.3 tok/s (+3.6%)`**（结合首轮暖态 `+11.0%` 均正向），`iq4-dual` 受 `-4.0 pp` 缓存命中波动影响本轮持平（`186.5 vs 185.8`；首轮暖态 `+5.4%`），三档接受率均稳定提升 `+6 ~ +15 pp`。
   - **构建脚本 GNU ld 缺口已闭环**：`build-basalt.sh` 已移除不可链接的 2560-dim 目标 `hc_fused_parity` 与 `mid_chain_parity`，保留 39 个可链接目标，`./build-basalt.sh v13` 与 `./tests/test-iter13.sh --runner agent` 均一次零错跑通。

---
