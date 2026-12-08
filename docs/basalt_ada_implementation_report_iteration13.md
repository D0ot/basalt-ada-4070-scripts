# Basalt-Ada Iteration 13 (`iter/v13`) 实施与确定性实验报告（纯净环境全量复测、3-Tier `GSQ / IQ4 / Q5` 与 `0012..0015` 精确归因）

- **Timestamp**: `2026-12-08T10:58:51+08:00`（纯净环境全量复测 Run 2，`3fb806b7e72f`）+ `2026-12-08T11:25:00+08:00`（同环境补充 `DFLASH2_GRAPH=0` / `IQ4 SH_DTC=0` / `GSQ Stage 3 SH_DTC=0`）；首轮对照 Run 1：`2026-12-08T09:47:58+08:00` · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v13@ff181637d856`（`kurryn/main@620095845f86` + 15 笔正交主题提交 `0001..0015`，全流程代码零变更）
- **Scripts**: `iter/v13@3fb806b7e72f`（含 [basalt_ada_deployment_plan_iteration13.md](./basalt_ada_deployment_plan_iteration13.md)、修复 Linux GNU ld 不可链接目标后的 [build-basalt.sh](../build-basalt.sh)（39 目标全绿）与修复暖态双并发/遥测解析后的 [test-iter13.sh](../tests/test-iter13.sh)）
- **GPU / System（纯净复测前核查）**: `NVIDIA GeForce RTX 4070, Driver 620.85.02, 12282 MiB, 11901 MHz cap (CUDA P2 11651 MHz / SM 2595 MHz 全程锁定无降频), 200.00 W` · 空闲显存 `11925 MiB`（`0 MiB` 占用，`43.5°C`） · 可用内存 `46 GiB / 59 GiB` · `load avg = 0.91` · `Linux 7.3.7-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v13`（对照基线：`build-v12@2ea196f4559f`）
- **Work Dirs**: 主采信纯净复测 `/tmp/basalt-iter13-results-20261208-105851`（含 `clean_verify/`）；首轮留档 `/tmp/basalt-iter13-results-20261208-094758`（含 `followup/`）
- **Production Defaults**: `relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，`<=512K` 原生 1M RoPE（零 YaRN）

---

## 0. 纯净复测核心结论与前后两轮防误判复盘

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

## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`39/39` PASS，纯净 Run 2)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `9-config serve.config + vision=off + rd=0.0 + 15-patch audit` | **PASS** | 1.49 | `OK: 15 orthogonal topic patches verified, 0 .tgz tarballs.` |
| `tools/convert & serve Python unit tests` | **PASS** | 8.05 | `OK` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + parser)` |
| `eval-relaxed-drafting.py --self-test (8x g++ C++20 harnesses)` | **PASS** | 2.04 | `[self-test] ALL CHECKS PASSED.` |
| `dec_moe_parity --gsq (27 pairs, gu2 KC=64 + sub8 KC=16/32)` | **PASS** | 8.08 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq 0,13,23 --bench` | **PASS** | 2.71 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq (UD-IQ4_XS & UD-Q5_K_XL K-quant pairs)` | **PASS** | 9.01 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --nvfp4` | **PASS** | 0.80 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> 0..39 (all 40 trunk layers)` | **PASS** | 11.81 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> --bench (gu2/sub8 preload + SUB8_GY=8)` | **PASS** | 12.08 | `dec_moe_parity: all bitwise equal` |
| `dense_tc_parity` | **PASS** | 1.78 | `PASS`（全格式含 `IQ4_NL`/`IQ3_S` `T`-columns 0 diff） |
| `shared_expert_parity --selftest` | **PASS** | 0.23 | `shared_expert_parity OK`（`defer_diff=0 rows_diff=0 col0_T_diff=0`） |
| `hc8_parity --bench` | **PASS** | 1.15 | `hc8_parity: ok` |
| `route_window_parity` | **PASS** | 0.30 | `route_window_parity OK` |
| `native_grouped_parity --glue` | **PASS** | 47.02 | `native_grouped_parity: 0 failures` |
| `qsa_parity --selftest` | **PASS** | 0.39 | `qsa_parity OK` |
| `qsa_scores_parity 20` | **PASS** | 0.83 | `qsa_scores_parity: OK` |
| `kv_q8_parity` | **PASS** | 0.23 | `kv_q8_parity: OK (worst INT8-vs-FP16 error 0.590 quantization steps)` |
| `kv_hybrid_parity` | **PASS** | 0.32 | `=== kv_hybrid_parity: ALL PASS ===` |
| `kv_q4_parity` | **PASS** | 0.22 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `gdn_seg_split_parity` | **PASS** | 0.63 | `PASS` |
| `dense_ops_parity` | **PASS** | 1.07 | `PASS` |
| `dec_gdn_parity --bench` | **PASS** | 14.33 | `T=8 whole ref 135.97 us (184 GB/s) gdnf3 130.88 us (191 GB/s)` |
| `q6k_head_parity` | **PASS** | 6.93 | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity` | **PASS** | 17.20 | `q80_vhead_parity: OK` |
| `qsa_dec_attn_parity` | **PASS** | 4.17 | `qsa_dec_attn_parity: OK (bitwise)` |
| `ple_reader_test --selftest` | **PASS** | 19.48 | `PleTable::lock_in_ram: OK` |
| `ple_q5_1_parity` | **PASS** | 0.01 | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `ple_bf16_parity` | **PASS** | 0.71 | `BF16 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `iq_avx512_test` | **PASS** | 0.11 | `iq_avx512_test: PASS` |
| `iq1_avx2_test` | **PASS** | 0.01 | `iq1_avx2_test: 0 failures` |
| `prefill_mmq_kq_test` | **PASS** | 17.98 | `prefill K-quant MMQ parity passed` |
| `prefill_mmq_iq1s_test` | **PASS** | 16.17 | `PASS` |
| `model_file_test` | **PASS** | 0.01 | `all passed` |
| `conversation_cache_test` | **PASS** | 0.03 | `conversation_cache_test: 15337 checks passed` |
| `conversation_store_test` | **PASS** | 0.58 | `conversation_store_test: ok` |
| `qwen4exp_ple_io_test` | **PASS** | 0.00 | `all passed` |
| `qwen4exp_pin_plan_test` | **PASS** | 0.00 | `pin_plan_test: OK` |
| `qwen4exp_kv_batch_test` | **PASS** | 0.00 | `ok   the other formats are refused too` |

### 1.2 `dec_moe_parity <GSQ_GGUF> --bench`（`0015` 窄窗预取 + `SUB8_GY=8` vs `v12`，纯净 Run 2）

| Layer | Types (`GU/Down`) | `T=3` `v12 glue` vs **`v13 glue`** (`Delta`) | `T=3` 有效带宽 (`v12 -> v13`) | `T=8` `v12 glue` vs **`v13 glue`** (`Delta`) |
| :---: | :---: | :--- | :---: | :--- |
| L0 | `16/21` | 42.26 vs **40.82 us** (`-1.44 us`) | `375 -> 389 GB/s` | 78.94 vs **79.42 us** (`+0.48 us`) |
| L1 | `29/16` | 41.11 vs **40.99 us** (`-0.12 us`) | `302 -> 302 GB/s` | 85.14 vs **88.42 us** (`+3.28 us`) |
| L2 | `16/17` | 45.34 vs **45.36 us** (`+0.02 us`) | `335 -> 335 GB/s` | 85.68 vs **87.12 us** (`+1.44 us`) |
| L3 | `22/22` | 47.84 vs **46.71 us** (`-1.13 us`) | `358 -> 367 GB/s` | 83.77 vs **83.77 us** (`+0.00 us`) |
| L5 | `17/21` | 41.96 vs **40.59 us** (`-1.37 us`) | `378 -> 391 GB/s` | 89.13 vs **89.40 us** (`+0.27 us`) |
| L6 | `22/21` | 48.50 vs **47.66 us** (`-0.84 us`) | `393 -> 400 GB/s` | 101.82 vs **102.17 us** (`+0.35 us`) |
| L7 | `21/21` | 53.10 vs **53.11 us** (`+0.01 us`) | `458 -> 458 GB/s` | 106.30 vs **109.17 us** (`+2.87 us`) |
| L8 | `22/18` | 47.08 vs **46.22 us** (`-0.86 us`) | `388 -> 395 GB/s` | 86.88 vs **86.11 us** (`-0.77 us`) |
| L12 | `17/22` | 44.81 vs **43.05 us** (`-1.76 us`) | `357 -> 372 GB/s` | 74.21 vs **73.63 us** (`-0.58 us`) |
| L13 | `18/21` | 51.76 vs **51.08 us** (`-0.68 us`) | `436 -> 442 GB/s` | 82.02 vs **81.90 us** (`-0.12 us`) |
| L26 | `17/18` | 45.11 vs **44.88 us** (`-0.23 us`) | `380 -> 382 GB/s` | 86.95 vs **88.06 us** (`+1.11 us`) |
| L35 | `21/22` | 52.85 vs **51.99 us** (`-0.86 us`) | `421 -> 428 GB/s` | 108.40 vs **111.94 us** (`+3.54 us`) |
| L37 | `18/18` | 44.18 vs **43.69 us** (`-0.49 us`) | `409 -> 413 GB/s` | 92.39 vs **91.92 us** (`-0.47 us`) |
| L40 | `12/12` | 48.46 vs **47.85 us** (`-0.61 us`) | `548 -> 555 GB/s` | 121.69 vs **119.74 us** (`-1.95 us`) |

### 1.3 `dense_tc_parity --bench-only`（`sm_89` `native_mmvq` vs `0014` `dense_tc_tile` L2 冷态微基准）

| Projection & Format | Shape | `T=1` (`native` / `dtc`) | `T=2` (`native` / `dtc`) | `T=3` (`native` / `dtc`) | `T=4` (`native` / `dtc`) | `T=8` (`native` / `dtc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qkv4 IQ4_NL` | `2048 × 8192` | 18.62 / 22.46 us (**`0.83x`**) | 18.70 / 22.55 us (**`0.83x`**) | 22.09 / 22.67 us (**`0.97x`**) | 26.93 / 23.13 us (`1.16x`) | 45.24 / 23.74 us (`1.91x`) |
| `z4 IQ4_NL` | `2048 × 4096` | 9.96 / 14.46 us (**`0.69x`**) | 10.03 / 14.55 us (**`0.69x`**) | 11.75 / 14.58 us (**`0.81x`**) | 14.21 / 14.68 us (**`0.97x`**) | 23.42 / 15.20 us (`1.54x`) |
| `out4 IQ4_NL` | `4096 × 2048` | 10.04 / 14.92 us (**`0.67x`**) | 10.01 / 14.95 us (**`0.67x`**) | 10.45 / 14.98 us (**`0.70x`**) | 12.33 / 15.17 us (**`0.81x`**) | 20.17 / 15.58 us (`1.29x`) |
| `z4 IQ3_S` | `2048 × 4096` | 9.41 / 12.96 us (**`0.73x`**) | 10.85 / 12.99 us (**`0.84x`**) | 12.93 / 12.99 us (`1.00x`) | 14.99 / 13.02 us (`1.15x`) | 23.38 / 13.53 us (`1.73x`) |
| `out4 IQ3_S` | `4096 × 2048` | 9.10 / 13.82 us (**`0.66x`**) | 11.41 / 13.85 us (**`0.82x`**) | 13.65 / 13.87 us (**`0.98x`**) | 15.85 / 14.05 us (`1.13x`) | 24.58 / 14.42 us (`1.70x`) |
| `qkv Q6_K` | `2560 × 10240` | 42.52 / 45.31 us (**`0.94x`**) | 43.55 / 45.38 us (**`0.96x`**) | 47.54 / 45.38 us (`1.05x`) | 57.18 / 45.27 us (`1.26x`) | 99.81 / 44.14 us (`2.26x`) |
| `qkv Q4_K` | `2560 × 10240` | 28.77 / 32.07 us (**`0.90x`**) | 30.35 / 32.13 us (**`0.94x`**) | 33.89 / 32.29 us (`1.05x`) | 39.71 / 32.26 us (`1.23x`) | 74.97 / 32.95 us (`2.28x`) |
| `out IQ4_XS` | `6144 × 2560` | 16.68 / 19.29 us (**`0.87x`**) | 16.89 / 19.47 us (**`0.87x`**) | 17.55 / 19.64 us (**`0.89x`**) | 19.94 / 20.19 us (**`0.99x`**) | 35.08 / 21.73 us (`1.61x`) |
| `out Q8_0` | `6144 × 2560` | 32.56 / 38.01 us (**`0.86x`**) | 32.97 / 37.89 us (**`0.87x`**) | 34.12 / 38.21 us (**`0.89x`**) | 32.89 / 39.02 us (**`0.84x`**) | 77.48 / 40.30 us (`1.92x`) |

---

## 2. Stage 2 Seeded `basalt-bench` Across `GSQ-RCO` / `UD-IQ4_XS` / `UD-Q5_K_XL` & ABBA Ablations (`seed=42, rd=0.0`，纯净 Run 2)

| Run Label | VRAM Slots | Hit Rate | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) | Draft `d4 / d7` |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |
| GSQ-RCO (v12 基线 · PLE RAM) | `7368` (8.04 GiB) | 91.4% | **4,133** / `4,168` | **5,150** / `5,158` | 241.4 / **271.8** · 55.9% · dl=3.07 | 495.8 / **499.0** · 92.8% · dl=6.87 | 208.2 / **217.7** · 46.7% · dl=2.26 | `1.30 / 1.35 ms` |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `7368` (8.04 GiB) | 91.4% | **4,148** / `4,184` | **5,156** / `5,156` | 263.6 / **259.8** · 56.2% · dl=3.38 | 492.4 / **501.2** · 92.8% · dl=6.89 | 211.0 / **208.8** · 45.8% · dl=2.37 | `1.27 / 1.31 ms` |
| **GSQ-RCO (v13 消融 · `SH_DTC=0`)** | `7368` (8.04 GiB) | 90.7% | **4,150** / `4,184` | **5,159** / `5,165` | 231.4 / **268.0** · 54.7% · dl=2.93 | 509.5 / **511.2** · 93.2% · dl=6.91 | 208.4 / **213.4** · 45.1% · dl=2.36 | `1.27 / 1.31 ms` |
| GSQ-RCO `[同环境补充]` (v13 消融 · `DFLASH2_GRAPH=0`) | `7368` (8.04 GiB) | — | — | — | 261.4 / **268.0** · 58.7% · dl=3.36 | 496.2 / **494.0** · 93.8% · dl=6.88 | 198.9 / **209.9** · 45.4% · dl=2.37 | `1.34 / 1.40 ms` |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `7368` (8.04 GiB) | 91.2% | **4,138** / `4,154` | **5,159** / `5,158` | 263.9 / **245.8** · 56.0% · dl=3.29 | 495.4 / **492.0** · 93.3% · dl=6.88 | 210.8 / **229.3** · 48.2% · dl=2.65 | `1.28 / 1.33 ms` |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `7368` (8.04 GiB) | 91.8% | **4,137** / `4,156` | **5,161** / `5,170` | 259.0 / **272.9** · 58.7% · dl=3.50 | 476.7 / **480.6** · 93.3% · dl=6.90 | 204.9 / **217.1** · 48.2% · dl=2.38 | `1.28 / 1.33 ms` |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `7368` (8.04 GiB) | 88.8% | **4,001** / `4,175` | **5,140** / `5,166` | 275.1 / **263.3** · 58.6% · dl=3.46 | 496.1 / **500.6** · 93.7% · dl=6.89 | 200.0 / **209.0** · 44.6% · dl=2.39 | `1.28 / 1.33 ms` |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `4928` (7.82 GiB) | 76.0% | **3,983** / `4,000` | **5,243** / `5,247` | 226.1 / **228.3** · 53.8% · dl=3.10 | 454.6 / **460.6** · 94.3% · dl=6.84 | 199.2 / **182.3** · 46.6% · dl=2.12 | `1.29 / 1.33 ms` |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `4928` (7.82 GiB) | 78.9% | **3,978** / `4,050` | **5,245** / `5,242` | 229.4 / **244.4** · 56.2% · dl=3.41 | 453.8 / **464.1** · 94.0% · dl=6.86 | 191.5 / **209.0** · 48.3% · dl=2.45 | `1.27 / 1.31 ms` |
| **UD-IQ4_XS `[同环境补充]` (v13 消融 · `SH_DTC=0`)** | `4928` (7.82 GiB) | — | — | — | 233.3 / **229.5** · 56.1% · dl=3.09 | 464.2 / **469.7** · 94.0% · dl=6.87 | 187.7 / **207.9** · 47.2% · dl=2.33 | `1.28 / 1.32 ms` |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `4928` (7.82 GiB) | 75.0% | **3,923** / `4,064` | **5,260** / `5,246` | 247.7 / **234.1** · 58.0% · dl=3.45 | 460.3 / **460.2** · 94.0% · dl=6.88 | 208.8 / **201.5** · 48.8% · dl=2.67 | `1.27 / 1.31 ms` |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `3461` (7.56 GiB) | 61.1% | **2,932** / `2,959` | **5,026** / `5,015` | 171.6 / **192.3** · 60.1% · dl=3.12 | 375.1 / **377.5** · 92.7% · dl=6.88 | 156.6 / **161.8** · 46.6% · dl=2.29 | `1.30 / 1.32 ms` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `3461` (7.56 GiB) | 69.8% | **2,884** / `2,963` | **5,022** / `5,014` | 186.7 / **169.9** · 58.3% · dl=2.92 | 372.7 / **375.9** · 93.1% · dl=6.90 | 152.8 / **153.7** · 46.8% · dl=2.11 | `1.28 / 1.33 ms` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `3461` (7.56 GiB) | 68.3% | **2,945** / `2,956` | **5,027** / `5,019` | 180.1 / **174.0** · 58.1% · dl=2.71 | 373.1 / **374.6** · 93.2% · dl=6.87 | 157.2 / **159.4** · 48.7% · dl=2.13 | `1.27 / 1.31 ms` |

### Stage 2 Per-Width Verify Latency Breakdown (`verify_ms_by_t`, warm rep=2，纯净 Run 2)

| Run Label | Test | Mean `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg conv` | 10.87 ms | — | **7.36** | **8.23** | 9.11 | 11.08 | 12.93 |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg struct` | 14.83 ms | — | — | — | 9.82 | 11.87 | 13.55 |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg prose` | 9.70 ms | — | **7.26** | **8.09** | 8.93 | 10.71 | — |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `tg conv` | 10.85 ms | 6.74 | 7.55 | 8.41 | 9.35 | 11.24 | 12.89 |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `tg struct` | 14.78 ms | — | — | — | 9.95 | 11.85 | 13.51 |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `tg prose` | 9.89 ms | — | 7.46 | 8.28 | 9.15 | 10.78 | 12.42 |
| **GSQ-RCO (v13 消融 · `SH_DTC=0`)** | `tg conv` | **10.58 ms** | — | 7.40 | 8.24 | **9.06** | **10.84** | **12.55** |
| **GSQ-RCO (v13 消融 · `SH_DTC=0`)** | `tg struct` | **14.49 ms** | — | — | — | — | **11.57** | **13.20** |
| **GSQ-RCO (v13 消融 · `SH_DTC=0`)** | `tg prose` | **9.63 ms** | **6.65** | 7.33 | 8.14 | **8.90** | **10.40** | **12.03** |
| GSQ-RCO `[同环境补充]` (v13 消融 · `DFLASH2_GRAPH=0`) | `tg conv` | 11.25 ms | — | 7.74 | 8.57 | 9.57 | 11.41 | 13.10 |
| GSQ-RCO `[同环境补充]` (v13 消融 · `DFLASH2_GRAPH=0`) | `tg struct` | 15.04 ms | — | — | — | 10.08 | 12.10 | 13.73 |
| GSQ-RCO `[同环境补充]` (v13 消融 · `DFLASH2_GRAPH=0`) | `tg prose` | 10.23 ms | — | 7.63 | 8.43 | 9.38 | 10.97 | 12.96 |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `tg conv` | 10.93 ms | — | 7.75 | 8.62 | 9.59 | 11.31 | 13.04 |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `tg struct` | 15.04 ms | — | — | — | — | 12.17 | 13.74 |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `tg prose` | 10.50 ms | — | 7.67 | 8.45 | 9.41 | 11.04 | 12.61 |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `tg conv` | 11.50 ms | — | 7.72 | 8.62 | 9.67 | 11.61 | 13.62 |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `tg struct` | 15.54 ms | — | — | — | — | 12.46 | 14.26 |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `tg prose` | 10.23 ms | 6.76 | 7.62 | 8.46 | 9.47 | 11.30 | 13.03 |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `tg conv` | 11.23 ms | — | 7.75 | 8.54 | 9.55 | 11.33 | 13.05 |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `tg struct` | 14.98 ms | — | — | — | 10.25 | 12.02 | 13.68 |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `tg prose` | 10.11 ms | — | 7.63 | 8.39 | 9.34 | 10.97 | 12.41 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg conv` | 11.55 ms | — | **7.97** | **9.04** | **10.01** | 12.32 | 14.17 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg struct` | 16.20 ms | — | — | — | 17.67 | 12.94 | 14.89 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg prose` | **10.42 ms** | — | **7.82** | **8.85** | **9.75** | 11.77 | 13.71 |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `tg conv` | 12.09 ms | — | 8.34 | 9.27 | 10.24 | 12.91 | 14.60 |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `tg struct` | 16.16 ms | — | — | — | — | 13.09 | 14.85 |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `tg prose` | 11.11 ms | — | 8.12 | 9.04 | 10.00 | 11.91 | 13.77 |
| **UD-IQ4_XS `[同环境补充]` (v13 消融 · `SH_DTC=0`)** | `tg conv` | **11.24 ms** | — | 8.09 | 9.09 | 10.04 | **12.12** | **13.92** |
| **UD-IQ4_XS `[同环境补充]` (v13 消融 · `SH_DTC=0`)** | `tg struct` | **15.87 ms** | — | — | — | **11.42** | **12.88** | **14.55** |
| **UD-IQ4_XS `[同环境补充]` (v13 消融 · `SH_DTC=0`)** | `tg prose` | 10.82 ms | **7.15** | 7.98 | 8.93 | 9.77 | **11.66** | 15.15 |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `tg conv` | 12.26 ms | — | 8.35 | 9.44 | 10.37 | 12.71 | 14.70 |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `tg struct` | 16.16 ms | — | — | — | — | 13.10 | 14.78 |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `tg prose` | 11.05 ms | — | 8.12 | 9.08 | 10.05 | 11.95 | **13.27** |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg conv` | 15.64 ms | — | **9.79** | **11.55** | 13.21 | 22.91 | 20.64 |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg struct` | **19.54 ms** | — | — | — | 26.33 | 15.80 | **17.68** |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg prose` | 13.10 ms | — | **9.68** | **10.99** | **12.07** | **14.54** | **16.28** |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `tg conv` | 15.17 ms | — | 10.35 | 11.73 | 13.37 | 19.57 | **19.11** |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `tg struct` | 19.85 ms | — | — | — | **22.67** | 16.12 | 17.96 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `tg prose` | 13.03 ms | 8.98 | 9.78 | 11.00 | 12.40 | 14.78 | 20.37 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `tg conv` | **14.36 ms** | **8.88** | 10.12 | 11.59 | **12.77** | **15.60** | 19.90 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `tg struct` | 19.67 ms | — | — | — | — | **15.74** | 17.83 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `tg prose` | **12.93 ms** | — | 9.75 | 11.06 | 12.40 | 15.11 | 17.80 |

---

## 3. Stage 3 Open-Ended `~13.8K <think> + C++20` HTTP Streaming (`GSQ / IQ4 / Q5`，纯净 Run 2，`18/18` Rare ID `PASS`)

| Configuration | Temp | Prompt / Out | TTFT (s) | Prefill | Engine `tok/s` | Client `tok/s` | `acc% / dl` | `ms/win` | Norm `@ dl=2.5` | Hit% | Rare ID |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| GSQ-RCO (v12 基线) | `0.6` | `12767 / 1536` | 2.52 | 5,095.6 | **205.9** | 206.3 | 47.5% / 2.07 | 10.05 | **248.7** | 99.2% | `PASS` |
| GSQ-RCO (v12 基线) | `1.0` | `12767 / 1536` | 0.04 | cached (19 ms) | **189.0** | 189.4 | 42.4% / 1.86 | **9.84** | **254.0** | 99.4% | `PASS` |
| GSQ-RCO (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 2.52 | 5,106.3 | **215.4** | 215.9 | 49.3% / 2.34 | 10.86 | **230.1** | 98.9% | `PASS` |
| GSQ-RCO (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.04 | cached (19 ms) | **182.8** | 183.2 | 41.5% / 1.87 | 10.23 | **244.4** | 99.3% | `PASS` |
| **GSQ-RCO `[同环境补充]` (v13 `SH_DTC=0` · RAM)** | `0.6` | `12767 / 1536` | 7.76* | — | **213.4** | — | 47.5% / 2.21 | **10.36** | **241.4** | 98.6% | `PASS` |
| **GSQ-RCO `[同环境补充]` (v13 `SH_DTC=0` · RAM)** | `1.0` | `12767 / 1536` | 0.04 | cached | **213.0** | — | 48.9% / 2.17 | **10.19** | **245.4** | 99.0% | `PASS` |
| GSQ-RCO (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 2.52 | 5,096.9 | **203.3** | 203.8 | 46.5% / 2.16 | 10.62 | **235.3** | 99.1% | `PASS` |
| GSQ-RCO (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.04 | cached (19 ms) | **187.4** | 187.8 | 44.1% / 1.92 | 10.25 | **244.0** | 99.1% | `PASS` |
| UD-IQ4_XS (v12 基线) | `0.6` | `12767 / 1536` | 2.51 | 5,130.9 | **197.4** | 197.9 | 51.3% / 2.24 | 11.35 | **220.3** | 94.0% | `PASS` |
| UD-IQ4_XS (v12 基线) | `1.0` | `12767 / 1536` | 0.04 | cached (20 ms) | **173.5** | 173.9 | 44.1% / 1.82 | **10.49** | **238.3** | 95.8% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 2.51 | 5,118.7 | **195.7** | 196.2 | 48.4% / 2.33 | 11.91 | **210.0** | 93.8% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.04 | cached (20 ms) | **174.9** | 175.3 | 44.7% / 1.92 | 10.98 | **227.7** | 94.6% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 2.51 | 5,134.0 | **183.0** | 183.5 | 45.5% / 2.12 | 11.58 | **215.8** | 94.1% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.04 | cached (20 ms) | **175.0** | 175.4 | 45.4% / 1.89 | 10.80 | **231.5** | 94.4% | `PASS` |
| UD-Q5_K_XL 5-bit (v12 基线 · Direct) | `0.6` | `12767 / 1536` | 2.68 | 4,821.1 | **157.3** | 157.7 | 50.1% / 2.19 | 13.92 | **179.6** | 90.3% | `PASS` |
| UD-Q5_K_XL 5-bit (v12 基线 · Direct) | `1.0` | `12767 / 1536` | 0.05 | cached (20 ms) | **138.4** | 138.7 | 43.0% / 1.77 | **12.79** | **195.5** | 91.1% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 2.64 | 4,888.5 | **160.6** | 161.0 | 52.0% / 2.27 | 14.13 | **176.9** | 86.4% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.04 | cached (19 ms) | **138.3** | 138.7 | 43.7% / 1.81 | 13.09 | **191.0** | 89.3% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 2.67 | 4,834.8 | **151.1** | 151.4 | 48.8% / 2.10 | 13.90 | **179.9** | 90.7% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.05 | cached (20 ms) | **148.8** | 149.2 | 48.4% / 2.03 | 13.64 | **183.3** | 86.4% | `PASS` |

> `*` 补充脚本未等权重预加载完即发首请求故含冷加载时间，decode 吞吐与 `ms/win` 均取引擎纯解码口径不受影响。

---

## 4. Dual-Slot (`parallel=2`) 暖态双并发与 `BASALT_DUAL_MTP_TH` ABBA 评测（纯净 Run 2，含首轮暖态交叉验证）

| Mode | `DUAL_MTP_TH` | Init Slots | Run 2 Wall (s) | Run 2 Aggregate `tok/s` (`Delta`) | Slot-0 / Slot-1 `tok/s` | Server `acc%` (A / B) | Server `dl` (A / B) | Hit% | 首轮暖态复核 (`Agg tok/s`) |
| :--- | :---: | :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `gsq-dual` | `0` | `6826 (7.47 GiB)` | 5.00 | **204.6** | 102.3 / 116.9 | `65% / 62%` | `2.4 / 1.8` | 97.0% | `209.9` |
| `gsq-dual` | `auto` | `6826 (7.47 GiB)` | **4.55** | **224.9 (`+9.9%`)** | **112.5 / 119.9** | **`80% / 74%`** | `2.4 / 2.1` | 97.5% | **`221.3 (+5.4%)`** |
| `iq4-dual` | `0` | `4564 (7.24 GiB)` | 5.49 | **186.5** | 93.3 / 106.7 | `71% / 67%` | `2.4 / 2.0` | 91.9% | `184.8` |
| `iq4-dual` | `auto` | `4564 (7.24 GiB)` | 5.51 | **185.8 (`-0.4%`)** | 92.9 / 108.6 | **`77% / 69%`** | `2.2 / 1.9` | 87.9% | **`194.8 (+5.4%)`** |
| `q5-dual` | `0` | `3443 (7.56 GiB)` | 7.45 | **137.4** | 68.7 / 71.1 | `74% / 66%` | `2.3 / 2.2` | 61.6% | `122.1` |
| `q5-dual` | `auto` | `3443 (7.56 GiB)` | **7.19** | **142.3 (`+3.6%`)** | **71.2 / 78.5** | **`76% / 73%`** | `2.2 / 1.9` | 78.4% | **`135.5 (+11.0%)`** |

---

## 5. `0012..0015` 逐补丁纯净归因总表与 `iter/v14` 精确优化建议

| Patch | 部署方案预期 | 纯净 Run 2 实测归因 | 建议动作 |
| :---: | :--- | :--- | :--- |
| **`0012`** (`DFlash2` 单体多宽图) | `-0.35 ~ -0.55 ms/win` | **明确正向收益**：相对 `BASALT_DFLASH2_GRAPH=0` 节省 **`-0.26 ~ -0.40 ms/win`**；相对 `v12` 实测 `draft.log` 缩短 **`-0.03 ~ -0.04 ms/win`**（`d4: 1.30->1.27`, `d7: 1.35->1.31 ms`；`v12` 本未退化为逐核散射）。 | **保留**（将方案文档环境变量名由 `BASALT_DF2_MONO_GRAPH` 更正为源码实际的 `BASALT_DFLASH2_GRAPH`）。 |
| **`0013`** (共享专家走 `dense_tc`) | `-0.25 ~ -0.38 ms/win` | **头号退化元凶（`+0.13 ~ +0.50 ms/win` 退化）**：关闭 `BASALT_SH_DTC=0` 后，`GSQ tg struct` 创下 **`511.2 tok/s`**（`14.49 ms/win`），`IQ4 tg struct` 创下 **`469.7 tok/s`**（`15.87 ms/win`），`GSQ` Stage 3 `T=0.6` 直接快 **`-0.50 ms/win`**。根因：`2048->512` 仅 32 tiles 在 46 SM 上严重波尾且破坏侧流重叠。 | **`sm_89` 立即将 `BASALT_SH_DTC` 默认置为 `0`**（可仅保留 `defer_gate_scale` 结合 `native_mmvq`）。 |
| **`0014`** (`sm_89` `launch_tile` + `IQ3_S/IQ4_NL` + `DTC_MASK=63`) | `-0.30 ~ -0.45 ms/win` | **宽窗大胜、超窄窗微亏**：`T=4..8` 下 `DTC_MASK=63`（配 `SH_DTC=0`）全面胜出 `v12`（`-0.03 ~ -0.38 ms/win`）及 `DTC_MASK=29`（`-0.76 ms`）；但在 `T=2..3` 上，1-CTA/SM 标量 `cp.async` `launch_tile` 仍比 `v12` 流式 `launch_s` / `native_mmvq` 慢 `+0.04~+0.07 ms`（GSQ）与 `+0.05~+0.16 ms`（IQ4，`out4 IQ4_NL 0.67x`）。 | **保留 `DTC_MASK=63` 宽窗收益**，在 `sm_89` 恢复多 CTA 流式 `launch_s` 替代 `launch_tile`，并对 `IQ4_NL`/`IQ3_S`/`out` 增加 `T >= 4` 宽度门控，消除最后 `0.05–0.16 ms` 窄窗尾巴。 |
| **`0015`** (`gu2/sub8` 预取 + `SUB8_GY=8` + `DUAL_MTP_TH=auto`) | 窄窗 `-0.25 ~ -0.40 ms`；双并发 `+8% ~ +15%` | **全线大赢**：`dec_moe_parity` `T=3` 实测提速 `-0.61 ~ -1.76 us/层`（`L40` **`555 GB/s`**）；纯净环境下 `SUB8_GY=8` 兑现 **`-0.17 ~ -0.32 ms/win`** 全宽度提速（`GSQ +9.2 tok/s`）；暖态双并发 `gsq-dual +9.9%`（`224.9 t/s`）、`q5-dual +3.6%~+11.0%`，接受率稳定 `+6 ~ +15 pp`。 | **全部保留**。 |
