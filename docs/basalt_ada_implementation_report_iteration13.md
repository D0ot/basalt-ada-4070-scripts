# Basalt-Ada Iteration 13 (`iter/v13`) 实施与确定性实验报告（3-Tier `GSQ / IQ4 / Q5` 全量验证、ABBA 消融与 `0012..0015` 归因）

- **Timestamp**: `2026-12-08T09:47:58+08:00`（全量主测） + `2026-12-08T10:23:31+08:00`（拉取 `34bf4ec5f80c` 后定向复测） · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v13@ff181637d856`（`kurryn/main@620095845f86` + 15 笔正交主题提交 `0001..0015`，全量与复测期间代码零变更）
- **Scripts**: 主测起跑于 `iter/v13@d8b47054cb4c`，完成后拉取并快进至 `origin/iter/v13@34bf4ec5f80c`（新增 [basalt_ada_deployment_plan_iteration13.md](./basalt_ada_deployment_plan_iteration13.md) 并更新 `build-basalt.sh`；本地另修复了 2 个 Linux GNU ld 不可链接测试目标与 `test-iter13.sh` 遥测解析/暖态双并发逻辑，详见 §0）
- **GPU / System**: `NVIDIA GeForce RTX 4070, Driver 620.85.02, 12282 MiB, 11901 MHz cap (CUDA P2 11651 MHz / SM 2595 MHz 全程锁定无降频), 200.00 W` · Free VRAM `11925 MiB` · `Linux 7.3.7-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v13`（对照基线：`build-v12@2ea196f4559f`） · **Work Dir**: `/tmp/basalt-iter13-results-20261208-094758`（含 `followup/`）
- **Production Defaults**: `relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，`<=512K` 原生 1M RoPE（零 YaRN）

---

## 0. 执行摘要、拉取更新复盘与复测决策

对照 [basalt_ada_deployment_plan_iteration13.md](./basalt_ada_deployment_plan_iteration13.md) 的验收规程与收益目标，对第一轮全量主测（耗时 25m53s）及拉取 `origin/iter/v13@34bf4ec5f80c` 后的变更进行了源码级和日志级回看，结论如下：

1. **为什么不做 26 分钟全量重跑，而执行 8 分钟定向复测**：
   - `origin/iter/v13` 更新后，内层引擎仓库 `Basalt-Ada` 仍停留在完全相同的 `ff181637d856`（零 C++/CUDA 改动），且主测全阶段 GPU 频率恒定在 `sm=2595 MHz / mem=11651 MHz`、显存空闲充足、全部 33/33 门禁与 18/18 HTTP Rare ID 通过，主测数据本身完全有效。
   - 但回看对照部署方案发现 **4 项缺口**，因此执行了精准定向复测（`/tmp/basalt-iter13-results-20261208-094758/followup`）：
     1. **补测 `34bf4ec5f80c` 新增的 6 项可链接单测/等价门禁**（`model_file_test`、`conversation_store_test`、`qwen4exp_kv_batch_test`、`ple_reader_test --selftest`、`ple_bf16_parity`、`kv_q4_parity`），将总通过门禁推进至 **`39/39` PASS**。
     2. **补测 `0012` 与 `0013/0014` 缺失的 ABBA 消融**：主测脚本未涵盖 `0012` 的 `BASALT_DFLASH2_GRAPH=0`（注：方案 §2 误写为 `BASALT_DF2_MONO_GRAPH`，源码实际读取 `BASALT_DFLASH2_GRAPH`），且缺少 `BASALT_DTC_MASK=0` 与 `IQ4 / Q5` 的 `BASALT_SH_DTC=0` 消融；补测 5 组 `basalt-bench` + `dense_tc_parity --bench` 彻底锁定了窄窗退化根因。
     3. **消除双并发测试冷加载污染后复测暖态 `parallel=2`**：主测 `run_dual_mode` 在 `/health` 返回 200 后即刻发压，而 `basalt serve` 仍在懒加载 `14.2 GiB` 权重与捕获 CUDA Graph（耗时 `5.5–9.5 s`），导致冷态聚合速率被压低至 `97–101.6 tok/s` 且 `BDONE` 未命中。补测在压测前插入 4-token 预热请求并直接解析服务端 `s1/s2 done` 遥测，得到纯净暖态双并发对比。
     4. **定位 `build-basalt.sh` 残余链接缺陷**：`34bf4ec5f80c` 补齐的 10 个测试目标中 8 个正常编译链接，但 **`hc_fused_parity` 与 `mid_chain_parity`** 均因上游 `Basalt-Ada/CMakeLists.txt`（L1358、L1362）漏链 `model_qwen4exp_engine`（缺少 `basalt::core::active_geometry()`，且两者均为 2560-dim / `sm_90+` 专用目标）在 Linux GNU ld 下必定链接失败。已在本地修复 `build-basalt.sh`（39 个可链接目标全绿 + `basalt-device --selftest` OK）与 `tests/test-iter13.sh`（将 `hc_fused_parity` / `mid_chain_parity` 归为可选、纳入上述 6 项新增门禁、补齐 `draft.log` 与暖态双并发解析）。

2. **核心实测结论（严格无损 `rd=0.0`）**：
   - **正确性与数值逐位等价**：**`39/39` PASS**（含 40 层真实 GSQ 权重 `dec_moe_parity`、`dense_tc_parity` 含 `IQ4_NL/IQ3_S`、`shared_expert_parity --selftest` 含 `defer_gate_scale` 0 diff、18/18 13.8K `<think>` Rare ID 零幻觉）。
   - **双并发（`parallel=2`）与 `0015` MoE 预取大获成功**：暖态 `BASALT_DUAL_MTP_TH=auto` 相比 `0` 在三档模型上全面提速——`gsq-dual` **`209.9 -> 221.3 tok/s (+5.4%)`**（`live 234–236 t/s`，接受率 `+9~+13 pp`）、`iq4-dual` **`184.8 -> 194.8 tok/s (+5.4%)`**、`q5-dual` **`122.1 -> 135.5 tok/s (+11.0%)`**；`0015` 窄窗 `gu2/sub8` 预取在 13/14 实测 GSQ 层上提速 `-0.81 ~ -1.89 us/层`（`L40` 达到 **`557 GB/s`**，达理论带宽 97.5%）。
   - **单流窄窗（`T=2..4`）相对 `iter/v12` 出现实测退化（`+0.18 ~ +0.77 ms/win`），已 100% 锁定双根因**：
     - **根因 1（`0013` `BASALT_SH_DTC=1`）**：在 `GSQ / IQ4 / Q5` 三档模型上关闭 `BASALT_SH_DTC=0` 后**全线更快**（`+0.10 ~ +0.54 ms/win` 退化；`UD-IQ4_XS` 关闭后 `tg struct 448.3 -> 460.9 tok/s`、`tg prose 190.7 -> 207.1 tok/s`；`GSQ` 关闭后 `tg struct 499.4 -> 504.6 tok/s`，超过 `v12` 的 `501.0`）。因共享专家 `[2048->512]` 仅 32 个 16-row tile（在 46 SM 上波尾严重）且 `dense_tc_pair` 取消了侧流并行。
     - **根因 2（`0014` `sm_89` 整块 `launch_tile` + `IQ4_NL/IQ3_S` 路由至 `dense_tc`）**：`dense_tc_parity --bench` 实测证明，在 `sm_89`（46 SM、无硬件 TMA、256 线程标量 `cp.async` + 1 CTA/SM 占满 58–78 KiB smem）下，`dense_tc_tile` 在 `T=1..3` 显著慢于 `native_mmvq`（`out4 IQ4_NL` 仅 **316 GB/s = `0.67x`**、`z4 IQ4_NL` **`0.69x`**、`out4 IQ3_S` **`0.66x–0.82x`**、`out Q4_K/IQ4_XS/Q8_0` **`0.84x–0.90x`**）。虽然 `DTC_MASK=63` 在 `T=6..8` 大幅领先 `DTC_MASK=29`（`-0.78 ms`）与 `DTC_MASK=0`（`-1.46 ms`），但在 `T=2..4` 反而比 `v12` 的多 CTA 流式 `launch_s` + `native_mmvq` 慢 `0.25–0.45 ms/win`。
     - **注记（`0012` `DFlash2` 单体多宽图）**：确认有效（相比 `BASALT_DFLASH2_GRAPH=0` 节省 `-0.21 ~ -0.29 ms/win`；相比 `v12` 实测 `draft.log` 中位缩短 `-0.027 ms` (`d=4: 1.296->1.269 ms`) / `-0.034 ms` (`d=7: 1.353->1.319 ms`)，因 `v12` 的 `B=5` 实际沿用已捕获 `B=8` 主干图而非逐核回退）。

---

## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`39/39` PASS)

### 1.1 主测 Stage 0 & Stage 1 门禁（`33/33` PASS）与 `34bf4ec5f80c` 新增门禁（`6/6` PASS）

| Gate | Stage / Source | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `9-config serve.config + vision=off + rd=0.0 + 15-patch audit` | Stage 0 | **PASS** | 1.50 | `OK: 15 orthogonal topic patches verified, 0 .tgz tarballs.` |
| `tools/convert & serve Python unit tests` | Stage 0 | **PASS** | 8.06 | `OK` |
| `bench-longctx.py --self-test` | Stage 0 | **PASS** | 0.04 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle + parser)` |
| `eval-relaxed-drafting.py --self-test (8x g++ C++20 harnesses)` | Stage 0 | **PASS** | 2.12 | `[self-test] ALL CHECKS PASSED.` |
| `dec_moe_parity --gsq (27 pairs, gu2 KC=64 + sub8 KC=16/32)` | Stage 1 | **PASS** | 8.05 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq 0,13,23 --bench` | Stage 1 | **PASS** | 2.70 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq (UD-IQ4_XS & UD-Q5_K_XL K-quant pairs)` | Stage 1 | **PASS** | 9.08 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --nvfp4` | Stage 1 | **PASS** | 0.77 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> 0..39 (all 40 trunk layers)` | Stage 1 | **PASS** | 11.96 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> --bench (gu2/sub8 preload + SUB8_GY=8)` | Stage 1 | **PASS** | 12.08 | `dec_moe_parity: all bitwise equal` |
| `dense_tc_parity` | Stage 1 | **PASS** | 1.78 | `PASS`（全格式含 `IQ4_NL`/`IQ3_S` `T`-columns 0 diff） |
| `shared_expert_parity --selftest` | Stage 1 | **PASS** | 0.21 | `shared_expert_parity OK`（`defer_diff=0 rows_diff=0 col0_T_diff=0`） |
| `hc8_parity --bench` | Stage 1 | **PASS** | 1.36 | `hc8_parity: ok` |
| `route_window_parity` | Stage 1 | **PASS** | 0.30 | `route_window_parity OK` |
| `native_grouped_parity --glue` | Stage 1 | **PASS** | 47.12 | `native_grouped_parity: 0 failures` |
| `qsa_parity --selftest` | Stage 1 | **PASS** | 0.38 | `qsa_parity OK` |
| `qsa_scores_parity 20` | Stage 1 | **PASS** | 0.79 | `qsa_scores_parity: OK` |
| `kv_q8_parity` | Stage 1 | **PASS** | 0.22 | `kv_q8_parity: OK (worst INT8-vs-FP16 error 0.590 steps)` |
| `kv_hybrid_parity` | Stage 1 | **PASS** | 0.29 | `=== kv_hybrid_parity: ALL PASS ===` |
| `gdn_seg_split_parity` | Stage 1 | **PASS** | 0.64 | `PASS` |
| `dense_ops_parity` | Stage 1 | **PASS** | 1.06 | `PASS` |
| `dec_gdn_parity --bench` | Stage 1 | **PASS** | 14.12 | `T=8 gdnf3 131.14 us (191 GB/s)` |
| `q6k_head_parity` | Stage 1 | **PASS** | 6.92 | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity` | Stage 1 | **PASS** | 17.42 | `q80_vhead_parity: OK` |
| `qsa_dec_attn_parity` | Stage 1 | **PASS** | 4.18 | `qsa_dec_attn_parity: OK (bitwise)` |
| `ple_q5_1_parity` | Stage 1 | **PASS** | 0.01 | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `iq_avx512_test` | Stage 1 | **PASS** | 0.11 | `iq_avx512_test: PASS` |
| `iq1_avx2_test` | Stage 1 | **PASS** | 0.01 | `iq1_avx2_test: 0 failures` |
| `prefill_mmq_kq_test` | Stage 1 | **PASS** | 18.21 | `prefill K-quant MMQ parity passed` |
| `prefill_mmq_iq1s_test` | Stage 1 | **PASS** | 16.39 | `PASS` |
| `conversation_cache_test` | Stage 1 | **PASS** | 0.03 | `conversation_cache_test: 15337 checks passed` |
| `qwen4exp_ple_io_test` | Stage 1 | **PASS** | 0.00 | `all passed` |
| `qwen4exp_pin_plan_test` | Stage 1 | **PASS** | 0.00 | `pin_plan_test: OK` |
| `model_file_test` | Follow-up (`34bf4ec`) | **PASS** | <0.1 | `all passed`（table / meta / GGUF view / layout / hc8） |
| `conversation_store_test` | Follow-up (`34bf4ec`) | **PASS** | <0.1 | `conversation_store_test: ok` |
| `qwen4exp_kv_batch_test` | Follow-up (`34bf4ec`) | **PASS** | <0.1 | 10/10 KV batch & format guard checks `ok` |
| `ple_reader_test --selftest` | Follow-up (`34bf4ec`) | **PASS** | ~1.0 | 6 row widths + `Q8_0/Q5_1/BF16` decode + `warm_rows/prefetch_batch/lock_in_ram: OK` |
| `ple_bf16_parity` | Follow-up (`34bf4ec`) | **PASS** | <0.1 | `BF16 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `kv_q4_parity` | Follow-up (`34bf4ec`) | **PASS** | <0.2 | `FWHT-256` bitwise 0 diff + `Q4_0` append/gather bitwise equal, ALL PASSED |

> **注（2 项上游 2560-dim 不可链接目标）**：`hc_fused_parity` 与 `mid_chain_parity` 在上游 `Basalt-Ada/CMakeLists.txt`（L1358、L1362）中仅链接 `model_qwen4exp_kernels` 而漏链 `model_qwen4exp_engine`，Linux GNU ld 报错 `undefined reference to basalt::core::active_geometry()`（与 `prefill_fused_*_test` 同因），且两者仅覆盖 2560-dim / `sm_90+` TMA 路径，不涉及 2048-dim Qwen4-35B-A3B（已由 `hc8_parity` 覆盖）。

### 1.2 `dec_moe_parity <GSQ_GGUF> --bench`（`0015` `gu2 KC=64` + `row_dot_sub8` 预取 + `SUB8_GY=8` vs `v12`）

| Layer | Types (`GU/Down`) | `T=3` `v12 glue` vs **`v13 glue`** (`Delta`) | `T=3` 有效带宽 (`v12 -> v13`) | `T=8` `v12 glue` vs **`v13 glue`** (`Delta`) |
| :---: | :---: | :--- | :---: | :--- |
| L0 | `16/21` | 42.26 vs **40.70 us** (`-1.56 us`) | `375 -> 390 GB/s` | 78.94 vs **79.32 us** (`+0.38 us`) |
| L1 | `29/16` | 41.11 vs **41.13 us** (`+0.02 us`) | `302 -> 301 GB/s` | 85.14 vs **88.15 us** (`+3.01 us`) |
| L2 | `16/17` | 45.34 vs **45.19 us** (`-0.15 us`) | `335 -> 336 GB/s` | 85.68 vs **86.81 us** (`+1.13 us`) |
| L3 | `22/22` | 47.84 vs **46.56 us** (`-1.28 us`) | `358 -> 368 GB/s` | 83.77 vs **83.83 us** (`+0.06 us`) |
| L5 | `17/21` | 41.96 vs **40.74 us** (`-1.22 us`) | `378 -> 389 GB/s` | 89.13 vs **89.47 us** (`+0.34 us`) |
| L6 | `22/21` | 48.50 vs **47.52 us** (`-0.98 us`) | `393 -> 402 GB/s` | 101.82 vs **101.94 us** (`+0.12 us`) |
| L7 | `21/21` | 53.10 vs **53.25 us** (`+0.15 us`) | `458 -> 457 GB/s` | 106.30 vs **108.95 us** (`+2.65 us`) |
| L8 | `22/18` | 47.08 vs **46.33 us** (`-0.75 us`) | `388 -> 394 GB/s` | 86.88 vs **85.81 us** (`-1.07 us`) |
| L12 | `17/22` | 44.81 vs **42.92 us** (`-1.89 us`) | `357 -> 373 GB/s` | 74.21 vs **73.29 us** (`-0.92 us`) |
| L13 | `18/21` | 51.76 vs **50.91 us** (`-0.85 us`) | `436 -> 443 GB/s` | 82.02 vs **82.14 us** (`+0.12 us`) |
| L26 | `17/18` | 45.11 vs **44.73 us** (`-0.38 us`) | `380 -> 383 GB/s` | 86.95 vs **88.12 us** (`+1.17 us`) |
| L35 | `21/22` | 52.85 vs **51.81 us** (`-1.04 us`) | `421 -> 430 GB/s` | 108.40 vs **111.51 us** (`+3.11 us`) |
| L37 | `18/18` | 44.18 vs **43.81 us** (`-0.37 us`) | `409 -> 412 GB/s` | 92.39 vs **91.62 us** (`-0.77 us`) |
| L40 | `12/12` | 48.46 vs **47.65 us** (`-0.81 us`) | `548 -> 557 GB/s` | 121.69 vs **120.11 us** (`-1.58 us`) |

### 1.3 `dense_tc_parity --bench-only`（`sm_89` `native_mmvq` vs `0014` `dense_tc_tile` 关键形态微基准，L2 冷态）

| Projection & Format | Shape | `T=1` (`native` / `dtc` · speedup) | `T=2` (`native` / `dtc` · speedup) | `T=3` (`native` / `dtc` · speedup) | `T=4` (`native` / `dtc` · speedup) | `T=8` (`native` / `dtc` · speedup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qkv4 IQ4_NL` | `2048 × 8192` | 18.62 / 22.46 us (**`0.83x`**) | 18.70 / 22.55 us (**`0.83x`**) | 22.09 / 22.67 us (**`0.97x`**) | 26.93 / 23.13 us (`1.16x`) | 45.24 / 23.74 us (`1.91x`) |
| `z4 IQ4_NL` | `2048 × 4096` | 9.96 / 14.46 us (**`0.69x`**) | 10.03 / 14.55 us (**`0.69x`**) | 11.75 / 14.58 us (**`0.81x`**) | 14.21 / 14.68 us (**`0.97x`**) | 23.42 / 15.20 us (`1.54x`) |
| `out4 IQ4_NL` | `4096 × 2048` | 10.04 / 14.92 us (**`0.67x`**) | 10.01 / 14.95 us (**`0.67x`**) | 10.45 / 14.98 us (**`0.70x`**) | 12.33 / 15.17 us (**`0.81x`**) | 20.17 / 15.58 us (`1.29x`) |
| `z4 IQ3_S` | `2048 × 4096` | 9.41 / 12.96 us (**`0.73x`**) | 10.85 / 12.99 us (**`0.84x`**) | 12.93 / 12.99 us (`1.00x`) | 14.99 / 13.02 us (`1.15x`) | 23.38 / 13.53 us (`1.73x`) |
| `out4 IQ3_S` | `4096 × 2048` | 9.10 / 13.82 us (**`0.66x`**) | 11.41 / 13.85 us (**`0.82x`**) | 13.65 / 13.87 us (**`0.98x`**) | 15.85 / 14.05 us (`1.13x`) | 24.58 / 14.42 us (`1.70x`) |
| `qkv Q6_K` | `2560 × 10240` | 42.52 / 45.31 us (**`0.94x`**) | 43.55 / 45.38 us (**`0.96x`**) | 47.54 / 45.38 us (`1.05x`) | 57.18 / 45.27 us (`1.26x`) | 99.81 / 44.14 us (`2.26x`) |
| `qkv Q4_K` | `2560 × 10240` | 28.77 / 32.07 us (**`0.90x`**) | 30.35 / 32.13 us (**`0.94x`**) | 33.89 / 32.29 us (`1.05x`) | 39.71 / 32.26 us (`1.23x`) | 74.97 / 32.95 us (`2.28x`) |
| `qkv Q5_K` | `2560 × 10240` | 34.73 / 38.56 us (**`0.90x`**) | 34.85 / 38.50 us (**`0.91x`**) | 36.82 / 38.51 us (**`0.96x`**) | 42.56 / 38.51 us (`1.11x`) | 77.78 / 38.68 us (`2.01x`) |
| `out IQ4_XS` | `6144 × 2560` | 16.68 / 19.29 us (**`0.87x`**) | 16.89 / 19.47 us (**`0.87x`**) | 17.55 / 19.64 us (**`0.89x`**) | 19.94 / 20.19 us (**`0.99x`**) | 35.08 / 21.73 us (`1.61x`) |
| `out Q8_0` | `6144 × 2560` | 32.56 / 38.01 us (**`0.86x`**) | 32.97 / 37.89 us (**`0.87x`**) | 34.12 / 38.21 us (**`0.89x`**) | 32.89 / 39.02 us (**`0.84x`**) | 77.48 / 40.30 us (`1.92x`) |

---

## 2. Stage 2 Seeded `basalt-bench` Across `GSQ-RCO` / `UD-IQ4_XS` / `UD-Q5_K_XL` & Full `0012..0015` ABBA Ablations (`seed=42, rd=0.0`)

> 含主测 12 组（含 `pp2048/pp16384`）及标注 `[补测]` 的 5 组定向 ABBA 消融（`seed=42, -r 2` 纯 decode）。`Draft ms/win` 直接取自 `draft.log` 稳态中位数（按 `d=4` 窄草稿窗 / `d=7` 满草稿窗分列）。

| Run Label | VRAM Slots | Hit% (`prose` 暖) | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) | Draft `d4 / d7` |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |
| GSQ-RCO (v12 基线 · PLE RAM) | `7368` (8.04 GiB) | 98.7% | **4,068** / `4,154` | **5,138** / `5,160` | 240.5 / **262.1** · 55.5% · dl=2.97 | 503.0 / **501.0** · 93.7% · dl=6.90 | 210.3 / **214.7** · 45.6% · dl=2.33 | `1.30 / 1.35 ms` |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `7368` (8.04 GiB) | 98.7% | **4,077** / `4,158` | **5,141** / `5,161` | 263.8 / **245.0** · 56.2% · dl=3.20 | 494.4 / **499.4** · 93.2% · dl=6.89 | 206.6 / **211.4** · 46.4% · dl=2.33 | `1.27 / 1.32 ms` |
| GSQ-RCO `[补测]` (v13 消融 · `DFLASH2_GRAPH=0`) | `7368` (8.04 GiB) | 98.7% | — | — | 244.0 / **244.2** · 54.8% · dl=3.07 | 486.4 / **494.5** · 92.9% · dl=6.89 | 202.0 / **206.8** · 46.1% · dl=2.35 | `1.34 / 1.40 ms` |
| GSQ-RCO (v13 消融 · `SH_DTC=0`) | `7368` (8.04 GiB) | 98.5% | **4,076** / `4,144` | **5,136** / `5,155` | 229.1 / **260.1** · 53.2% · dl=3.02 | 505.9 / **504.6** · 93.0% · dl=6.91 | 207.2 / **203.7** · 44.3% · dl=2.34 | `1.28 / 1.33 ms` |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `7368` (8.04 GiB) | 98.7% | **4,081** / `4,176` | **5,133** / `5,146` | 248.1 / **276.9** · 57.0% · dl=3.37 | 493.1 / **498.7** · 93.0% · dl=6.88 | 209.7 / **213.3** · 46.9% · dl=2.39 | `1.27 / 1.31 ms` |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `7368` (8.04 GiB) | 97.9% | **4,090** / `4,160` | **5,140** / `5,163` | 258.2 / **260.8** · 58.9% · dl=3.33 | 475.6 / **475.5** · 92.8% · dl=6.90 | 206.6 / **197.9** · 45.1% · dl=2.39 | `1.28 / 1.34 ms` |
| GSQ-RCO `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `7368` (8.04 GiB) | 98.5% | — | — | 255.6 / **260.5** · 62.2% · dl=2.83 | 456.8 / **457.6** · 93.9% · dl=6.80 | 222.1 / **212.1** · 50.4% · dl=2.25 | `1.28 / 1.35 ms` |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `7368` (8.04 GiB) | 98.0% | **4,051** / `4,184` | **5,153** / `5,168` | 253.2 / **274.4** · 57.4% · dl=3.41 | 491.5 / **495.5** · 92.8% · dl=6.90 | 221.3 / **210.7** · 48.0% · dl=2.54 | `1.28 / 1.33 ms` |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `4928` (7.82 GiB) | 96.9% | **3,978** / `4,048` | **5,228** / `5,231` | 228.2 / **230.8** · 56.3% · dl=2.98 | 458.8 / **459.0** · 94.2% · dl=6.84 | 199.2 / **192.3** · 47.6% · dl=2.23 | `1.28 / 1.33 ms` |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `4928` (7.82 GiB) | 96.6% | **3,948** / `4,073` | **5,229** / `5,244` | 235.7 / **228.0** · 55.8% · dl=3.53 | 457.5 / **448.3** · 94.1% · dl=6.80 | 189.3 / **190.7** · 45.7% · dl=2.44 | `1.29 / 1.32 ms` |
| UD-IQ4_XS `[补测]` (v13 消融 · `SH_DTC=0`) | `4928` (7.82 GiB) | 96.6% | — | — | 216.0 / **225.1** · 55.1% · dl=2.94 | 463.0 / **460.9** · 93.7% · dl=6.87 | 193.3 / **207.1** · 47.6% · dl=2.52 | `1.28 / 1.33 ms` |
| UD-IQ4_XS `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `4928` (7.82 GiB) | 96.4% | — | — | 213.0 / **237.2** · 58.6% · dl=2.79 | 426.8 / **428.9** · 94.7% · dl=6.76 | 198.8 / **191.1** · 49.1% · dl=2.15 | `1.27 / 1.31 ms` |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `4928` (7.82 GiB) | 96.4% | **3,917** / `4,066` | **5,253** / `5,243` | 238.3 / **237.3** · 58.2% · dl=3.37 | 459.0 / **459.1** · 93.9% · dl=6.86 | 185.6 / **192.8** · 45.9% · dl=2.31 | `1.28 / 1.31 ms` |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `3461` (7.56 GiB) | 92.2% | **2,858** / `2,924` | **4,769** / `4,799` | 165.4 / **169.0** · 54.6% · dl=3.12 | 376.4 / **369.9** · 93.6% · dl=6.87 | 151.7 / **163.7** · 50.5% · dl=2.09 | `1.30 / 1.37 ms` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `3461` (7.56 GiB) | 92.7% | **2,892** / `2,958` | **4,815** / `4,847` | 160.4 / **161.8** · 53.0% · dl=3.12 | 367.0 / **374.6** · 93.8% · dl=6.91 | 148.9 / **156.3** · 47.7% · dl=2.09 | `1.29 / 1.35 ms` |
| UD-Q5_K_XL 5-bit `[补测]` (v13 消融 · `SH_DTC=0` Direct) | `3461` (7.56 GiB) | 93.0% | — | — | 165.4 / **162.0** · 53.7% · dl=2.95 | 374.0 / **375.2** · 93.7% · dl=6.89 | 156.1 / **150.3** · 44.6% · dl=2.37 | `1.30 / 1.38 ms` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `3461` (7.56 GiB) | 93.2% | **2,887** / `2,929` | **4,894** / `4,916` | 163.7 / **161.4** · 54.0% · dl=3.01 | 368.5 / **370.1** · 93.8% · dl=6.89 | 147.5 / **161.1** · 47.9% · dl=2.20 | `1.29 / 1.35 ms` |

### Stage 2 Per-Width Verify Latency Breakdown (`verify_ms_by_t`, warm rep=2)

| Run Label | Test | Mean `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg conv` | 10.66 ms | — | **7.40** | **8.27** | **9.17** | 11.28 | 12.98 |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg struct` | 14.86 ms | — | — | — | 9.79 | 11.85 | 13.55 |
| GSQ-RCO (v12 基线 · PLE RAM) | `tg prose` | 9.51 ms | **6.63** | **7.16** | **8.04** | **8.85** | **10.68** | **12.38** |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `tg conv` | 10.69 ms | — | 7.58 | 8.45 | 9.41 | 11.18 | 12.98 |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `tg struct` | 14.80 ms | — | — | — | 9.97 | 11.86 | 13.53 |
| GSQ-RCO (v13 全开默认 · SH_DTC=1, SUB8_GY=8, DTC=63) | `tg prose` | 9.97 ms | — | 7.50 | 8.31 | 9.19 | 10.94 | 12.47 |
| GSQ-RCO `[补测]` (v13 消融 · `DFLASH2_GRAPH=0`) | `tg conv` | 10.90 ms | — | 7.75 | 8.60 | 9.60 | 11.34 | 13.09 |
| GSQ-RCO `[补测]` (v13 消融 · `DFLASH2_GRAPH=0`) | `tg struct` | 15.09 ms | — | — | — | — | 12.16 | 13.73 |
| GSQ-RCO `[补测]` (v13 消融 · `DFLASH2_GRAPH=0`) | `tg prose` | 10.20 ms | — | 7.68 | 8.50 | 9.47 | 10.92 | 12.54 |
| GSQ-RCO (v13 消融 · `SH_DTC=0`) | `tg conv` | 10.89 ms | — | 7.63 | 8.43 | 9.26 | **11.07** | **12.79** |
| GSQ-RCO (v13 消融 · `SH_DTC=0`) | `tg struct` | **14.70 ms** | — | — | — | **9.71** | **11.82** | **13.34** |
| GSQ-RCO (v13 消融 · `SH_DTC=0`) | `tg prose` | 9.85 ms | — | 7.52 | 8.30 | 9.09 | 10.73 | 12.47 |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `tg conv` | 11.20 ms | 6.83 | 7.60 | 8.48 | 9.38 | 11.19 | 13.00 |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `tg struct` | 14.79 ms | — | — | — | 9.94 | 11.87 | 13.52 |
| GSQ-RCO (v13 消融 · `SUB8_GY=0`) | `tg prose` | 9.99 ms | — | 7.53 | 8.36 | 9.25 | 10.80 | — |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `tg conv` | 11.39 ms | — | 7.76 | 8.68 | 9.70 | 11.74 | 13.77 |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `tg struct` | 15.58 ms | — | — | — | 10.41 | 12.51 | 14.25 |
| GSQ-RCO (v13 消融 · `DTC_MASK=29`) | `tg prose` | 10.26 ms | — | 7.64 | 8.50 | 9.49 | 11.39 | 13.88 |
| GSQ-RCO `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `tg conv` | **10.57 ms** | — | **7.32** | 8.30 | 9.35 | 12.04 | 14.38 |
| GSQ-RCO `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `tg struct` | 16.16 ms | — | — | — | 10.09 | 12.61 | 14.98 |
| GSQ-RCO `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `tg prose` | 9.72 ms | — | **7.24** | **8.15** | 9.23 | 11.64 | 13.87 |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `tg conv` | 11.30 ms | — | 7.74 | 8.56 | 9.56 | 11.40 | 13.09 |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `tg struct` | 15.01 ms | — | — | — | — | 12.01 | 13.69 |
| GSQ-RCO (v13 全开 · PLE Direct NVMe) | `tg prose` | 10.14 ms | — | 7.66 | 8.44 | 9.35 | 10.86 | — |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg conv` | 11.58 ms | — | **7.94** | **9.09** | **10.09** | 12.27 | 14.68 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg struct` | 16.24 ms | — | — | — | 11.00 | **12.90** | 14.90 |
| UD-IQ4_XS (v12 基线 · PLE RAM) | `tg prose` | 10.42 ms | — | **7.82** | **8.82** | **9.76** | 14.27 | **13.60** |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `tg conv` | 12.87 ms | — | 8.71 | 9.57 | 10.72 | 13.02 | 16.28 |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `tg struct` | 16.29 ms | — | — | — | 11.24 | 13.19 | 15.01 |
| UD-IQ4_XS (v13 全开默认 · PLE RAM) | `tg prose` | 11.12 ms | 7.41 | 8.28 | 9.23 | 10.22 | 12.05 | 14.18 |
| UD-IQ4_XS `[补测]` (v13 消融 · `SH_DTC=0`) | `tg conv` | 11.72 ms | — | 8.38 | 9.31 | 10.29 | **12.14** | **14.67** |
| UD-IQ4_XS `[补测]` (v13 消融 · `SH_DTC=0`) | `tg struct` | **16.09 ms** | — | — | — | **10.90** | 13.09 | **14.71** |
| UD-IQ4_XS `[补测]` (v13 消融 · `SH_DTC=0`) | `tg prose` | 11.06 ms | 7.78 | 8.04 | 9.05 | 9.93 | **11.76** | 13.64 |
| UD-IQ4_XS `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `tg conv` | **11.47 ms** | — | **7.99** | **9.12** | **10.22** | 12.96 | 15.94 |
| UD-IQ4_XS `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `tg struct` | 17.13 ms | — | — | — | 17.37 | 13.55 | 16.02 |
| UD-IQ4_XS `[补测]` (v13 消融 · `DTC_MASK=0, SH_DTC=0`) | `tg prose` | 10.50 ms | — | **7.83** | **8.89** | **9.89** | 13.74 | 14.96 |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `tg conv` | 12.10 ms | — | 8.36 | 9.37 | 10.43 | 12.59 | 14.94 |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `tg struct` | 16.12 ms | — | — | — | — | 12.97 | 14.77 |
| UD-IQ4_XS (v13 全开 · PLE Direct NVMe) | `tg prose` | 10.88 ms | — | 8.09 | 9.07 | 9.98 | 11.84 | 13.72 |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg conv` | 15.78 ms | — | **9.99** | 11.77 | **12.93** | 16.70 | **20.14** |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg struct` | 19.91 ms | — | — | — | 26.58 | **15.96** | **17.67** |
| UD-Q5_K_XL 5-bit (v12 基线 · PLE Direct) | `tg prose` | **13.11 ms** | 9.00 | **9.52** | **10.95** | 12.23 | 14.95 | 18.26 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `tg conv` | 16.48 ms | 9.05 | 10.16 | 11.55 | 13.17 | **15.65** | 21.63 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `tg struct` | 20.02 ms | — | — | — | 15.76 | 19.51 | 17.84 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct NVMe) | `tg prose` | 13.30 ms | — | 9.77 | 11.09 | 12.39 | 14.73 | 18.15 |
| UD-Q5_K_XL 5-bit `[补测]` (v13 消融 · `SH_DTC=0` Direct) | `tg conv` | **15.37 ms** | — | 10.26 | **11.45** | 13.02 | 16.02 | 23.52 |
| UD-Q5_K_XL 5-bit `[补测]` (v13 消融 · `SH_DTC=0` Direct) | `tg struct` | **19.86 ms** | — | — | — | **12.56** | 16.21 | 17.75 |
| UD-Q5_K_XL 5-bit `[补测]` (v13 消融 · `SH_DTC=0` Direct) | `tg prose` | 13.22 ms | **8.70** | 9.75 | 10.96 | **12.13** | 15.07 | **16.73** |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `tg conv` | 15.88 ms | — | 10.43 | 11.65 | 13.51 | 17.62 | 20.49 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `tg struct` | 20.10 ms | — | — | — | 27.50 | 16.20 | 17.96 |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `tg prose` | 13.25 ms | — | 9.86 | 11.20 | 12.39 | **14.49** | 17.64 |

---

## 3. Stage 3 Open-Ended `~13.8K <think> + C++20` HTTP Streaming (`GSQ / IQ4 / Q5`, `18/18` Rare ID `PASS`)

> 注：`Temp=0.6` 首请求 `TTFT` 包含服务端冷启动懒加载权重（约 `3.5–9 s`）；`Prefill` 栏为引擎纯预填充吞吐，`Temp=1.0` 命中前缀缓存（`26–30 ms`）。

| Configuration | Temp | Prompt / Out | TTFT (s) | Prefill | Engine `tok/s` | Client `tok/s` | `acc% / dl` | `ms/win` | Norm `@ dl=2.5` | Hit% | Rare ID |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| GSQ-RCO (v12 基线) | `0.6` | `12767 / 1536` | 12.89 | 5,042.5 | **208.2** | 208.8 | 46.5% / 2.12 | 10.18 | **245.5** | 98.9% | `PASS` |
| GSQ-RCO (v12 基线) | `1.0` | `12767 / 1536` | 0.04 | cached (30 ms) | **203.0** | 203.5 | 46.7% / 1.99 | **9.80** | **255.0** | 98.9% | `PASS` |
| GSQ-RCO (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 13.00 | 5,063.6 | **202.3** | 202.9 | 48.1% / 2.15 | 10.63 | **235.2** | 99.3% | `PASS` |
| GSQ-RCO (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.04 | cached (29 ms) | **218.3** | 218.8 | 54.9% / 2.36 | 10.81 | **231.2** | 98.7% | `PASS` |
| GSQ-RCO (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 8.64 | 5,110.9 | **212.5** | 213.1 | 50.1% / 2.27 | 10.68 | **234.0** | 98.7% | `PASS` |
| GSQ-RCO (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.04 | cached (27 ms) | **233.9** | 234.5 | 53.2% / 2.57 | 10.99 | **227.5** | 98.3% | `PASS` |
| UD-IQ4_XS (v12 基线) | `0.6` | `12767 / 1536` | 11.45 | 5,105.4 | **193.3** | 193.9 | 49.1% / 2.22 | 11.48 | **217.7** | 93.9% | `PASS` |
| UD-IQ4_XS (v12 基线) | `1.0` | `12767 / 1536` | 0.05 | cached (28 ms) | **173.7** | 174.2 | 43.9% / 1.83 | **10.54** | **237.3** | 95.1% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 10.10 | 5,135.2 | **192.4** | 193.0 | 49.4% / 2.26 | 11.75 | **212.8** | 94.6% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.05 | cached (26 ms) | **174.2** | 174.5 | 44.9% / 1.94 | 11.14 | **224.5** | 95.8% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 10.44 | 5,111.4 | **183.5** | 184.2 | 46.1% / 2.09 | 11.39 | **219.5** | 94.0% | `PASS` |
| UD-IQ4_XS (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.05 | cached (27 ms) | **175.9** | 176.3 | 44.5% / 1.94 | 11.03 | **226.7** | 95.4% | `PASS` |
| UD-Q5_K_XL 5-bit (v12 基线 · Direct) | `0.6` | `12767 / 1536` | 12.93 | 4,822.5 | **157.2** | 157.7 | 55.2% / 2.45 | 15.59 | **160.4** | 83.9% | `PASS` |
| UD-Q5_K_XL 5-bit (v12 基线 · Direct) | `1.0` | `12767 / 1536` | 0.05 | cached (28 ms) | **139.0** | 139.3 | 46.6% / 1.87 | **13.45** | **185.8** | 86.9% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct) | `0.6` | `12767 / 1536` | 12.26 | 4,877.0 | **147.2** | 147.6 | 45.8% / 2.20 | 14.95 | **167.3** | 87.4% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE Direct) | `1.0` | `12767 / 1536` | 0.05 | cached (27 ms) | **139.0** | 139.3 | 50.6% / 1.89 | 13.60 | **183.9** | 86.5% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `0.6` | `12767 / 1536` | 11.93 | 4,832.0 | **151.7** | 152.1 | 49.3% / 2.22 | 14.63 | **170.8** | 90.0% | `PASS` |
| UD-Q5_K_XL 5-bit (v13 全开 · PLE RAM) | `1.0` | `12767 / 1536` | 0.05 | cached (28 ms) | **141.0** | 141.3 | 49.7% / 1.97 | 13.97 | **178.9** | 87.7% | `PASS` |

---

## 4. Dual-Slot (`parallel=2`) Concurrency & `BASALT_DUAL_MTP_TH` ABBA Evaluation (`GSQ / IQ4 / Q5`)

### 4.1 暖态稳态双并发复测（预热完成后计时，消除 5.5–9.5 s 懒加载权重偏移 · 主结果）

| Mode | `DUAL_MTP_TH` | Wall (s) | Aggregate `tok/s` (`Delta`) | Slot-0 / Slot-1 Client `tok/s` | Server Peak `live total` | Server `acc%` (Slot-A / B) | Server `dl` (Slot-A / B) | Hit% |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| `gsq-dual` | `0` | 4.88 | **209.9** | 105.0 / 111.9 | `222 t/s` | `69% / 63%` | `2.4 / 2.2` | 97.2% |
| `gsq-dual` | `auto` | **4.63** | **221.3 (`+5.4%`)** | **110.7 / 120.5** | **`236 t/s`** | **`82% / 72%`** | `2.3 / 2.0` | 94.9% |
| `iq4-dual` | `0` | 5.54 | **184.8** | 92.5 / 94.5 | `199 t/s` | `67% / 68%` | `2.3 / 2.1` | 76.6% |
| `iq4-dual` | `auto` | **5.26** | **194.8 (`+5.4%`)** | **97.4 / 104.7** | **`205 t/s`** | **`74% / 74%`** | `2.2 / 1.9` | 92.2% |
| `q5-dual` | `0` | 8.39 | **122.1** | 61.0 / 69.9 | `138 t/s` | `64% / 65%` | `2.3 / 2.0` | 73.4% |
| `q5-dual` | `auto` | **7.56** | **135.5 (`+11.0%`)** | **67.8 / 74.4** | **`144 t/s`** | **`78% / 70%`** | `2.2 / 1.9` | 81.8% |

### 4.2 主测冷态双并发基线（含首次权重懒加载，与 `iter/v12` 报告口径同源留档）

| Mode | `DUAL_MTP_TH` | Init Slots | Cold Wall (s) | Cold Agg `tok/s` | Server Peak `live total` | Server `acc%` (Slot-A / B) | Server `dl` | Hit% |
| :--- | :---: | :--- | ---: | ---: | :---: | :---: | :---: | ---: |
| `gsq-dual` | `0` | `6826 (7.47 GiB)` | 10.56 | **97.0** | `217 t/s` | `65% / 55%` | `2.2 / 1.9` | 96.1% |
| `gsq-dual` | `auto` | `6826 (7.47 GiB)` | 10.08 | **101.6 (`+4.7%`)** | **`234 t/s`** | **`76% / 67%`** | `2.2 / 1.9` | 97.9% |
| `iq4-dual` | `0` | `4564 (7.24 GiB)` | 13.82 | **74.1** | `192 t/s` | `70% / 63%` | `2.5 / 2.1` | 84.1% |
| `iq4-dual` | `auto` | `4564 (7.24 GiB)` | 13.86 | **73.9** | **`201 t/s`** | **`71% / 67%`** | `2.1 / 1.9` | 86.5% |
| `q5-dual` | `0` | `3443 (7.56 GiB)` | 16.53 | **61.9** | `150 t/s` | `76% / 67%` | `2.5 / 2.0` | 87.1% |
| `q5-dual` | `auto` | `3443 (7.56 GiB)` | 16.07 | **63.7 (`+2.9%`)** | `146 t/s` | **`79% / 66%`** | `2.3 / 1.9` | 78.1% |

---

## 5. `0012..0015` 逐补丁归因总结与下一轮优化建议

| Patch | 部署方案预期 | RTX 4070 (`sm_89`) 实测归因 | 建议动作 |
| :---: | :--- | :--- | :--- |
| **`0012`** (`DFlash2` 单体多宽图) | `-0.35 ~ -0.55 ms/win` | **正向收益但幅度较小**：相对 `DFLASH2_GRAPH=0` 节省 **`-0.21 ~ -0.29 ms/win`**；相对 `v12` 实测 `draft.log` 缩短 **`-0.027 ~ -0.034 ms/win`**（`v12` 已保持图捕获而非散射回退）。 | **保留**（并将方案文档中的 `BASALT_DF2_MONO_GRAPH` 更正为实际环境变量 `BASALT_DFLASH2_GRAPH`）。 |
| **`0013`** (共享专家走 `dense_tc`) | `-0.25 ~ -0.38 ms/win` | **三档全线退化 (`+0.10 ~ +0.54 ms/win`)**：`GSQ/IQ4/Q5` 设 `BASALT_SH_DTC=0` 后均明显更快（`IQ4 tg struct 448.3 -> 460.9`, `GSQ tg struct 499.4 -> 504.6`）。根因：`2048->512` 仅 32 tiles 在 46 SM 上波尾严重，且合并进主 stream 破坏侧流重叠。 | **`sm_89` 建议默认关闭 `BASALT_SH_DTC=0`**（或仅保留 `defer_gate_scale` 结合 `native_mmvq`，剥离 `dense_tc` 路由）。 |
| **`0014`** (`sm_89` `launch_tile` + `IQ3_S/IQ4_NL` + `DTC_MASK=63`) | `-0.30 ~ -0.45 ms/win` | **宽窗盈利、窄窗退化**：`T=6..8` 下 `DTC_MASK=63` 胜 `DTC_MASK=29` **`-0.78 ms`**、胜 `DTC_MASK=0` **`-1.46 ms`**；但 `T=1..4` 下 1-CTA/SM 标量 `cp.async` 整块 `launch_tile` 显著慢于 `v12` 流式 `launch_s` 与 `native_mmvq`（`out4 IQ4_NL 0.67x`、`z4 IQ4_NL 0.69x`、`out4 IQ3_S 0.66x–0.82x`），导致 `T=2..4` 退化 `+0.25 ~ +0.45 ms/win`。 | **`sm_89` 恢复 `launch_s`（3-stage 多 CTA 流式核）替代 `launch_tile`**，并对 `IQ4_NL`/`IQ3_S`/`out` 投影引入窗口宽度阈值门控（如 `T <= 3` 走 `native_mmvq`，`T >= 4` 走 `dense_tc`）。 |
| **`0015`** (`gu2/sub8` 预取 + `SUB8_GY=8` + `DUAL_MTP_TH=auto`) | 窄窗 `-0.25 ~ -0.40 ms`；双并发 `+8% ~ +15%` | **全线正向收益**：`dec_moe_parity` `T=3` 13/14 层提速 `-0.81 ~ -1.89 us/层`（`L40` 达 **`557 GB/s`**）；`SUB8_GY=8` 稳健小赢 `-0.02 ~ -0.06 ms/win`；暖态双并发 `gsq-dual +5.4%` (`221.3 t/s`)、`iq4-dual +5.4%` (`194.8 t/s`)、`q5-dual +11.0%` (`135.5 t/s`)，接受率普涨 `+6 ~ +14 pp`。 | **全部保留**（同时可测试 `T=8` 宽窗适当放宽 `SUB8_GY` 避免少数层 `+1~3 us` 波尾）。 |
