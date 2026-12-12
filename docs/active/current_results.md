# Basalt-Ada Iteration 20 (`iter/v20` / `iter/v20-fix2`) Native Single-Beat 16-Row `sm_89` Verify Kernels, 1M Precision & Opt-In `sm_89` Tensor Core Verification Report

> **最新双哈希全量门禁报告**：合入微算子全矩阵后的最新 `69/69` 实测账本已归档于 [`../reports/basalt_ada_test_results_iteration20_f99cab019227_483a7d59daed.md`](../reports/basalt_ada_test_results_iteration20_f99cab019227_483a7d59daed.md)。
>
> **基准溯源说明**：本报告实测数据采集于历史分支合并整理前的 `iter/v20-fix2`（内层 `3a163c0c7262` / 外层 `8ce85eb7a7b2`），其算子代码与线性整理后的 `iter/v20` 基线（内层 `f8bd51977f4c`、`0001..0051` / 外层 `2d1dfe9081e5`）逐字节等价；`iter/v20-fix-dev` 在此之上新增的 `0052..0053` 仅为离线诊断探针、审计工具与文档结构收口，不改变热路径推理吞吐。


- **Timestamp**: `2026-12-11T12:30:19+08:00` · **Runner**: `manual` · **Seed**: `42`
- **Basalt-Ada**: `iter/v20-fix2@3a163c0c7262` · **Scripts**: `iter/v20-fix2@8ce85eb7a7b2`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11922 MiB` · `Linux 7.3.8-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v20-fix2` · **Work Dir**: `/tmp/basalt-iter20-results-20261211-123019` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `kVerifyMaxT = 8` (solo) / `kBatchVerifyMaxT = 16` (`batch == 2`), `ple-io = "direct"` (`4M` cache)

## 1. Stage 0 & Stage 1 Correctness / Stack-Frame / Parity Gates (`32/32` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + dual parallel=2 + 51-patch plain-text audit` | **PASS** | 1.69 | `OK: 12 JSON configs & 51 orthogonal topic patches (0001..0051) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.09 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `tools/convert & serve Python unit tests (all modules isolated)` | **PASS** | 118.13 | `OK: 95 serve.tests modules passed (1603 unit tests total).` |
| `run-qwen4.sh SIGTERM forwarding + TMP_CFG/LOG_FILE cleanup self-test` | **PASS** | 1.21 | `OK: run-qwen4.sh forwards non-group SIGTERM, preserves pure-LOG_FILE & fast-fail exit codes, flushes tee, and removes TM` |
| `ENGINE_CONFIG_PATHS canonicalization & host C++20/AVX-512 unit suite (9 binaries)` | **PASS** | 16.54 | `shipped_profiles ok` |
| `dual_dflash2_plan_test (dual-constant 8/16 + 8+8 & 8+3 batch_round + 3-store ctx_rows + DraftPolicy)` | **PASS** | 0.00 | `dual_dflash2_plan_test: ok` |
| `v20_fix1_host_test (QSA prefill plan + folded admit_draft + persistent DraftPolicy + wide sampler tail)` | **PASS** | 0.00 | `v20_fix1_host_test: ok` |
| `dense_tc_parity (native single-beat 1..16-col sm_89 MMA across 9 quant formats + dense_tc_pair)` | **PASS** | 2.52 | `PASS` |
| `q6k_vhead_parity 65536 5 (native single-beat 1..16-col TC vscore + vrescore + col_from invariance)` | **PASS** | 5.71 | `q6k_vhead_parity: OK` |
| `q6k_head_parity 8192 5 (native single-beat 1..16-col q6k_head_mmvq & rows_multi bitwise)` | **PASS** | 0.96 | `q6k_head_parity: OK (bitwise)` |
| `hc8_parity --bench (native single-beat 1..16-row hc8_gr + inline FTZ/IEEE q8_1 + L2 microbench)` | **PASS** | 1.54 | `hc8_parity: ok` |
| `gr_parity --selftest (kFusedGrMaxT=16 single-beat fused_gr_read_multi + CUDA Graph replay)` | **PASS** | 0.32 | `gr_parity OK` |
| `route_window_parity (1..16-row bf16_mmvf_multi NR=2/4 + 256-CTA fused router bitwise)` | **PASS** | 0.41 | `route_window_parity OK` |
| `qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)` | **PASS** | 1.12 | `qsa_scores_parity: OK` |
| `qsa_seg_parity (G=8 & G=12 nvfp4/int8/fp16 segmented batch attention)` | **PASS** | 13.57 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `nvfp4_idx_fp8_host_test (NVFP4/FP8 E4M3 host precision contract)` | **PASS** | 1.37 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `kv_stream_parity` | **PASS** | 26.92 | `PASS (G=8 & G=12)` |
| `bf16_gemv_parity --selftest (BF16 GEMV + opt-in 2xBF16 MMA row invariance)` | **PASS** | 0.27 | `bf16_gemv_parity OK` |
| `gqa_attn_parity (DFlash2/GQA pure-FP32 4-part RoPE + Hadamard NVFP4 cache)` | **PASS** | 4.86 | `PASS` |
| `rope_parity --selftest (1M..4M pure-FP32 4-part 2*pi modulo parity)` | **PASS** | 0.19 | `rope_parity OK` |
| `qsa_dec_attn_parity (opt-in sm_89 FP32-acc MMA allow_tc=true & bitwise allow_tc=false)` | **PASS** | 26.24 | `qsa_dec_attn_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_prompt_attn_parity 4096 256 2 (NVFP4 V-bias + page=-1 & alignment guards)` | **PASS** | 18.40 | `FAILURES: 0` |
| `sampler_parity --selftest` | **PASS** | 10.07 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.27 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.38 | `DRAWN PARITY OK` |
| `iq_multi_parity` | **PASS** | 5.11 | `iq_multi_parity: 0 failures` |
| `dec_moe_parity --kq --35b (includes IQ4_XS+Q6_K & CPU double ref)` | **PASS** | 8.40 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq (27 GSQ-RCO pairs + CPU double ref)` | **PASS** | 10.27 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue)` | **PASS** | 4.22 | `dec_moe_parity: all bitwise equal` |
| `cuobjdump sm_89 single-GPU stack-frame <= 288 B + 0 B native 16-row v20 kernel audit (basalt)` | **PASS** | 0.23 | `OK: max qwen4exp sm_89 stack = 280 B <= 288 B (_ZN6basalt7kernels46_GLOBAL__N__908c928c_13_iq_kernels_cu_ff8f9ae917nativ` |
| `Dual-slot 16-row DFlash2 SLEEP -> WAKE + post-wake concurrent decode` | **PASS** | 9.61 | `OK: dual-slot DFlash2 SLEEP (VRAM=5161.0 MiB) -> WAKE + 2-slot concurrent decode (4.68s)` |

## 2. Stage 2A Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup (`tools/batch_identity.py --slots 2`)

| Run Label | Pinned Slots | KV + Indexer | Drafter | Greedy Verdict (`batch=1 == alone == together`) | Concurrent Aggregate `tok/s` | Total Tokens / Wall (s) | RAM Experts |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| GSQ-RCO (v20 基线 · DFlash2) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **276.0 tok/s** | `512 tok / 1.86s` | `0` |
| GSQ-RCO (v20-fix2 同二进制对照 · --drafter mtp) | `5000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **193.2 tok/s** | `512 tok / 2.65s` | `0` |
| GSQ-RCO (v20-fix2 原生单拍 16 行核 · DFlash2 int8+fp32) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **251.0 tok/s** | `512 tok / 2.04s` | `0` |
| GSQ-RCO (v20-fix2 原生单拍 16 行核 · DFlash2 nvfp4+fp32) | `5000` | `nvfp4+fp32` | `auto` | **BATCH IDENTICAL** | **266.3 tok/s** | `512 tok / 1.92s` | `0` |
| UD-IQ4_XS (v20 基线 · DFlash2) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **196.7 tok/s** | `512 tok / 2.60s` | `0` |
| UD-IQ4_XS (v20-fix2 同二进制对照 · --drafter mtp) | `4000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **138.1 tok/s** | `512 tok / 3.71s` | `0` |
| UD-IQ4_XS (v20-fix2 原生单拍 16 行核 · DFlash2 int8+fp32) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **201.8 tok/s** | `512 tok / 2.54s` | `0` |
| UD-Q5_K_XL (v20 基线 · DFlash2) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **117.4 tok/s** | `512 tok / 4.36s` | `0` |
| UD-Q5_K_XL (v20-fix2 同二进制对照 · --drafter mtp) | `2800` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **98.2 tok/s** | `512 tok / 5.21s` | `0` |
| UD-Q5_K_XL (v20-fix2 原生单拍 16 行核 · DFlash2 int8+fp32) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **129.6 tok/s** | `512 tok / 3.95s` | `0` |

## 3. Stage 2B Single-Stream (`batch=1`, `kVerifyMaxT=8`) `512K` Non-Regression (`basalt-bench`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v20 单流 512K 基线 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 79.1% | `512k-nvfp4` | **5,978** / `6,302` | **7,074** / `7,100` | 286.1 / **266.2** · 58.5% · dl=3.24 | 525.7 / **521.7** · 93.6% · dl=6.91 | 229.1 / **226.3** · 47.3% · dl=2.53 |
| GSQ-RCO (v20-fix2 单流 512K 零增量显存隔离核验 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 77.7% | `512k-nvfp4` | **5,984** / `6,219` | **7,068** / `7,096` | 257.4 / **267.2** · 54.9% · dl=3.17 | 516.7 / **516.7** · 93.1% · dl=6.90 | 222.8 / **220.4** · 46.3% · dl=2.48 |
| UD-IQ4_XS (v20 单流 512K 基线) | `5057` (8.03 GiB) | 55.1% | `512k-nvfp4` | **4,607** / `4,857` | **6,814** / `6,820` | 224.0 / **221.5** · 50.9% · dl=3.22 | 475.1 / **477.7** · 95.0% · dl=6.88 | 193.5 / **196.8** · 46.9% · dl=2.23 |
| UD-IQ4_XS (v20-fix2 单流 512K 零增量显存隔离核验) | `5057` (8.03 GiB) | 57.6% | `512k-nvfp4` | **4,595** / `4,778` | **6,800** / `6,803` | 220.3 / **254.3** · 54.2% · dl=3.49 | 469.8 / **472.0** · 94.6% · dl=6.87 | 198.6 / **196.6** · 46.7% · dl=2.35 |

## 4. Stage 3 Live HTTP `*-dual` Concurrent Workload Matrix, `ov_active` Overlapped Prefill & Lifecycle

| Mode | Init VRAM Slots | Drafter | `struct + struct` Agg `tok/s` | `code + code` Agg `tok/s` | `conv + conv` Agg `tok/s` | `code + prose` Asymmetric `tok/s` | `ov_active` (`decode + 12K prefill`) | `/v1/vram` + `/v1/trim` + `SLEEP/WAKE` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `gsq-dual` | `7088` | `dflash2 (3-store 16-row)` | **555.1 tok/s** (`s1:dl=7.1/94%, s2:dl=7.1/94%`) | **363.6 tok/s** (`s2:dl=3.9/67%, s1:dl=3.6/61%`) | **270.2 tok/s** (`s1:dl=2.1/40%, s2:dl=2.1/41%`) | **316.9 tok/s** (`s2:dl=4.3/75%, s2:dl=2.5/46%`) | **PASS** (`126.2 t/s (s1:dl=3.5/56%, s2:dl=3.0/59%, ov=91w/5c)`) | **PASS (vram-guard=400+trim+sleep/wake=OK)** |
| `iq4-dual` | `4768` | `dflash2 (3-store 16-row)` | **458.8 tok/s** (`s2:dl=7.2/97%, s1:dl=7.1/94%`) | **257.4 tok/s** (`s2:dl=3.7/62%, s2:dl=2.6/53%`) | **234.8 tok/s** (`s1:dl=2.3/48%, s2:dl=2.0/41%`) | **238.0 tok/s** (`s1:dl=3.7/63%, s2:dl=2.0/43%`) | **PASS** (`109.5 t/s (s2:dl=3.3/59%, s1:dl=2.8/58%, ov=118w/4c)`) | **PASS (vram-guard=400+trim=OK)** |
| `q5-dual` | `3331` | `dflash2 (3-store 16-row)` | **297.7 tok/s** (`s2:dl=7.2/95%, s1:dl=7.0/94%`) | **213.9 tok/s** (`s2:dl=4.1/72%, s1:dl=3.8/62%`) | **168.3 tok/s** (`s1:dl=2.3/45%, s2:dl=2.1/43%`) | **144.4 tok/s** (`s2:dl=3.5/46%, s2:dl=2.2/40%`) | **PASS** (`85.9 t/s (s1:dl=3.3/60%, s2:dl=2.5/55%, ov=123w/4c)`) | **PASS (vram-guard=400+trim=OK)** |

## 5. 引擎级批次剖析、`v19` vs `v20` 同场 AB 对照、`--profile` 微架构归因与缺陷闭环

### 5.1 Stage 2A `batch_identity` 引擎逐窗分解（固定显存槽位，`--slots 2 --tokens 256`）

从 `/tmp/basalt-iter20-final/batch_id_logs_*/batch_identity.2.log` 末尾并发阶段（`together`）提取的精确引擎指标如下（全部 **10/10** 组均实现 **`BATCH IDENTICAL`**，且 `PCIe = 0.00`、`RAM Experts = 0`）：

| 档位与配置 | 固定槽位 | 引擎聚合 `tok/s`（墙钟 `tok/s`） | 较 `v19 DFlash2` 增幅 | 窗口数 / 平均行数 | `run ms/win`（**`GPU-reach` + `CPU`**） | `GPU-reach` 净降幅 | `draft ms/win`（每槽） | 草稿接受 / 提议 |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSQ-RCO` `v19` (`DFlash2 int8`) | `5000` | `258.9` (`248.8`) | 基线 | `116` / `5.75` | `14.55` (**`6.95`** + `6.74`) | — | `1.59` (`1.22`) | `359 / 515` |
| `GSQ-RCO` `v20` (`--drafter mtp`) | `5000` | `185.3` (`180.4`) | `-28.4%` (`MTP`) | `124` / `4.83` | `13.79` (`5.99` + `7.10`) | — | `7.71` (`4.83`) | `313 / 401` |
| **`GSQ-RCO` `v20` (`DFlash2 int8`)** | `5000` | **`273.1`** (**`261.6`**) | **`+5.5%` / `+5.1%`** | `109` / `6.08` | `14.61` (**`6.46`** + `7.38`) | **`-0.49 ms` (`-7.1%`)** | `1.63` (`1.23`) | `366 / 518` |
| **`GSQ-RCO` `v20` (`DFlash2 nvfp4`)** | `5000` | **`284.8`** (**`272.5`**) | **`+10.0%` / `+9.5%`** | `111` / `5.86` | `13.63` (**`6.43`** + `6.46`) | **`-0.52 ms` (`-7.5%`)** | `1.63` (`1.23`) | `364 / 504` |
| `UD-IQ4_XS` `v19` (`DFlash2 int8`) | `4000` | `191.2` (`183.5`) | 基线 | `103` / `6.18` | `23.07` (**`7.69`** + `14.48`) | — | `1.63` (`1.21`) | `372 / 498` |
| `UD-IQ4_XS` `v20` (`--drafter mtp`) | `4000` | `145.5` (`140.9`) | `-23.9%` (`MTP`) | `116` / `5.06` | `21.24` (`6.66` + `13.87`) | — | `8.01` (`5.05`) | `327 / 403` |
| **`UD-IQ4_XS` `v20` (`DFlash2 int8`)** | `4000` | **`198.5`** (**`189.9`**) | **`+3.8%` / `+3.5%`** | `103` / `6.17` | `22.12` (**`6.90`** + `14.43`) | **`-0.79 ms` (`-10.3%`)** | `1.64` (`1.21`) | `372 / 497` |
| `UD-Q5_K_XL` `v19` (`DFlash2 int8`) | `2800` | `136.7` (`130.9`) | 基线 | `106` / `6.13` | `31.99` (**`7.91`** + `22.28`) | — | `1.65` (`1.23`) | `369 / 508` |
| `UD-Q5_K_XL` `v20` (`--drafter mtp`) | `2800` | `102.1` (`98.9`) | `-25.3%` (`MTP`) | `125` / `4.80` | `29.53` (`6.71` + `21.43`) | — | `9.21` (`5.99`) | `319 / 408` |
| **`UD-Q5_K_XL` `v20` (`DFlash2 int8`)** | `2800` | **`141.7`** (**`135.6`**) | **`+3.7%` / `+3.6%`** | `106` / `6.10` | `30.74` (**`7.12`** + `21.82`) | **`-0.79 ms` (`-10.0%`)** | `1.66` (`1.24`) | `369 / 505` |

> **注**：`tools/batch_identity.py` 两槽分别跑 `conv`（短接受）与 `struct`（长接受），平均窗宽仅 `5.75–6.18` 行，且 `UD-IQ4_XS` / `UD-Q5_K_XL` 在固定低槽数下大部分窗时消耗在 CPU 专家（`14.4 / 21.8 ms`）；即便如此，三档模型上的 **`CUDA0 GPU-reach wait` 仍稳定净降 `-0.49 ~ -0.79 ms`（`-7.1% ~ -10.3%`）**，全量墙钟与引擎 `tok/s` 均稳定反超 `v19`（`+3.5% ~ +9.5%`）。同时，Stage 2B 单流 `512K` 验证显存分配与 `v19` 逐字节一致（`GSQ-RCO`: `7549` 槽 / `58.0 MiB`；`UD-IQ4_XS`: `5057` 槽 / `63.4 MiB`；均严格 **`+0 B`**），单窗验证耗时无回退（`GSQ tg struct warm`: `14.14 -> 14.01 ms/win`, `527.1 -> 529.2 tok/s`；`IQ4 tg struct`: `15.92/15.73 -> 15.87/15.91 ms/win`）。

### 5.2 Stage 3 背靠背 `v19` vs `v20` 实盘 HTTP AB 对照与三档引擎汇总

在同机同配置 `configs/qwen4-gsq-dual.json` 与 `configs/qwen4-iq4-dual.json` 上使用完全一致的 5 组并发负载完成 `build-v19`（两拍宿主切片）与 `build-v20@491bcf08aa09`（原生单拍 16 行核 + `patch/0040` 优化）的背靠背同场实测（工作目录 `/tmp/basalt-iter20-final/ab_http/summary.json`）：

| 预设与并发负载（`seed=42/43`, `rd=0.0`） | `v19` HTTP / 引擎 `tok/s`（行数 · `GPU-reach`） | `v20` HTTP / 引擎 `tok/s`（行数 · `GPU-reach`） | HTTP / 引擎净增幅 | **`GPU-reach` 净降幅** | `rows/s` 净增幅 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `gsq-dual` `struct_cold` (`512t`, `T=0.0`) | `542.3` / `632.7` (`15.35` 行 · `17.24 ms`) | **`583.0`** / **`689.6`** (`15.15` 行 · **`13.46 ms`**) | **`+7.5%` / `+9.0%`** | **`-3.78 ms` (`-21.9%`)** | `655.7 -> 726.0` (`+10.7%`) |
| **`gsq-dual` `struct_warm` (`512t`, `T=0.0`)** | `596.0` / `642.4` (`15.35` 行 · `17.44 ms`) | **`652.4`** / **`720.1`** (`14.80` 行 · **`14.91 ms`**) | **`+9.5%` / `+12.1%`** | **`-2.53 ms` (`-14.5%`)** | `665.7 -> 729.2` (`+9.5%`) |
| **`gsq-dual` `code + code` (`384t`, `T=0.0`)** | `328.9` / `391.2` (`9.50` 行 · `11.05 ms`) | **`413.2`** / **`477.1`** (`10.52` 行 · **`10.38 ms`**) | **`+25.6%` / `+22.0%`** | **`-0.67 ms` (`-6.1%`, 行数 `+1.02`)** | `546.5 -> 628.3` (`+15.0%`) |
| `gsq-dual` `conv + conv` (`384t`, `T=0.6`) | `262.8` / `283.0` (`5.82` 行 · `8.58 ms`) | **`264.6`** / **`284.1`** (`5.88` 行 · **`8.49 ms`**) | `+0.7%` / `+0.4%` | `-0.09 ms` (`-1.0%`) | `453.3 -> 459.7` (`+1.4%`) |
| `gsq-dual` `code + prose` (`384t`, `T=0/0.8`) | `278.6` / `342.7` (`8.04` 行 · `10.14 ms`) | **`305.6`** / **`365.5`** (`8.36` 行 · **`9.56 ms`**) | **`+9.7%` / `+6.7%`** | **`-0.58 ms` (`-5.7%`)** | `502.0 -> 554.0` (`+10.4%`) |
| `iq4-dual` `struct_cold` (`512t`, `T=0.0`) | `439.8` / `520.9` (`15.26` 行 · `14.14 ms`) | **`462.7`** / **`556.4`** (`15.15` 行 · **`11.62 ms`**) | **`+5.2%` / `+6.8%`** | **`-2.52 ms` (`-17.8%`)** | `544.4 -> 585.8` (`+7.6%`) |
| **`iq4-dual` `struct_warm` (`512t`, `T=0.0`)** | `506.8` / `558.6` (`15.11` 行 · `14.64 ms`) | **`567.0`** / **`631.8`** (`15.01` 行 · **`12.14 ms`**) | **`+11.9%` / `+13.1%`** | **`-2.50 ms` (`-17.1%`)** | `585.9 -> 640.4` (`+9.3%`) |
| `iq4-dual` `code + code` (`384t`, `T=0.0`) | `276.2` / `317.8` (`9.47` 行 · `10.28 ms`) | `261.2` / **`330.9`** (`8.74` 行 · **`8.80 ms`**) | `-5.4%` / **`+4.1%`** | **`-1.48 ms` (`-14.4%`)** | `451.8 -> 457.1` (`+1.2%`) |
| `iq4-dual` `conv + conv` (`384t`, `T=0.6`) | `224.7` / `237.0` (`6.39` 行 · `9.10 ms`) | **`227.9`** / **`253.2`** (`6.26` 行 · **`8.74 ms`**) | `+1.4%` / **`+6.8%`** | **`-0.36 ms` (`-4.0%`)** | `381.7 -> 414.1` (`+8.5%`) |
| `iq4-dual` `code + prose` (`384t`, `T=0/0.8`) | `221.4` / `278.6` (`8.41` 行 · `9.34 ms`) | **`229.2`** / **`281.1`** (`8.38` 行 · **`8.05 ms`**) | **`+3.5%` / `+0.9%`** | **`-1.29 ms` (`-13.8%`)** | `404.3 -> 415.6` (`+2.8%`) |

Stage 3 官测全量运行（`/tmp/basalt-iter20-final`）三档引擎批次汇总如下（`gsq-dual` 与 `iq4-dual` 全程 `0.0 GiB` SSD 溢出；`q5-dual` 仅静态置放 `2.1 GiB` / `950` 个专家于 SSD）：

| 生产预设 | 阶段 | 引擎聚合 `tok/s`（HTTP `tok/s`） | 平均行数（活跃槽） | `run ms/win`（`GPU-reach + CPU`） | `commit + draft ms/win` | 备注 |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| `gsq-dual` (`7090` 槽) | `struct+struct` | **`697.7`** (`558.1`) | `15.17` (`2.00`) | `18.28` (**`13.19`** + `3.43`) | `0.12 + 2.21` | `732.3 rows/s`, `VRAM hits 116.85` |
| `gsq-dual` | `code+code` | **`408.8`** (`365.9`) | `8.80` (`1.92`) | `12.82` (**`9.49`** + `2.16`) | `0.10 + 2.09` | `582.3 rows/s`, `VRAM hits 67.25` |
| `gsq-dual` | `conv+conv` | **`299.1`** (`276.4`) | `6.48` (`1.96`) | `11.08` (**`8.91`** + `0.98`) | `0.08 + 2.03` | `488.1 rows/s`, `VRAM hits 50.70` |
| `gsq-dual` | `code+prose` | **`373.7`** (`294.2`) | `8.53` (`1.99`) | `13.07` (**`9.59`** + `2.21`) | `0.08 + 2.13` | `555.2 rows/s`, 非对称收敛 `dl=3.6/2.3` |
| `gsq-dual` | `ov_active` (`27.3K`) | `98.2` 并发期 (`127.7` 总) | `5.30` (`1.00`) | `37.89` (`33.65 + 2.90`) | `0.09 + 3.59` | **`ov=81w/5c`**（`pp 5,634 tok/s`） |
| `iq4-dual` (`4770` 槽) | `struct+struct` | **`543.5`** (`436.7`) | `15.04` (`1.98`) | `23.59` (**`11.33`** + `10.58`) | `0.11 + 2.24` | `575.3 rows/s`, `VRAM hits 107.48` |
| `iq4-dual` | `code+code` | **`372.4`** (`297.0`) | `8.90` (`1.96`) | `15.74` (**`9.00`** + `5.62`) | `0.10 + 2.15` | `486.5 rows/s`, `VRAM hits 64.90` |
| `iq4-dual` | `conv+conv` | **`262.0`** (`236.4`) | `6.06` (`1.96`) | `12.85` (**`8.57`** + `3.11`) | `0.08 + 2.01` | `402.2 rows/s`, `VRAM hits 45.14` |
| `iq4-dual` | `code+prose` | **`295.0`** (`260.4`) | `7.80` (`1.97`) | `15.58` (**`8.05`** + `6.50`) | `0.09 + 2.10` | `431.9 rows/s`, 非对称收敛 `dl=3.5/2.2` |
| `iq4-dual` | `ov_active` (`27.4K`) | `79.6` 并发期 (`108.8` 总) | `4.63` (`1.00`) | `34.91` (`25.47 + 8.31`) | `0.10 + 2.61` | **`ov=121w/4c`**（`pp 4,864 tok/s`） |
| `q5-dual` (`3336` 槽) | `struct+struct` | **`274.8`** (`207.2`) | `15.02` (`1.98`) | `48.35` (**`10.27`** + `35.32`) | `0.12 + 2.17` | `285.6 rows/s`, `VRAM hits 96.68` |
| `q5-dual` | `code+code` | **`221.4`** (`178.6`) | `9.16` (`1.97`) | `26.41` (**`8.71`** + `15.32`) | `0.11 + 2.19` | `305.4 rows/s`, 较 v19 HTTP `+30.8%` |
| `q5-dual` | `conv+conv` | **`163.4`** (`154.6`) | `5.84` (`1.96`) | `19.02` (**`8.32`** + `9.85`) | `0.09 + 2.09` | `250.2 rows/s`, 较 v19 HTTP `+35.3%` |
| `q5-dual` | `code+prose` | **`182.1`** (`157.2`) | `8.55` (`1.97`) | `28.74` (**`8.12`** + `18.35`) | `0.09 + 2.17` | `266.1 rows/s`, 较 v19 HTTP `+26.0%` |
| `q5-dual` | `27.3K` 并发阶段 | **`176.7`** (`78.2` 含读) | `8.96` (`1.96`) | `30.85` (**`8.86`** + `19.64`) | `0.10 + 2.22` | `beside_=false` 安全独占读（`4,600 tok/s`）后恢复双并发 |

### 5.3 `--profile` 逐阶段对比（`v19` → `v20 Run 1` → `v20 Run 2`）与核心算子微基准

在 `gsq-dual` 热态 `struct_warm`（`512t/槽`, `avg ~15.0 rows/win`）下开启 `--profile` 逐阶段打点，清晰揭示初测（Run 1）不升反降与 `patch/0040`（Run 2）全面反超的精确毫秒归因：

| `gsq-dual` GPU 阶段（`ms/window`，`avg ~15.0 rows`） | `v19`（两拍切片） | `v20 Run 1`（原 `0037..0039`） | **`v20 Run 2`（终版 `patch/0040`）** | Run 2 相对 `v19` | Run 2 相对 Run 1 |
| :--- | ---: | ---: | ---: | :---: | :---: |
| GDN `hc-read0`（30L `hc8_gr` + inline `q8_1`） | `2.01` | `2.51` (**`+0.50`** 劣化) | **`1.63`** | **`-0.38 ms`** | **`-0.88 ms`** |
| GDN `out-proj`（含 `qkv+z+rec+out` 稠密 `dense_tc`） | `3.64` | `2.96` (`-0.68`) | **`2.90`** | **`-0.74 ms`** | `-0.06 ms` |
| GDN `hc-read1+router`（30L `hc8_gr` + 路由） | `2.37` | `2.85` (**`+0.48`** 劣化) | **`2.09`** | **`-0.28 ms`** | **`-0.76 ms`** |
| GDN `shared+quant`（30L 共享专家 `Q8_0`） | `1.28` | `1.40` (`+0.12`) | **`1.29`** | `+0.01 ms` | `-0.11 ms` |
| QSA `hc-read0`（10L `hc8_gr` + inline `q8_1`） | `0.55` | `0.67` (**`+0.12`** 劣化) | **`0.44`** | **`-0.11 ms`** | **`-0.23 ms`** |
| QSA `q8+kv-idx`（10L `wq` `dense_tc` + `wk/wv/wiq/wik` `bf16`） | `1.07` | `1.10` (**`+0.03`** 无收益) | **`0.82`** | **`-0.25 ms`** | **`-0.28 ms`** |
| QSA `out-proj`（10L `Q5_K` `dense_tc`） | `0.27` | `0.19` (`-0.08`) | **`0.19`** | **`-0.08 ms`** | `0.00 ms` |
| QSA `hc-read1+router`（10L `hc8_gr` + 路由） | `0.79` | `0.95` (**`+0.16`** 劣化) | **`0.70`** | **`-0.09 ms`** | **`-0.25 ms`** |
| LM `head`（`output_hc` + `q6k_vhead` 248K 词表） | `1.54` | `1.27` (`-0.27`) | **`1.27`** | **`-0.27 ms`** | `0.00 ms` |
| GDN + QSA `VRAM hits`（路由 MoE 专家命中，~118 次/层窗） | `8.22` | `8.35` (`+0.13`) | `8.39` | `+0.17 ms`（结构下限） | `+0.04 ms` |
| **GPU 总计（`--profile` 事件总和）** | **`22.92`** | **`23.47`** (**`+0.55`** 回退) | **`20.88`** | **`-2.04 ms` (`-8.9%`)** | **`-2.59 ms` (`-11.0%`)** |
| **非打点实测 `CUDA0 GPU-reach` / HTTP（同场 `struct_warm`）** | `16.85 ms` / `565.3` | `17.34 ms` / `555.7` | **`15.04 ms` / `653.2`** | **`-1.81 ms` / `+15.5%`** | **`-2.30 ms` / `+17.5%`** |

关键算子独立微基准（`RTX 4070 sm_89`, `11,901 MHz`）：
- **`hc8_gr_read_multi`（`2048×256` `cold+q8`）**：`v19` 两拍估算 `74.5 us` → `v20 Run 1` **`87.15 us`**（`53 GB/s`, 劣化） → **`v20 Run 2` `54.36 us`**（`86 GB/s`, 较 Run 1 **`1.60×`**、较两拍 **`-20.1 us`**）；`2560×320 T=16`：`119.5 us -> 83.7 us`；`T=1..8` 零回退（`T=8: 35.94 us`）。
- **`bf16_gemv_fp32_mmvf_multi`（`2048×512` `T=16`）**：`v19` 两拍 `29.11 us` → `v20 Run 1` **`39.34 us`**（128 KiB L1 抖动劣化） → **`v20 Run 2` (`NR=4`) `24.62 us`**（较 Run 1 **`1.60×`**、较两拍 `-4.49 us`）；`T=12` (`NR=2`)：`22.52 -> 19.42 us`。
- **`dense_tc`（`2048×8192` `Q4_K` / `IQ4_XS`）**：`sm_89` 默认切换至 `launch_s`（`dense_tc_tile_max_smem=0`）后，`Q4_K` `T=8: 35.82 -> 33.12 us`、`T=16: 50.12 -> 40.35 us`（`-19.5%`）；`IQ4_XS` `T=16: 42.15 -> 37.63 us`（`-10.7%`）。
- **`q6k_vhead`（`65536` 行冷态 `spread`）**：`n_in=2048` `T=8: 143.0 us -> T=16: 198.0 us`（较 `q6k_head 787.9 us` 达 **`3.98×`**）；`n_in=2560` `T=8: 177.2 us -> T=16: 235.9 us`（**`3.28×`**）；`q6k_head_mmvq_rows_multi` `1..16` 列全量逐位一致。

> **为什么 `15.1` 行 `GPU-reach` 实测降至 `14.91 ms`（`IQ4` `12.14 ms`）而非计划预估的 `~11.5–12.5 ms`？** `--profile` 明确指出：`GSQ-RCO` 在 `R = 15` 时的 **`VRAM hits`（路由 MoE 专家组算子）独占 `8.39 ms`（占非专家外其余 GPU 时间仅剩 `12.49 ms`）**——当行数从 `8` 翻倍至 `15` 时，单层窗口激活的去重 VRAM 专家命中数几乎翻倍（`~64 -> 118` 次/层窗），该部分属于 `native_expert_grouped` 而非稠密/HC/Head 核，在 `v20` 中已将非专家可压缩区间的冗余全部榨干（`-2.04 ms` `--profile` / `-2.53 ms` `GPU-reach`），同时精确锁定了 `iter/v21`（多行融合路由 MoE 专家核）的下一个最高 ROI 目标。

### 5.4 本轮实测定位并闭环修复的问题（`patch/0040` + 外层测试脚本）

详尽根因分析与 SASS/微架构归因见完整实施报告 [basalt_ada_implementation_report_iteration20.md](../archive/iterations/v20/implementation_report.md)，摘要如下：

1. **引擎 4 大类修复（`Basalt-Ada@491bcf08aa09` / [0040-fix-kernels-cmake-eliminate-sm_89-stack-spills-fix-g.patch](../../patch/0040-fix-kernels-cmake-eliminate-sm_89-stack-spills-fix-g.patch)）**：
   - `CMakeLists.txt`：`gr_parity` 补充链接 `model_qwen4exp_engine`，修复 `--testing` 全量构建时 `basalt::core::active_geometry()` 未定义符号链接失败（67/67 目标零告警通过）。
   - `hc8_gr.cu`：将 `9..16` 行宽路径重构为单发射双编译期子趟 `hc8_down_wide_kernel<TB, 3>`（降低 `xn` L2 流量 `1.5×`）与去过度展开 + 双流配对 `(c0, c0+1)` 的 `hc8_up_wide_kernel` / `hc8_up_q8_wide_kernel`（消除 152 KiB SASS I-cache 抖动与 4× 冗余 `slo4` `LDS.128`），并固化 `<6, 3, true>` `minBlocks=4`，消除全部 7 个 `hc8_*` 栈溢出（`8–32 B -> 0 B`）并使 `2048×256 T=16 cold+q8` 从 `87.15 us` 骤降至 `54.36 us`（`1.60×`）。
   - `native_bf16.cu` + `route_window_parity.cpp`：新增多行复用激活的 `bf16_f32_mmvf_multi_nr_kernel`（`9..12` 行 `NR=2`、`13..16` 行 `n_out>=184` 用 `NR=4`），根治 `16 × 8 KiB = 128 KiB` 超出 SM L1 导致的 65.5 MB L2 重复读取（`2048×512 T=16: 39.34 -> 24.62 us`），同步扩展 `route_window_parity` 覆盖 `n_out ∈ {256, 512, 129, 1}`、`T ∈ {2..16}` 逐位验证。
   - `dense_tc.cu`：`sm_80/sm_89` 设 `dense_tc_tile_max_smem() = 0`（默认 `launch_s` 保留 `>=64 KiB` L1 空间，全线加速 `T=1..16`），并消除 `dense_tc_kernel<13,3,1,1,1>`（`8 B -> 0 B`）、`dense_tc_tile_kernel<11,0,*,2>`（`8 B -> 0 B`）以及 `dense_tc_pair_block` 中因 `const PairMat& m = second ? m1 : m0;` 导致的全部 10 个实例化 **`48 B` 本地栈帧 -> `0 B`**，实现 **`353/353` 被审计 `v17..v20` 核函数严格 `0 B` 栈帧**。
2. **外层验收脚本修复（[tests/test-iter20.sh](../../tests/test-iter20.sh)）**：
   - 修复 `--build` 误调 `build-basalt.sh v19` 为 `v20`；Stage 3 报告合成器补齐 `struct + struct` 列；Stage 1 补齐 `route_window_parity`、`qsa_seg_parity`、`nvfp4_idx_fp8_host_test` 与全部新内核（含 `dense_tc_kernel`、`dense_tc_pair_kernel`、`hc8_*_wide_kernel`、`bf16_f32_mmvf_multi_nr_kernel`）的 `0 B` 栈审计；Stage 0 补丁门禁更新至 `40` 枚（`0001..0040`）。
3. **40 枚补丁零字节重放核验**：从 `kurryn/main@620095845f86` 在纯净克隆 `/tmp/basalt-replay-v20` 顺序执行 `git am --3way patch/0001..0040-*.patch`，零冲突应用且 `git diff 491bcf08aa09 | wc -c` 严格为 **`REPLAY_40_PATCH_DIFF_BYTES = 0`**，12 份生产 JSON 配置 **`CONFIGS_DIFF_BYTES = 0`**，完整非 `--quick` 官测 `23/23` 门禁以退出码 `0` 收口。
