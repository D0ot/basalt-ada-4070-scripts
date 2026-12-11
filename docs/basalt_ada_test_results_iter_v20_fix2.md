# Basalt-Ada Iteration 20 (`iter/v20` / `iter/v20-fix2`) Native Single-Beat 16-Row `sm_89` Verify Kernels, 1M Precision & Opt-In `sm_89` Tensor Core Verification Report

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

