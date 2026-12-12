# Basalt-Ada Iteration 20 (`iter/v20`) Native Single-Beat 16-Row `sm_89` Verify Kernels Verification Report

- **Timestamp**: `2026-12-11T11:38:18+08:00` · **Runner**: `manual` · **Seed**: `42`
- **Basalt-Ada**: `iter/v20@18e9069ecac7` · **Scripts**: `iter/v20@dc43746eaa2e`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11922 MiB` · `Linux 7.3.8-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v20` · **Work Dir**: `/tmp/basalt-iter20-results-20261211-113818` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `kVerifyMaxT = 8` (solo) / `kBatchVerifyMaxT = 16` (`batch == 2`), `ple-io = "direct"` (`4M` cache)

## 1. Stage 0 & Stage 1 Correctness / Stack-Frame / Parity Gates (`26/26` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + dual parallel=2 + 44-patch plain-text audit` | **PASS** | 1.65 | `OK: 12 JSON configs & 44 orthogonal topic patches (0001..0044) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.07 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `tools/convert & serve Python unit tests` | **PASS** | 23.72 | `OK` |
| `run-qwen4.sh SIGTERM forwarding + TMP_CFG/LOG_FILE cleanup self-test` | **PASS** | 0.94 | `OK: run-qwen4.sh forwards non-group SIGTERM, preserves pure-LOG_FILE & fast-fail exit codes, flushes tee, and removes TM` |
| `offline g++ C++20 host unit suite (dual_dflash2_plan_test + v20_fix1_host_test)` | **PASS** | 1.64 | `v20_fix1_host_test: ok` |
| `dual_dflash2_plan_test (dual-constant 8/16 + 8+8 & 8+3 batch_round + 3-store ctx_rows + DraftPolicy)` | **PASS** | 0.00 | `dual_dflash2_plan_test: ok` |
| `v20_fix1_host_test (QSA prefill plan + folded admit_draft + persistent DraftPolicy + wide sampler tail)` | **PASS** | 0.00 | `v20_fix1_host_test: ok` |
| `dense_tc_parity (native single-beat 1..16-col sm_89 MMA across 9 quant formats + dense_tc_pair)` | **PASS** | 2.52 | `PASS` |
| `q6k_vhead_parity 65536 5 (native single-beat 1..16-col TC vscore + vrescore + col_from invariance)` | **PASS** | 5.66 | `q6k_vhead_parity: OK` |
| `q6k_head_parity 8192 5 (native single-beat 1..16-col q6k_head_mmvq & rows_multi bitwise)` | **PASS** | 0.95 | `q6k_head_parity: OK (bitwise)` |
| `hc8_parity --bench (native single-beat 1..16-row hc8_gr + inline FTZ/IEEE q8_1 + L2 microbench)` | **PASS** | 1.47 | `hc8_parity: ok` |
| `gr_parity --selftest (kFusedGrMaxT=16 single-beat fused_gr_read_multi + CUDA Graph replay)` | **PASS** | 0.26 | `gr_parity OK` |
| `route_window_parity (1..16-row bf16_mmvf_multi NR=2/4 + 256-CTA fused router bitwise)` | **PASS** | 0.41 | `route_window_parity OK` |
| `qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)` | **PASS** | 1.10 | `qsa_scores_parity: OK` |
| `qsa_seg_parity (G=8 & G=12 nvfp4/int8/fp16 segmented batch attention)` | **PASS** | 12.70 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `nvfp4_idx_fp8_host_test (NVFP4/FP8 E4M3 host precision contract)` | **PASS** | 1.36 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `kv_stream_parity` | **PASS** | 26.89 | `PASS (G=8 & G=12)` |
| `sampler_parity --selftest` | **PASS** | 9.99 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.22 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.17 | `DRAWN PARITY OK` |
| `iq_multi_parity` | **PASS** | 5.08 | `iq_multi_parity: 0 failures` |
| `dec_moe_parity --kq --35b` | **PASS** | 6.58 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue)` | **PASS** | 4.27 | `dec_moe_parity: all bitwise equal` |
| `cuobjdump sm_89 single-GPU stack-frame <= 288 B + 0 B native 16-row v20 kernel audit (basalt)` | **PASS** | 0.23 | `OK: max qwen4exp sm_89 stack = 280 B <= 288 B (_ZN6basalt7kernels46_GLOBAL__N__908c928c_13_iq_kernels_cu_ff8f9ae917nativ` |
| `Dual-slot 16-row DFlash2 SLEEP -> WAKE + post-wake concurrent decode` | **PASS** | 9.62 | `OK: dual-slot DFlash2 SLEEP (VRAM=5159.0 MiB) -> WAKE + 2-slot concurrent decode (4.68s)` |

## 2. Stage 2A Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup (`tools/batch_identity.py --slots 2`)

| Run Label | Pinned Slots | KV + Indexer | Drafter | Greedy Verdict (`batch=1 == alone == together`) | Concurrent Aggregate `tok/s` | Total Tokens / Wall (s) | RAM Experts |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| GSQ-RCO (v19 两拍宿主切片基线 · DFlash2) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **256.6 tok/s** | `512 tok / 2.00s` | `0` |
| GSQ-RCO (v20 同二进制对照 · --drafter mtp) | `5000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **183.9 tok/s** | `512 tok / 2.78s` | `0` |
| GSQ-RCO (v20 原生单拍 16 行核 · DFlash2 int8+fp32) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **273.3 tok/s** | `512 tok / 1.87s` | `0` |
| GSQ-RCO (v20 原生单拍 16 行核 · DFlash2 nvfp4+fp32) | `5000` | `nvfp4+fp32` | `auto` | **BATCH IDENTICAL** | **270.5 tok/s** | `512 tok / 1.89s` | `0` |
| UD-IQ4_XS (v19 两拍宿主切片基线 · DFlash2) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **190.6 tok/s** | `512 tok / 2.69s` | `0` |
| UD-IQ4_XS (v20 同二进制对照 · --drafter mtp) | `4000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **141.5 tok/s** | `512 tok / 3.62s` | `0` |
| UD-IQ4_XS (v20 原生单拍 16 行核 · DFlash2 int8+fp32) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **192.5 tok/s** | `512 tok / 2.66s` | `0` |
| UD-Q5_K_XL (v19 两拍宿主切片基线 · DFlash2) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **130.5 tok/s** | `512 tok / 3.92s` | `0` |
| UD-Q5_K_XL (v20 同二进制对照 · --drafter mtp) | `2800` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **100.4 tok/s** | `512 tok / 5.10s` | `0` |
| UD-Q5_K_XL (v20 原生单拍 16 行核 · DFlash2 int8+fp32) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **131.2 tok/s** | `512 tok / 3.90s` | `0` |

## 3. Stage 2B Single-Stream (`batch=1`, `kVerifyMaxT=8`) `512K` Non-Regression (`basalt-bench`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v19 单流 512K 基线 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 80.5% | `512k-nvfp4` | **5,952** / `6,246` | **7,125** / `7,152` | 254.4 / **270.4** · 53.8% · dl=3.27 | 524.2 / **524.5** · 94.3% · dl=6.91 | 225.8 / **225.5** · 47.2% · dl=2.53 |
| GSQ-RCO (v20 单流 512K 零增量显存隔离核验 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 80.0% | `512k-nvfp4` | **5,918** / `6,243` | **7,062** / `7,091` | 278.3 / **247.7** · 55.1% · dl=3.13 | 526.4 / **524.3** · 94.0% · dl=6.91 | 218.7 / **225.7** · 46.6% · dl=2.44 |
| UD-IQ4_XS (v19 单流 512K 基线) | `5057` (8.03 GiB) | 55.8% | `512k-nvfp4` | **4,515** / `4,755` | **6,888** / `6,886` | 220.9 / **237.9** · 53.1% · dl=3.25 | 467.9 / **475.1** · 94.1% · dl=6.88 | 197.7 / **202.7** · 47.7% · dl=2.30 |
| UD-IQ4_XS (v20 单流 512K 零增量显存隔离核验) | `5057` (8.03 GiB) | 56.6% | `512k-nvfp4` | **4,595** / `4,837` | **6,807** / `6,806` | 222.9 / **233.2** · 53.5% · dl=3.17 | 472.1 / **466.3** · 94.2% · dl=6.84 | 189.3 / **202.5** · 46.6% · dl=2.33 |

## 4. Stage 3 Live HTTP `*-dual` Concurrent Workload Matrix, `ov_active` Overlapped Prefill & Lifecycle

| Mode | Init VRAM Slots | Drafter | `struct + struct` Agg `tok/s` | `code + code` Agg `tok/s` | `conv + conv` Agg `tok/s` | `code + prose` Asymmetric `tok/s` | `ov_active` (`decode + 12K prefill`) | `/v1/vram` + `/v1/trim` + `SLEEP/WAKE` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `gsq-dual` | `7088` | `dflash2 (3-store 16-row)` | **561.8 tok/s** (`s2:dl=7.2/97%, s1:dl=7.1/94%`) | **352.6 tok/s** (`s2:dl=4.0/66%, s2:dl=3.2/62%`) | **267.1 tok/s** (`s2:dl=2.0/45%, s1:dl=1.9/42%`) | **301.9 tok/s** (`s1:dl=3.0/62%, s2:dl=2.2/48%`) | **PASS** (`127.8 t/s (s2:dl=3.5/65%, s1:dl=2.9/62%, ov=92w/5c)`) | **PASS (vram-guard=400+trim+sleep-ram-guard=OK)** |
| `iq4-dual` | `4769` | `dflash2 (3-store 16-row)` | **445.2 tok/s** (`s2:dl=7.2/97%, s1:dl=7.2/95%`) | **271.0 tok/s** (`s2:dl=3.9/66%, s2:dl=3.0/60%`) | **222.0 tok/s** (`s1:dl=2.0/48%, s2:dl=1.8/44%`) | **231.0 tok/s** (`s2:dl=3.5/69%, s2:dl=2.1/44%`) | **PASS** (`108.2 t/s (s1:dl=3.5/69%, s2:dl=2.5/56%, ov=101w/4c)`) | **PASS (vram-guard=400+trim=OK)** |
| `q5-dual` | `3334` | `dflash2 (3-store 16-row)` | **251.3 tok/s** (`s1:dl=7.1/94%, s2:dl=7.2/97%`) | **202.9 tok/s** (`s2:dl=3.7/67%, s1:dl=3.7/69%`) | **145.5 tok/s** (`s2:dl=2.1/53%, s1:dl=1.9/47%`) | **144.8 tok/s** (`s2:dl=3.1/72%, s2:dl=2.1/45%`) | **PASS** (`73.1 t/s (s1:dl=3.4/62%, s2:dl=2.5/56%)`) | **PASS (vram-guard=400+trim=OK)** |

