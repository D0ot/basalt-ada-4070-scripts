# Basalt-Ada Iteration 20 (`iter/v20` / `iter/v20-fix2`) Native Single-Beat 16-Row `sm_89` Verify Kernels, 1M Precision & Opt-In `sm_89` Tensor Core Verification Report

- **Timestamp**: `2026-12-12T06:14:49+08:00` · **Runner**: `manual` · **Seed**: `42`
- **Basalt-Ada**: `iter/v20-fix-test@483a7d59daed` · **Scripts**: `iter/v20-fix-test@f99cab019227`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11922 MiB` · `Linux 7.3.8-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v20-fix-test` · **Work Dir**: `/tmp/basalt-iter20-results-20261212-061449` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `kVerifyMaxT = 8` (solo) / `kBatchVerifyMaxT = 16` (`batch == 2`), `ple-io = "direct"` (`4M` cache)

## 1. Stage 0 & Stage 1 Correctness / Stack-Frame / Parity Gates (`69/69` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + dual parallel=2 + plain-text patch sequence audit` | **PASS** | 1.60 | `OK: 12 JSON configs & 58 orthogonal topic patches (0001..0058) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.10 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `Basalt-Ada static architecture & hygiene gates (model_layering + cu_includes + platform_boundary + stderr_logging + benchmarks + web_logs)` | **PASS** | 0.44 | `Log SSE parser and web log handler: passed` |
| `migrations, tools & serve Python unit tests (all 125 modules isolated)` | **PASS** | 115.61 | `OK: 125 Python test modules (migrations + tools + serve) passed (1993 unit tests total).` |
| `run-qwen4.sh SIGTERM forwarding + TMP_CFG/LOG_FILE cleanup self-test` | **PASS** | 1.11 | `OK: run-qwen4.sh forwards non-group SIGTERM, preserves pure-LOG_FILE & fast-fail exit codes, flushes tee, and removes TM` |
| `ENGINE_CONFIG_PATHS canonicalization & host C++20/PLE-Q8_0 unit suite (11 binaries)` | **PASS** | 23.80 | `Q8_0 PLE parity (160-dim, 170 B/row): 4096-row synthetic table, 164160 elements checked, OK` |
| `check_isa_isolation.py (zero EVEX/AVX-512 leakage outside isolated AVX-512 TUs)` | **PASS** | 8.25 | `0 function(s) outside the dispatched kernels use AVX-512` |
| `dual_dflash2_plan_test (dual-constant 8/16 + 8+8 & 8+3 batch_round + 3-store ctx_rows + DraftPolicy)` | **PASS** | 0.00 | `dual_dflash2_plan_test: ok` |
| `v20_fix1_host_test (QSA prefill plan + folded admit_draft + persistent DraftPolicy + wide sampler tail)` | **PASS** | 0.00 | `v20_fix1_host_test: ok` |
| `nvfp4_idx_fp8_host_test (NVFP4/FP8 E4M3 host precision contract)` | **PASS** | 1.37 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `ple_q5_1_parity (Q5_1 160d + Q8_0 128d/160d Direct/Mmap/cache/16-tok batch + subnormal/page-straddle)` | **PASS** | 0.04 | `Q8_0 PLE parity (160-dim, 170 B/row): 4096-row synthetic table, 164160 elements checked, OK` |
| `ple_bf16_parity (BF16 PLE table reader parity)` | **PASS** | 0.72 | `BF16 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `iq_avx2_test (AVX2/AVX-VNNI i-quant CPU expert rows vs FP64)` | **PASS** | 0.62 | `iq_avx2_test: 8004 base/vnni and gathered-row comparisons, 0 failures` |
| `iq1_avx2_test (AVX2/AVX-VNNI IQ1_S/IQ1_M CPU expert rows vs ggml & FP64)` | **PASS** | 0.01 | `iq1_avx2_test: 0 failures` |
| `iq_avx512_test (AVX-512 VNNI+VBMI i-quant CPU expert rows vs FP64)` | **PASS** | 0.11 | `iq_avx512_test: PASS` |
| `kq_cpu_rows_test (AVX2 K-quant/Q5/Q8 CPU expert rows vs FP64)` | **PASS** | 0.19 | `kq_cpu_rows_test: 0 failures` |
| `dequant_f16_parity 1024 2560 5 (IQ4_XS/Q8_0/Q5_K/Q6_K -> FP16 dequantization parity)` | **PASS** | 0.33 | `dequant_f16_parity: OK` |
| `elementwise_parity --selftest (GDN gate softplus, RMSNorm & SwiGLU parity)` | **PASS** | 0.23 | `elementwise_parity OK` |
| `quantize_act_parity --selftest (Q8_0/Q8_1 activation quantization parity)` | **PASS** | 0.23 | `quantize_act_parity OK` |
| `dense_ops_parity (strided RMSNorm & dense helper ops)` | **PASS** | 1.08 | `PASS` |
| `dense_tc_parity (1..16-col sm_89 MMA across all 9 quant formats vs native_mmvq & CPU FP64 + edge scales)` | **PASS** | 11.70 | `PASS` |
| `BASALT_DTC_TILE=1 dense_tc_parity (opt-in 99 KiB whole-tile sm_89 cp.async path across T=1..16)` | **PASS** | 11.69 | `PASS` |
| `bf16_gemv_parity --selftest (2048/2560 BF16 GEMV + bf16_mma_fp32_cols T=1..16 + mmvf_multi NR=2/4)` | **PASS** | 0.51 | `bf16_gemv_parity OK` |
| `gqa_attn_parity (DFlash2/GQA pure-FP32 4-part RoPE + Hadamard NVFP4 cache)` | **PASS** | 4.88 | `PASS` |
| `rope_parity --selftest (1M..4M pure-FP32 4-part 2*pi modulo parity)` | **PASS** | 0.19 | `rope_parity OK` |
| `qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)` | **PASS** | 1.11 | `qsa_scores_parity: OK` |
| `qsa_topk_parity --selftest (all-depth partitioned radix top-k selection)` | **PASS** | 12.22 | `qsa_topk_parity: PASS` |
| `qsa_seg_parity (G=8 & G=12 nvfp4/int8/fp16 segmented batch attention up to 16 rows)` | **PASS** | 13.50 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_attn_parity 20 (T=1..16 allow_tc=false bitwise + allow_tc=true 4-mode col invariance & FP64)` | **PASS** | 43.99 | `qsa_dec_attn_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity 20 (G=8 & G=12 INT8 fused decode QSA)` | **PASS** | 0.69 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity 20 0 2 1 (G=8 & G=12 NVFP4 KV + FP8 indexer fused decode QSA)` | **PASS** | 0.75 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_mid_parity (mid-chain QSA parity; skips cleanly with 77 on < sm_90)` | **PASS** | 0.10 | `qsa_mid_parity: needs compute capability 9.0+` |
| `qsa_prompt_attn_parity 4096 256 2 (NVFP4 V-bias + page=-1 & alignment guards)` | **PASS** | 18.30 | `FAILURES: 0` |
| `kv_q8_parity (INT8 KV cache quantization & append parity)` | **PASS** | 0.24 | `kv_q8_parity: OK (worst INT8-vs-FP16 error 0.590 quantization steps)` |
| `kv_q4_parity (Q4_0 & NVFP4 KV cache quantization & append parity)` | **PASS** | 0.22 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `kv_hybrid_parity (hybrid KV residency & format parity)` | **PASS** | 0.38 | `=== kv_hybrid_parity (G=8 & G=12): ALL PASS ===` |
| `kv_stream_parity (G=8 & G=12 INT8/FP16/Q4_0/NVFP4 streamed KV up to NQ=16 + 16-row segments)` | **PASS** | 28.56 | `PASS (G=8 & G=12)` |
| `dec_gdn_parity (2048 & 2560 GDN T=1..16 + Ada sm_89 dec_gdn_gates & dec_gdn_rec_seg_split)` | **PASS** | 22.06 | `dec_gdn_parity: PASS (bitwise, 2048 & 2560, T=1..16 + Ada seg_split)` |
| `gdn_seg_split_parity (2048/2560/5120 multi-segment GDN split kernel parity)` | **PASS** | 0.75 | `PASS` |
| `gr_parity --selftest (kFusedGrMaxT=16 single-beat fused_gr_read_multi + CUDA Graph replay)` | **PASS** | 0.29 | `gr_parity OK` |
| `hc8_parity --bench (native single-beat 1..16-row hc8_gr + inline FTZ/IEEE q8_1 + L2 microbench)` | **PASS** | 1.44 | `hc8_parity: ok` |
| `hc_fused_parity 20 1 8 --check-only --a3b (Qwen4-35B-A3B 2048-wide hc_fused_a3b)` | **PASS** | 0.27 | `hc_fused_parity: 0 window sizes where a counting read's outputs, xq or counts differ (must be 0)` |
| `hc_fused_parity 20 1 8 --check-only (Flash-Next 2560-wide hc_fused)` | **PASS** | 0.36 | `hc_fused_parity: 0 window sizes where the shared expert's gate, rows or the read's outputs differ (must be 0)` |
| `mid_chain_parity 20 (fused mid_chain parity)` | **PASS** | 0.19 | `mid_chain_parity: mid_chain not available on this device (sm_90+ TMA required); skipped` |
| `ple_win_parity 20 (2048/128 & 2560/160 native_ple_window plain & segmented T=1..16 bitwise)` | **PASS** | 0.86 | `PLE WINDOW PARITY OK (bitwise, 2048 & 2560, T=1..16)` |
| `ple_key_rows_parity 20 (2048/128 & 2560/160 BF16/Q8_0/Q2_0/IQ4_XS key rows & windows T=1..16)` | **PASS** | 3.47 | `PLE KEY ROWS PARITY OK (bitwise, 2048 & 2560, T=1..16)` |
| `route_window_parity (1..16-row bf16_mmvf_multi NR=2/4 + 256-CTA fused router bitwise)` | **PASS** | 0.40 | `route_window_parity OK` |
| `shared_expert_parity --selftest (shared expert fused gate & projection parity)` | **PASS** | 0.22 | `shared_expert_parity OK` |
| `iq_multi_parity (multi-column i-quant MMVQ parity)` | **PASS** | 5.05 | `iq_multi_parity: 0 failures` |
| `native_grouped_parity (grouped MoE expert kernels parity)` | **PASS** | 7.47 | `native_grouped_parity: 0 failures` |
| `prefill_fused_iq_test (2048x512 & 2560x640 v2 fused i-quant MoE prefill vs MMQ & FP64)` | **PASS** | 86.12 | `prefill fused MoE (native formats) parity passed` |
| `prefill_fused_moe_test (fused MoE prefill parity)` | **PASS** | 1.51 | `prefill fused MoE parity passed` |
| `prefill_mmq_kq_test (MMQ K-quant/Q5/Q8 MoE prefill vs FP64)` | **PASS** | 27.59 | `prefill K-quant MMQ parity passed` |
| `prefill_mmq_iq1s_test (MMQ IQ1_S/IQ1_M/IQ2_XXS MoE prefill vs FP64)` | **PASS** | 16.27 | `iq2_xs 5120 x 2304: launch-independent no (rel RMS 1.38e-07), row order no (1.40e-07), against the dp4a matvec rel RMS 2` |
| `dec_moe_parity --nvfp4 --35b (NVFP4 35B T=1..16 up to 128 entries + real kernels_cpu tier parity)` | **PASS** | 0.86 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq --35b (17 K-quant/i-quant 35B pairs T=1..16 + real kernels_cpu & FP64 ref)` | **PASS** | 12.96 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq (27 GSQ-RCO 35B pairs T=1..16 + gu2 + real kernels_cpu & FP64 ref)` | **PASS** | 17.00 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue + kernels_cpu tier)` | **PASS** | 7.79 | `dec_moe_parity: all bitwise equal` |
| `q5k_head_parity 8192 5 (2048 & 2560 q5k_head_mmvq ncols=1..16 + top1 + proxy_top1)` | **PASS** | 0.29 | `q5k_head_parity: OK (bitwise, 2048 & 2560, ncols 1..16)` |
| `q6k_vhead_parity 65536 5 (native single-beat 1..16-col TC vscore + vrescore + col_from invariance)` | **PASS** | 5.66 | `q6k_vhead_parity: OK` |
| `q6k_head_parity 8192 5 (native single-beat 1..16-col q6k_head_mmvq & rows_multi bitwise)` | **PASS** | 0.95 | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity 8192 2 (2048 & 2560 q80p_mmvq, rows_multi & vhead ncols=1..16 + split_head)` | **PASS** | 0.85 | `q80_vhead_parity: OK (2048 & 2560, ncols 1..16)` |
| `sampler_parity --selftest` | **PASS** | 10.05 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.25 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.19 | `DRAWN PARITY OK` |
| `logprobs_parity (multi-vocab logprobs reduction parity)` | **PASS** | 0.41 | `logprobs_parity: ok` |
| `cuobjdump sm_89 single-GPU stack-frame <= 288 B + 0 B native 16-row v20 kernel audit (basalt)` | **PASS** | 0.23 | `OK: max qwen4exp sm_89 stack = 280 B <= 288 B (_ZN6basalt7kernels46_GLOBAL__N__908c928c_13_iq_kernels_cu_ff8f9ae917nativ` |
| `Dual-slot 16-row DFlash2 SLEEP -> WAKE + post-wake concurrent decode` | **PASS** | 9.58 | `OK: dual-slot DFlash2 SLEEP (VRAM=5161.0 MiB) -> WAKE + 2-slot concurrent decode (4.66s)` |

## 2. Stage 2A Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup (`tools/batch_identity.py --slots 2`)

| Run Label | Pinned Slots | KV + Indexer | Drafter | Greedy Verdict (`batch=1 == alone == together`) | Concurrent Aggregate `tok/s` | Total Tokens / Wall (s) | RAM Experts |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| GSQ-RCO (v19 两拍宿主切片基线 · DFlash2) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **258.2 tok/s** | `512 tok / 1.98s` | `0` |
| GSQ-RCO (v20-fix-test 同二进制对照 · --drafter mtp) | `5000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **193.5 tok/s** | `512 tok / 2.65s` | `0` |
| GSQ-RCO (v20-fix-test 原生单拍 16 行核 · DFlash2 int8+fp32) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **266.9 tok/s** | `512 tok / 1.92s` | `0` |
| GSQ-RCO (v20-fix-test 原生单拍 16 行核 · DFlash2 nvfp4+fp32) | `5000` | `nvfp4+fp32` | `auto` | **BATCH IDENTICAL** | **276.0 tok/s** | `512 tok / 1.86s` | `0` |
| UD-IQ4_XS (v19 两拍宿主切片基线 · DFlash2) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **188.6 tok/s** | `512 tok / 2.72s` | `0` |
| UD-IQ4_XS (v20-fix-test 同二进制对照 · --drafter mtp) | `4000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **142.1 tok/s** | `512 tok / 3.60s` | `0` |
| UD-IQ4_XS (v20-fix-test 原生单拍 16 行核 · DFlash2 int8+fp32) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **199.3 tok/s** | `512 tok / 2.57s` | `0` |
| UD-Q5_K_XL (v19 两拍宿主切片基线 · DFlash2) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **130.8 tok/s** | `512 tok / 3.92s` | `0` |
| UD-Q5_K_XL (v20-fix-test 同二进制对照 · --drafter mtp) | `2800` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **105.8 tok/s** | `512 tok / 4.84s` | `0` |
| UD-Q5_K_XL (v20-fix-test 原生单拍 16 行核 · DFlash2 int8+fp32) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **143.6 tok/s** | `512 tok / 3.57s` | `0` |

## 3. Stage 2B Single-Stream (`batch=1`, `kVerifyMaxT=8`) `512K` Non-Regression (`basalt-bench`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v19 单流 512K 基线 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 80.3% | `512k-nvfp4` | **5,889** / `6,263` | **7,115** / `7,162` | 255.9 / **247.7** · 52.0% · dl=3.08 | 517.4 / **521.7** · 93.7% · dl=6.85 | 233.0 / **220.0** · 46.3% · dl=2.61 |
| GSQ-RCO (v20-fix-test 单流 512K 零增量显存隔离核验 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 85.2% | `512k-nvfp4` | **5,899** / `6,224` | **7,060** / `7,093` | 254.4 / **231.1** · 51.3% · dl=2.85 | 523.6 / **522.2** · 94.2% · dl=6.89 | 213.8 / **218.0** · 45.1% · dl=2.39 |
| UD-IQ4_XS (v19 单流 512K 基线) | `5057` (8.03 GiB) | 57.9% | `512k-nvfp4` | **4,540** / `4,788` | **6,885** / `6,886` | 214.3 / **231.1** · 51.0% · dl=3.23 | 472.0 / **466.1** · 94.2% · dl=6.86 | 194.2 / **196.3** · 47.0% · dl=2.28 |
| UD-IQ4_XS (v20-fix-test 单流 512K 零增量显存隔离核验) | `5057` (8.03 GiB) | 55.0% | `512k-nvfp4` | **4,606** / `4,844` | **6,808** / `6,807` | 233.9 / **242.1** · 53.8% · dl=3.33 | 480.9 / **481.1** · 95.0% · dl=6.89 | 210.1 / **182.4** · 46.5% · dl=2.22 |

## 4. Stage 3 Live HTTP `*-dual` Concurrent Workload Matrix, `ov_active` Overlapped Prefill & Lifecycle

| Mode | Init VRAM Slots | Drafter | `struct + struct` Agg `tok/s` | `code + code` Agg `tok/s` | `conv + conv` Agg `tok/s` | `code + prose` Asymmetric `tok/s` | `ov_active` (`decode + 12K prefill`) | `/v1/vram` + `/v1/trim` + `SLEEP/WAKE` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `gsq-dual` | `7080` | `dflash2 (3-store 16-row)` | **553.9 tok/s** (`s1:dl=7.1/94%, s2:dl=7.1/94%`) | **369.9 tok/s** (`s2:dl=4.4/74%, s2:dl=3.5/59%`) | **260.9 tok/s** (`s2:dl=2.1/39%, s1:dl=1.9/36%`) | **314.1 tok/s** (`s1:dl=3.3/59%, s1:dl=2.4/49%`) | **PASS** (`132.5 t/s (s2:dl=4.4/69%, s1:dl=3.3/66%, ov=64w/5c)`) | **PASS (vram-guard=400+trim+sleep-ram-guard=OK)** |
| `iq4-dual` | `4768` | `dflash2 (3-store 16-row)` | **454.3 tok/s** (`s2:dl=7.2/97%, s1:dl=7.1/94%`) | **321.5 tok/s** (`s1:dl=3.7/67%, s2:dl=3.7/63%`) | **219.5 tok/s** (`s2:dl=2.0/38%, s1:dl=1.9/37%`) | **246.5 tok/s** (`s1:dl=3.7/68%, s1:dl=2.3/43%`) | **PASS** (`110.7 t/s (s2:dl=3.6/61%, s1:dl=2.8/57%, ov=97w/4c)`) | **PASS (vram-guard=400+trim=OK)** |
| `q5-dual` | `3337` | `dflash2 (3-store 16-row)` | **219.8 tok/s** (`s1:dl=7.0/94%, s1:dl=6.3/82%`) | **169.2 tok/s** (`s2:dl=4.1/66%, s2:dl=3.6/62%`) | **149.8 tok/s** (`s2:dl=2.1/47%, s1:dl=1.9/40%`) | **146.5 tok/s** (`s1:dl=3.8/73%, s1:dl=2.3/41%`) | **PASS** (`68.6 t/s (s2:dl=3.8/63%, s1:dl=2.8/66%, excl-read (RAM-guarded beside=false))`) | **PASS (vram-guard=400+trim=OK)** |

