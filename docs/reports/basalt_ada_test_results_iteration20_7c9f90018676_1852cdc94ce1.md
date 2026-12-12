# Basalt-Ada Iteration 20 (`iter/v20` / `iter/v20-fix2`) Native Single-Beat 16-Row `sm_89` Verify Kernels, 1M Precision & Opt-In `sm_89` Tensor Core Verification Report

- **Timestamp**: `2026-12-12T13:07:07+08:00` · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v20@1852cdc94ce1` · **Scripts**: `iter/v20@7c9f90018676`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11922 MiB` · `Linux 7.3.8-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v20` · **Work Dir**: `/tmp/basalt-iter20-results-20261212-130707` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `kVerifyMaxT = 8` (solo) / `kBatchVerifyMaxT = 16` (`batch == 2`), `ple-io = "direct"` (`4M` cache)

## 1. Stage 0 & Stage 1 Correctness / Stack-Frame / Parity Gates (`70/72` PASS, `2` SKIP(77))

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + dual parallel=2 + plain-text patch sequence audit` | **PASS** | 1.63 | `OK: 12 JSON configs & 66 orthogonal topic patches (0001..0066) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.12 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `Basalt-Ada static architecture & hygiene gates (model_layering + cu_includes + platform_boundary + stderr_logging + benchmarks + web_logs)` | **PASS** | 0.53 | `Log SSE parser and web log handler: passed` |
| `migrations, tools & serve Python unit tests (all 126 modules isolated)` | **PASS** | 116.34 | `OK: 126 Python test modules (migrations + tools + serve) passed (2000 unit tests total).` |
| `run-qwen4.sh SIGTERM forwarding + TMP_CFG/LOG_FILE cleanup self-test` | **PASS** | 1.15 | `OK: run-qwen4.sh forwards non-group SIGTERM, preserves pure-LOG_FILE & fast-fail exit codes, flushes tee, and removes TM` |
| `ENGINE_CONFIG_PATHS canonicalization & host C++20/PLE-Q8_0 unit suite (12 binaries)` | **PASS** | 26.24 | `Q8_0 PLE parity (160-dim, 170 B/row): 4096-row synthetic table, 164160 elements checked, OK` |
| `check_isa_isolation.py (zero EVEX/AVX-512 leakage outside isolated AVX-512 TUs)` | **PASS** | 8.19 | `0 function(s) outside the dispatched kernels use AVX-512` |
| `platform_env_test (cross-platform latched BASALT_* parser + active override registry)` | **PASS** | 0.00 | `OK` |
| `conversation_validation_test (NVFP4 V-bias +64 snapshot format & conversation validation)` | **PASS** | 0.04 | `conversation_validation_test: 2024 host-only checks passed` |
| `CLI --version smoke check (basalt, basalt serve, basalt-bench, basalt-probe, basalt-vision)` | **PASS** | 0.06 | `basalt-vision --version -> basalt-vision 0.5.7-v20` |
| `dual_dflash2_plan_test (dual-constant 8/16 + 8+8 & 8+3 batch_round + 3-store ctx_rows + DraftPolicy)` | **PASS** | 0.00 | `dual_dflash2_plan_test: ok` |
| `v20_fix1_host_test (QSA prefill plan + folded admit_draft + persistent DraftPolicy + wide sampler tail)` | **PASS** | 0.00 | `v20_fix1_host_test: ok` |
| `nvfp4_idx_fp8_host_test (NVFP4/FP8 E4M3 host precision contract)` | **PASS** | 1.37 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `ple_q5_1_parity (Q5_1 160d + Q8_0 128d/160d Direct/Mmap/cache/16-tok batch + subnormal/page-straddle)` | **PASS** | 0.03 | `Q8_0 PLE parity (160-dim, 170 B/row): 4096-row synthetic table, 164160 elements checked, OK` |
| `ple_bf16_parity (BF16 PLE table reader parity)` | **PASS** | 0.71 | `BF16 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `iq_avx2_test (AVX2/AVX-VNNI i-quant CPU expert rows vs FP64)` | **PASS** | 0.63 | `iq_avx2_test: 8004 base/vnni and gathered-row comparisons, 0 failures` |
| `iq1_avx2_test (AVX2/AVX-VNNI IQ1_S/IQ1_M CPU expert rows vs ggml & FP64)` | **PASS** | 0.01 | `iq1_avx2_test: 0 failures` |
| `iq_avx512_test (AVX-512 VNNI+VBMI i-quant CPU expert rows vs FP64)` | **PASS** | 0.12 | `iq_avx512_test: PASS` |
| `kq_cpu_rows_test (AVX2 K-quant/Q5/Q8 CPU expert rows vs FP64)` | **PASS** | 0.20 | `kq_cpu_rows_test: 0 failures` |
| `dequant_f16_parity 1024 2560 5 (IQ4_XS/Q8_0/Q5_K/Q6_K -> FP16 dequantization parity)` | **PASS** | 0.34 | `dequant_f16_parity: OK` |
| `elementwise_parity --selftest (GDN gate softplus, RMSNorm & SwiGLU parity)` | **PASS** | 0.22 | `elementwise_parity OK` |
| `quantize_act_parity --selftest (Q8_0/Q8_1 activation quantization parity)` | **PASS** | 0.22 | `quantize_act_parity OK` |
| `dense_ops_parity (strided RMSNorm & dense helper ops)` | **PASS** | 1.07 | `PASS` |
| `dense_tc_parity (1..16-col sm_89 MMA across all 9 quant formats vs native_mmvq & CPU FP64 + edge scales)` | **PASS** | 11.72 | `PASS` |
| `BASALT_DTC_TILE=1 dense_tc_parity (opt-in 99 KiB whole-tile sm_89 cp.async path across T=1..16)` | **PASS** | 11.71 | `PASS` |
| `bf16_gemv_parity --selftest (2048/2560 BF16 GEMV + bf16_mma_fp32_cols T=1..16 + mmvf_multi NR=2/4)` | **PASS** | 0.53 | `bf16_gemv_parity OK` |
| `gqa_attn_parity (DFlash2/GQA pure-FP32 4-part RoPE + Hadamard NVFP4 cache)` | **PASS** | 5.03 | `PASS` |
| `rope_parity --selftest (1M..4M pure-FP32 4-part 2*pi modulo parity)` | **PASS** | 0.22 | `rope_parity OK` |
| `qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)` | **PASS** | 1.11 | `qsa_scores_parity: OK` |
| `qsa_topk_parity --selftest (all-depth partitioned radix top-k selection)` | **PASS** | 12.19 | `qsa_topk_parity: PASS` |
| `qsa_seg_parity (G=8 & G=12 nvfp4/int8/fp16 segmented batch attention up to 16 rows)` | **PASS** | 13.75 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_attn_parity 20 (T=1..16 allow_tc=false bitwise + allow_tc=true 4-mode col invariance & FP64)` | **PASS** | 46.66 | `qsa_dec_attn_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity 20 (G=8 & G=12 INT8 fused decode QSA)` | **PASS** | 0.74 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity 20 0 2 1 (G=8 & G=12 NVFP4 KV + FP8 indexer fused decode QSA)` | **PASS** | 0.80 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_mid_parity (mid-chain QSA parity; skips cleanly with 77 on < sm_90)` | **SKIP(77)** | 0.13 | `SKIP_77 (arch/feature guarded)` |
| `qsa_prompt_attn_parity 4096 256 2 (NVFP4 V-bias + page=-1 & alignment guards)` | **PASS** | 19.95 | `FAILURES: 0` |
| `kv_q8_parity (INT8 KV cache quantization & append parity)` | **PASS** | 0.22 | `kv_q8_parity: OK (worst INT8-vs-FP16 error 0.590 quantization steps)` |
| `kv_q4_parity (Q4_0 & NVFP4 KV cache quantization & append parity)` | **PASS** | 0.23 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `kv_hybrid_parity (hybrid KV residency & format parity)` | **PASS** | 0.39 | `=== kv_hybrid_parity (G=8 & G=12): ALL PASS ===` |
| `kv_stream_parity (G=8 & G=12 INT8/FP16/Q4_0/NVFP4 streamed KV up to NQ=16 + 16-row segments)` | **PASS** | 28.32 | `PASS (G=8 & G=12)` |
| `dec_gdn_parity (2048 & 2560 GDN T=1..16 + Ada sm_89 dec_gdn_gates & dec_gdn_rec_seg_split)` | **PASS** | 22.32 | `dec_gdn_parity: PASS (bitwise, 2048 & 2560, T=1..16 + Ada seg_split)` |
| `gdn_seg_split_parity (2048/2560/5120 multi-segment GDN split kernel parity)` | **PASS** | 0.79 | `PASS` |
| `gr_parity --selftest (kFusedGrMaxT=16 single-beat fused_gr_read_multi + CUDA Graph replay)` | **PASS** | 0.31 | `gr_parity OK` |
| `hc8_parity --bench (native single-beat 1..16-row hc8_gr + inline FTZ/IEEE q8_1 + L2 microbench)` | **PASS** | 1.50 | `hc8_parity: ok` |
| `hc_fused_parity 20 1 8 --check-only --a3b (Qwen4-35B-A3B 2048-wide hc_fused_a3b)` | **PASS** | 0.32 | `hc_fused_parity: 0 window sizes where a counting read's outputs, xq or counts differ (must be 0)` |
| `hc_fused_parity 20 1 8 --check-only (Flash-Next 2560-wide hc_fused)` | **PASS** | 0.40 | `hc_fused_parity: 0 window sizes where the shared expert's gate, rows or the read's outputs differ (must be 0)` |
| `mid_chain_parity 20 (fused mid_chain parity)` | **SKIP(77)** | 0.22 | `SKIP_77 (arch/feature guarded)` |
| `ple_win_parity 20 (2048/128 & 2560/160 native_ple_window plain & segmented T=1..16 bitwise)` | **PASS** | 0.95 | `PLE WINDOW PARITY OK (bitwise, 2048 & 2560, T=1..16)` |
| `ple_key_rows_parity 20 (2048/128 & 2560/160 BF16/Q8_0/Q2_0/IQ4_XS key rows & windows T=1..16)` | **PASS** | 3.54 | `PLE KEY ROWS PARITY OK (bitwise, 2048 & 2560, T=1..16)` |
| `route_window_parity (1..16-row bf16_mmvf_multi NR=2/4 + 256-CTA fused router bitwise)` | **PASS** | 0.43 | `route_window_parity OK` |
| `shared_expert_parity --selftest (shared expert fused gate & projection parity)` | **PASS** | 0.23 | `shared_expert_parity OK` |
| `iq_multi_parity (multi-column i-quant MMVQ parity)` | **PASS** | 5.12 | `iq_multi_parity: 0 failures` |
| `native_grouped_parity (grouped MoE expert kernels parity)` | **PASS** | 7.60 | `native_grouped_parity: 0 failures` |
| `prefill_fused_iq_test (2048x512 & 2560x640 v2 fused i-quant MoE prefill vs MMQ & FP64)` | **PASS** | 86.93 | `prefill fused MoE (native formats) parity passed` |
| `prefill_fused_moe_test (fused MoE prefill parity)` | **PASS** | 1.60 | `prefill fused MoE parity passed` |
| `prefill_mmq_kq_test (MMQ K-quant/Q5/Q8 MoE prefill vs FP64)` | **PASS** | 28.95 | `prefill K-quant MMQ parity passed` |
| `prefill_mmq_iq1s_test (MMQ IQ1_S/IQ1_M/IQ2_XXS MoE prefill vs FP64)` | **PASS** | 16.39 | `iq2_xs 5120 x 2304: launch-independent no (rel RMS 1.38e-07), row order no (1.40e-07), against the dp4a matvec rel RMS 2` |
| `dec_moe_parity --nvfp4 --35b (NVFP4 35B T=1..16 up to 128 entries + real kernels_cpu tier parity)` | **PASS** | 0.90 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq --35b (17 K-quant/i-quant 35B pairs T=1..16 + real kernels_cpu & FP64 ref)` | **PASS** | 13.11 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq (27 GSQ-RCO 35B pairs T=1..16 + gu2 + real kernels_cpu & FP64 ref)` | **PASS** | 17.10 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue + kernels_cpu tier)` | **PASS** | 7.87 | `dec_moe_parity: all bitwise equal` |
| `q5k_head_parity 8192 5 (2048 & 2560 q5k_head_mmvq ncols=1..16 + top1 + proxy_top1)` | **PASS** | 0.32 | `q5k_head_parity: OK (bitwise, 2048 & 2560, ncols 1..16)` |
| `q6k_vhead_parity 65536 5 (native single-beat 1..16-col TC vscore + vrescore + col_from invariance)` | **PASS** | 5.72 | `q6k_vhead_parity: OK` |
| `q6k_head_parity 8192 5 (native single-beat 1..16-col q6k_head_mmvq & rows_multi bitwise)` | **PASS** | 0.95 | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity 8192 2 (2048 & 2560 q80p_mmvq, rows_multi & vhead ncols=1..16 + split_head)` | **PASS** | 0.90 | `q80_vhead_parity: OK (2048 & 2560, ncols 1..16)` |
| `sampler_parity --selftest` | **PASS** | 10.15 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.31 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.48 | `DRAWN PARITY OK` |
| `logprobs_parity (multi-vocab logprobs reduction parity)` | **PASS** | 0.43 | `logprobs_parity: ok` |
| `cuobjdump sm_89 single-GPU stack-frame <= 288 B + 0 B native 16-row v20 kernel audit (basalt)` | **PASS** | 0.24 | `OK: max qwen4exp sm_89 stack = 280 B <= 288 B (_ZN6basalt7kernels46_GLOBAL__N__908c928c_13_iq_kernels_cu_ff8f9ae917nativ` |
| `Dual-slot 16-row DFlash2 SLEEP -> WAKE + post-wake concurrent decode` | **PASS** | 11.05 | `OK: dual-slot DFlash2 SLEEP (VRAM=11581.0 MiB) -> WAKE + 2-slot concurrent decode (2.53s)` |

## 2. Stage 2A Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup (`tools/batch_identity.py --slots 2`)

| Run Label | Pinned Slots | KV + Indexer | Drafter | Greedy Verdict (`batch=1 == alone == together`) | Concurrent Aggregate `tok/s` | Total Tokens / Wall (s) | RAM Experts |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| GSQ-RCO (v19 两拍宿主切片基线 · DFlash2) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **255.0 tok/s** | `512 tok / 2.01s` | `0` |
| GSQ-RCO (v20 同二进制对照 · --drafter mtp) | `5000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **186.0 tok/s** | `512 tok / 2.75s` | `0` |
| GSQ-RCO (v20 原生单拍 16 行核 · DFlash2 int8+fp32) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **277.8 tok/s** | `512 tok / 1.84s` | `0` |
| GSQ-RCO (v20 原生单拍 16 行核 · DFlash2 nvfp4+fp32) | `5000` | `nvfp4+fp32` | `auto` | **BATCH IDENTICAL** | **265.0 tok/s** | `512 tok / 1.93s` | `0` |
| UD-IQ4_XS (v19 两拍宿主切片基线 · DFlash2) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **188.2 tok/s** | `512 tok / 2.72s` | `0` |
| UD-IQ4_XS (v20 同二进制对照 · --drafter mtp) | `4000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **147.2 tok/s** | `512 tok / 3.48s` | `0` |
| UD-IQ4_XS (v20 原生单拍 16 行核 · DFlash2 int8+fp32) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **193.8 tok/s** | `512 tok / 2.64s` | `0` |
| UD-Q5_K_XL (v19 两拍宿主切片基线 · DFlash2) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **130.4 tok/s** | `512 tok / 3.93s` | `0` |
| UD-Q5_K_XL (v20 同二进制对照 · --drafter mtp) | `2800` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **96.5 tok/s** | `512 tok / 5.30s` | `0` |
| UD-Q5_K_XL (v20 原生单拍 16 行核 · DFlash2 int8+fp32) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **143.0 tok/s** | `512 tok / 3.58s` | `0` |

## 3. Stage 2B Single-Stream (`batch=1`, `kVerifyMaxT=8`) `512K` Non-Regression (`basalt-bench`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v19 单流 512K 基线 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 80.2% | `512k-nvfp4` | **5,957** / `6,244` | **7,126** / `7,157` | 251.0 / **253.1** · 52.6% · dl=3.04 | 516.0 / **524.1** · 93.8% · dl=6.87 | 223.4 / **216.9** · 45.4% · dl=2.50 |
| GSQ-RCO (v20 单流 512K 零增量显存隔离核验 · kVerifyMaxT=8) | `7549` (8.25 GiB) | 83.4% | `512k-nvfp4` | **5,876** / `6,244` | **7,115** / `7,163` | 268.6 / **273.4** · 55.6% · dl=3.28 | 524.1 / **531.2** · 93.7% · dl=6.90 | 225.6 / **228.3** · 47.5% · dl=2.42 |
| UD-IQ4_XS (v19 单流 512K 基线) | `5060` (8.03 GiB) | 76.9% | `512k-nvfp4` | **4,590** / `4,789` | **6,435** / `6,464` | 224.8 / **228.6** · 54.1% · dl=3.35 | 461.6 / **459.0** · 92.9% · dl=6.86 | 192.5 / **208.7** · 47.3% · dl=2.46 |
| UD-IQ4_XS (v20 单流 512K 零增量显存隔离核验) | `5059` (8.03 GiB) | 71.4% | `512k-nvfp4` | **4,583** / `4,873` | **6,457** / `6,478` | 235.7 / **215.4** · 54.5% · dl=3.17 | 469.3 / **472.4** · 94.7% · dl=6.83 | 195.9 / **195.3** · 47.7% · dl=2.25 |

## 4. Stage 3 Live HTTP `*-dual` Concurrent Workload Matrix, `ov_active` Overlapped Prefill & Lifecycle

| Mode | Init VRAM Slots | Drafter | `struct + struct` Agg `tok/s` | `code + code` Agg `tok/s` | `conv + conv` Agg `tok/s` | `code + prose` Asymmetric `tok/s` | `ov_active` (`decode + 12K prefill`) | `/v1/vram` + `/v1/trim` + `SLEEP/WAKE` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `gsq-dual` | `7132` | `dflash2 (3-store 16-row)` | **551.3 tok/s** (`s1:dl=7.2/97%, s2:dl=7.2/95%`) | **355.6 tok/s** (`s2:dl=3.7/66%, s2:dl=3.3/59%`) | **268.8 tok/s** (`s2:dl=2.0/42%, s1:dl=2.0/38%`) | **290.0 tok/s** (`s1:dl=3.7/65%, s1:dl=2.0/38%`) | **PASS** (`126.2 t/s (s2:dl=4.1/66%, s1:dl=2.6/55%, ov=74w/6c)`) | **PASS (vram-guard=400+trim+sleep/wake=OK)** |
| `iq4-dual` | `4768` | `dflash2 (3-store 16-row)` | **430.8 tok/s** (`s2:dl=7.2/95%, s1:dl=7.0/94%`) | **351.8 tok/s** (`s1:dl=4.3/67%, s2:dl=4.1/74%`) | **240.3 tok/s** (`s2:dl=2.1/54%, s1:dl=2.1/39%`) | **271.3 tok/s** (`s1:dl=3.3/63%, s1:dl=2.4/52%`) | **PASS** (`110.0 t/s (s2:dl=3.5/61%, s1:dl=2.5/51%, ov=99w/4c)`) | **PASS (vram-guard=400+trim=OK)** |
| `q5-dual` | `3321` | `dflash2 (3-store 16-row)` | **281.0 tok/s** (`s2:dl=7.2/97%, s1:dl=6.6/86%`) | **196.8 tok/s** (`s2:dl=3.7/68%, s2:dl=3.1/54%`) | **173.2 tok/s** (`s1:dl=2.3/46%, s1:dl=2.0/45%`) | **170.0 tok/s** (`s1:dl=3.6/66%, s1:dl=2.2/42%`) | **PASS** (`94.2 t/s (s2:dl=3.0/57%, s1:dl=2.6/58%, ov=133w/3c)`) | **PASS (vram-guard=400+trim=OK)** |

