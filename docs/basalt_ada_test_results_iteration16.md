# Basalt-Ada Iteration 16 (`iter/v16`) `hc_fused_a3b` (40-Layer `dec_moe_glue`), Async TTFT Loan Return, Bundle A1 & Dual-Slot `NVFP4` Report

- **Timestamp**: `2026-12-09T11:55:32+08:00` · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v16@5423e215253b` · **Scripts**: `iter/v16@4998560dbde7`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11924 MiB` · `Linux 7.3.7-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v16` · **Work Dir**: `/tmp/basalt-iter16-final` · **Production Defaults**: `relaxed-drafting = 0.0` (strictly lossless), `vision = "off"`

## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`64/64` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `9-config serve.config + vision=off + rd=0.0 + nvfp4/fp32 + 24-patch audit` | **PASS** | 1.51 | `OK: 24 orthogonal topic patches (0001..0024) verified, 0 .tgz tarballs.` |
| `tools/convert & serve Python unit tests` | **PASS** | 10.05 | `OK` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + engine log parser verified)` |
| `eval-relaxed-drafting.py --self-test (8x g++ C++20 harnesses)` | **PASS** | 1.90 | `[self-test] ALL CHECKS PASSED.` |
| `test-capability-guard.py --self-test` | **PASS** | 0.07 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `nvfp4_idx_fp8_host_test (E2M1*E4M3 0-ULP + QAT SNR + 128K Top-512 recall)` | **PASS** | 1.34 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `qsa_dec_fused_parity (int8 + fp32 idx)` | **PASS** | 0.72 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity (rotated q4_0)` | **PASS** | 0.73 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity (unrotated nvfp4 + fp8 idx)` | **PASS** | 0.73 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity (unrotated nvfp4 split + fp8 idx)` | **PASS** | 0.73 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity (rotated nvfp4 + fp32 idx)` | **PASS** | 0.75 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_prompt_attn_parity (fp16/int8/q4_0/nvfp4 warp Tensor-Core)` | **PASS** | 18.48 | `FAILURES: 0` |
| `reply_rows_test (CUDA_VISIBLE_DEVICES=-1)` | **PASS** | 0.02 | `reply_rows_test: ok` |
| `loan_moves_test (CUDA_VISIBLE_DEVICES=-1)` | **PASS** | 0.00 | `loan_moves_test: all passed` |
| `qwen4exp_tier_rank_test (CUDA_VISIBLE_DEVICES=-1)` | **PASS** | 0.25 | `tier rank: 1088 ordered parity comparisons passed` |
| `qwen4exp_kv_batch_test (CUDA_VISIBLE_DEVICES=-1)` | **PASS** | 0.00 | `ok   q4_0 and k8v4 are refused with slots` |
| `conversation_validation_test (CUDA_VISIBLE_DEVICES=-1)` | **PASS** | 0.03 | `conversation_validation_test: 2008 host-only checks passed` |
| `conversation_transfer_test (CUDA_VISIBLE_DEVICES=-1)` | **PASS** | 0.05 | `conversation_validation_test: 3168 host-only checks passed` |
| `dec_moe_parity --gsq (27 pairs, gu2 KC=64 + sub8 KC=16/32)` | **PASS** | 8.00 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --gsq 0,13,23 --bench` | **PASS** | 2.70 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq --35b (Qwen4-35B-A3B 2048x512 top-8 K-quant pairs)` | **PASS** | 6.53 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --nvfp4 --35b (Qwen4-35B-A3B 2048x512 top-8 NVFP4)` | **PASS** | 0.62 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --kq (122B 2560x640 top-10 K-quant pairs)` | **PASS** | 8.96 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity --nvfp4 (122B 2560x640 top-10 NVFP4)` | **PASS** | 0.77 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> 0..39 (all 40 trunk layers)` | **PASS** | 8.41 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity <GSQ_GGUF> --bench (gu2/sub8 preload + SUB8_GY=8)` | **PASS** | 11.91 | `dec_moe_parity: all bitwise equal` |
| `dense_tc_parity (BASALT_DTC_TILE=1 sm_89 cp.async whole-tile)` | **PASS** | 1.97 | `PASS` |
| `kv_q4_parity` | **PASS** | 0.21 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `kv_stream_parity` | **PASS** | 12.74 | `PASS (G=8 & G=12)` |
| `qsa_scores_parity 20` | **PASS** | 0.91 | `qsa_scores_parity: OK` |
| `qsa_dec_attn_parity 20` | **PASS** | 23.97 | `qsa_dec_attn_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_seg_parity 20` | **PASS** | 12.42 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `conversation_snapshot_test` | **PASS** | 0.32 | `conversation_snapshot_test: 4079 checks passed` |
| `prompt_split_state_test` | **PASS** | 8.21 | `prompt_split_state_test: ok` |
| `dense_tc_parity` | **PASS** | 1.94 | `PASS` |
| `shared_expert_parity --selftest` | **PASS** | 0.19 | `shared_expert_parity OK` |
| `hc8_parity --bench` | **PASS** | 1.10 | `hc8_parity: ok` |
| `hc_fused_parity 20 1 8 --check-only --stress 100` | **PASS** | 0.36 | `hc_fused_parity: stress 112 reads, 0 differ from the first read of their (T, order) (must be 0)` |
| `hc_fused_parity 20 1 8 --a3b` | **PASS** | 0.40 | `hc_fused_parity: 0 stuck reads` |
| `route_window_parity` | **PASS** | 0.28 | `route_window_parity OK` |
| `native_grouped_parity --glue` | **PASS** | 71.57 | `native_grouped_parity: 0 failures` |
| `qsa_parity --selftest` | **PASS** | 0.52 | `qsa_parity OK` |
| `kv_q8_parity` | **PASS** | 0.21 | `kv_q8_parity: OK (worst INT8-vs-FP16 error 0.590 quantization steps)` |
| `kv_hybrid_parity` | **PASS** | 0.36 | `=== kv_hybrid_parity (G=8 & G=12): ALL PASS ===` |
| `gdn_seg_split_parity` | **PASS** | 0.74 | `PASS` |
| `dense_ops_parity` | **PASS** | 1.04 | `PASS` |
| `dec_gdn_parity --bench` | **PASS** | 14.93 | `T=8 whole        ref 136.23 us (  184 GB/s)  gdnf1   0.00  gdnf2 133.11  gdnf3 131.13 us (  191 GB/s)` |
| `q6k_head_parity` | **PASS** | 6.91 | `q6k_head_parity: OK (bitwise)` |
| `q80_vhead_parity` | **PASS** | 17.07 | `q80_vhead_parity: OK` |
| `ple_reader_test --selftest` | **PASS** | 19.65 | `PleTable::lock_in_ram: OK` |
| `ple_q5_1_parity` | **PASS** | 0.01 | `Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `ple_bf16_parity` | **PASS** | 0.70 | `BF16 PLE parity: 4096-row synthetic table, 28480 elements checked, OK` |
| `iq_avx512_test` | **PASS** | 0.11 | `iq_avx512_test: PASS` |
| `iq_avx2_test` | **PASS** | 0.61 | `iq_avx2_test: 8004 base/vnni and gathered-row comparisons, 0 failures` |
| `iq1_avx2_test` | **PASS** | 0.01 | `iq1_avx2_test: 0 failures` |
| `kq_cpu_rows_test` | **PASS** | 0.19 | `kq_cpu_rows_test: 0 failures` |
| `expert_cache_seg_start_test` | **PASS** | 0.23 | `expert cache seg_start_below: the largest mapped start below pos, the kv_fit retry boundary` |
| `prefill_mmq_kq_test` | **PASS** | 27.36 | `prefill K-quant MMQ parity passed` |
| `prefill_mmq_iq1s_test` | **PASS** | 16.03 | `iq2_xs 5120 x 2304: launch-independent no (rel RMS 1.38e-07), row order no (1.40e-07), against the dp4a matvec rel RMS 2` |
| `model_file_test` | **PASS** | 0.01 | `all passed` |
| `conversation_cache_test` | **PASS** | 0.03 | `conversation_cache_test: 15337 checks passed` |
| `conversation_store_test` | **PASS** | 0.58 | `conversation_store_test: ok` |
| `qwen4exp_ple_io_test` | **PASS** | 0.00 | `all passed` |
| `qwen4exp_pin_plan_test` | **PASS** | 0.00 | `pin_plan_test: OK` |

## 2. Stage 2 Seeded `basalt-bench` (`v15` Baseline vs `v16` `hc_fused_a3b` / `loan_moves` / Bundle A1 / `nvfp4+fp32`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Indexer | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) | Draft `ms/win` |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- | ---: |
| GSQ-RCO (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `7368` (8.04 GiB) | 91.4% | `int8+fp32` | **4,087** / `4,193` | **5,166** / `5,167` | 264.6 / **271.4** · 55.6% · dl=3.21 | 520.6 / **520.1** · 92.6% · dl=6.89 | 229.5 / **220.2** · 45.4% · dl=2.53 | `1.30 ms` |
| GSQ-RCO (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `7411` (8.09 GiB) | 84.3% | `int8+hcf_on` | **4,281** / `4,479` | **5,294** / `5,317` | 245.0 / **260.0** · 54.6% · dl=3.18 | 494.5 / **499.7** · 93.2% · dl=6.90 | 216.0 / **213.5** · 48.1% · dl=2.31 | `1.28 ms` |
| GSQ-RCO (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `7411` (8.09 GiB) | 82.4% | `int8+fp32` | **4,257** / `4,444` | **5,289** / `5,310` | 282.8 / **269.8** · 56.3% · dl=3.38 | 521.8 / **521.5** · 92.9% · dl=6.87 | 222.4 / **212.1** · 44.7% · dl=2.33 | `1.30 ms` |
| GSQ-RCO (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `7549` (8.25 GiB) | 84.9% | `nvfp4+fp32` | **4,333** / `4,547` | **5,471** / `5,495` | 259.7 / **262.9** · 51.6% · dl=3.35 | 522.9 / **525.4** · 93.5% · dl=6.85 | 226.6 / **212.9** · 45.5% · dl=2.35 | `1.27 ms` |
| UD-IQ4_XS (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `4927` (7.82 GiB) | 77.7% | `int8+fp32` | **3,902** / `4,027` | **5,259** / `5,247` | 229.6 / **241.4** · 54.5% · dl=3.14 | 475.1 / **475.9** · 93.8% · dl=6.90 | 207.8 / **197.1** · 47.5% · dl=2.36 | `1.42 ms` |
| UD-IQ4_XS (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `4958` (7.87 GiB) | 73.4% | `int8+hcf_on` | **4,064** / `4,216` | **5,550** / `5,541` | 216.2 / **231.0** · 51.9% · dl=3.44 | 448.6 / **450.0** · 94.3% · dl=6.84 | 192.5 / **191.0** · 46.1% · dl=2.50 | `1.39 ms` |
| UD-IQ4_XS (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `4958` (7.87 GiB) | 74.6% | `int8+fp32` | **4,142** / `4,357` | **5,543** / `5,531` | 241.5 / **209.2** · 54.8% · dl=2.81 | 474.4 / **471.4** · 93.9% · dl=6.86 | 201.6 / **202.6** · 48.3% · dl=2.28 | `1.37 ms` |
| UD-IQ4_XS (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `5057` (8.03 GiB) | 73.2% | `nvfp4+fp32` | **4,242** / `4,363` | **5,759** / `5,746` | 227.5 / **234.8** · 51.1% · dl=3.41 | 480.9 / **476.4** · 95.0% · dl=6.85 | 182.8 / **206.3** · 45.7% · dl=2.22 | `1.38 ms` |
| UD-Q5_K_XL 5-bit (v15 基线 · int8 + 共享 Q8_0) | `3460` (7.56 GiB) | 65.7% | `int8+fp32` | **2,895** / `2,980` | **5,020** / `5,013` | 182.1 / **183.1** · 59.0% · dl=2.92 | 384.7 / **387.3** · 93.9% · dl=6.86 | 166.5 / **159.6** · 49.3% · dl=2.12 | `1.78 ms` |
| UD-Q5_K_XL 5-bit (v16 默认 · Q5_K DM_PAIRS + loan_moves + A1 · int8) | `3483` (7.61 GiB) | 58.7% | `int8+fp32` | **3,068** / `3,141` | **5,311** / `5,300` | 178.5 / **171.9** · 49.7% · dl=3.25 | 385.7 / **383.0** · 94.0% · dl=6.77 | 156.4 / **164.2** · 48.4% · dl=2.07 | `1.67 ms` |
| UD-Q5_K_XL 5-bit (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `3554` (7.77 GiB) | 56.4% | `nvfp4+fp32` | **3,089** / `3,182` | **5,505** / `5,489` | 172.9 / **183.7** · 53.7% · dl=3.02 | 380.4 / **391.5** · 94.3% · dl=6.78 | 159.0 / **165.7** · 48.9% · dl=2.14 | `1.80 ms` |

### Stage 2 Per-Width Verify Latency Breakdown (`verify_ms_by_t`, warm run)

| Run Label | Test | Mean `ms/win` | `T=1` | `T=2` | `T=3` | `T=4` | `T=6` | `T=8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `tg conv` | 10.28 ms | — | 7.13 | 7.97 | 8.78 | 10.57 | 12.28 |
| GSQ-RCO (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `tg struct` | 14.17 ms | — | — | — | 9.46 | 11.34 | 12.91 |
| GSQ-RCO (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `tg prose` | 9.48 ms | — | 7.08 | 7.85 | 8.61 | 10.30 | 11.88 |
| GSQ-RCO (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `tg conv` | 10.88 ms | — | 7.52 | 8.45 | 9.28 | 11.25 | 12.99 |
| GSQ-RCO (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `tg struct` | 14.93 ms | — | — | — | 9.77 | 11.94 | 13.68 |
| GSQ-RCO (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `tg prose` | 9.88 ms | — | 7.44 | 8.29 | 9.06 | 10.76 | 12.28 |
| GSQ-RCO (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `tg conv` | 10.38 ms | — | 7.17 | 8.01 | 8.79 | 10.66 | 12.23 |
| GSQ-RCO (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `tg struct` | 14.13 ms | — | — | — | 9.38 | 11.21 | 12.88 |
| GSQ-RCO (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `tg prose` | 9.30 ms | — | 7.08 | 7.84 | 8.61 | 10.22 | 11.64 |
| GSQ-RCO (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg conv` | 10.49 ms | — | 7.14 | 7.96 | 8.73 | 10.43 | 12.28 |
| GSQ-RCO (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg struct` | 14.13 ms | — | — | — | 9.56 | 11.23 | 12.89 |
| GSQ-RCO (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg prose` | 9.30 ms | — | 7.09 | 7.85 | 8.65 | 10.12 | — |
| UD-IQ4_XS (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `tg conv` | 11.59 ms | 7.00 | 7.94 | 8.96 | 9.86 | 11.87 | 13.79 |
| UD-IQ4_XS (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `tg struct` | 15.71 ms | — | — | — | — | 12.56 | 14.36 |
| UD-IQ4_XS (v15 基线 · int8 + 共享 Q8_0 Direct 4M) | `tg prose` | 10.48 ms | — | 7.77 | 8.72 | 9.65 | 11.26 | — |
| UD-IQ4_XS (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `tg conv` | 12.49 ms | — | 8.37 | 9.48 | 10.43 | 12.60 | 14.69 |
| UD-IQ4_XS (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `tg struct` | 16.58 ms | — | — | — | 11.01 | 13.38 | 15.29 |
| UD-IQ4_XS (v16 消融 · BASALT_HC_FUSED=1 强制 hc_fused_a3b) | `tg prose` | 10.79 ms | — | 8.20 | 9.30 | 10.09 | 12.07 | 14.24 |
| UD-IQ4_XS (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `tg conv` | 10.85 ms | — | 7.93 | 8.97 | 9.94 | 12.11 | 14.13 |
| UD-IQ4_XS (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `tg struct` | 15.68 ms | — | — | — | 10.47 | 12.67 | 14.40 |
| UD-IQ4_XS (v16 默认 · SM 门控 hc8_gr + loan_moves + Bundle A1 · int8) | `tg prose` | 10.32 ms | 7.03 | 7.80 | 8.78 | 9.61 | 11.45 | 13.36 |
| UD-IQ4_XS (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg conv` | 11.57 ms | — | 7.92 | 8.95 | 9.92 | 11.88 | 13.92 |
| UD-IQ4_XS (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg struct` | 15.68 ms | — | — | — | 10.43 | 12.60 | 14.38 |
| UD-IQ4_XS (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg prose` | 10.44 ms | — | 7.78 | 8.79 | 9.64 | 11.38 | 13.20 |
| UD-Q5_K_XL 5-bit (v15 基线 · int8 + 共享 Q8_0) | `tg conv` | 14.79 ms | — | 9.87 | 11.70 | 12.68 | 16.27 | 19.29 |
| UD-Q5_K_XL 5-bit (v15 基线 · int8 + 共享 Q8_0) | `tg struct` | 19.30 ms | — | — | — | 24.44 | 15.29 | 17.46 |
| UD-Q5_K_XL 5-bit (v15 基线 · int8 + 共享 Q8_0) | `tg prose` | 12.55 ms | — | 9.52 | 10.78 | 12.06 | 13.98 | 17.27 |
| UD-Q5_K_XL 5-bit (v16 默认 · Q5_K DM_PAIRS + loan_moves + A1 · int8) | `tg conv` | 14.84 ms | — | 9.84 | 11.11 | 12.73 | 15.33 | 17.49 |
| UD-Q5_K_XL 5-bit (v16 默认 · Q5_K DM_PAIRS + loan_moves + A1 · int8) | `tg struct` | 19.20 ms | — | — | — | 26.65 | 16.14 | 17.45 |
| UD-Q5_K_XL 5-bit (v16 默认 · Q5_K DM_PAIRS + loan_moves + A1 · int8) | `tg prose` | 12.69 ms | — | 9.53 | 10.83 | 11.92 | 18.41 | 17.03 |
| UD-Q5_K_XL 5-bit (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg conv` | 15.04 ms | — | 9.94 | 11.32 | 12.58 | 15.08 | 19.42 |
| UD-Q5_K_XL 5-bit (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg struct` | 19.14 ms | — | — | — | 26.61 | 15.46 | 17.45 |
| UD-Q5_K_XL 5-bit (v16 默认 · 原生未旋转 nvfp4 + fp32 idx) | `tg prose` | 12.75 ms | 8.59 | 9.57 | 10.87 | 12.09 | 14.15 | 16.70 |

## 3. Stage 3 Open-Ended `~13.8K <think> + C++20` HTTP Streaming (`GSQ / IQ4 / Q5`, `int8` vs `nvfp4+fp32`)

| Configuration | VRAM Slots | Temp | Prompt / Out | TTFT (s) | Prefill | Engine `tok/s` | Client `tok/s` | `acc% / dl` | `ms/win` | Norm `@ dl=2.5` | Hit% | Rare ID |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| GSQ-RCO (v16 · 256K int8 + loan_moves + Bundle A1) | `7394 (8.09 GiB)` | `0.6` | `12767 / 1536` | 2.40 | 5,365.2 | **228.9** | 229.6 | 49.9% / 2.36 | 10.31 | **242.5** | 98.9% | `PASS` |
| GSQ-RCO (v16 · 256K int8 + loan_moves + Bundle A1) | `7394 (8.09 GiB)` | `1.0` | `12767 / 1536` | 0.04 | cached (27 ms) | **192.0** | 192.4 | 42.3% / 1.82 | 9.48 | **263.7** | 99.2% | `PASS` |
| GSQ-RCO (v16 · 512K nvfp4+fp32 + loan_moves + Bundle A1) | `7535 (8.24 GiB)` | `0.6` | `12767 / 1536` | 2.32 | 5,562.5 | **210.3** | 210.9 | 43.3% / 2.18 | 10.37 | **241.2** | 98.3% | `PASS` |
| GSQ-RCO (v16 · 512K nvfp4+fp32 + loan_moves + Bundle A1) | `7535 (8.24 GiB)` | `1.0` | `12767 / 1536` | 0.04 | cached (22 ms) | **200.0** | 200.5 | 43.7% / 1.93 | 9.65 | **259.1** | 98.9% | `PASS` |
| UD-IQ4_XS (v16 · 256K int8 + loan_moves + Bundle A1) | `4958 (7.87 GiB)` | `0.6` | `12767 / 1536` | 2.39 | 5,397.4 | **200.2** | 200.9 | 45.4% / 2.35 | 11.74 | **213.0** | 93.9% | `PASS` |
| UD-IQ4_XS (v16 · 256K int8 + loan_moves + Bundle A1) | `4958 (7.87 GiB)` | `1.0` | `12767 / 1536` | 0.05 | cached (27 ms) | **184.5** | 185.0 | 46.6% / 1.96 | 10.62 | **235.3** | 94.6% | `CHECK` |
| UD-IQ4_XS (v16 · 512K nvfp4+fp32 + loan_moves + Bundle A1) | `5054 (8.02 GiB)` | `0.6` | `12767 / 1536` | 2.31 | 5,596.9 | **190.1** | 190.7 | 43.8% / 2.17 | 11.42 | **219.0** | 93.8% | `PASS` |
| UD-IQ4_XS (v16 · 512K nvfp4+fp32 + loan_moves + Bundle A1) | `5054 (8.02 GiB)` | `1.0` | `12767 / 1536` | 0.04 | cached (22 ms) | **177.8** | 178.2 | 44.7% / 1.84 | 10.35 | **241.6** | 96.9% | `PASS` |
| UD-Q5_K_XL 5-bit (v16 · 256K int8 + Q5_K DM + loan_moves) | `3468 (7.61 GiB)` | `0.6` | `12767 / 1536` | 2.51 | 5,147.8 | **170.7** | 171.3 | 57.9% / 2.46 | 14.41 | **173.5** | 83.3% | `PASS` |
| UD-Q5_K_XL 5-bit (v16 · 256K int8 + Q5_K DM + loan_moves) | `3468 (7.61 GiB)` | `1.0` | `12767 / 1536` | 0.05 | cached (27 ms) | **144.4** | 144.8 | 47.4% / 1.86 | 12.88 | **194.1** | 88.0% | `PASS` |
| UD-Q5_K_XL 5-bit (v16 · 512K nvfp4+fp32 + loan_moves) | `3538 (7.76 GiB)` | `0.6` | `12767 / 1536` | 2.44 | 5,306.2 | **147.5** | 147.9 | 41.1% / 2.05 | 13.90 | **179.9** | 90.4% | `CHECK` |
| UD-Q5_K_XL 5-bit (v16 · 512K nvfp4+fp32 + loan_moves) | `3538 (7.76 GiB)` | `1.0` | `12767 / 1536` | 0.05 | cached (22 ms) | **143.9** | 144.4 | 44.8% / 1.86 | 12.93 | **193.4** | 89.2% | `PASS` |

## 4. Dual-Slot (`parallel=2`, Shared `Q8_0` Direct Engram) Concurrency Evaluation (`GSQ / IQ4 / Q5`)

| Mode | `DUAL_MTP_TH` | KV Pool | Init Slots | Wall (s) | Aggregate `tok/s` | Slot-0 / Slot-1 `tok/s` | `acc%` (`acc/off`) | `tpw/slot` (`windows`) | Hit% | Isolation |
| :--- | :---: | :---: | :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `gsq-dual` | `auto` | `0.8/6.4GiB cuda0 elastic slots=2` | `6881 (7.51 GiB)` | 4.59 | **223.0** | 111.5 / 129.9 | 73% / 66% | 2.4 / 1.9 | 97.2% | `PASS` |
| `gsq-dual-nvfp4` | `auto` | `0.5/3.9GiB cuda0 elastic slots=2` | `7119 (7.78 GiB)` | 4.68 | **218.9** | 109.5 / 128.5 | 75% / 65% | 2.3 / 1.7 | 98.8% | `PASS` |
| `iq4-dual` | `auto` | `0.8/6.4GiB cuda0 elastic slots=2` | `4593 (7.29 GiB)` | 5.14 | **199.2** | 99.6 / 113.6 | 80% / 69% | 2.3 / 1.9 | 88.9% | `PASS` |
| `iq4-dual-nvfp4` | `auto` | `0.5/3.9GiB cuda0 elastic slots=2` | `4764 (7.56 GiB)` | 5.03 | **203.4** | 101.7 / 110.7 | 77% / 68% | 2.3 / 2.0 | 84.0% | `PASS` |
| `q5-dual` | `auto` | `0.8/6.4GiB cuda0 elastic slots=2` | `3205 (7.03 GiB)` | 7.46 | **137.3** | 68.7 / 81.7 | 77% / 64% | 2.2 / 1.7 | 86.3% | `PASS` |
| `q5-dual-nvfp4` | `auto` | `0.5/3.9GiB cuda0 elastic slots=2` | `3331 (7.30 GiB)` | 6.76 | **151.5** | 75.8 / 85.4 | 80% / 69% | 2.3 / 1.9 | 77.5% | `PASS` |

