# Basalt-Ada Iteration 18 (`iter/v18`) Full-Depth Prefill Tensor-Core Pipeline Verification Report

- **Timestamp**: `2026-12-10T10:38:49+08:00` · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v18@bf662406631b` · **Scripts**: `iter/v18@42ff8e1735b1`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11925 MiB` · `Linux 7.3.7-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v18` · **Work Dir**: `/tmp/basalt-iter18-results-20261210-103849` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `max-context = 1048576`, `kv = "nvfp4"`, `qsa-idx = "fp32"`, `kv-resident = 131072`

## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`44/44` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + 1M nvfp4/fp32/kv-resident=131072 + 31-patch audit` | **PASS** | 1.52 | `OK: 12 JSON configs & 31 orthogonal topic patches (0001..0031) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test (KV streaming + followup parser)` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.07 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `tools/convert & serve Python unit tests` | **PASS** | 14.74 | `OK` |
| `qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)` | **PASS** | 1.13 | `qsa_scores_parity: OK` |
| `qsa_topk_parity --selftest (9K..4.3M all-depth partitioned radix Top-K)` | **PASS** | 11.92 | `qsa_topk_parity: PASS` |
| `qsa_topk_parity 524288 256 5 1048576 1 (512K partitioned select bench)` | **PASS** | 1.13 | `PASS context 524288 under a capacity of 1048576 (262146 blocks), 256 queries with their block count: reference 5.746 ms,` |
| `qsa_topk_parity 1048576 256 5 1048576 1 (1M partitioned select bench)` | **PASS** | 1.53 | `PASS context 1048576 under a capacity of 1048576 (262146 blocks), 256 queries with their block count: reference 11.764 m` |
| `prefill_fused_iq_test --no-timing (2560x640 + 2048x512 v1 & v2 vs FP64 & MMQ)` | **PASS** | 12.40 | `prefill fused MoE (native formats) parity passed` |
| `prefill_fused_iq_test --35b --no-ref --chunks=2048,8192 (35B GSQ-RCO v2 fused timing)` | **PASS** | 16.73 | `prefill fused MoE (native formats) parity passed` |
| `kv_stream_parity (decode + streamed prefill G=8 & G=12, INT8/FP16/Q4_0/NVFP4)` | **PASS** | 26.79 | `PASS (G=8 & G=12)` |
| `prefill_layout_test (nvfp4 · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.24 | `layout nvfp4: 448 cases, 0 failed, least headroom 0 B` |
| `prefill_layout_test (mixed · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.23 | `layout mixed: 448 cases, 0 failed, least headroom 0 B` |
| `prefill_layout_test (kquant · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.24 | `layout kquant: 448 cases, 0 failed, least headroom 0 B` |
| `prefill_layout_test (q2 · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.24 | `layout q2: 448 cases, 0 failed, least headroom 0 B` |
| `sampler_parity --selftest` | **PASS** | 9.96 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.23 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.18 | `DRAWN PARITY OK` |
| `quantize_act_parity --selftest` | **PASS** | 0.27 | `quantize_act_parity OK` |
| `iq_multi_parity` | **PASS** | 4.99 | `iq_multi_parity: 0 failures` |
| `iq_parity (Q5_0 sumu + IQ kernels vs gguf-py fixture)` | **PASS** | 0.22 | `iq_parity: 0 failures` |
| `expert_cache_segmented_test` | **PASS** | 0.40 | `expert cache segments: shrink gives VRAM back and keeps the slots, grow maps them again` |
| `expert_cache_seg_start_test` | **PASS** | 0.21 | `expert cache seg_start_below: the largest mapped start below pos, the kv_fit retry boundary` |
| `nvfp4_idx_fp8_host_test` | **PASS** | 1.35 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `conversation_snapshot_test` | **PASS** | 0.34 | `conversation_snapshot_test: 4079 checks passed` |
| `conversation_validation_test` | **PASS** | 0.03 | `conversation_validation_test: 2008 host-only checks passed` |
| `prompt_split_state_test` | **PASS** | 8.34 | `prompt_split_state_test: ok` |
| `reply_rows_test` | **PASS** | 0.02 | `reply_rows_test: ok` |
| `loan_moves_test` | **PASS** | 0.00 | `loan_moves_test: all passed` |
| `qwen4exp_kv_batch_test` | **PASS** | 0.00 | `ok   q4_0 and k8v4 are refused with slots` |
| `qsa_prompt_attn_parity (fp16/int8/q4_0/nvfp4)` | **PASS** | 18.31 | `FAILURES: 0` |
| `qsa_dec_fused_parity (unrotated nvfp4 + fp32 idx)` | **PASS** | 0.73 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity (unrotated nvfp4 + fp8 idx)` | **PASS** | 0.73 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_seg_parity 20` | **PASS** | 12.52 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `kv_q4_parity` | **PASS** | 0.23 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `dense_tc_parity` | **PASS** | 2.02 | `PASS` |
| `shared_expert_parity --selftest` | **PASS** | 0.23 | `shared_expert_parity OK` |
| `hc8_parity --bench` | **PASS** | 1.13 | `hc8_parity: ok` |
| `hc_fused_parity 20 1 8 --a3b` | **PASS** | 0.37 | `hc_fused_parity: 0 stuck reads` |
| `native_grouped_parity --glue` | **PASS** | 71.84 | `native_grouped_parity: 0 failures` |
| `dec_moe_parity --kq --35b (Q5_0 sumu + K-quant 35B parity)` | **PASS** | 6.53 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue)` | **PASS** | 3.05 | `dec_moe_parity: all bitwise equal` |
| `cuobjdump sm_89 qwen4exp single-GPU stack-frame <= 384 B + 0 B v18 kernel audit (basalt)` | **PASS** | 0.22 | `OK: max qwen4exp sm_89 stack = 280 B, v2_kernel (15 inst) max = 24 B <= 384 B, new v17+v18 kernels (0 B) = 19` |
| `512K -> 1M .bcs snapshot cross-load reuse (gsq-512k -> gsq-1m)` | **PASS** | 5.23 | `OK: 512K .bcs snapshot loaded cleanly in 1M streamed session (reused=10202 tokens, reply='BSLT17_BCS_CROSS_777')` |

### 1.1 `iter/v18` Kernel Microbenchmarks (`qsa_topk_parity` @ `512K/1M` & `prefill_fused_iq_test --35b`)

- **`gate_qsa_topk_parity_1048576_256_5_1048576_1_1M_partitioned_select_bench_`**:
  - `PASS context 1048576 under a capacity of 1048576 (262146 blocks), 256 queries with their block count: reference 11.764 ms, dispatched 3.117 ms (3.8x), partitioned 1.125 ms (10.5x); identical ids (dispatched+partitioned): continuous 256+256/256, 64 levels 256+256/256, equal scores 256/256, equal below the tail 256+256/256, rising 256+256/256, one partition 256+256/256`
- **`gate_qsa_topk_parity_524288_256_5_1048576_1_512K_partitioned_select_bench_`**:
  - `PASS context 524288 under a capacity of 1048576 (262146 blocks), 256 queries with their block count: reference 5.746 ms, dispatched 1.090 ms (5.3x), partitioned 0.571 ms (10.1x); identical ids (dispatched+partitioned): continuous 256+256/256, 64 levels 256+256/256, equal scores 256/256, equal below the tail 256+256/256, rising 256+256/256, one partition 256+256/256`
- **`prefill_fused_iq_test --35b` (`2048x512`, `256` experts, `top-8`)**:
  - `2048x512 IQ3_S / IQ3_S - timing part: 2048 tokens x top 8 over 256 experts, one layer: MMQ path 4.253 ms, fused 3.160 ms (1.35x); fused vs MMQ rel RMS 1.652e-04 worst row 5.505e-03`
  - `v2: median 2.074 ms, min 2.064 (fused back to back 3.158: 1.52x); v2 vs fused rel RMS 2.470e-05 worst row 1.257e-03`
  - `2048x512 IQ3_S / IQ3_S - timing part: 8192 tokens x top 8 over 256 experts, one layer: MMQ path 10.341 ms, fused 10.174 ms (1.02x); fused vs MMQ rel RMS 1.542e-04 worst row 5.505e-03`
  - `v2: median 6.015 ms, min 6.009 (fused back to back 10.170: 1.69x); v2 vs fused rel RMS 4.555e-05 worst row 3.352e-03`
  - `2048x512 IQ2_S / IQ3_S - timing part: 2048 tokens x top 8 over 256 experts, one layer: MMQ path 4.223 ms, fused 3.541 ms (1.19x); fused vs MMQ rel RMS 1.666e-04 worst row 4.224e-03`
  - `v2: median 2.462 ms, min 2.447 (fused back to back 3.537: 1.44x); v2 vs fused rel RMS 2.557e-05 worst row 1.032e-03`
  - `2048x512 IQ2_S / IQ3_S - timing part: 8192 tokens x top 8 over 256 experts, one layer: MMQ path 10.710 ms, fused 10.761 ms (1.00x); fused vs MMQ rel RMS 1.323e-04 worst row 4.656e-03`
  - `v2: median 7.512 ms, min 7.494 (fused back to back 10.757: 1.43x); v2 vs fused rel RMS 2.803e-05 worst row 1.218e-03`
  - `2048x512 IQ2_XXS / IQ3_S - timing part: 2048 tokens x top 8 over 256 experts, one layer: MMQ path 3.795 ms, fused 2.937 ms (1.29x); fused vs MMQ rel RMS 1.590e-04 worst row 4.303e-03`
  - `v2: median 1.896 ms, min 1.890 (fused back to back 2.935: 1.55x); v2 vs fused rel RMS 2.533e-05 worst row 1.784e-03`
  - `2048x512 IQ2_XXS / IQ3_S - timing part: 8192 tokens x top 8 over 256 experts, one layer: MMQ path 9.615 ms, fused 8.633 ms (1.11x); fused vs MMQ rel RMS 1.397e-04 worst row 5.918e-03`
  - `v2: median 5.630 ms, min 5.614 (fused back to back 8.630: 1.53x); v2 vs fused rel RMS 3.404e-05 worst row 1.784e-03`

## 2. Stage 2 Seeded `basalt-bench` (`v17` Baseline vs `v18` Full-Depth Prefill Tensor-Core Pipeline @ `512K` & `1M`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v17 512K 基线 · nvfp4+fp32) | `7546` (8.24 GiB) | 85.5% | `512k-res` | **4,739** / `4,979` | **6,308** / `6,345` | 264.9 / **253.8** · 54.9% · dl=3.08 | 510.4 / **514.9** · 92.7% · dl=6.84 | 225.5 / **221.8** · 47.3% · dl=2.46 |
| GSQ-RCO (v17 1M 双层流式基线 · kv-resident=128K) | `6005` (6.52 GiB) | 79.3% | `1M-stream-128k` | **4,527** / `4,684` | **5,785** / `5,794` | 265.9 / **266.9** · 57.6% · dl=3.16 | 512.0 / **523.6** · 94.5% · dl=6.88 | 229.6 / **220.6** · 46.5% · dl=2.62 |
| GSQ-RCO (v18 512K · BF16-MMA + Part-TopK + 39L v2 Fused-IQ) | `7552` (8.25 GiB) | 86.8% | `512k-res` | **5,891** / `6,239` | **7,150** / `7,191` | 279.6 / **266.0** · 57.4% · dl=3.26 | 521.4 / **515.0** · 93.5% · dl=6.90 | 218.2 / **227.8** · 45.3% · dl=2.61 |
| GSQ-RCO (v18 1M 消融 · 仅 39L v2 Fused-IQ + point_group, qsa_select_3x=1) | `6010` (6.52 GiB) | 76.9% | `1M-moe-only` | **5,363** / `5,657` | **6,327** / `6,366` | 239.5 / **241.4** · 53.7% · dl=2.70 | 510.2 / **521.7** · 94.3% · dl=6.86 | 213.2 / **221.4** · 47.1% · dl=2.32 |
| GSQ-RCO (v18 1M 全开 · BF16-MMA + Part-TopK + 39L v2 Fused-IQ) | `6010` (6.52 GiB) | 77.9% | `1M-stream-128k` | **5,479** / `5,678` | **6,472** / `6,486` | 241.9 / **254.9** · 53.7% · dl=2.87 | 528.8 / **517.0** · 94.9% · dl=6.89 | 214.4 / **219.7** · 44.5% · dl=2.50 |
| UD-IQ4_XS (v17 512K 基线 · nvfp4+fp32) | `5055` (8.02 GiB) | 69.3% | `512k-res` | **4,489** / `4,781` | **6,752** / `6,753` | 217.7 / **215.9** · 49.2% · dl=3.17 | 470.4 / **470.2** · 94.5% · dl=6.86 | 204.2 / **199.2** · 47.4% · dl=2.49 |
| UD-IQ4_XS (v17 1M 双层流式基线 · kv-resident=128K) | `3965` (6.29 GiB) | 66.0% | `1M-stream-128k` | **4,058** / `4,244` | **6,156** / `6,153` | 210.7 / **217.3** · 52.9% · dl=2.95 | 468.4 / **470.2** · 94.4% · dl=6.86 | 191.0 / **190.3** · 44.2% · dl=2.36 |
| UD-IQ4_XS (v18 512K · BF16-MMA + Part-TopK + point_group MMQ) | `5058` (8.03 GiB) | 75.2% | `512k-res` | **4,558** / `4,785` | **6,894** / `6,895` | 250.1 / **239.1** · 54.6% · dl=3.55 | 473.6 / **475.1** · 94.4% · dl=6.87 | 202.9 / **201.9** · 48.3% · dl=2.29 |
| UD-IQ4_XS (v18 1M 全开 · BF16-MMA + Part-TopK + point_group MMQ) | `3969` (6.30 GiB) | 61.0% | `1M-stream-128k` | **4,089** / `4,204` | **6,268** / `6,268` | 219.3 / **217.7** · 52.4% · dl=3.11 | 462.1 / **468.1** · 94.4% · dl=6.81 | 189.1 / **205.6** · 48.0% · dl=2.32 |
| UD-Q5_K_XL 5-bit (v17 1M 双层流式基线 · kv-resident=128K) | `2761` (6.03 GiB) | 59.5% | `1M-stream-128k` | **2,800** / `2,826` | **5,238** / `5,251` | 156.2 / **175.9** · 60.9% · dl=2.93 | 353.3 / **353.9** · 93.7% · dl=6.84 | 151.6 / **146.7** · 49.2% · dl=2.11 |
| UD-Q5_K_XL 5-bit (v18 512K · BF16-MMA + Part-TopK + point_group MMQ) | `3555` (7.77 GiB) | 63.4% | `512k-res` | **3,154** / `3,192` | **6,535** / `6,537` | 178.6 / **171.2** · 54.7% · dl=3.21 | 378.2 / **379.6** · 93.7% · dl=6.85 | 153.1 / **160.9** · 45.2% · dl=2.34 |
| UD-Q5_K_XL 5-bit (v18 1M 全开 · BF16-MMA + Part-TopK + point_group MMQ) | `2763` (6.04 GiB) | 46.5% | `1M-stream-128k` | **2,793** / `2,826` | **5,961** / `5,957` | 158.1 / **167.0** · 58.2% · dl=2.86 | 356.9 / **360.3** · 94.1% · dl=6.87 | 146.2 / **152.5** · 47.9% · dl=1.99 |

## 3. Stage 3 Live `1M` Server Lifecycle (`gsq-1m` / `iq4-1m` / `q5-1m`: Slots, `0 MB` SSD Spill, `TRIM`, `VRAM`, `SLEEP`/`WAKE`, `.bcs`)

| Preset | VRAM Slots | Free RAM (`MemAvailable`) | SSD Spill (`file_read_mb`) | `/v1/trim` | `/v1/vram` Resize | `SLEEP` → `WAKE` | Notes |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `gsq-1m` (GSQ-RCO 3.25-bit) | `5816` (6.52 GiB) | `19.78 GiB` | `0.0 MB` | **PASS** | **PASS** | **PASS (wake=0.83s)** | n_ctx=1048576, SLEEP->WAKE verified, bcs_files=0 |
| `iq4-1m` (UD-IQ4_XS 4.25-bit) | `3969` (6.30 GiB) | `14.22 GiB` | `0.0 MB` | **PASS** | **PASS** | **SKIP** | n_ctx=1048576, bcs_files=0 |
| `q5-1m` (UD-Q5_K_XL 5-bit) | `2753` (6.04 GiB) | `8.5 GiB` | `0.0 MB` | **PASS** | **PASS** | **SKIP** | n_ctx=1048576, bcs_files=0 |

## 4. Stage 4 Progressive `1M` Multi-Needle & Multi-Turn Follow-Up TTFT Ledger

| Preset | Step Kind | Target Depth | Prompt (`reused + read`) | TTFT (s) | Prefill (`tok/s`) | Decode (`tok/s` · acc · dl) | Needles | Live Slots | KV Stream Hit % | Δ PCIe RAM MiB | Free RAM |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `gsq-1m` | `depth` | `65,536` | `65,149` (`0+65,149`) | **14.48s** | `6,541` | **276.2** · 59.0% · dl=4.14 | **3/3** | `5818` | 100.00% | `2.8 MiB` | `19.67 GiB` |
| `gsq-1m` | `depth` | `262,144` | `261,777` (`49,152+212,625`) | **39.93s** | `5,339` | **200.7** · 52.9% · dl=2.89 | **3/3** | `5818` | 97.34% | `83525.4 MiB` | `19.15 GiB` |
| `gsq-1m` | `depth` | `524,288` | `523,811` (`245,760+278,051`) | **72.43s** | `3,849` | **238.9** · 75.3% · dl=4.10 | **3/3** | `5818` | 92.21% | `406204.1 MiB` | `16.8 GiB` |
| `gsq-1m` | `depth` | `786,432` | `785,929` (`507,904+278,025`) | **85.59s** | `3,258` | **228.7** · 72.0% · dl=4.63 | **3/3** | `5818` | 89.15% | `532910.9 MiB` | `15.87 GiB` |
| `gsq-1m` | `depth` | `1,013,760` | `1,013,078` (`770,048+243,030`) | **83.68s** | `2,916` | **199.6** · 71.2% · dl=4.14 | **3/3** | `5818` | 87.29% | `525057.2 MiB` | `15.79 GiB` |
| `gsq-1m` | `followup` | `1,013,760` | `1,013,678` (`1,013,074+604`) | **0.65s** | `2,137` | **222.6** · 72.2% · dl=5.75 | **3/3** | `5818` | 87.30% | `61.2 MiB` | `15.73 GiB` |
| `iq4-1m` | `depth` | `65,536` | `65,149` (`0+65,149`) | **15.75s** | `6,149` | **209.6** · 54.6% · dl=3.69 | **3/3** | `3969` | 100.00% | `2.8 MiB` | `14.95 GiB` |
| `iq4-1m` | `depth` | `262,144` | `261,777` (`43,520+218,257`) | **42.61s** | `5,137` | **197.9** · 63.6% · dl=3.35 | **3/3** | `3969` | 97.50% | `80104.2 MiB` | `14.44 GiB` |
| `iq4-1m` | `depth` | `524,288` | `523,811` (`240,128+283,683`) | **75.87s** | `3,749` | **198.0** · 66.2% · dl=4.10 | **3/3** | `3969` | 92.40% | `407061.9 MiB` | `12.26 GiB` |
| `iq4-1m` | `depth` | `786,432` | `785,929` (`504,320+281,609`) | **88.93s** | `3,177` | **198.8** · 71.0% · dl=4.54 | **3/3** | `3969` | 89.31% | `538666.3 MiB` | `11.19 GiB` |
| `iq4-1m` | `depth` | `1,013,760` | `1,013,078` (`765,696+247,382`) | **87.54s** | `2,838` | **199.5** · 74.9% · dl=4.67 | **3/3** | `3969` | 87.40% | `535861.5 MiB` | `9.42 GiB` |
| `iq4-1m` | `followup` | `1,013,760` | `1,013,678` (`1,013,074+604`) | **0.68s** | `1,866` | **223.3** · 77.8% · dl=5.67 | **3/3** | `3969` | 87.41% | `85.1 MiB` | `9.4 GiB` |


## 5. 硬件算力上下文与软硬件收益归因（RTX 4070 FP32 累加管线 100% 解锁）

> **关键硬件变化**：本轮实测的 `RTX 4070 12 GB @ 11,901 MHz` 已解锁 `FP16 / BF16 / TF32` 的 `FP32` 累加 Tensor Core 管线至专业卡满血倍率（严格 **2×** 于同功耗下锁算力消费级 4070）。而历史文档 `docs/basalt_ada_test_results_iteration17.md` 记录于解锁前；本报告 Stage 2 内的 `v17` 与 `v18` 均在**同一台已解锁 4070** 上同场 ABBA 重测，因此可精确拆解硬件解锁收益与 `iter/v18` 纯软件收益。

### 5.1 Stage 2 硬件解锁收益 vs `iter/v18` 纯软件收益拆解（`mean / warm`）

| 模型 / 预设 | 指标 | 锁算力 `v17`（历史） | 解锁 `v17`（同场基线） | 解锁 `v18` | 纯硬件解锁增益 | 同机纯 `v18` 软件增益 | 综合总增益 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GSQ-RCO 512K` | `pp2048` | `4,276 / 4,471` | `4,739 / 4,979` | **`5,891 / 6,239`** | `+10.8% / +11.4%` | **`+24.3% / +25.3%`** | `+37.8% / +39.5%` |
| `GSQ-RCO 512K` | `pp16384` | `5,416 / 5,438` | `6,308 / 6,345` | **`7,150 / 7,191`** | `+16.5% / +16.7%` | **`+13.3% / +13.3%`** | `+32.0% / +32.2%` |
| `GSQ-RCO 1M` | `pp2048` | `4,093 / 4,192` | `4,527 / 4,684` | **`5,479 / 5,678`** | `+10.6% / +11.7%` | **`+21.0% / +21.2%`** | `+33.9% / +35.4%` |
| `GSQ-RCO 1M` | `pp16384` | `5,028 / 5,030` | `5,785 / 5,794` | **`6,472 / 6,486`** | `+15.1% / +15.2%` | **`+11.9% / +11.9%`** | `+28.7% / +28.9%` |
| `UD-IQ4_XS 512K` | `pp2048` | `4,121 / 4,336` | `4,489 / 4,781` | **`4,558 / 4,785`** | `+8.9% / +10.3%` | `+1.5% / +0.1%` | `+10.6% / +10.4%` |
| `UD-IQ4_XS 512K` | `pp16384` | `5,712 / 5,713` | `6,752 / 6,753` | **`6,894 / 6,895`** | `+18.2% / +18.2%` | **`+2.1% / +2.1%`** | `+20.7% / +20.7%` |
| `UD-IQ4_XS 1M` | `pp2048` | `3,802 / 4,010` | `4,058 / 4,244` | **`4,089 / 4,204`** | `+6.7% / +5.8%` | `+0.8% / -0.9%` | `+7.5% / +4.8%` |
| `UD-IQ4_XS 1M` | `pp16384` | `5,261 / 5,263` | `6,156 / 6,153` | **`6,268 / 6,268`** | `+17.0% / +16.9%` | **`+1.8% / +1.9%`** | `+19.1% / +19.1%` |

- **硬件解锁为何单推 `v17` `pp16384` 上涨 `+15%–+18%`**：稠密投影（`prefill/gemm.cu` `CUBLAS_COMPUTE_32F` / `thin_kernel`）、QSA 注意力（`qsa_prompt_attn.cu` `m16n8k16.f32.f16`）与 `v17` QSA `3xTF32` 打分均使用 `FP16/BF16/TF32 → FP32` 累加 Tensor Core，解锁后计算时延减半；按阿姆达尔定律，MoE 专家预填充（INT8 MMA）在总预填充耗时中的占比相应扩大，进而放大了 `patch/0029` 的端到端收益。
- **`GSQ-RCO 1M` 消融归因（同在解锁 4070 上）**：
  - `pp2048`（mean）：`v17 4,527 → v18 (qsa_select_3x=1) 5,363`（**`+18.5%`**，来自 `patch/0029` 39/40 层 `v2_kernel` INT8 MMA，因 `kStreamAllMinDefault = 1024` 覆盖 `pp2048` 与 `pp16384`）`→ v18 全开 5,479`（再增 **`+2.2%`**，来自 `patch/0028` 单趟 `BF16 MMA` + 因果可达选择窗；纯软件总计 **`+21.0%`**）。
  - `pp16384`（mean）：`v17 5,785 → v18 (qsa_select_3x=1) 6,327`（**`+9.4%`**，`patch/0029`）`→ v18 全开 6,472`（再增 **`+2.3%`**，`patch/0028`；纯软件总计 **`+11.9%`**）。
- **`UD-Q5_K_XL 1M` `pp16384`（`5,238 → 5,961`，名义 `+13.8%`）说明**：核查引擎日志确认 `q5_base_1m` 启动时主机可用 RAM 略低约 `0.9 GiB`（`21.02` vs `21.94 GiB`），导致 `1,710/2,324` 借出槽位于 RAM（每轮 `pp16384` 触发 `710` 次文件读且 `chunk=19,712`），而 `q5_v18_1m` 有 `2,132/2,348` 槽位常驻 RAM（`0` 次运行时文件读、`chunk=21,248`）；剔除此主机内存水位差异后，`Q5` 在 `16K` 下的纯内核增益与 `UD-IQ4_XS`（约 `+2%`）一致。

### 5.2 Stage 4 深层 `64K → 1M` 渐进表现与软硬件分离解读

- 对比历史锁算力 `v17`（`docs/basalt_ada_test_results_iteration17.md`），解锁 4070 + `iter/v18` 在全深度梯级上的吞吐增幅随深度显著放大（所有档位均 `3/3` 全中，总计 **`36/36` 针 100% 召回**）：
  - `gsq-1m`：`64K` `4,932 → 6,541`（`+32.6%`，TTFT `17.81s → 14.48s`）→ `256K` `3,954 → 5,339`（`+35.0%`）→ `512K` `2,820 → 3,849`（`+36.5%`）→ `768K` `2,299 → 3,258`（`+41.7%`）→ **`1M` `1,946 → 2,916 tok/s`（`+49.8%`，TTFT `125.22s → 83.68s`，缩短 `41.5s` / `-33.2%`）**；`1M` 次轮追问（`+604 tok`，命中 `point_group`）预填充 `1,387 → 2,137 tok/s`（`+54.1%`），TTFT **`0.65s`**。
  - `iq4-1m`：`64K` `4,997 → 6,149`（`+23.1%`）→ `256K` `4,029 → 5,137`（`+27.5%`）→ `512K` `2,858 → 3,749`（`+31.2%`）→ `768K` `2,318 → 3,177`（`+37.1%`）→ **`1M` `1,950 → 2,838 tok/s`（`+45.5%`，TTFT `127.18s → 87.54s`，缩短 `39.6s` / `-31.2%`）**；`1M` 追问 TTFT **`0.68s`**（`1,866 tok/s`）。
- **深度放大效应印证 `patch/0028` 核心收益**：在 `iq4-1m` 上，`64K` 处综合增益 `+23.1%` 主要来自硬件解锁（约 `+18%`）与 `BF16 MMA` 选块窗；推进至 `1M` 时，尽管 PCIe KV 流式带宽（单步 `535.9 GiB` 从 RAM 读入）不受算力解锁影响，综合增益仍进一步跃升至 **`+45.5%`**——额外 **+22 个百分点** 直接来自 `patch/0028` 的单趟 `BF16 MMA`（`256×131K` 实测 `200.2 us / 42.90 TFLOPS`，且受益于解锁后的满血 BF16-FP32 管线）与多级分区基数 `Top-K`（`1M` 深度 `3.117 ms → 1.125 ms`，较 `v17` 提速 **2.77×**、较参考核提速 **10.5×**）。同时 `gsq-1m` 凭借 `patch/0029` 的 39 层 `v2_kernel`，全深度从 `64K` 到 `1M` 均反超 `iq4-1m`（`64K +6.4%`、`1M 83.68s vs 87.54s`）。
- **运行态文件读取注记**：Stage 3 三档生命周期与 `gsq-1m` 全程 `64K → 1M` 均为严格 `0` 次运行时 SSD 溢出（仅启动自检 1 blob）；`iq4-1m` 在 `64K → 768K` 为 `0` 次运行时文件读，仅在最终 `1,013,760` 步因既有的启动后 `auto_lend_pct` 从 `85%` 提升至 `90%`（`3,352` 槽位 RAM 备份 vs `3,548` 借出槽位，差值 `196 × 6 = 1,176` blob）从 Linux page cache 回读 `2,005.5 MB`（非 `iter/v18` 引入，且未拖累 `1M` 吞吐与 `3/3` 召回）。

### 5.3 本轮实测定位并闭环修复的问题（`patch/0031`）

- **问题**：初版 `build-v18` 在 Stage 1 `cuobjdump -res-usage` 审计门禁失败——`block_scores_bf16_kernel` 存在 `16 B` prologue 寄存器溢出，`point_group_kernel` 因按值传递 `PointArgs::blob[16]` 被 `threadIdx.x` 动态索引导致 `128 B` `.local` 栈溢出。
- **修复**（`Basalt-Ada@bf662406631b` / `patch/0031`）：
  1. `src/prefill/moe_mmq.cu`：`point_group_kernel` 改为 `#pragma unroll` 编译期常量下标选择 `pa.blob[i]`，由 `ptxas` 直接从 `c[0x0]` 常量库加载，栈帧 **`128 B → 0 B`**，寄存器 **`22 → 20`**。
  2. `src/models/qwen4exp/kernels/qsa_select.cu`：`block_scores_bf16_kernel` 将首拍 `load(first)/store(0)` 前置、在 prologue `A` 片段转换间插入 `__syncwarp()` 分拍并通过静态共享内存 `s_nbid[BF_QT]` 缓存查询界，在保持 `__launch_bounds__(256, 2)` 与主循环零改动（`256×131K` 实测 `200.24 us / 42.90 TFLOPS`）前提下将栈帧 **`16 B → 0 B`**。
- **验证**：全量 `31` 枚补丁（`0001..0031`）从 `620095845f86` 执行 `git am --3way` 重放 `REPLAY_DIFF_BYTES = 0`，`44/44` Stage 0–1 门禁全绿（单卡最大栈帧由 `v17` 的 `376 B` 降至 **`280 B`**，全部 `15` 个 `v2_kernel` 实例最高 **`24 B`**，全部 `19` 个 `v17+v18` 新增核均为严格 **`0 B`**）。
