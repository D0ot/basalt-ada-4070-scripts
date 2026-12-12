# Basalt-Ada Iteration 17 (`iter/v17`) `1M = 1,048,576` Dual-Tier Streaming Context Verification Report

- **Timestamp**: `2026-12-10T05:03:04+08:00` · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v17@d85b6d816ce5` · **Scripts**: `iter/v17@c57184fcc84e`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11924 MiB` · `Linux 7.3.7-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v17` · **Work Dir**: `/tmp/basalt-iter17-results-20261210-050303` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `max-context = 1048576`, `kv = "nvfp4"`, `qsa-idx = "fp32"`, `kv-resident = 131072`

## 1. Stage 0 & Stage 1 Correctness / Bitwise Parity Gates (`38/38` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + 1M nvfp4/fp32/kv-resident=131072 + 27-patch audit` | **PASS** | 1.51 | `OK: 12 JSON configs & 27 orthogonal topic patches (0001..0027) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test (KV streaming + followup parser)` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.07 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `tools/convert & serve Python unit tests` | **PASS** | 14.82 | `OK` |
| `kv_stream_parity (decode + streamed prefill G=8 & G=12, INT8/FP16/Q4_0/NVFP4)` | **PASS** | 26.96 | `PASS (G=8 & G=12)` |
| `prefill_layout_test (nvfp4 · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.19 | `layout nvfp4: 448 cases, 0 failed, least headroom 0 B` |
| `prefill_layout_test (mixed · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.22 | `layout mixed: 448 cases, 0 failed, least headroom 0 B` |
| `prefill_layout_test (kquant · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.19 | `layout kquant: 448 cases, 0 failed, least headroom 0 B` |
| `prefill_layout_test (q2 · kv_mode=0 & kv_mode=1 zero-stage)` | **PASS** | 0.20 | `layout q2: 448 cases, 0 failed, least headroom 0 B` |
| `sampler_parity --selftest` | **PASS** | 9.87 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.21 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.17 | `DRAWN PARITY OK` |
| `quantize_act_parity --selftest` | **PASS** | 0.19 | `quantize_act_parity OK` |
| `iq_multi_parity` | **PASS** | 4.95 | `iq_multi_parity: 0 failures` |
| `iq_parity (Q5_0 sumu + IQ kernels vs gguf-py fixture)` | **PASS** | 0.23 | `iq_parity: 0 failures` |
| `expert_cache_segmented_test` | **PASS** | 0.35 | `expert cache segments: shrink gives VRAM back and keeps the slots, grow maps them again` |
| `expert_cache_seg_start_test` | **PASS** | 0.18 | `expert cache seg_start_below: the largest mapped start below pos, the kv_fit retry boundary` |
| `nvfp4_idx_fp8_host_test` | **PASS** | 1.34 | `ok   128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean scor` |
| `conversation_snapshot_test` | **PASS** | 0.31 | `conversation_snapshot_test: 4079 checks passed` |
| `conversation_validation_test` | **PASS** | 0.03 | `conversation_validation_test: 2008 host-only checks passed` |
| `prompt_split_state_test` | **PASS** | 8.25 | `prompt_split_state_test: ok` |
| `reply_rows_test` | **PASS** | 0.02 | `reply_rows_test: ok` |
| `loan_moves_test` | **PASS** | 0.00 | `loan_moves_test: all passed` |
| `qwen4exp_kv_batch_test` | **PASS** | 0.00 | `ok   q4_0 and k8v4 are refused with slots` |
| `qsa_prompt_attn_parity (fp16/int8/q4_0/nvfp4)` | **PASS** | 18.26 | `FAILURES: 0` |
| `qsa_dec_fused_parity (unrotated nvfp4 + fp32 idx)` | **PASS** | 0.71 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_dec_fused_parity (unrotated nvfp4 + fp8 idx)` | **PASS** | 0.71 | `qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)` |
| `qsa_seg_parity 20` | **PASS** | 12.29 | `qsa_seg_parity: OK (bitwise, G=8 & G=12)` |
| `kv_q4_parity` | **PASS** | 0.21 | `=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===` |
| `dense_tc_parity` | **PASS** | 1.94 | `PASS` |
| `shared_expert_parity --selftest` | **PASS** | 0.20 | `shared_expert_parity OK` |
| `hc8_parity --bench` | **PASS** | 1.11 | `hc8_parity: ok` |
| `hc_fused_parity 20 1 8 --a3b` | **PASS** | 0.34 | `hc_fused_parity: 0 stuck reads` |
| `native_grouped_parity --glue` | **PASS** | 71.57 | `native_grouped_parity: 0 failures` |
| `dec_moe_parity --kq --35b (Q5_0 sumu + K-quant 35B parity)` | **PASS** | 6.55 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue)` | **PASS** | 4.25 | `dec_moe_parity: all bitwise equal` |
| `cuobjdump sm_89 qwen4exp single-GPU stack-frame <= 384 B audit (basalt)` | **PASS** | 0.22 | `OK: max qwen4exp single-GPU sm_89 stack = 376 B (_ZN6basalt7prefill5fused48_GLOBAL__N__2c831a30_15_moe_fu), new v17 kern` |
| `512K -> 1M .bcs snapshot cross-load reuse (gsq-512k -> gsq-1m)` | **PASS** | 5.17 | `OK: 512K .bcs snapshot loaded cleanly in 1M streamed session (reused=10202 tokens, reply='BSLT17_BCS_CROSS_777')` |

## 2. Stage 2 Seeded `basalt-bench` (`v16` 512K vs `v17` 512K `thin_kernel` vs `v17` `1M` Streamed `--kv-resident 131072`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v16 512K 全驻留基线 · nvfp4+fp32) | `7545` (8.24 GiB) | 86.6% | `512k-res` | **4,332** / `4,530` | **5,482** / `5,500` | 263.0 / **275.1** · 55.5% · dl=3.29 | 521.8 / **524.4** · 93.6% · dl=6.89 | 220.8 / **221.2** · 48.4% · dl=2.20 |
| GSQ-RCO (v17 512K 全驻留 · thin_kernel 64x64) | `7545` (8.24 GiB) | 83.0% | `512k-res` | **4,276** / `4,471` | **5,416** / `5,438` | 267.5 / **263.1** · 54.7% · dl=3.26 | 525.2 / **528.8** · 94.4% · dl=6.86 | 215.5 / **224.9** · 45.1% · dl=2.43 |
| GSQ-RCO (v17 1M 双层流式 · kv-resident=128K · 0B stage) | `6004` (6.52 GiB) | 78.0% | `1M-stream-128k` | **4,093** / `4,192` | **5,028** / `5,030` | 255.9 / **258.7** · 54.4% · dl=3.08 | 519.0 / **517.2** · 93.6% · dl=6.86 | 217.6 / **226.7** · 47.6% · dl=2.37 |
| UD-IQ4_XS (v16 512K 全驻留基线 · nvfp4+fp32) | `5054` (8.02 GiB) | 70.6% | `512k-res` | **4,198** / `4,372` | **5,761** / `5,742` | 214.4 / **236.1** · 47.8% · dl=3.53 | 472.4 / **480.3** · 94.1% · dl=6.89 | 207.2 / **204.6** · 46.1% · dl=2.59 |
| UD-IQ4_XS (v17 512K 全驻留 · thin_kernel 64x64) | `5054` (8.02 GiB) | 67.9% | `512k-res` | **4,121** / `4,336` | **5,712** / `5,713` | 220.6 / **237.0** · 50.6% · dl=3.34 | 471.8 / **475.3** · 93.9% · dl=6.82 | 193.1 / **211.2** · 47.7% · dl=2.32 |
| UD-IQ4_XS (v17 1M 双层流式 · kv-resident=128K · 0B stage) | `3964` (6.29 GiB) | 58.5% | `1M-stream-128k` | **3,802** / `4,010` | **5,261** / `5,263` | 218.3 / **221.6** · 53.8% · dl=3.04 | 463.5 / **461.2** · 93.5% · dl=6.83 | 196.4 / **189.0** · 47.4% · dl=2.22 |
| UD-Q5_K_XL 5-bit (v17 512K 全驻留 · thin_kernel 64x64) | `3552` (7.76 GiB) | 66.1% | `512k-res` | **3,080** / `3,174` | **5,463** / `5,464` | 174.0 / **186.7** · 57.6% · dl=2.89 | 385.4 / **387.6** · 93.8% · dl=6.88 | 160.1 / **159.1** · 47.2% · dl=2.18 |
| UD-Q5_K_XL 5-bit (v17 1M 双层流式 · kv-resident=128K · 0 SSD spill) | `2760` (6.03 GiB) | 61.3% | `1M-stream-128k` | **2,765** / `2,816` | **5,047** / `5,049` | 157.7 / **157.6** · 55.6% · dl=2.84 | 355.2 / **354.9** · 94.3% · dl=6.85 | 153.0 / **155.1** · 50.5% · dl=2.03 |

## 3. Stage 3 Live `1M` Server Lifecycle (`gsq-1m` / `iq4-1m` / `q5-1m`: Slots, `0 MB` SSD Spill, `TRIM`, `VRAM`, `SLEEP`/`WAKE`, `.bcs`)

| Preset | VRAM Slots | Free RAM (`MemAvailable`) | SSD Spill (`file_read_mb`) | `/v1/trim` | `/v1/vram` Resize | `SLEEP` → `WAKE` | Notes |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `gsq-1m` (GSQ-RCO 3.25-bit) | `5899` (6.52 GiB) | `21.4 GiB` | `0.0 MB` | **PASS** | **PASS** | **PASS (wake=0.83s)** | n_ctx=1048576, SLEEP->WAKE verified, bcs_files=0 |
| `iq4-1m` (UD-IQ4_XS 4.25-bit) | `3964` (6.29 GiB) | `16.36 GiB` | `0.0 MB` | **PASS** | **PASS** | **SKIP** | n_ctx=1048576, bcs_files=0 |
| `q5-1m` (UD-Q5_K_XL 5-bit) | `2750` (6.03 GiB) | `9.98 GiB` | `0.0 MB` | **PASS** | **PASS** | **SKIP** | n_ctx=1048576, bcs_files=0 |

## 4. Stage 4 Progressive `1M` Multi-Needle & Multi-Turn Follow-Up TTFT Ledger

| Preset | Step Kind | Target Depth | Prompt (`reused + read`) | TTFT (s) | Prefill (`tok/s`) | Decode (`tok/s` · acc · dl) | Needles | Live Slots | KV Stream Hit % | Δ PCIe RAM MiB | Free RAM |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `gsq-1m` | `depth` | `65,536` | `65,149` (`0+65,149`) | **17.81s** | `4,932` | **300.3** · 62.0% · dl=4.94 | **3/3** | `5796` | 100.00% | `2.8 MiB` | `21.36 GiB` |
| `gsq-1m` | `depth` | `262,144` | `261,777` (`49,152+212,625`) | **53.88s** | `3,954` | **194.2** · 53.3% · dl=2.61 | **3/3** | `5796` | 97.32% | `84047.5 MiB` | `20.79 GiB` |
| `gsq-1m` | `depth` | `524,288` | `523,811` (`245,760+278,051`) | **98.80s** | `2,820` | **261.4** · 75.8% · dl=4.80 | **3/3** | `5796` | 92.19% | `406970.7 MiB` | `18.39 GiB` |
| `gsq-1m` | `depth` | `786,432` | `785,929` (`507,904+278,025`) | **121.21s** | `2,299` | **241.9** · 77.3% · dl=4.94 | **3/3** | `5796` | 89.14% | `533056.6 MiB` | `17.35 GiB` |
| `gsq-1m` | `depth` | `1,013,760` | `1,013,078` (`770,048+243,030`) | **125.22s** | `1,946` | **170.7** · 60.0% · dl=3.33 | **3/3** | `5796` | 87.26% | `526982.2 MiB` | `16.96 GiB` |
| `gsq-1m` | `followup` | `1,013,760` | `1,013,678` (`1,013,074+604`) | **0.79s** | `1,387` | **246.1** · 76.8% · dl=5.69 | **3/3** | `5796` | 87.27% | `76.4 MiB` | `16.97 GiB` |
| `iq4-1m` | `depth` | `65,536` | `65,149` (`0+65,149`) | **18.20s** | `4,997` | **216.8** · 81.1% · dl=3.33 | **3/3** | `3964` | 100.00% | `2.8 MiB` | `16.46 GiB` |
| `iq4-1m` | `depth` | `262,144` | `261,777` (`43,520+218,257`) | **54.29s** | `4,029` | **229.3** · 74.7% · dl=4.04 | **3/3** | `3964` | 97.52% | `79429.0 MiB` | `16.04 GiB` |
| `iq4-1m` | `depth` | `524,288` | `523,811` (`240,128+283,683`) | **99.47s** | `2,858` | **193.9** · 67.3% · dl=4.04 | **3/3** | `3964` | 92.42% | `406057.4 MiB` | `13.61 GiB` |
| `iq4-1m` | `depth` | `786,432` | `785,929` (`504,320+281,609`) | **121.79s** | `2,318` | **172.2** · 67.7% · dl=3.46 | **3/3** | `3964` | 89.32% | `538721.8 MiB` | `12.31 GiB` |
| `iq4-1m` | `depth` | `1,013,760` | `1,013,078` (`765,696+247,382`) | **127.18s** | `1,950` | **155.5** · 64.8% · dl=3.18 | **3/3** | `3964` | 87.42% | `535390.5 MiB` | `10.52 GiB` |
| `iq4-1m` | `followup` | `1,013,760` | `1,013,680` (`1,013,589+91`) | **0.52s** | `476` | **221.5** · 80.3% · dl=5.56 | **3/3** | `3964` | 87.42% | `56.0 MiB` | `10.51 GiB` |

