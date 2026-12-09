# Basalt-Ada Capability & Historical Anti-Regression Report (`v16` · `iq4`)

- **Generated At**: `2026-12-09T12:40:22+0800` · **Overall Verdict**: **ALL PASS (`7/7`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v16/basalt`
- **Reference Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt`
- **Shared Engram (`--ple-model`)**: `/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `4000` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 1A** | batch_identity (batch=1 vs batch=2 concurrent greedy invariance on int8+fp8) | `PASS` | 15.9 | 2 slots: 256 tokens in 1.83 s = 140.0 tok/s together, 0 experts in RAM; slot 0 conv IDENTICAL, slot 1 struct IDENTICAL | BATCH IDENTICAL |
| **Stage 1B** | Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance | `PASS` | 25.5 | spec=0 vs spec=8: 128/128 identical (EXACT); .bcs files=5, live/disk RESUME=8400/8400 (DISK-HIT), disk-reload vs live-resume: 128/128 (BIT-IDENTICAL) |
| **Stage 1C** | Historical greedy_identity (build-v15 vs build-v16 under IEEE MMVQ) | `PASS` | 14.5 | ref: 384 tokens, 3 requests | new: 384 tokens, 3 requests | GREEDY IDENTICAL |
| **Stage 2H** | Historical Upstream Anchor KLD & PPL (build-v16 vs hist_build-v15_int8) | `PASS` | 16.2 | int8_ieee_mmvq@mid_4k: med/mean KLD=0.00003/0.00436, top1=99.6%; int8_ieee_mmvq@deep_14k: med/mean KLD=0.00161/0.00555, top1=98.0%; int8_fp32@mid_4k: med/mean KLD=0.00000/0.00000, top1=100.0%; int8_fp32@deep_14k: med/mean KLD=0.00000/0.00000, top1=100.0%; nvfp4_fp32@mid_4k: med/mean KLD=0.00008/0.00683, top1=98.0%; nvfp4_fp32@deep_14k: med/mean KLD=0.00702/0.02343, top1=94.1%; nvfp4_fp8@mid_4k: med/mean KLD=0.00006/0.00894, top1=98.0%; nvfp4_fp8@deep_14k: med/mean KLD=0.00731/0.02186, top1=93.4%; DIAG nvfp4_fp8@mid_4k (ln(PPL/ref)=+0.02887>+0.01747) |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | `PASS` | 71.9 | mid_4k: PPL 1.2725->1.2737 (KLD=0.00683, top1=98.0%); deep_14k: PPL 3.1354->3.1893 (KLD=0.02343, top1=94.1%); unrotated vs rotated mean KLD: 0.01540 vs 0.01477; DIAG nvfp4_fp8@mid_4k (ln(PPL/ref)=+0.02887>+0.01747); DIAG nvfp4_rot1_fp8@deep_14k (ln(PPL/ref)=+0.02805>+0.02500) |
| **Stage 3** | Executable C++20 g++ + 32K Multi-Hop Ledger + <tool_call> A/B (iq4 vs iq4-nvfp4) | `PASS` | 315.0 | C++20 Pass@1: 50.0% -> 37.5% (-12.5%), Pass@k: 75.0% -> 50.0% (-25.0%), Ledger EM: 100.0% -> 100.0% (+0.0%), Tool Valid: 100.0% -> 100.0% (+0.0%), Decode: 289.7 -> 285.0 tok/s [quick sample note: C++20 Pass@1 -12.5% (z=-0.50, n=8 within 95% CI); C++20 Pass@k -25.0% (z=-0.73, n=4 within 95% CI)] |
| **Stage 4** | Extreme-Sparsity 512K (64K -> 384K -> 490K) 3-Needle & Synthesis (iq4-512k) | `PASS` | 147.8 | 63K: 3/3 needles (pp=5466.8 t/s, tg=232.2 t/s, slots=4823) | 383K: 3/3 needles (pp=4410.3 t/s, tg=188.7 t/s, slots=3460) | 489K: 3/3 needles (pp=3550.2 t/s, tg=218.1 t/s, slots=3004) |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_ieee_mmvq` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.27246 | **1.28592** (`+0.01345`) | `+0.01052` | 0.000030 | **0.00436** | 0.0535 / 0.2143 | 0.01110 | **99.61%** | 0 | `INFO (PASS)` |
| `int8_ieee_mmvq` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.13539 | **3.14984** (`+0.01445`) | `+0.00460` | 0.001606 | **0.00555** | 0.0452 / 0.0821 | 0.02492 | **98.05%** | 0 | `INFO (PASS)` |
| `int8_fp32` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.27246 | **1.27246** (`+0.00000`) | `+0.00000` | 0.000000 | **0.00000** | 0.0000 / 0.0000 | 0.00000 | **100.00%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.13539 | **3.13539** (`+0.00000`) | `+0.00000` | 0.000000 | **0.00000** | 0.0000 / 0.0000 | 0.00000 | **100.00%** | 0 | `PASS` |
| `nvfp4_fp32` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.27246 | **1.27367** (`+0.00121`) | `+0.00095` | 0.000084 | **0.00683** | 0.1297 / 0.2483 | 0.01377 | **98.05%** | 0 | `PASS` |
| `nvfp4_fp32` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.13539 | **3.18932** (`+0.05393`) | `+0.01705` | 0.007021 | **0.02343** | 0.2013 / 0.4004 | 0.05241 | **94.14%** | 0 | `PASS` |
| `nvfp4_fp8` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.27246 | **1.30973** (`+0.03727`) | `+0.02887` | 0.000063 | **0.00894** | 0.1473 / 0.5928 | 0.01400 | **98.05%** | 0 | `INFO (DIAG)` |
| `nvfp4_fp8` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.13539 | **3.14726** (`+0.01187`) | `+0.00378` | 0.007310 | **0.02186** | 0.1941 / 0.4384 | 0.04964 | **93.36%** | 0 | `INFO (PASS)` |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.27246 | **1.27367** (`+0.00121`) | `+0.00095` | 0.000084 | **0.00683** | 0.1297 / 0.2483 | 0.01377 | **98.05%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.13539 | **3.18932** (`+0.05393`) | `+0.01705` | 0.007021 | **0.02343** | 0.2013 / 0.4004 | 0.05241 | **94.14%** | 0 | `PASS` |
| `nvfp4_fp8` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.27246 | **1.30973** (`+0.03727`) | `+0.02887` | 0.000063 | **0.00894** | 0.1473 / 0.5928 | 0.01400 | **98.05%** | 0 | `INFO (DIAG)` |
| `nvfp4_fp8` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.13539 | **3.14726** (`+0.01187`) | `+0.00378` | 0.007310 | **0.02186** | 0.1941 / 0.4384 | 0.04964 | **93.36%** | 0 | `INFO (PASS)` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.27246 | **1.29015** (`+0.01769`) | `+0.01380` | 0.000067 | **0.00928** | 0.1713 / 0.4489 | 0.01535 | **98.83%** | 0 | `INFO (PASS)` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.13539 | **3.22459** (`+0.08920`) | `+0.02805` | 0.006229 | **0.02026** | 0.1049 / 0.2212 | 0.04888 | **94.92%** | 0 | `INFO (DIAG)` |
| `int8_ieee_mmvq` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.27246 | **1.28592** (`+0.01345`) | `+0.01052` | 0.000030 | **0.00436** | 0.0535 / 0.2143 | 0.01110 | **99.61%** | 0 | `INFO (PASS)` |
| `int8_ieee_mmvq` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.13539 | **3.14984** (`+0.01445`) | `+0.00460` | 0.001606 | **0.00555** | 0.0452 / 0.0821 | 0.02492 | **98.05%** | 0 | `INFO (PASS)` |

## 3. Stage 3 Same-Seed Lossless (`rd=0.0`) Executable C++20 & Multi-Hop Ledger A/B (`k=2` seeds)

| Arm (`rd=0.0`) | C++20 `g++` Compile % | C++20 `Pass@1` | C++20 `Pass@k` | Multi-Hop Ledger EM | `<tool_call>` Valid % | Mean Decode `tok/s` | Mean `dl` | `relaxed_kept` |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `iq4` (`int8 + fp32`) | 62.5% | **50.0%** | **75.0%** | **100.0%** | **100.0%** | 289.7 | 3.89 | 0 |
| `iq4-nvfp4` (`nvfp4 + fp32`) | 75.0% | **37.5%** | **50.0%** | **100.0%** | **100.0%** | 285.0 | 3.79 | 0 |

## 4. Stage 4 Extreme-Sparsity `512K` (`64K -> 490K`) 3-Needle & Synthesis Matrix (`*-512k` default `nvfp4 + fp32`)

| Target Depth | Actual Prompt Tokens | Reused / Read | Live Expert Slots | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM (GiB) |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `64K` | `65149` | `0 / 65149` | `5054 -> 4823` | **5466.8** | 17.0 | **232.2** | 70.6% / 3.44 | 89.7% | **`3/3`** | 20.67 |
| `384K` | `392754` | `40960 / 351794` | `5054 -> 3460` | **4410.3** | 79.9 | **188.7** | 66.8% / 3.64 | 80.0% | **`3/3`** | 20.06 |
| `490K` | `501278` | `376832 / 124446` | `5054 -> 3004` | **3550.2** | 35.2 | **218.1** | 77.7% / 5.25 | 78.1% | **`3/3`** | 16.96 |
