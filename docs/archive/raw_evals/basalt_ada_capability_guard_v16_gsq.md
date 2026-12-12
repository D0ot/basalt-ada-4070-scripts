# Basalt-Ada Capability & Historical Anti-Regression Report (`v16` · `gsq`)

- **Generated At**: `2026-12-09T12:29:09+0800` · **Overall Verdict**: **ALL PASS (`7/7`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v16/basalt`
- **Reference Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`
- **Shared Engram (`--ple-model`)**: `/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `5000` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 1A** | batch_identity (batch=1 vs batch=2 concurrent greedy invariance on int8+fp8) | `PASS` | 13.6 | 2 slots: 256 tokens in 1.43 s = 179.4 tok/s together, 0 experts in RAM; slot 0 conv IDENTICAL, slot 1 struct IDENTICAL | BATCH IDENTICAL |
| **Stage 1B** | Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance | `PASS` | 23.2 | spec=0 vs spec=8: 128/128 identical (EXACT); .bcs files=5, live/disk RESUME=8400/8400 (DISK-HIT), disk-reload vs live-resume: 128/128 (BIT-IDENTICAL) |
| **Stage 1C** | Historical greedy_identity (build-v15 vs build-v16 under IEEE MMVQ) | `PASS` | 11.9 | ref: 384 tokens, 3 requests | new: 384 tokens, 3 requests | GREEDY IDENTICAL |
| **Stage 2H** | Historical Upstream Anchor KLD & PPL (build-v16 vs hist_build-v15_int8) | `PASS` | 14.9 | int8_ieee_mmvq@mid_4k: med/mean KLD=0.00004/0.00308, top1=99.2%; int8_ieee_mmvq@deep_14k: med/mean KLD=0.00113/0.00390, top1=97.3%; int8_fp32@mid_4k: med/mean KLD=0.00000/0.00000, top1=100.0%; int8_fp32@deep_14k: med/mean KLD=0.00000/0.00000, top1=100.0%; nvfp4_fp32@mid_4k: med/mean KLD=0.00008/0.01009, top1=98.8%; nvfp4_fp32@deep_14k: med/mean KLD=0.00867/0.02037, top1=95.3%; nvfp4_fp8@mid_4k: med/mean KLD=0.00007/0.00948, top1=98.8%; nvfp4_fp8@deep_14k: med/mean KLD=0.00680/0.02408, top1=94.5%; DIAG nvfp4_fp8@deep_14k (ln(PPL/ref)=+0.02371>+0.01747) |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | `PASS` | 64.6 | mid_4k: PPL 1.3719->1.3780 (KLD=0.01009, top1=98.8%); deep_14k: PPL 3.2014->3.2258 (KLD=0.02037, top1=95.3%); unrotated vs rotated mean KLD: 0.01678 vs 0.01540; DIAG nvfp4_fp8@deep_14k (ln(PPL/ref)=+0.02371>+0.01747) |
| **Stage 3** | Executable C++20 g++ + 32K Multi-Hop Ledger + <tool_call> A/B (gsq vs gsq-nvfp4) | `PASS` | 291.9 | C++20 Pass@1: 25.0% -> 25.0% (+0.0%), Pass@k: 25.0% -> 25.0% (+0.0%), Ledger EM: 100.0% -> 100.0% (+0.0%), Tool Valid: 100.0% -> 100.0% (+0.0%), Decode: 325.0 -> 322.7 tok/s [quick sample note: C++20 compile -25.0% (z=-1.00, n=8 within 95% CI)] |
| **Stage 4** | Extreme-Sparsity 512K (64K -> 384K -> 490K) 3-Needle & Synthesis (gsq-512k) | `PASS` | 146.8 | 63K: 3/3 needles (pp=5376.7 t/s, tg=301.4 t/s, slots=7199) | 383K: 3/3 needles (pp=4345.9 t/s, tg=179.9 t/s, slots=5230) | 489K: 3/3 needles (pp=3530.4 t/s, tg=192.8 t/s, slots=4580) |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_ieee_mmvq` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.37185 | **1.36833** (`-0.00353`) | `-0.00257` | 0.000036 | **0.00308** | 0.0449 / 0.1144 | 0.01087 | **99.22%** | 0 | `INFO (PASS)` |
| `int8_ieee_mmvq` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.20136 | **3.16743** (`-0.03393`) | `-0.01066` | 0.001126 | **0.00390** | 0.0270 / 0.0356 | 0.02097 | **97.27%** | 0 | `INFO (PASS)` |
| `int8_fp32` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.37185 | **1.37185** (`+0.00000`) | `+0.00000` | 0.000000 | **0.00000** | 0.0000 / 0.0000 | 0.00000 | **100.00%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.20136 | **3.20136** (`+0.00000`) | `+0.00000` | 0.000000 | **0.00000** | 0.0000 / 0.0000 | 0.00000 | **100.00%** | 0 | `PASS` |
| `nvfp4_fp32` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.37185 | **1.37802** (`+0.00617`) | `+0.00449` | 0.000083 | **0.01009** | 0.1629 / 0.3522 | 0.01801 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp32` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.20136 | **3.22581** (`+0.02445`) | `+0.00761` | 0.008670 | **0.02037** | 0.1344 / 0.2093 | 0.04921 | **95.31%** | 0 | `PASS` |
| `nvfp4_fp8` | `hist_build-v15_int8` | `mid_4k` (`4096..4351`) | 1.37185 | **1.37873** (`+0.00687`) | `+0.00500` | 0.000073 | **0.00948** | 0.1640 / 0.2675 | 0.01878 | **98.83%** | 0 | `INFO (PASS)` |
| `nvfp4_fp8` | `hist_build-v15_int8` | `deep_14k` (`14336..14591`) | 3.20136 | **3.27816** (`+0.07681`) | `+0.02371` | 0.006799 | **0.02408** | 0.1895 / 0.4307 | 0.05111 | **94.53%** | 0 | `INFO (DIAG)` |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.37185 | **1.37802** (`+0.00617`) | `+0.00449` | 0.000083 | **0.01009** | 0.1629 / 0.3522 | 0.01801 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.20136 | **3.22581** (`+0.02445`) | `+0.00761` | 0.008670 | **0.02037** | 0.1344 / 0.2093 | 0.04921 | **95.31%** | 0 | `PASS` |
| `nvfp4_fp8` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.37185 | **1.37873** (`+0.00687`) | `+0.00500` | 0.000073 | **0.00948** | 0.1640 / 0.2675 | 0.01878 | **98.83%** | 0 | `INFO (PASS)` |
| `nvfp4_fp8` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.20136 | **3.27816** (`+0.07681`) | `+0.02371` | 0.006799 | **0.02408** | 0.1895 / 0.4307 | 0.05111 | **94.53%** | 0 | `INFO (DIAG)` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.37185 | **1.37316** (`+0.00130`) | `+0.00095` | 0.000075 | **0.00988** | 0.1358 / 0.5362 | 0.01764 | **98.83%** | 0 | `INFO (PASS)` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.20136 | **3.24972** (`+0.04836`) | `+0.01499` | 0.006082 | **0.02092** | 0.1505 / 0.2378 | 0.04799 | **95.70%** | 0 | `INFO (PASS)` |
| `int8_ieee_mmvq` | `int8_fp32` | `mid_4k` (`4096..4351`) | 1.37185 | **1.36833** (`-0.00353`) | `-0.00257` | 0.000036 | **0.00308** | 0.0449 / 0.1144 | 0.01087 | **99.22%** | 0 | `INFO (PASS)` |
| `int8_ieee_mmvq` | `int8_fp32` | `deep_14k` (`14336..14591`) | 3.20136 | **3.16743** (`-0.03393`) | `-0.01066` | 0.001126 | **0.00390** | 0.0270 / 0.0356 | 0.02097 | **97.27%** | 0 | `INFO (PASS)` |

## 3. Stage 3 Same-Seed Lossless (`rd=0.0`) Executable C++20 & Multi-Hop Ledger A/B (`k=2` seeds)

| Arm (`rd=0.0`) | C++20 `g++` Compile % | C++20 `Pass@1` | C++20 `Pass@k` | Multi-Hop Ledger EM | `<tool_call>` Valid % | Mean Decode `tok/s` | Mean `dl` | `relaxed_kept` |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `gsq` (`int8 + fp32`) | 62.5% | **25.0%** | **25.0%** | **100.0%** | **100.0%** | 325.0 | 3.81 | 0 |
| `gsq-nvfp4` (`nvfp4 + fp32`) | 37.5% | **25.0%** | **25.0%** | **100.0%** | **100.0%** | 322.7 | 3.79 | 0 |

## 4. Stage 4 Extreme-Sparsity `512K` (`64K -> 490K`) 3-Needle & Synthesis Matrix (`*-512k` default `nvfp4 + fp32`)

| Target Depth | Actual Prompt Tokens | Reused / Read | Live Expert Slots | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM (GiB) |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `64K` | `65149` | `0 / 65149` | `7535 -> 7199` | **5376.7** | 16.6 | **301.4** | 55.0% / 4.54 | 97.6% | **`3/3`** | 25.34 |
| `384K` | `392754` | `49152 / 343602` | `7535 -> 5230` | **4345.9** | 79.2 | **179.9** | 45.4% / 2.53 | 96.5% | **`3/3`** | 24.79 |
| `490K` | `501278` | `376832 / 124446` | `7535 -> 4580` | **3530.4** | 35.4 | **192.8** | 55.8% / 3.05 | 92.0% | **`3/3`** | 21.70 |
