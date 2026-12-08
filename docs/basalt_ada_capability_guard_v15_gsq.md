# Basalt-Ada Capability & Historical Anti-Regression Report (`v15` · `gsq`)

- **Generated At**: `2026-12-09T02:39:43+0800` · **Overall Verdict**: **FAILED (3 gate(s) failed) (`2/5`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Reference Engine**: `self (intra-build int8+fp32 reference)`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`
- **Shared Engram (`--ple-model`)**: `/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `5000` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 1A** | batch_identity (batch=1 vs batch=2 concurrent greedy invariance on int8+fp8) | `PASS` | 17.8 | 2 slots: 512 tokens in 2.67 s = 191.7 tok/s together, 0 experts in RAM; slot 0 conv IDENTICAL, slot 1 struct IDENTICAL | BATCH IDENTICAL |
| **Stage 1B** | Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance | **`FAIL`** | 22.8 | spec=0 vs spec=8: 256/256 identical (EXACT); .bcs files=4, RESUME=8400 (DISK-HIT), cold-reload vs fresh: MISMATCH |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | **`FAIL`** | 89.2 | mid_4k: PPL 1.4060->1.4049 (KLD=0.01225, top1=98.4%); deep_14k: PPL 3.4530->3.4752 (KLD=0.02221, top1=95.3%); unrotated vs rotated mean KLD: 0.01723 vs 0.01744 |
| **Stage 3** | Executable C++20 g++ + 32K Multi-Hop Ledger + <tool_call> A/B (gsq vs gsq-nvfp4) | **`FAIL`** | 1050.4 | REGRESSION (C++20 compile dropped -10.0%; C++20 Pass@1 dropped -7.5%; C++20 Pass@k dropped -12.5%) | C++20 Pass@1: 50.0% -> 42.5% (-7.5%), Pass@k: 87.5% -> 75.0% (-12.5%), Ledger EM: 100.0% -> 100.0% (+0.0%), Tool Valid: 100.0% -> 100.0% (+0.0%), Decode: 348.0 -> 345.5 tok/s |
| **Stage 4** | Extreme-Sparsity 512K (64K -> 192K -> 384K -> 490K) 3-Needle & Synthesis (gsq-512k) | `PASS` | 156.4 | 63K: 3/3 needles (pp=5278.2 t/s, tg=323.6 t/s, slots=7220) | 191K: 3/3 needles (pp=4740.0 t/s, tg=211.6 t/s, slots=6533) | 383K: 3/3 needles (pp=3907.8 t/s, tg=252.5 t/s, slots=5505) | 489K: 3/3 needles (pp=3353.0 t/s, tg=236.6 t/s, slots=4950) |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nvfp4_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.40605 | **1.40486** (`-0.00119`) | `-0.00085` | 0.000080 | **0.01225** | 0.1995 / 0.7392 | 0.02076 | **98.44%** | 0 | `PASS` |
| `nvfp4_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.45302 | **3.47518** (`+0.02216`) | `+0.00640` | 0.006799 | **0.02221** | 0.2096 / 0.4307 | 0.05048 | **95.31%** | 0 | **`FAIL`** |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.40605 | **1.39768** (`-0.00837`) | `-0.00597` | 0.000078 | **0.01243** | 0.2207 / 0.7456 | 0.02083 | **98.05%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.45302 | **3.43196** (`-0.02106`) | `-0.00612` | 0.007651 | **0.02058** | 0.2093 / 0.3070 | 0.04928 | **96.09%** | 0 | **`FAIL`** |
| `nvfp4_rot1_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.40605 | **1.41039** (`+0.00434`) | `+0.00308` | 0.000088 | **0.01323** | 0.3216 / 0.5690 | 0.02042 | **98.05%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.45302 | **3.49167** (`+0.03865`) | `+0.01113` | 0.006227 | **0.02165** | 0.2077 / 0.3687 | 0.04973 | **95.31%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.40605 | **1.39264** (`-0.01341`) | `-0.00958` | 0.000031 | **0.00542** | 0.0982 / 0.4819 | 0.01333 | **98.44%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.45302 | **3.43513** (`-0.01789`) | `-0.00519` | 0.001621 | **0.00500** | 0.0455 / 0.0748 | 0.02458 | **97.07%** | 0 | **`FAIL`** |

## 3. Stage 3 Same-Seed Lossless (`rd=0.0`) Executable C++20 & Multi-Hop Ledger A/B (`k=5` seeds)

| Arm (`rd=0.0`) | C++20 `g++` Compile % | C++20 `Pass@1` | C++20 `Pass@k` | Multi-Hop Ledger EM | `<tool_call>` Valid % | Mean Decode `tok/s` | Mean `dl` | `relaxed_kept` |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `gsq` (`int8 + fp32`) | 65.0% | **50.0%** | **87.5%** | **100.0%** | **100.0%** | 348.0 | 4.09 | 0 |
| `gsq-nvfp4` (`nvfp4 + fp8`) | 55.0% | **42.5%** | **75.0%** | **100.0%** | **100.0%** | 345.5 | 4.08 | 0 |

## 4. Stage 4 Extreme-Sparsity `512K` (`64K -> 490K`) 3-Needle & Synthesis Matrix (`nvfp4 + fp8`)

| Target Depth | Actual Prompt Tokens | Reused / Read | Live Expert Slots | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM (GiB) |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `64K` | `65149` | `0 / 65149` | `7343 -> 7220` | **5278.2** | 16.8 | **323.6** | 71.6% / 4.14 | 98.4% | **`3/3`** | 29.45 |
| `192K` | `196266` | `49152 / 147114` | `7343 -> 6533` | **4740.0** | 31.1 | **211.6** | 53.8% / 2.46 | 97.8% | **`3/3`** | 28.93 |
| `384K` | `392754` | `180224 / 212530` | `7343 -> 5505` | **3907.8** | 54.5 | **252.5** | 70.6% / 3.53 | 94.7% | **`3/3`** | 27.37 |
| `490K` | `501278` | `376832 / 124446` | `7343 -> 4950` | **3353.0** | 37.3 | **236.6** | 68.7% / 3.61 | 91.8% | **`3/3`** | 26.83 |
