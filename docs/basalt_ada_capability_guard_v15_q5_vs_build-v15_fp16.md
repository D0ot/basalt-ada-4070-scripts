# Basalt-Ada Capability & Historical Anti-Regression Report (`v15` · `q5`)

- **Generated At**: `2026-12-09T03:18:13+0800` · **Overall Verdict**: **ALL PASS (`6/6`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Reference Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt`
- **Shared Engram (`--ple-model`)**: `/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `2800` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 1A** | batch_identity (batch=1 vs batch=2 concurrent greedy invariance on int8+fp8) | `PASS` | 29.5 | 2 slots: 512 tokens in 4.99 s = 102.7 tok/s together, 0 experts in RAM; slot 0 conv IDENTICAL, slot 1 struct IDENTICAL | BATCH IDENTICAL |
| **Stage 1B** | Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance | `PASS` | 34.8 | spec=0 vs spec=8: 256/256 identical (EXACT); .bcs files=7, live/disk RESUME=8400/8400 (DISK-HIT), disk-reload vs live-resume: 256/256 (BIT-IDENTICAL) |
| **Stage 1C** | Historical greedy_identity (build-v15 vs build-v15 under IEEE MMVQ) | `PASS` | 25.1 | ref: 768 tokens, 3 requests | new: 768 tokens, 3 requests | GREEDY IDENTICAL |
| **Stage 2H** | Historical Upstream Anchor KLD & PPL (build-v15 vs hist_build-v15_fp16) | `PASS` | 152.6 | int8_ieee_mmvq@mid_4k: med/mean KLD=0.00002/0.00749, top1=98.8%; int8_ieee_mmvq@deep_14k: med/mean KLD=0.00331/0.00968, top1=95.1%; int8_fp32@mid_4k: med/mean KLD=0.00003/0.00706, top1=99.0%; int8_fp32@deep_14k: med/mean KLD=0.00304/0.00900, top1=96.1%; nvfp4_fp8@mid_4k: med/mean KLD=0.00008/0.01574, top1=98.6%; nvfp4_fp8@deep_14k: med/mean KLD=0.00783/0.02066, top1=93.2% |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | `PASS` | 157.6 | mid_4k: PPL 1.2486->1.2503 (KLD=0.01325, top1=98.8%); deep_14k: PPL 3.3344->3.3723 (KLD=0.02231, top1=93.0%); unrotated vs rotated mean KLD: 0.01778 vs 0.01732 |
| **Stage 4** | Extreme-Sparsity 512K (64K -> 192K -> 384K -> 490K) 3-Needle & Synthesis (q5-512k) | `PASS` | 170.5 | 63K: 3/3 needles (pp=5131.6 t/s, tg=187.9 t/s, slots=3378) | 191K: 3/3 needles (pp=4678.4 t/s, tg=162.6 t/s, slots=3033) | 383K: 3/3 needles (pp=3829.6 t/s, tg=149.2 t/s, slots=2513) | 489K: 3/3 needles (pp=3278.4 t/s, tg=151.1 t/s, slots=2236) |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_ieee_mmvq` | `hist_build-v15_fp16` | `mid_4k` (`4096..4607`) | 1.24752 | **1.25028** (`+0.00277`) | `+0.00221` | 0.000024 | **0.00749** | 0.1635 / 0.3526 | 0.01495 | **98.83%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `hist_build-v15_fp16` | `deep_14k` (`14336..14847`) | 3.34391 | **3.33962** (`-0.00429`) | `-0.00128` | 0.003314 | **0.00968** | 0.0878 / 0.1272 | 0.03451 | **95.12%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v15_fp16` | `mid_4k` (`4096..4607`) | 1.24752 | **1.24857** (`+0.00105`) | `+0.00084` | 0.000033 | **0.00706** | 0.1462 / 0.3261 | 0.01495 | **99.02%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v15_fp16` | `deep_14k` (`14336..14847`) | 3.34391 | **3.33445** (`-0.00946`) | `-0.00283` | 0.003040 | **0.00900** | 0.0711 / 0.0965 | 0.03294 | **96.09%** | 0 | `PASS` |
| `nvfp4_fp8` | `hist_build-v15_fp16` | `mid_4k` (`4096..4607`) | 1.24752 | **1.25030** (`+0.00278`) | `+0.00223` | 0.000080 | **0.01574** | 0.2970 / 0.8601 | 0.02139 | **98.63%** | 0 | `PASS` |
| `nvfp4_fp8` | `hist_build-v15_fp16` | `deep_14k` (`14336..14847`) | 3.34391 | **3.37231** (`+0.02840`) | `+0.00846` | 0.007831 | **0.02066** | 0.1570 / 0.2317 | 0.05013 | **93.16%** | 0 | `PASS` |
| `nvfp4_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.24857 | **1.25030** (`+0.00173`) | `+0.00138` | 0.000088 | **0.01325** | 0.2273 / 0.6334 | 0.01984 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33445 | **3.37231** (`+0.03787`) | `+0.01129` | 0.008787 | **0.02231** | 0.2120 / 0.2519 | 0.05201 | **92.97%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.24857 | **1.23707** (`-0.01150`) | `-0.00925` | 0.000056 | **0.01309** | 0.2636 / 0.7499 | 0.01907 | **98.63%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33445 | **3.30376** (`-0.03068`) | `-0.00924` | 0.008674 | **0.02356** | 0.2591 / 0.7796 | 0.05067 | **93.36%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.24857 | **1.23988** (`-0.00869`) | `-0.00699` | 0.000046 | **0.01300** | 0.3091 / 0.6426 | 0.02091 | **98.63%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33445 | **3.31577** (`-0.01868`) | `-0.00562` | 0.009089 | **0.02164** | 0.1530 / 0.6171 | 0.05127 | **92.97%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.24857 | **1.25028** (`+0.00171`) | `+0.00137` | 0.000027 | **0.00742** | 0.1204 / 0.5211 | 0.01422 | **98.63%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33445 | **3.33962** (`+0.00517`) | `+0.00155` | 0.001803 | **0.00533** | 0.0544 / 0.1768 | 0.02518 | **97.07%** | 0 | `PASS` |

## 4. Stage 4 Extreme-Sparsity `512K` (`64K -> 490K`) 3-Needle & Synthesis Matrix (`nvfp4 + fp8`)

| Target Depth | Actual Prompt Tokens | Reused / Read | Live Expert Slots | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM (GiB) |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `64K` | `65149` | `0 / 65149` | `3449 -> 3378` | **5131.6** | 18.6 | **187.9** | 67.4% / 3.86 | 79.4% | **`3/3`** | 20.83 |
| `192K` | `196266` | `40960 / 155306` | `3449 -> 3033` | **4678.4** | 33.3 | **162.6** | 67.4% / 3.22 | 77.7% | **`3/3`** | 20.05 |
| `384K` | `392754` | `173824 / 218930` | `3449 -> 2513` | **3829.6** | 57.3 | **149.2** | 70.0% / 3.39 | 70.0% | **`3/3`** | 18.48 |
| `490K` | `501278` | `374528 / 126750` | `3449 -> 2236` | **3278.4** | 38.9 | **151.1** | 75.9% / 4.07 | 66.7% | **`3/3`** | 17.79 |
