# Basalt-Ada Capability & Historical Anti-Regression Report (`v16` · `iq4`)

- **Generated At**: `2026-12-09T12:42:57+0800` · **Overall Verdict**: **ALL PASS (`2/2`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v16/basalt`
- **Reference Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt`
- **Shared Engram (`--ple-model`)**: `/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `4000` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 2H** | Historical Upstream Anchor KLD & PPL (build-v16 vs hist_build-v15_int8) | `PASS` | 21.6 | int8_fp32@mid_4k: med/mean KLD=0.00000/0.00000, top1=100.0%; int8_fp32@deep_14k: med/mean KLD=0.00000/0.00000, top1=100.0%; nvfp4_fp32@mid_4k: med/mean KLD=0.00007/0.00877, top1=98.8%; nvfp4_fp32@deep_14k: med/mean KLD=0.00786/0.02273, top1=94.1% |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | `PASS` | 39.5 | mid_4k: PPL 1.2723->1.2787 (KLD=0.00877, top1=98.8%); deep_14k: PPL 3.3375->3.3447 (KLD=0.02273, top1=94.1%) |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_fp32` | `hist_build-v15_int8` | `mid_4k` (`4096..4607`) | 1.27234 | **1.27234** (`+0.00000`) | `+0.00000` | 0.000000 | **0.00000** | 0.0000 / 0.0000 | 0.00000 | **100.00%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v15_int8` | `deep_14k` (`14336..14847`) | 3.33746 | **3.33746** (`+0.00000`) | `+0.00000` | 0.000000 | **0.00000** | 0.0000 / 0.0000 | 0.00000 | **100.00%** | 0 | `PASS` |
| `nvfp4_fp32` | `hist_build-v15_int8` | `mid_4k` (`4096..4607`) | 1.27234 | **1.27870** (`+0.00636`) | `+0.00499` | 0.000070 | **0.00877** | 0.1420 / 0.2483 | 0.01653 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp32` | `hist_build-v15_int8` | `deep_14k` (`14336..14847`) | 3.33746 | **3.34473** (`+0.00727`) | `+0.00218` | 0.007862 | **0.02273** | 0.2013 / 0.4004 | 0.05311 | **94.14%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.27870** (`+0.00636`) | `+0.00499` | 0.000070 | **0.00877** | 0.1420 / 0.2483 | 0.01653 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.34473** (`+0.00727`) | `+0.00218` | 0.007862 | **0.02273** | 0.2013 / 0.4004 | 0.05311 | **94.14%** | 0 | `PASS` |
