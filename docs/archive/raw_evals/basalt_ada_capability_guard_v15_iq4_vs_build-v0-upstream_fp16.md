# Basalt-Ada Capability & Historical Anti-Regression Report (`v15` · `iq4`)

- **Generated At**: `2026-12-09T02:52:38+0800` · **Overall Verdict**: **FAILED (2 gate(s) failed) (`0/2`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Reference Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v0-upstream/basalt`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt`
- **Shared Engram (`--ple-model`)**: `embedded` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `4000` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 2H** | Historical Upstream Anchor KLD & PPL (build-v15 vs hist_build-v0-upstream_fp16) | **`FAIL`** | 126.0 | int8_ieee_mmvq@mid_4k: med/mean KLD=0.00003/0.00747, top1=99.2%; int8_ieee_mmvq@deep_14k: med/mean KLD=0.00293/0.01188, top1=95.5%; int8_fp32@mid_4k: med/mean KLD=0.00003/0.00662, top1=99.4%; int8_fp32@deep_14k: med/mean KLD=0.00345/0.01159, top1=95.1%; nvfp4_fp8@mid_4k: med/mean KLD=0.00009/0.01254, top1=98.8%; nvfp4_fp8@deep_14k: med/mean KLD=0.00813/0.02619, top1=93.6% |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | **`FAIL`** | 131.1 | mid_4k: PPL 1.2723->1.2930 (KLD=0.01021, top1=98.2%); deep_14k: PPL 3.3375->3.3714 (KLD=0.02176, top1=94.5%); unrotated vs rotated mean KLD: 0.01598 vs 0.01740 |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_ieee_mmvq` | `hist_build-v0-upstream_fp16` | `mid_4k` (`4096..4607`) | 1.27549 | **1.28471** (`+0.00922`) | `+0.00720` | 0.000025 | **0.00747** | 0.1101 / 0.8029 | 0.01347 | **99.22%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `hist_build-v0-upstream_fp16` | `deep_14k` (`14336..14847`) | 3.32687 | **3.33538** (`+0.00850`) | `+0.00255` | 0.002929 | **0.01188** | 0.1272 / 0.2497 | 0.03485 | **95.51%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v0-upstream_fp16` | `mid_4k` (`4096..4607`) | 1.27549 | **1.27234** (`-0.00315`) | `-0.00247` | 0.000030 | **0.00662** | 0.1513 / 0.3764 | 0.01338 | **99.41%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v0-upstream_fp16` | `deep_14k` (`14336..14847`) | 3.32687 | **3.33746** (`+0.01059`) | `+0.00318` | 0.003446 | **0.01159** | 0.0802 / 0.3607 | 0.03563 | **95.12%** | 0 | `PASS` |
| `nvfp4_fp8` | `hist_build-v0-upstream_fp16` | `mid_4k` (`4096..4607`) | 1.27549 | **1.29299** (`+0.01749`) | `+0.01362` | 0.000087 | **0.01254** | 0.2061 / 0.9516 | 0.01785 | **98.83%** | 0 | **`FAIL`** |
| `nvfp4_fp8` | `hist_build-v0-upstream_fp16` | `deep_14k` (`14336..14847`) | 3.32687 | **3.37136** (`+0.04449`) | `+0.01328` | 0.008131 | **0.02619** | 0.1903 / 1.4931 | 0.05265 | **93.55%** | 0 | **`FAIL`** |
| `nvfp4_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.29299** (`+0.02065`) | `+0.01610` | 0.000056 | **0.01021** | 0.1799 / 0.5928 | 0.01721 | **98.24%** | 0 | **`FAIL`** |
| `nvfp4_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.37136** (`+0.03390`) | `+0.01010` | 0.008243 | **0.02176** | 0.1941 / 0.4384 | 0.05098 | **94.53%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.27870** (`+0.00636`) | `+0.00499` | 0.000070 | **0.00877** | 0.1420 / 0.2483 | 0.01653 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.34473** (`+0.00727`) | `+0.00218` | 0.007862 | **0.02273** | 0.2013 / 0.4004 | 0.05311 | **94.14%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.28991** (`+0.01757`) | `+0.01372` | 0.000063 | **0.01220** | 0.2783 / 0.5946 | 0.01866 | **98.44%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.40372** (`+0.06626`) | `+0.01966` | 0.007063 | **0.02259** | 0.1894 / 0.6478 | 0.05239 | **94.53%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.28471** (`+0.01237`) | `+0.00967` | 0.000024 | **0.00551** | 0.1096 / 0.2424 | 0.01227 | **99.41%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.33538** (`-0.00209`) | `-0.00063` | 0.001711 | **0.00569** | 0.0489 / 0.1217 | 0.02607 | **97.66%** | 0 | `PASS` |
