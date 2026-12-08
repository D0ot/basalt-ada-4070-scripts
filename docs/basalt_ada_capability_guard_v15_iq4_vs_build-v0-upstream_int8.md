# Basalt-Ada Capability & Historical Anti-Regression Report (`v15` · `iq4`)

- **Generated At**: `2026-12-09T02:49:55+0800` · **Overall Verdict**: **FAILED (3 gate(s) failed) (`2/5`)**
- **Candidate Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v15/basalt`
- **Reference Engine**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v0-upstream/basalt`
- **Model Trunk**: `/mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt`
- **Shared Engram (`--ple-model`)**: `embedded` (`direct + 4M` row cache)
- **Pinned Expert Slots (Stages 1 & 2)**: `4000` (`--adapt-swaps 0`, isolating pure algorithmic precision)

## 1. Executive Gate Ledger

| Stage | Capability / Historical Guard Gate | Verdict | Time (s) | Quantitative Evidence |
| :--- | :--- | :---: | ---: | :--- |
| **Stage 1A** | batch_identity (batch=1 vs batch=2 concurrent greedy invariance on int8+fp8) | `PASS` | 22.0 | 2 slots: 512 tokens in 3.42 s = 149.7 tok/s together, 0 experts in RAM; slot 0 conv IDENTICAL, slot 1 struct IDENTICAL | BATCH IDENTICAL |
| **Stage 1B** | Speculative T-width (spec=0 vs spec=8) & .bcs format=36 disk snapshot reload invariance | `PASS` | 29.0 | spec=0 vs spec=8: 256/256 identical (EXACT); .bcs files=5, live/disk RESUME=8400/8400 (DISK-HIT), disk-reload vs live-resume: 256/256 (BIT-IDENTICAL) |
| **Stage 1C** | Historical greedy_identity (build-v0-upstream vs build-v15 under IEEE MMVQ) | **`FAIL`** | 22.8 | ref: 768 tokens, 3 requests | new: 768 tokens, 3 requests | GREEDY DIFFERS: conv, token 29: ref [25, 417, 2308, 7610, 60445] new [13, 417, 2308, 7610, 513] (logs: /tmp/greedy-identity-k775h0y4) |
| **Stage 2H** | Historical Upstream Anchor KLD & PPL (build-v15 vs hist_build-v0-upstream_int8) | **`FAIL`** | 125.8 | int8_ieee_mmvq@mid_4k: med/mean KLD=0.00003/0.00623, top1=99.4%; int8_ieee_mmvq@deep_14k: med/mean KLD=0.00232/0.00770, top1=97.5%; int8_fp32@mid_4k: med/mean KLD=0.00003/0.00553, top1=99.6%; int8_fp32@deep_14k: med/mean KLD=0.00250/0.00800, top1=96.9%; nvfp4_fp8@mid_4k: med/mean KLD=0.00006/0.01131, top1=98.6%; nvfp4_fp8@deep_14k: med/mean KLD=0.00819/0.02362, top1=94.5% |
| **Stage 2** | Pinned-slot full-vocab teacher-forced PPL & exact KLD differential (4K & 14K sparse bands) | **`FAIL`** | 130.7 | mid_4k: PPL 1.2723->1.2930 (KLD=0.01021, top1=98.2%); deep_14k: PPL 3.3375->3.3714 (KLD=0.02176, top1=94.5%); unrotated vs rotated mean KLD: 0.01598 vs 0.01740 |

## 2. Stage 2 Pinned-Slot Full-Vocabulary PPL & Exact KL-Divergence Matrix (`score_top=0`)

| Candidate Arm | vs Ref | Context Band | `PPL_ref` | `PPL_arm` (`ΔPPL`) | `ln(PPL/ref)` | Median `KLD` | Mean `KLD` (nats) | `p99 / max KLD` | Mean `TV` | Top-1 Agree | Non-Finite | Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_ieee_mmvq` | `hist_build-v0-upstream_int8` | `mid_4k` (`4096..4607`) | 1.28105 | **1.28471** (`+0.00366`) | `+0.00285` | 0.000031 | **0.00623** | 0.1160 / 0.2446 | 0.01310 | **99.41%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `hist_build-v0-upstream_int8` | `deep_14k` (`14336..14847`) | 3.32246 | **3.33538** (`+0.01292`) | `+0.00388` | 0.002321 | **0.00770** | 0.0774 / 0.1373 | 0.02737 | **97.46%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v0-upstream_int8` | `mid_4k` (`4096..4607`) | 1.28105 | **1.27234** (`-0.00871`) | `-0.00682` | 0.000033 | **0.00553** | 0.0991 / 0.3770 | 0.01197 | **99.61%** | 0 | `PASS` |
| `int8_fp32` | `hist_build-v0-upstream_int8` | `deep_14k` (`14336..14847`) | 3.32246 | **3.33746** (`+0.01500`) | `+0.00451` | 0.002496 | **0.00800** | 0.0582 / 0.1198 | 0.02844 | **96.88%** | 0 | **`FAIL`** |
| `nvfp4_fp8` | `hist_build-v0-upstream_int8` | `mid_4k` (`4096..4607`) | 1.28105 | **1.29299** (`+0.01194`) | `+0.00928` | 0.000060 | **0.01131** | 0.2534 / 0.3833 | 0.01710 | **98.63%** | 0 | `PASS` |
| `nvfp4_fp8` | `hist_build-v0-upstream_int8` | `deep_14k` (`14336..14847`) | 3.32246 | **3.37136** (`+0.04890`) | `+0.01461` | 0.008190 | **0.02362** | 0.1915 / 0.4535 | 0.05139 | **94.53%** | 0 | **`FAIL`** |
| `nvfp4_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.29299** (`+0.02065`) | `+0.01610` | 0.000056 | **0.01021** | 0.1799 / 0.5928 | 0.01721 | **98.24%** | 0 | **`FAIL`** |
| `nvfp4_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.37136** (`+0.03390`) | `+0.01010` | 0.008243 | **0.02176** | 0.1941 / 0.4384 | 0.05098 | **94.53%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.27870** (`+0.00636`) | `+0.00499` | 0.000070 | **0.00877** | 0.1420 / 0.2483 | 0.01653 | **98.83%** | 0 | `PASS` |
| `nvfp4_fp32` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.34473** (`+0.00727`) | `+0.00218` | 0.007862 | **0.02273** | 0.2013 / 0.4004 | 0.05311 | **94.14%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.28991** (`+0.01757`) | `+0.01372` | 0.000063 | **0.01220** | 0.2783 / 0.5946 | 0.01866 | **98.44%** | 0 | `PASS` |
| `nvfp4_rot1_fp8` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.40372** (`+0.06626`) | `+0.01966` | 0.007063 | **0.02259** | 0.1894 / 0.6478 | 0.05239 | **94.53%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `mid_4k` (`4096..4607`) | 1.27234 | **1.28471** (`+0.01237`) | `+0.00967` | 0.000024 | **0.00551** | 0.1096 / 0.2424 | 0.01227 | **99.41%** | 0 | `PASS` |
| `int8_ieee_mmvq` | `int8_fp32` | `deep_14k` (`14336..14847`) | 3.33746 | **3.33538** (`-0.00209`) | `-0.00063` | 0.001711 | **0.00569** | 0.0489 / 0.1217 | 0.02607 | **97.66%** | 0 | `PASS` |
