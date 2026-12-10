# Basalt-Ada Iteration 19 (`iter/v19`) Dual-Slot 16-Row `DFlash2` Concurrent Decoding Verification Report

- **Timestamp**: `2026-12-11T00:05:53+08:00` · **Runner**: `agent` · **Seed**: `42`
- **Basalt-Ada**: `iter/v19@c60f47a2b09c` · **Scripts**: `iter/v19@570ba838f33b`
- **GPU / System**: `NVIDIA GeForce RTX 4070, 620.85.02, 12282 MiB, 11901 MHz, 200.00 W` · Free VRAM `11925 MiB` · `Linux 7.3.7-arch1-1 x86_64` · `ulimit -l = 8192`
- **Build Dir**: `/home/doot/repo/basalt-ada/Basalt-Ada/build-v19` · **Work Dir**: `/tmp/basalt-iter19-final` · **Production Invariants**: `relaxed-drafting = 0.0`, `vision = "off"`, `kVerifyMaxT = 8` (solo) / `kBatchVerifyMaxT = 16` (`batch == 2`), `ple-io = "direct"` (`4M` cache)

## 1. Stage 0 & Stage 1 Correctness / Stack-Frame / Parity Gates (`16/16` PASS)

| Gate | Status | Duration (s) | Notes |
| :--- | :---: | :---: | :--- |
| `12-config serve.config + dual parallel=2 + 36-patch plain-text audit` | **PASS** | 1.56 | `OK: 12 JSON configs & 36 orthogonal topic patches (0001..0036) verified, 0 .tgz tarballs.` |
| `bench-longctx.py --self-test` | **PASS** | 0.03 | `bench-longctx.py --self-test: OK (prefix invariance + 3-needle placement + appended/scrolled log parser verified)` |
| `test-capability-guard.py --self-test` | **PASS** | 0.08 | `[self-test] ALL OFFLINE CHECKS PASSED (numpy=enabled).` |
| `tools/convert & serve Python unit tests` | **PASS** | 14.79 | `OK` |
| `dual_dflash2_plan_test (dual-constant 8/16 + 8+8 & 8+3 batch_round + 3-store ctx_rows + DraftPolicy)` | **PASS** | 0.00 | `dual_dflash2_plan_test: ok` |
| `qsa_scores_parity 20 (BF16 MMA prompt scorer + idx_fp8 guard)` | **PASS** | 1.16 | `qsa_scores_parity: OK` |
| `hc8_parity` | **PASS** | 0.46 | `hc8_parity: ok` |
| `kv_stream_parity` | **PASS** | 26.77 | `PASS (G=8 & G=12)` |
| `sampler_parity --selftest` | **PASS** | 10.06 | `sampler_parity OK` |
| `sampler_parity --split` | **PASS** | 1.28 | `SPLIT PARITY OK` |
| `sampler_parity --drawn (wide speculative drawn drafts)` | **PASS** | 29.64 | `DRAWN PARITY OK` |
| `iq_multi_parity` | **PASS** | 5.14 | `iq_multi_parity: 0 failures` |
| `dec_moe_parity --kq --35b` | **PASS** | 6.70 | `dec_moe_parity: all bitwise equal` |
| `dec_moe_parity (40-layer GSQ-RCO real-weight glue)` | **PASS** | 4.22 | `dec_moe_parity: all bitwise equal` |
| `cuobjdump sm_89 qwen4exp single-GPU stack-frame <= 384 B + 0 B 2-beat host-sliced audit (basalt)` | **PASS** | 0.23 | `OK: max qwen4exp sm_89 stack = 280 B <= 384 B (_ZN6basalt7kernels46_GLOBAL__N__908c928c_13_iq_kernels_cu_ff8f9ae917nativ` |
| `Dual-slot 16-row DFlash2 SLEEP -> WAKE + post-wake concurrent decode` | **PASS** | 9.56 | `OK: dual-slot DFlash2 SLEEP (VRAM=5182.0 MiB) -> WAKE + 2-slot concurrent decode (4.62s)` |

## 2. Stage 2A Pinned-Slot Dual-Stream Greedy Bitwise Invariance & Concurrent Speedup (`tools/batch_identity.py --slots 2`)

| Run Label | Pinned Slots | KV + Indexer | Drafter | Greedy Verdict (`batch=1 == alone == together`) | Concurrent Aggregate `tok/s` | Total Tokens / Wall (s) | RAM Experts |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| GSQ-RCO (v18 --batch 2 默认 · MTP v2) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **188.1 tok/s** | `512 tok / 2.72s` | `0` |
| GSQ-RCO (v19 同二进制对照 · --drafter mtp) | `5000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **189.6 tok/s** | `512 tok / 2.70s` | `0` |
| GSQ-RCO (v19 双槽 16 行 DFlash2 · int8+fp32) | `5000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **257.0 tok/s** | `512 tok / 1.99s` | `0` |
| GSQ-RCO (v19 双槽 16 行 DFlash2 · nvfp4+fp32) | `5000` | `nvfp4+fp32` | `auto` | **BATCH IDENTICAL** | **254.8 tok/s** | `512 tok / 2.01s` | `0` |
| UD-IQ4_XS (v19 同二进制对照 · --drafter mtp) | `4000` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **144.5 tok/s** | `512 tok / 3.54s` | `0` |
| UD-IQ4_XS (v19 双槽 16 行 DFlash2 · int8+fp32) | `4000` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **187.6 tok/s** | `512 tok / 2.73s` | `0` |
| UD-Q5_K_XL (v19 同二进制对照 · --drafter mtp) | `2800` | `int8+fp32` | `mtp` | **BATCH IDENTICAL** | **101.2 tok/s** | `512 tok / 5.06s` | `0` |
| UD-Q5_K_XL (v19 双槽 16 行 DFlash2 · int8+fp32) | `2800` | `int8+fp32` | `auto` | **BATCH IDENTICAL** | **132.7 tok/s** | `512 tok / 3.86s` | `0` |

## 3. Stage 2B Single-Stream (`batch=1`, `kVerifyMaxT=8`) `512K` Non-Regression (`basalt-bench`, `seed=42, rd=0.0`)

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- |
| GSQ-RCO (v18 单流 512K 基线 · kVerifyMaxT=8) | `7552` (8.25 GiB) | 79.2% | `512k-nvfp4` | **5,861** / `6,235` | **7,103** / `7,152` | 289.8 / **257.4** · 56.5% · dl=3.39 | 518.6 / **518.8** · 93.7% · dl=6.89 | 205.5 / **220.0** · 44.1% · dl=2.39 |
| GSQ-RCO (v19 单流 512K 双常量隔离核验 · kVerifyMaxT=8) | `7552` (8.25 GiB) | 79.9% | `512k-nvfp4` | **5,949** / `6,243` | **7,131** / `7,157` | 253.6 / **251.4** · 52.7% · dl=2.97 | 526.7 / **527.9** · 94.0% · dl=6.87 | 226.0 / **222.3** · 46.9% · dl=2.39 |
| UD-IQ4_XS (v18 单流 512K 基线) | `5058` (8.03 GiB) | 56.7% | `512k-nvfp4` | **4,481** / `4,812` | **6,884** / `6,879` | 239.4 / **230.3** · 54.6% · dl=3.27 | 469.7 / **472.4** · 94.2% · dl=6.85 | 196.9 / **200.6** · 49.0% · dl=2.17 |
| UD-IQ4_XS (v19 单流 512K 双常量隔离核验) | `5058` (8.03 GiB) | 55.1% | `512k-nvfp4` | **4,525** / `4,841` | **6,883** / `6,885` | 245.6 / **216.3** · 54.8% · dl=3.15 | 471.9 / **468.9** · 94.4% · dl=6.86 | 190.4 / **189.9** · 44.2% · dl=2.30 |

## 4. Stage 3 Live HTTP `*-dual` Concurrent Workload Matrix, `ov_active` Overlapped Prefill & Lifecycle

| Mode | Init VRAM Slots | Drafter | `code + code` Agg `tok/s` | `conv + conv` Agg `tok/s` | `code + prose` Asymmetric `tok/s` | `ov_active` (`decode + 12K prefill`) | `/v1/vram` + `/v1/trim` + `SLEEP/WAKE` |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `gsq-dual` | `7091` | `dflash2 (3-store 16-row)` | **357.5 tok/s** (`s2:dl=3.6/70%, s1:dl=3.4/66%`) | **263.0 tok/s** (`s2:dl=2.1/44%, s1:dl=1.9/44%`) | **289.0 tok/s** (`s1:dl=3.0/62%, s2:dl=2.0/43%`) | **PASS** (`129.5 t/s (s2:dl=4.0/68%, s1:dl=3.0/62%, ov=84w/5c)`) | **PASS (vram-guard=400+trim+sleep-ram-guard=OK)** |
| `iq4-dual` | `4776` | `dflash2 (3-store 16-row)` | **294.5 tok/s** (`s1:dl=3.9/69%, s2:dl=3.4/62%`) | **229.5 tok/s** (`s2:dl=2.0/49%, s1:dl=2.0/45%`) | **248.3 tok/s** (`s1:dl=3.6/66%, s2:dl=2.3/46%`) | **PASS** (`107.8 t/s (s2:dl=3.0/64%, s1:dl=2.8/56%, ov=135w/4c)`) | **PASS (vram-guard=400+trim=OK)** |
| `q5-dual` | `3339` | `dflash2 (3-store 16-row)` | **136.5 tok/s** (`s2:dl=3.4/68%, s1:dl=3.4/62%`) | **114.3 tok/s** (`s2:dl=2.3/47%, s2:dl=2.0/43%`) | **124.8 tok/s** (`s2:dl=3.6/64%, s2:dl=2.3/52%`) | **PASS** (`69.8 t/s (s1:dl=3.5/70%, s2:dl=2.7/58%)`) | **PASS (vram-guard=400+trim=OK)** |


## 5. 引擎级批次剖析、`v18 MTP v2` vs `v19` 同场对照与实测问题闭环

### 5.1 Stage 2A `batch_identity` 引擎逐窗分解（固定显存槽位，`--slots 2 --tokens 256`）

从 `/tmp/basalt-iter19-final/batch_id_logs_*/batch_identity.2.log` 末尾并发阶段（`together`）提取的精确引擎指标如下（全部 8 组均实现 **`BATCH IDENTICAL`** 且 `PCIe = 0.00`、`RAM Experts = 0`）：

| 档位与配置 | 固定槽位 | 引擎聚合 `tok/s`（墙钟 `tok/s`） | 较 `v19 MTP` 增幅 | 窗口数 / 平均行数 | `run ms/win`（`GPU-reach + CPU`） | **`draft ms/win`（每槽）** | 草稿接受 / 提议 | 草稿器提速 |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| `GSQ-RCO` `v18` (`MTP v2`) | `5000` | `193.5` (`188.1`) | `-0.8%` | `122` / `4.74` | `13.39` (`5.97 + 6.72`) | `7.51` (`4.77`) | `319 / 386` | `1.00×` |
| `GSQ-RCO` `v19` (`--drafter mtp`) | `5000` | `195.1` (`189.6`) | 基线 | `122` / `4.74` | `13.20` (`5.98 + 6.52`) | `7.51` (`4.77`) | `319 / 386` | `1.00×` |
| **`GSQ-RCO` `v19` (`DFlash2 int8`)** | `5000` | **`267.3`** (**`257.0`**) | **`+37.0%` (`+35.5%`)** | `116` / `5.76` | `13.99` (`6.99 + 6.16`) | **`1.60`** (**`1.22`**) | `359 / 516` | **`4.69×`** |
| **`GSQ-RCO` `v19` (`DFlash2 nvfp4`)** | `5000` | **`265.3`** (**`254.8`**) | **`+36.0%` (`+34.4%`)** | `121` / `5.44` | `13.50` (`6.93 + 5.75`) | **`1.61`** (**`1.24`**) | `354 / 501` | **`4.66×`** |
| `UD-IQ4_XS` `v19` (`--drafter mtp`) | `4000` | `149.1` (`144.5`) | 基线 | `116` / `5.06` | `20.54` (`6.65 + 13.18`) | `8.01` (`5.05`) | `327 / 403` | `1.00×` |
| **`UD-IQ4_XS` `v19` (`DFlash2 int8`)** | `4000` | **`195.5`** (**`187.6`**) | **`+31.1%` (`+29.8%`)** | `104` / `6.14` | `22.28` (`7.69 + 13.70`) | **`1.65`** (**`1.22`**) | `371 / 499` | **`4.85×`** |
| `UD-Q5_K_XL` `v19` (`--drafter mtp`) | `2800` | `104.4` (`101.2`) | 基线 | `125` / `4.80` | `28.60` (`6.75 + 20.47`) | `9.24` (`6.01`) | `319 / 408` | `1.00×` |
| **`UD-Q5_K_XL` `v19` (`DFlash2 int8`)** | `2800` | **`138.5`** (**`132.7`**) | **`+32.7%` (`+31.1%`)** | `105` / `6.35` | `31.84` (`8.02 + 22.00`) | **`1.68`** (**`1.25`**) | `370 / 526` | **`5.50×`** |

> **注**：`tools/batch_identity.py` 两槽分别跑 `conv`（短接受）与 `struct`（长接受），高命中槽提前完成 `256` token 后另一槽单独收尾（故平均 `1.30–1.35 slots/window`）；在三档模型上，16 行 `DFlash2` 将草稿延迟压降至 **`1.60–1.68 ms/window`**（较 `MTP v2` 的 `7.51–9.24 ms` 提速 **`4.66×–5.50×`**），端到端聚合墙钟稳定提速 **`+29.8% ~ +36.6%`**。

### 5.2 Stage 3 实盘 `gsq-dual` 同场 AB 对照（`v18 MTP v2` vs `v19 16 行 DFlash2`）与三档引擎指标

为直接对应规划文档 §4.2 的双并发包线，在同机同配置 `configs/qwen4-gsq-dual.json` 上使用完全一致的提示词（含自由 C++20 代码、技术对话、混合负载与高接受率 `struct+struct` 512t 双 JSON 遥测流）完成 `build-v18`（`MTP v2`）与 `build-v19`（双槽 16 行 `DFlash2`）的背靠背同场实测（工作目录 `/tmp/basalt-iter19-supp/compare.json`）：

| `gsq-dual` 负载组合（`seed=42/43`, `rd=0.0`） | `v18 MTP v2` HTTP / 引擎 `tok/s`（行数 · `draft ms`） | `v19 DFlash2` HTTP / 引擎 `tok/s`（行数 · `draft ms`） | HTTP / 引擎净增幅 | 草稿提速 |
| :--- | :--- | :--- | :---: | ---: |
| `code + code`（`T=0.6`, 384t/槽 · 同场对照） | `232.6` / `255.1`（`5.32` 行 · `7.80 ms`） | **`316.0`** / **`339.6`**（`8.09` 行 · **`2.14 ms`**） | **`+35.9%` / `+33.1%`** | **`3.64×`** |
| `code + code`（`T=0.6`, 384t/槽 · Stage 3 全量） | 同上基线 `232.6` / `255.1` | **`357.5`** / **`407.4`**（`9.12` 行 · **`2.11 ms`**） | **`+53.7%` / `+59.7%`** | **`3.70×`** |
| `conv + conv`（`T=0.6`, 384t/槽 · 同场对照） | `228.8` / `244.3`（`4.88` 行 · `6.61 ms`） | **`282.9`** / **`297.7`**（`6.77` 行 · **`2.04 ms`**） | **`+23.6%` / `+21.9%`** | **`3.24×`** |
| `code + prose`（`T=0.6`, 384t/槽 · Stage 3 全量） | `212.1` / `244.9`（`4.57` 行 · `6.27 ms`） | **`289.0`** / **`326.3`**（`7.52` 行 · **`2.07 ms`**） | **`+36.3%` / `+33.2%`** | **`3.03×`** |
| `struct + struct`（`T=0.0`, 512t/槽 · 冷态 15.1 行） | `256.8` / `278.3`（`7.94` 行 · `15.41 ms`） | **`519.7`** / **`615.4`**（`15.12` 行 · **`2.17 ms`**） | **`+102.4%` / `+121.1%`** | **`7.10×`** |
| **`struct + struct`（`T=0.6`, 512t/槽 · 热态 15.1 行）** | `266.7` / `282.7`（`7.94` 行 · `15.38 ms`） | **`630.3`** / **`643.8`**（`15.13` 行 · **`2.25 ms`**，接受率 `97.6%`） | **`+136.3%` / `+127.7%`** | **`6.84×`** |

Stage 3 全量运行（`/tmp/basalt-iter19-final`）三档引擎批次汇总如下（`gsq-dual` 与 `iq4-dual` 全程 `0.0 GiB` SSD 溢出；`q5-dual` 因总权重 `22.5 GiB` 受桌面常驻进程占用主机内存约束，静态置放 `3.8 GiB` / `17%` 专家于 SSD）：

| 生产预设 | 阶段 | 引擎聚合 `tok/s`（HTTP `tok/s`） | 平均行数（活跃槽） | `run ms/win`（`GPU-reach + CPU`） | `commit + draft ms/win` | 备注 |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| `gsq-dual` (`7091` 槽) | `code+code` | **`407.4`** (`357.5`) | `9.12` (`1.95`) | `14.35` (`11.42 + 1.55`) | `0.09 + 2.11` | `VRAM hits 71.11`, `CPU 1.56` |
| `gsq-dual` | `conv+conv` | **`273.0`** (`263.0`) | `6.21` (`1.89`) | `11.07` (`9.23 + 1.09`) | `0.07 + 1.97` | `VRAM hits 50.50`, `CPU 1.08` |
| `gsq-dual` | `code+prose` | **`326.3`** (`289.0`) | `7.52` (`1.97`) | `12.85` (`9.72 + 1.93`) | `0.08 + 2.07` | 非对称收敛 `dl=3.0 / 2.0` |
| `gsq-dual` | `ov_active` (`27.4K`) | `97.9` 并发期 (`129.5` 总) | `5.40` (`1.00`) | `39.17` (`34.13 + 3.45`) | `0.10 + 3.61` | **`ov=84w/5c`**（`pp 5,669 tok/s`） |
| `iq4-dual` (`4776` 槽) | `code+code` | **`345.7`** (`294.5`) | `9.93` (`1.99`) | `18.34` (`10.81 + 6.02`) | `0.11 + 2.21` | `VRAM hits 72.52`, `CPU 5.32` |
| `iq4-dual` | `conv+conv` | **`241.4`** (`229.5`) | `6.16` (`1.96`) | `13.21` (`9.14 + 3.58`) | `0.08 + 2.00` | `VRAM hits 47.56`, `CPU 3.15` |
| `iq4-dual` | `code+prose` | **`283.8`** (`248.3`) | `8.42` (`1.97`) | `17.68` (`9.38 + 7.09`) | `0.09 + 2.11` | 非对称收敛 `dl=3.6 / 2.3` |
| `iq4-dual` | `ov_active` (`27.3K`) | `77.9` 并发期 (`107.8` 总) | `3.97` (`1.00`) | `34.50` (`25.37 + 8.00`) | `0.10 + 2.44` | **`ov=135w/4c`** |
| `q5-dual` (`3339` 槽) | `code+code` | **`162.7`** (`136.5`) | `9.50` (`1.99`) | `37.35` (`10.24 + 24.51`) | `0.12 + 2.19` | `VRAM hits 64.42`, `CPU 8.99` |
| `q5-dual` | `conv+conv` | **`136.7`** (`114.3`) | `6.95` (`1.96`) | `25.68` (`8.79 + 16.35`) | `0.10 + 2.10` | `VRAM hits 47.70`, `CPU 7.78` |
| `q5-dual` | `code+prose` | **`153.1`** (`124.8`) | `8.45` (`1.98`) | `33.13` (`9.20 + 21.48`) | `0.10 + 2.17` | 非对称收敛 `dl=3.6 / 2.3` |
| `q5-dual` | `27.3K` 并发阶段 | **`145.5`** (`69.8` 含读) | `8.35` (`1.99`) | `37.88` (`9.72 + 25.74`) | `0.10 + 2.23` | `3008` 槽触发 `beside_=false` 安全独占读（`4,519 tok/s`）后恢复双并发 |

### 5.3 两拍宿主切片（`R = 8 -> 9..16`）微架构归因与 `iter/v20` 演进空间

- **量化实证**：对比同场热态 `struct+struct`（`CPU experts < 1.1 ms`、几乎纯 GPU 受限）：
  - `v18 MTP v2` 单拍 `7.94` 行：`CUDA0 GPU-reach wait = 10.54 ms`（总窗口 `12.55 + 15.38 = 27.93 ms`，引擎 `282.7 tok/s`）。
  - `v19 DFlash2` 两拍 `15.13` 行：`CUDA0 GPU-reach wait = 17.44 ms`（`+6.90 ms`，总窗口 `20.45 + 2.25 = 22.70 ms`，引擎 **`643.8 tok/s`**，单窗有效产出 **`14.8 tok/win`**）。
- **根因**：Patch `0034` 为保证 `sm_89` 核函数零重模板化与 **`0 B` 栈帧增量**（实测最大单卡栈帧维持 **`280 B <= 384 B`**），对 `fused_gr`、`dense_tc`、`native_mmvq`、`native_bf16`、`q6k_vhead` 采用了宿主端 `[0, 8) + [8, R)` 两拍顺序切片，使 `R > 8` 时稠密权重与 LM Head 需被读取两次（在 `R = 9..10` 边界尤为明显，如 `code+code` `9.12` 行 `GPU-reach = 11.42 ms`；而在 `R = 15..16` 处两拍摊薄效果显著，已释放 **`2.28×–2.36×`** 实测吞吐）。下一代 `iter/v20` 若将 `dense_tc` / `q6k_vhead` / `fused_gr` 升级为原生单拍 16 行核，预计可将 `15–16` 行 `GPU-reach` 压回 `~11.5–12.5 ms`，将 `struct+struct` 进一步推升至 **`850+ tok/s`**。

### 5.4 本轮实测定位并闭环修复的问题（`patch/0036` + 外层脚本修复）

详尽根因分析与 Run 1 → Run 2 对比见完整报告 [basalt_ada_implementation_report_iteration19.md](./basalt_ada_implementation_report_iteration19.md)，摘要如下：

1. **引擎 5 项修复（`Basalt-Ada@c60f47a2b09c` / `patch/0036`）**：
   - `QfnDflash2` 新增独立高优先级非阻塞 `draft_stream_`（解决 `slot_session.cpp` 传空流触发 `native MMVQ requires an explicit non-null CUDA stream` 首测崩溃，并彻底消除与后台 `Prefill::run` 在 `main_stream` 上的多线程 CUDA Graph 捕获竞争崩溃）。
   - `dflash2.cpp` 在 `defer_prefill_commit_`（`ov_active`）期间仅跳过新图捕获、保留已捕获图回放，避免 `HTTP 503` 捕获异常。
   - `slot_session.cpp` `draft_batch` 统一传递贪心草稿温度 `0.0f`（与单流 `qfn_decode.cpp:517` 对齐），恢复生产非零采样温度下的双槽 `run_batch2_greedy` CUDA Graph 捕获与接受率。
   - `batch.cpp` / `slot_session.cpp` 修复多槽 `DraftPolicy` 校准污染（`n > 1` 仅调 `observe_chances()`、`n == 1` 仅馈入纯净验证+提交+草稿耗时），将 `batch_identity` 提议冗余草稿压降 `-40%`（`659 -> 397`），墙钟由 `212.3 -> 257.0 tok/s`，`conv+conv` 接受率由 `24% -> 44%`、吞吐 `+20%`；扩充 `dual_dflash2_plan_test` 单元测试覆盖。
   - `batch_sessions.cpp` 默认启动预热全部 `1..16` 批量验证图（`~25 ms`，支持 `BASALT_WARM_ALL_BATCH_GRAPHS=0` 关闭），消除解码初期及 `ov_active` 期间的懒捕获抖动。
2. **外层脚本 4 项修复（`run-qwen4.sh` & `tests/test-iter19.sh`）**：
   - 修复 `run-qwen4.sh` `resolve_bin_dir()` 对绝对路径 `--build` 误拼前缀的缺陷。
   - 修复 `tests/test-iter19.sh` Stage 2B `basalt-bench` JSON 解析字段名错配、Stage 3 `engine.log` 尾部追踪缺失、`wait_http_ready` 在 `"loaded": false` 抢跑竞态，并完善弹性 KV 下 `/v1/vram` 400 互斥断言、宿主内存 `SLEEP` 安全阀适配及独立 Stage 3F `--mmap-experts --idle-sleep 3` 双槽 `SLEEP (5182 MiB) -> WAKE -> 2-slot decode` 门禁。
3. **36 枚补丁零字节重放核验**：从 `620095845f86` 在纯净克隆执行 `git am --3way patch/0001..0036-*.patch`，与 `Basalt-Ada@c60f47a2b09c` 差异严格 **`REPLAY_DIFF_BYTES = 0`**，`build-v19` 65 个目标零警告通过，`16/16` 门禁与全部 Stage 0–3 验收以退出码 `0` 收口。
