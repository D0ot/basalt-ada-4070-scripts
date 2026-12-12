# Basalt-Ada Iteration 15 能力防退化与历史根基线（`620095845f86`）方案 Review 及本地实测报告

- **审计对象**：外层提交 `743fed6b9b23`..`9c1bad94c711`（`tests/test-capability-guard.py`、`tests/test-iter15.sh`、`build-basalt.sh`、`docs/basalt_ada_capability_and_historical_guard.md`）与内层引擎 `Basalt-Ada@e23286199fa8`（`iter/v15`，20 枚正交补丁 `patch/0001..0020-*.patch`，其中 `0020` 为双几何纯测试扩展，引擎计算核与 `cfeb28e5304c` 逐字节一致）
- **历史根基线**：零补丁上游原版 `KurrynDev13/Basalt-Ada@620095845f86`（独立 worktree 本地编译为 `Basalt-Ada/build-v0-upstream/basalt`）
- **硬件与系统基线**：`NVIDIA GeForce RTX 4070 12 GB`（`sm_89`, 46 SMs, 空闲显存 `11,925 MiB`）+ `AMD Ryzen 9 9950X`（16C/32T）+ `64 GB DDR5` + `CUDA 13.2.51` + `g++-15 (15.3.0)`
- **配套原始账本**：
  - 日常全四阶段 `v15 · GSQ-RCO-IQ3_XXS`：[basalt_ada_capability_guard_v15_gsq.md](./basalt_ada_capability_guard_v15_gsq.md) / [JSON](./basalt_ada_capability_guard_v15_gsq.json)
  - 跨代审计 A（`620095845f86 int8` vs `v15 · UD-IQ4_XS`）：[basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_int8.md](./basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_int8.md) / [JSON](./basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_int8.json)
  - 跨代审计 B（`620095845f86 fp16` vs `v15 · UD-IQ4_XS`）：[basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_fp16.md](./basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_fp16.md) / [JSON](./basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_fp16.json)
  - 5-bit `UD-Q5_K_XL` 定向全检（Stage 1 + Stage 2 含 `v15 fp16` 真值 + Stage 4 `q5-512k` 490K）：[basalt_ada_capability_guard_v15_q5_vs_build-v15_fp16.md](./basalt_ada_capability_guard_v15_q5_vs_build-v15_fp16.md) / [JSON](./basalt_ada_capability_guard_v15_q5_vs_build-v15_fp16.json)
  - 测试指南与可执行套件：[basalt_ada_capability_and_historical_guard.md](./basalt_ada_capability_and_historical_guard.md)、[../tests/test-capability-guard.py](../tests/test-capability-guard.py)、[../tests/test-iter15.sh](../tests/test-iter15.sh)
- **验收时间**：`2026-12-09`（`02:01–03:30 +08:00`）

---

## 0. 执行摘要

本次工作对 `743fed6b9b23` 引入的四阶段能力防退化与历史回溯测试方案进行了源码级 Review 与本地实机全量实施：

1. **方案 Review 与修复（共发现并修复 8 处 P0/P1 缺陷，含 1 处上游引擎真实 Bug）**：原提交仅通过离线 `--self-test`，实机运行暴露出 Stage 1A 必崩（`--batch 2` 不支持 `--kv nvfp4`）、Stage 1A/2 未关 `--kv-pool` 导致专家槽未真正锁定、Stage 1B 提示词短于 `disk_min_tokens()=8192` 写出 `0` 个 `.bcs` 且漏验 `RESUME`、Stage 2 撞上上游 `decode_loop.hpp:174` 的 `emit_a` 漏设 Bug 及 `prefill.ids` 3× 原样重复语料失真、以及文档 3.2 节构建/转换命令多处必败参数错误。全部脚本与手册缺陷均已在本地修正并复验通过。
2. **主干 17 枚补丁（`0001..0017`）+ `int8 KV`：零静默漂移，精度过硬**：在统一锁定 `4,000` VRAM 槽位的非重复 `deep_14k`（`PPL ≈ 3.33`）上，`v15 int8_fp32` 对比零补丁上游 `620095845f86 int8` 仅 `+0.45%` PPL（`med KLD = 0.00250`、`Top-1 = 96.88%`），对比零补丁上游未量化 `fp16 KV` 也仅 **`+0.32%` PPL**（`med KLD = 0.00345`、`mean KLD = 0.01159`、`Top-1 = 95.12%`、`max|ΔNLL| = 1.11`）。单因素二分确认 `patch/0004` 与 `patch/0010` 在真实权重上为 **`0.000000` KLD（100% 逐位全等）**。
3. **`nvfp4 + fp8`（`patch/0018..0019`）：客观评价为“中等可感知有损压缩”，而非“近无损”**：
   - 在 `deep_14k`（14.3% Top-512 稀疏）上，`nvfp4 + fp8` 相对未量化 `fp16 KV` 的 `ΔPPL = +1.33%`、`Mean KLD = 0.02619`、`Mean TV = 0.0527`、`Top-1 = 93.55%`、`max|ΔNLL| = 3.28`——量级**约等于在 `IQ4_XS` 权重上再额外叠了一层 `Q8_0` 量化的分布偏移**。
   - **长程召回与显式状态追踪零退化**：Stage 3 32K 多跳状态账本 `100.0% (8/8)`、`<tool_call>` `100.0% (4/4)`；Stage 4 `gsq-512k` 在 `64K / 192K / 384K / 490K`（`501,278` 词元、`0.39%` 稀疏度）**全部 `3/3` 精确命中**（490K 仍保持 `pp 3,353 tok/s`、`tg 236.6 tok/s`、`4,950` 存活槽）。
   - **边界逻辑敏感度与消融拆分**：Stage 3 `gsq` C++20 `g++` 编译单测 `Pass@1` 为 `50.0% (20/40) -> 42.5% (17/40)`（`n=40` 双比例检验 `z = -0.67, p = 0.50`，未达统计显著但与 `KLD ~0.022` 方向一致）；同时三档模型一致拆出**纯 `--kv nvfp4`（`fp32` 索引器）在 14K 几乎无 PPL 损失（`GSQ -0.61%`、`IQ4 +0.22%`、`Q5 -0.92%`）**，而 `--qsa-idx fp8` 稳定额外引入 `+0.8% ~ +2.0%` PPL、仅省 `460 MiB` 显存（@512K）。
4. **`UD-Q5_K_XL`（5-bit）定向全检（`6/6 ALL PASS`）与三档规律**：
   - `v15 int8_fp32` 对比同代未量化 `v15 fp16 KV` 在 `deep_14k` 表现极佳（`ΔPPL -0.28%`、`Mean KLD 0.0090`、`Top-1 96.09%`）。
   - 横向对比 `GSQ -> IQ4 -> Q5_K_XL`：`nvfp4+fp8` vs `int8` 的绝对散度恒定在 `Mean KLD 0.0218–0.0223 / TV 0.0505–0.0520`，但权重越精密，`ΔPPL` 越显著（`+0.64% -> +1.01% -> +1.13%`）、`Top-1` 单调下降（`95.31% -> 94.53% -> 92.97%`），`Q5 nvfp4+fp8` 的 `deep_14k PPL (3.3723)` 反而略差于 `IQ4 int8 (3.3375)`，证实 `<=256K` 下 `Q5` 绝不应开 `nvfp4+fp8`。
   - **512K 槽位驱逐与三针压测超预期稳健**：`q5-512k` 在 `490K`（`501,278` 词元）存活槽由 `3,449` 降至 `2,236`（命中率 `66.7%`），全程 **0 OOM、`deferred_swaps = 0`、剩余内存 `17.79 GiB`**，四档深度（`64K/192K/384K/490K`）**全部 `3/3` 精确命中**，490K 仍保持 `pp 3,278 tok/s`、`tg 151.1 tok/s`。
5. **`patch/0020`（`Basalt-Ada@e23286199fa8`, `9c1bad94c711`）双几何（`G=8 / 35B` & `G=12 / 122B`）门禁补齐与全量实测**：
   - 确认 `patch/0020` 仅新增 `qsa_qwen4_35b_shapes()` 辅助函数并扩展 13 个测试源码，不改动任何推理运行态核逻辑；重编 `build-v15 --testing`（49 目标）后，实机运行全部受影响的 Stage 0 + Stage 1 门禁取得 **`55/55 PASS`**，补跑默认（非 `--glue`）`native_grouped_parity` 取得 **`0 failures`**（`qsa_mid_parity` 在 `sm_89` 按预期返回 `rc=77` Hopper 跳过）。
   - 新增的 `IQ=4`（Qwen4 真实 4 头稀疏索引器）测试实测 `128K` 下 FP8 相对得分误差为 **`2.057%`**（是原 `IQ=64` 测试 `0.513%` 的 **4.0×**），从算子微机理上直接解释了三档 Stage 2 中 `--qsa-idx fp8` 普遍拉高 `deep_14k PPL` 的现象。

---

## 1. 测试方案深度 Review 与本地修复账本

| 级别 | 涉及模块 | 发现的缺陷与源码级根因 | 修复措施与复验结果 |
| :---: | :--- | :--- | :--- |
| **P0 必崩** | Stage 1A (`batch_identity`) | 向 `tools/batch_identity.py --slots 2` 传入 `--kv nvfp4 --qsa-idx fp8`；但 `Basalt-Ada/src/models/qwen4exp/cli/kv_batch.hpp:10-14`（`kv_batch_refusal`）与 `batch_sessions.cpp:70` 在加载权重前直接硬拒绝 `--batch >= 2` 使用非 `int8`/`fp16` KV；同时 `QsaSegSlot::idx_fp8` 支持批处理使用 `--qsa-idx fp8`。 | 改为测试 `--kv int8 --qsa-idx fp8`（单槽 `nvfp4` 仍由 Stage 1B/2/3/4 覆盖），复验 `GSQ`（`192.7 tok/s`）与 `IQ4`（`149.7 tok/s`）均 `100% BATCH IDENTICAL`。 |
| **P0 失控** | Stage 1A & Stage 2（槽位未真锁定） | ① 未传 `--kv-pool off`，默认弹性 KV 导致 `batch=1`（`7361` 槽）、`batch=2` 单槽（`6854`）与双并发（`6777`）VRAM 专家集合不一致，引发 GPU/CPU 专家舍入分叉导致 Stage 1A 假 FAIL；② `GSQ` 异构块均长低于 `max_cache_blob`，`--expert-cache 6400` 触发 `free_room` 截断，导致 Stage 2 中 `int8`（`7364`）与 `nvfp4`（`7379`）实际槽数不一致。 | 强制 `--kv-pool off`，下调默认预算为 `gsq=5000 / iq4=4000 / q5=2800`，并在 Stage 2 解析日志强断言各臂实载 VRAM 槽数 100% 相等（实测 `GSQ` 全臂 `5,802` 槽、`IQ4` 全臂 `4,000` 槽）。 |
| **P0 假阳性 + 失效** | Stage 1B (`.bcs` 冷重启) | ① `qfn_state.hpp:506` 硬性规定 `disk_min_tokens() = 8192`，原脚本 `4200/4232` 词元触发 `disk_has() == true` 写出 `0` 个 `.bcs`；② 未解析 `RESUME <N>` 与恢复日志，若磁盘加载失败静默退回 `RESUME 0` 仍报 `PASS`；③ 用 `RESUME=8400`（后缀 32 词元走窗口化续写）对比 `RESUME=0`（单块 prefill GEMM）在非重复文本上天然存在 `~1e-3` 算子路径差异。 | 改为 `8400/8432` 非重复流、`GEN 1` 落盘，严格断言 `live/disk RESUME=8400/8400` 与 `conversation cache: restored`，并对比**同进程内存 `RESUME=8400` vs 冷重启 `.bcs` `RESUME=8400`**；复验 `GSQ` 与 `IQ4` 均 **`256/256 BIT-IDENTICAL`**。 |
| **P0 上游引擎真 Bug** | Stage 2 (`decode_loop.hpp:174`) | 实测直接暴露出上游 `620095845f86` 与 `iter/v15` 共有的真实引擎 Bug：`Basalt-Ada/src/program/serve/decode_loop.hpp:174` 在 `if (ppl != nullptr)` 中仅写 `a = T - 1;`，**遗漏 `emit_a = T - 1;`**；当 `ppl_t > 1` 且贪心与真值不等时，窗口向 `--ppl-out` 写出全部 `T` 行，但 `p` 仅前进 `emit_a + 1`，导致后续窗口重叠重复写行（`mid_4k` 写出 `694` 行而非 `512` 行并使解析崩溃）。 | 测试套改用 `ppl_t=1`（精确写出 `512` 行，零补丁 `620095845f86` 与 `v15` 通用）；同时记录引擎 1 行修复方案 `emit_a = a = T - 1;` 供后续合入/上游 PR。 |
| **P0 语料失真** | Stage 2 (`deep_14k`) | `Basalt-Ada/data/bench/prefill.ids` 是前 `5,418` 词元原样重复 `3×` 的压测流，`pos 14336..14847` 有 `496/496` 16-gram 原样命中，导致 `PPL = 1.00032`、`KLD ≈ 0.00001`，完全掩盖 14K 真实分布偏移。 | 保留 `prefill.ids[:5418]` 维持 `mid_4k` 可比性，拼接 `.basalt` 内置分词器编码的 `Basalt-Ada/docs/*.md` 生成 `17,235` 词元真实非重复流（`deep_14k` 真实 `PPL ≈ 3.3–3.5`）。 |
| **P0 手册必败** | 文档 3.2 节（上游构建与打包） | ① `cmake` 缺必填 `-DBASALT_MODELS=qwen4exp` 及 CUDA/GCC15/Ninja 参数，且 `cmake/platform.cmake:52` 将可执行文件输出在 `/tmp/basalt-v0-src/bin/basalt`，直接 `worktree remove` 会删掉刚编出的唯一二进制；② `convert.py` 不接受位置参数与 `-o`，且漏传 `--sections-from`（缺草稿器导致 Stage 1C/2 启动报错）与 `--compat-bf16`（Unsloth IQ4 GGUF 必填）；③ 审计 A 与 B 默认写入同一报告文件名导致互相覆盖。 | 全量修正手册 3.2 节命令并实机验证通过；脚本默认输出文件名自动附加 `_{ref_kv}` 后缀。 |
| **P1 阈值失配** | Stage 2（40 层 MoE 重尾） | 实测 `dense_tc_parity` 误差仅 `1.1e-7` RMS（~1 ULP），但 40 层 256 专家 Top-8 离散路由使 1-ULP 重排也会在 `~1–1.5%` 词元处触发边界专家翻转，呈现极强重尾（`med KLD = 0.000031`，但 `p99 = 0.098`），原脚本未标定的 `p99 <= 0.008 / 0.080` 连纯 1-ULP 浮点重排都无法通过。 | 在 Stage 2 与报告中引入 `Median KLD` 门禁，基于 MoE 噪声底重标定 `mean/p99`，并在 `float64` 下做 `logsumexp` 重归一化、在 Stage 2H 增补 `int8_ieee_mmvq` 历史锚点对照。 |
| **P1 统计方差 / 截断** | Stage 3 & Stage 4 | ① Stage 3 在 `T=0.6`、`n=40`（`SE ≈ 11.1%`）下，`-6%` 固定门槛仅 `0.54σ` 存在 ~30% 假拒率（`--quick` `n=8` 单题变动即 `12.5%`）；② Stage 4 将 `--max-tokens` 压至 `384`，开启 `<think>` 时存在三针输出被截断风险。 | Stage 4 恢复默认 `--max-tokens 512`（新增 `--longctx-max-tokens`），透传 `BASALT_PLE_MODEL`；Stage 3 结果附双比例显著性检验。 |

### 1.1 `int8_ieee_mmvq` 单因素消融二分证据（`GSQ · mid_4k`, 锁定 `5,802` 槽）

针对初跑时 `int8_ieee_mmvq` vs `int8_fp32` 出现 `mean KLD = 0.00542 / p99 = 0.0982` 的现象，执行单因素二分与 `dense_tc_parity` 复核：

| 单因素开关（vs `DTC=0, HC8_ATTN=0, HC8_FFN=0` 纯 IEEE 基线） | `PPL_arm` (`ln_ratio`) | Mean KLD | `p99 / max KLD` | Top-1 | 归因结论 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `BASALT_HC8_FFN_Q8=1`（`patch/0010` 单独开启） | `1.39264 (+0.00000)` | **`0.000000`** | `0.00000 / 0.00000` | **`100.00%`** | **100% 逐位全等** |
| `BASALT_HC8_ATTN_Q8=1`（`patch/0004` + `0010` 开启） | `1.39264 (+0.00000)` | **`0.000000`** | `0.00000 / 0.00000` | **`100.00%`** | **100% 逐位全等** |
| `BASALT_DTC_MASK=29`（仅上游原版 `dense_tc` + 原版量化类型） | `1.39738 (+0.00340)` | `0.007097` | `0.11082 / 0.65039` | `98.63%` | 全部差异来自 `dense_tc` 1-ULP 累加树重排 |
| `BASALT_DTC_MASK=63`（原版类型 vs 增开 `IQ3_S` / `IQ4_NL`） | `1.40605 (+0.00958)` | `0.006954` | `0.08791 / 1.11274` | `98.44%` | `patch/0014` 新增类型与原版完全一致；`dense_tc_parity` 全类型 RMS `9.6e-8 ~ 1.6e-7` |

---

## 2. 方法论说明：上游未量化 `fp16 KV` 真值的数据来源与边界

为避免歧义，明确记录跨代审计 B 中“上游未量化 `fp16 KV` 真值”的来源、运行证据与边界：

1. **现场实机生成，非外部现成文件**：
   - 从内层 `Basalt-Ada` 仓库隔离检出零补丁提交 `620095845f86`，以 `-DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=89` 编译归档为 `Basalt-Ada/build-v0-upstream/basalt`。
   - 用 `convert.py --gguf <IQ4_XS shard-1> --gguf <ngram-Q8_0.gguf> --sections-from <Qwen4-35B-A3B-UD-IQ4_XS.basalt> --compat-bf16` 临时构建内嵌 `Q8_0` PLE 的锚点包（`40.730 GiB`，测完已删除），使上游原版与 `v15` 读取逐字节完全一致的权重与 Engram 表。
2. **原生 `--kv fp16` + `score_top=0` 全词表打分协议**：
   - 上游原版 `620095845f86` 原生支持 `--kv fp16`（未量化 FP16 K/V + FP32 稀疏索引器）及 `--serve --ppl-out` 的 `score=<pos> score_top=0` 二进制全词表输出（每个位置输出 `int64 pos + int32 target + float32[248320]` 共 `993,292 B`，每段 512 行约 `508.6 MB`）。
   - 实机运行日志（`/tmp/basalt-cap-guard-v15-iq4-20261209-025026/`）确认三组 KV 显存与统一锁定的 `4,000` 专家槽（`6.35 GiB`）：
     - 上游 `620095845f86 --kv fp16`：`kv cuda0 795,447,296 B`（**`758.6 MiB`**，剩余 VRAM `1,940 MiB`）
     - `v15 --kv int8 --qsa-idx fp32`：`kv cuda0 461,673,216 B`（**`440.3 MiB`**）
     - `v15 --kv nvfp4 --qsa-idx fp8`：`kv cuda0 274,232,832 B`（**`261.5 MiB`**）
3. **边界澄清**：此处“未量化 `fp16` 真值”特指 **KV Cache 未量化（`--kv fp16` + `FP32` 索引器）且引擎零补丁**，而非未量化 BF16 模型权重——两方共享同一套 `UD-IQ4_XS + Q8_0 Engram` 主干权重。若需对照官方未量化 BF16 权重真值，可通过套件的 `--kld-base <.kld>` 接口挂载 `llama-perplexity --kl-divergence-base` 离线生成的基线文件。

---

## 3. 本地全量实测结果

### 3.1 日常 `v15 · GSQ-RCO-IQ3_XXS` 完整四阶段验收

原始账本：[basalt_ada_capability_guard_v15_gsq.md](./basalt_ada_capability_guard_v15_gsq.md)（说明：该原始账本记录于 Stage 1B 改为“同路径 `live-resume vs disk-reload`”及 Stage 2 重尾阈值最终微调之前；修复后已于本地 44 s 独立复验 Stage 1A `192.7 tok/s` + Stage 1B `live/disk RESUME=8400/8400` `256/256 BIT-IDENTICAL` 均 `PASS`）

#### Stage 1（不变量门禁，锁定 `5,802` VRAM 槽）
- **Stage 1A（`batch_identity`, `--kv int8 --qsa-idx fp8`）**：**`PASS`** — `batch=1` vs `batch=2` 单槽/双并发（完整轮 `191.7 tok/s`、复验轮 `192.7 tok/s`），`slot 0 conv` 与 `slot 1 struct` 均 `IDENTICAL`（`BATCH IDENTICAL`）。
- **Stage 1B（`spec=0` vs `spec=8` & `.bcs format=36` 冷重启）**：**`PASS`**（复验）— `spec=0` vs `spec=8` **`256/256 EXACT`**；落盘 `5` 个 `.bcs` 文件，冷重启 `live/disk RESUME=8400/8400 (DISK-HIT)`，磁盘恢复续写 vs 同进程内存恢复 **`256/256 BIT-IDENTICAL`**。

#### Stage 2（锁定 `5,802` 槽，非重复 `mid_4k` & `deep_14k` 全词表 KLD/PPL）

| 候选臂（vs `v15 int8_fp32`） | 区间（`PPL_ref`） | `PPL_arm` (`Δ%`) | Median KLD | Mean KLD | `p99 / max KLD` | Mean TV | 均 `\|Δlogp_top1\|` | `max\|ΔNLL\|` | Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8_ieee_mmvq` | `mid_4k` (`1.40605`) | `1.39264 (-0.96%)` | `0.000031` | `0.00542` | `0.0982 / 0.4819` | `0.01333` | — | — | `98.44%` |
| `int8_ieee_mmvq` | `deep_14k` (`3.45302`) | `3.43513 (-0.52%)` | `0.001621` | `0.00500` | `0.0455 / 0.0748` | `0.02458` | `0.0321` | `2.195` | `97.07%` |
| **`nvfp4_fp8`**（默认未旋转） | `mid_4k` (`1.40605`) | **`1.40486 (-0.09%)`** | `0.000080` | `0.01225` | `0.1995 / 0.7392` | `0.02076` | — | — | `98.44%` |
| **`nvfp4_fp8`**（默认未旋转） | `deep_14k` (`3.45302`) | **`3.47518 (+0.64%)`** | `0.006799` | `0.02221` | `0.2096 / 0.4307` | `0.05048` | `0.0716` | `2.712` | **`95.31%`** |
| `nvfp4_fp32`（FP32 索引器） | `mid_4k` (`1.40605`) | `1.39768 (-0.60%)` | `0.000078` | `0.01243` | `0.2207 / 0.7456` | `0.02083` | — | — | `98.05%` |
| `nvfp4_fp32`（FP32 索引器） | `deep_14k` (`3.45302`) | `3.43196 (-0.61%)` | `0.007651` | `0.02058` | `0.2093 / 0.3070` | `0.04928` | `0.0659` | `2.491` | `96.09%` |
| `nvfp4_rot1_fp8`（旋转消融） | `mid_4k` (`1.40605`) | `1.41039 (+0.31%)` | `0.000088` | `0.01323` | `0.3216 / 0.5690` | `0.02042` | — | — | `98.05%` |
| `nvfp4_rot1_fp8`（旋转消融） | `deep_14k` (`3.45302`) | `3.49167 (+1.11%)` | `0.006227` | `0.02165` | `0.2077 / 0.3687` | `0.04973` | `0.0699` | `1.817` | `95.31%` |

#### Stage 3（`rd=0.0` 同种子 5 轮可执行 C++20 `g++` + 32K 多跳状态账本 + `<tool_call>` A/B）

| 候选臂（`rd=0.0`, `T=0.6`, 5 seeds） | C++20 Compile % | C++20 `Pass@1` | C++20 `Pass@5` | 32K 多跳账本 EM | `<tool_call>` 合法率 | Mean Decode `tok/s` | Mean `dl` | `relaxed_kept` |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `gsq`（`int8 + fp32`） | `65.0%` | **`50.0%`** (`20/40`) | **`87.5%`** (`7/8`) | **`100.0%`** (`8/8`) | **`100.0%`** (`4/4`) | `348.0` | `4.09` | `0` |
| `gsq-nvfp4`（`nvfp4 + fp8`） | `55.0%` | **`42.5%`** (`17/40`) | **`75.0%`** (`6/8`) | **`100.0%`** (`8/8`) | **`100.0%`** (`4/4`) | `345.5` | `4.08` | `0` |

C++20 逐题明细（每题 5 seeds）：
- `cpp01_constexpr_crc32`：`int8 1/5` vs **`nvfp4 3/5`**（`+2`）
- `cpp02_move_ring_queue`：`0/5` vs `0/5`
- `cpp03_interval_set`：`1/5` vs `0/5`（`-1`，导致 `Pass@5` 单题下降 `-12.5%`）
- `cpp04_lru_ttl_cache`：`3/5` vs `2/5`（`-1`）
- `cpp05_lex_topo_sort`：`5/5` vs `4/5`（`-1`）
- `cpp06_strict_utf8`：`3/5` vs `2/5`（`-1`）
- `cpp07_dijkstra_path`：`4/5` vs **`nvfp4 5/5`**（`+1`）
- `cpp08_arith_parser`：`3/5` vs `1/5`（`-2`）
- 统计注记：双比例检验 `20/40` vs `17/40` 得 `SE = 11.15%`, `z = -0.67`, `p = 0.50`（未达统计显著，但方向与 `deep_14k` `KLD = 0.022` 一致）。

#### Stage 4（`gsq-512k` 满 512K 极稀三针 `64K -> 192K -> 384K -> 490K`）：**`PASS`**

| 目标深度 | 实际 Prompt 词元 | Reused / Read | 存活专家槽 (`init -> live`) | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | 可用 RAM (GiB) |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `64K` | `65,149` | `0 / 65,149` | `7343 -> 7220` | **5,278.2** | `16.8` | **323.6** | `71.6% / 4.14` | `98.4%` | **`3/3`** | `29.45` |
| `192K` | `196,266` | `49,152 / 147,114` | `7343 -> 6533` | **4,740.0** | `31.1` | **211.6** | `53.8% / 2.46` | `97.8%` | **`3/3`** | `28.93` |
| `384K` | `392,754` | `180,224 / 212,530` | `7343 -> 5505` | **3,907.8** | `54.5` | **252.5** | `70.6% / 3.53` | `94.7%` | **`3/3`** | `27.37` |
| **`490K`** | **`501,278`** | `376,832 / 124,446` | `7343 -> 4950` | **3,353.0** | `37.3` | **236.6** | `68.7% / 3.61` | `91.8%` | **`3/3`** | `26.83` |

---

### 3.2 跨代回溯审计 A & B（零补丁上游 `620095845f86` vs `iter/v15 · UD-IQ4_XS`）

原始账本：[Audit A (`int8`)](./basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_int8.md) · [Audit B (`fp16`)](./basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_fp16.md)（全臂严格锁定 `4,000` VRAM 槽）

- **Stage 1A / 1B（`UD-IQ4_XS`）**：全部 **`PASS`**（`BATCH IDENTICAL`、`149.7 tok/s`；`spec=0 vs spec=8` `256/256 EXACT`；`.bcs format=36` `live/disk RESUME=8400/8400` **`256/256 BIT-IDENTICAL`**）。
- **Stage 1C（跨代贪心一致性，`620095845f86` vs `v15` IEEE MMVQ）**：在 `conv` 第 29 个词元处分叉（`ref=25` vs `new=13`），原因系 `patch/0003`（256-CTA BF16 Router + 2048 维融合 GDN）常驻开启，与零补丁上游存在 ~`1e-6` 舍入差；但全词表分布几乎重合（见下表）。

#### Stage 2H & Stage 2 汇总矩阵（`UD-IQ4_XS`，锁定 `4,000` 槽）

| 对比组 | 区间（`PPL_ref`） | `PPL_arm` (`Δ%`) | Median KLD | Mean KLD | `p99 / max KLD` | Mean TV | 均 `\|Δlogp_top1\|` | `max\|ΔNLL\|` | Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v15 int8_ieee_mmvq` vs `v15 int8_fp32`（1-ULP 标尺） | `mid_4k` (`1.27234`) | `1.28471 (+0.97%)` | `0.000024` | `0.00551` | `0.1096 / 0.2424` | `0.01227` | — | — | `99.41%` |
| `v15 int8_ieee_mmvq` vs `v15 int8_fp32`（1-ULP 标尺） | `deep_14k` (`3.33746`) | `3.33538 (-0.06%)` | `0.001711` | `0.00569` | `0.0489 / 0.1217` | `0.02607` | `0.0354` | `0.669` | **`97.66%`** |
| `v15 int8_ieee_mmvq` vs **`上游 620095845f86 int8`** | `mid_4k` (`1.28105`) | `1.28471 (+0.29%)` | `0.000031` | `0.00623` | `0.1160 / 0.2446` | `0.01310` | — | — | `99.41%` |
| `v15 int8_ieee_mmvq` vs **`上游 620095845f86 int8`** | `deep_14k` (`3.32246`) | `3.33538 (+0.39%)` | `0.002321` | `0.00770` | `0.0774 / 0.1373` | `0.02737` | — | — | `97.46%` |
| **`v15 int8_fp32` (`0001..0017`)** vs **`上游 int8`** | `mid_4k` (`1.28105`) | `1.27234 (-0.68%)` | `0.000033` | `0.00553` | `0.0991 / 0.3770` | `0.01197` | — | — | `99.61%` |
| **`v15 int8_fp32` (`0001..0017`)** vs **`上游 int8`** | `deep_14k` (`3.32246`) | `3.33746 (+0.45%)` | `0.002496` | `0.00800` | `0.0582 / 0.1198` | `0.02844` | — | — | `96.88%` |
| **`v15 int8_fp32` (`0001..0017`)** vs **`上游 fp16`** | `mid_4k` (`1.27549`) | `1.27234 (-0.25%)` | `0.000030` | `0.00662` | `0.1513 / 0.3764` | `0.01338` | — | — | `99.41%` |
| **`v15 int8_fp32` (`0001..0017`)** vs **`上游 fp16`** | `deep_14k` (`3.32687`) | **`3.33746 (+0.32%)`** | `0.003446` | `0.01159` | `0.0802 / 0.3607` | `0.03563` | `0.0515` | `1.110` | **`95.12%`** |
| `v15 nvfp4_fp32` vs `v15 int8_fp32`（纯 NVFP4 KV） | `mid_4k` (`1.27234`) | `1.27870 (+0.50%)` | `0.000070` | `0.00877` | `0.1420 / 0.2483` | `0.01653` | — | — | `98.83%` |
| `v15 nvfp4_fp32` vs `v15 int8_fp32`（纯 NVFP4 KV） | `deep_14k` (`3.33746`) | **`3.34473 (+0.22%)`** | `0.007862` | `0.02273` | `0.2013 / 0.4004` | `0.05311` | `0.0770` | `1.652` | `94.14%` |
| **`v15 nvfp4_fp8`** vs `v15 int8_fp32` | `mid_4k` (`1.27234`) | `1.29299 (+1.61%)` | `0.000056` | `0.01021` | `0.1799 / 0.5928` | `0.01721` | — | — | `98.24%` |
| **`v15 nvfp4_fp8`** vs `v15 int8_fp32` | `deep_14k` (`3.33746`) | `3.37136 (+1.01%)` | `0.008243` | `0.02176` | `0.1941 / 0.4384` | `0.05098` | `0.0638` | `2.165` | `94.53%` |
| `v15 nvfp4_rot1_fp8` vs `v15 int8_fp32`（旋转消融） | `deep_14k` (`3.33746`) | `3.40372 (+1.97%)` | `0.007063` | `0.02259` | `0.1894 / 0.6478` | `0.05239` | `0.0720` | `2.503` | `94.53%` |
| **`v15 nvfp4_fp8` (`0001..0019`)** vs **`上游 fp16`** | `mid_4k` (`1.27549`) | `1.29299 (+1.36%)` | `0.000087` | `0.01254` | `0.2061 / 0.9516` | `0.01785` | — | — | `98.83%` |
| **`v15 nvfp4_fp8` (`0001..0019`)** vs **`上游 fp16`** | `deep_14k` (`3.32687`) | **`3.37136 (+1.33%)`** | `0.008131` | **`0.02619`** | `0.1903 / 1.4931` | **`0.05265`** | `0.0756` | **`3.275`** | **`93.55%`** |

---

### 3.3 5-bit `v15 · UD-Q5_K_XL` 定向实测（Stage 1 + Stage 2 含 `v15 fp16` + Stage 4 `q5-512k`）与三档横向对比

原始账本：[basalt_ada_capability_guard_v15_q5_vs_build-v15_fp16.md](./basalt_ada_capability_guard_v15_q5_vs_build-v15_fp16.md) / [JSON](./basalt_ada_capability_guard_v15_q5_vs_build-v15_fp16.json)（耗时 6 分 58 秒，**`6/6 ALL PASS`**）

#### Stage 1（不变量门禁，锁定 `3,079` 槽 / `6.73 GiB`）
- **Stage 1A（`batch_identity`, `--kv int8 --qsa-idx fp8`）**：**`PASS`** — 双并发 `102.7 tok/s`，`slot 0 conv` 与 `slot 1 struct` 均 `BATCH IDENTICAL`。
- **Stage 1B（`spec=0` vs `spec=8` & `.bcs format=36` 冷重启）**：**`PASS`** — `spec=0` vs `spec=8` **`256/256 EXACT`**；落盘 `7` 个 `.bcs`，`live/disk RESUME=8400/8400 (DISK-HIT)`，磁盘冷重启续写 vs 同进程内存恢复 **`256/256 BIT-IDENTICAL`**。
- **Stage 1C（`v15 fp16` IEEE MMVQ 确定性自检）**：**`PASS`** — `768/768 tokens GREEDY IDENTICAL`。

#### Stage 2（锁定 `3,079` 槽，非重复 `mid_4k` & `deep_14k` 全词表 KLD/PPL）

实测 KV 显存：`v15 fp16 = 750.3 MiB`（`786,731,008 B`）、`v15 int8 = 440.3 MiB`、`v15 nvfp4+fp8 = 261.5 MiB`：

| 对比组（`UD-Q5_K_XL`, 3,079 槽） | 区间（`PPL_ref`） | `PPL_arm` (`Δ%`) | Median KLD | Mean KLD | `p99 / max KLD` | Mean TV | Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8_ieee_mmvq` vs `int8_fp32`（1-ULP 标尺） | `mid_4k` (`1.24857`) | `1.25028 (+0.14%)` | `0.000027` | `0.00742` | `0.1204 / 0.5211` | `0.01422` | `98.63%` |
| `int8_ieee_mmvq` vs `int8_fp32`（1-ULP 标尺） | `deep_14k` (`3.33445`) | `3.33962 (+0.16%)` | `0.001803` | `0.00533` | `0.0544 / 0.1768` | `0.02518` | `97.07%` |
| **`int8_fp32` vs `v15 fp16 KV`** | `mid_4k` (`1.24752`) | `1.24857 (+0.08%)` | `0.000033` | `0.00706` | `0.1462 / 0.3261` | `0.01495` | **`99.02%`** |
| **`int8_fp32` vs `v15 fp16 KV`** | `deep_14k` (`3.34391`) | **`3.33445 (-0.28%)`** | `0.003040` | **`0.00900`** | `0.0711 / 0.0965` | `0.03294` | **`96.09%`** |
| `nvfp4_fp32` vs `int8_fp32`（纯 NVFP4 KV） | `mid_4k` (`1.24857`) | `1.23707 (-0.92%)` | `0.000056` | `0.01309` | `0.2636 / 0.7499` | `0.01907` | `98.63%` |
| `nvfp4_fp32` vs `int8_fp32`（纯 NVFP4 KV） | `deep_14k` (`3.33445`) | **`3.30376 (-0.92%)`** | `0.008674` | `0.02356` | `0.2591 / 0.7796` | `0.05067` | `93.36%` |
| **`nvfp4_fp8` vs `int8_fp32`** | `mid_4k` (`1.24857`) | `1.25030 (+0.14%)` | `0.000088` | `0.01325` | `0.2273 / 0.6334` | `0.01984` | `98.83%` |
| **`nvfp4_fp8` vs `int8_fp32`** | `deep_14k` (`3.33445`) | **`3.37231 (+1.13%)`** | `0.008787` | `0.02231` | `0.2120 / 0.2519` | `0.05201` | **`92.97%`** |
| `nvfp4_rot1_fp8` vs `int8_fp32`（旋转消融） | `deep_14k` (`3.33445`) | `3.31577 (-0.56%)` | `0.009089` | `0.02164` | `0.1530 / 0.6171` | `0.05127` | `92.97%` |
| **`nvfp4_fp8` vs `v15 fp16 KV`** | `mid_4k` (`1.24752`) | `1.25030 (+0.22%)` | `0.000080` | `0.01574` | `0.2970 / 0.8601` | `0.02139` | `98.63%` |
| **`nvfp4_fp8` vs `v15 fp16 KV`** | `deep_14k` (`3.34391`) | **`3.37231 (+0.85%)`** | `0.007831` | **`0.02066`** | `0.1570 / 0.2317` | `0.05013` | **`93.16%`** |

#### Stage 4（`q5-512k` 满 512K 极稀三针 `64K -> 192K -> 384K -> 490K`）：**`PASS`**

| 目标深度 | 实际 Prompt 词元 | Reused / Read | 存活专家槽 (`3449 -> live`) | Prefill (`tok/s`) | TTFT (s) | Engine Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | 可用 RAM (GiB) |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `64K` | `65,149` | `0 / 65,149` | `3449 -> 3378` | **5,131.6** | `18.6` | **187.9** | `67.4% / 3.86` | `79.4%` | **`3/3`** | `20.83` |
| `192K` | `196,266` | `40,960 / 155,306` | `3449 -> 3033` | **4,678.4** | `33.3` | **162.6** | `67.4% / 3.22` | `77.7%` | **`3/3`** | `20.05` |
| `384K` | `392,754` | `173,824 / 218,930` | `3449 -> 2513` | **3,829.6** | `57.3` | **149.2** | `70.0% / 3.39` | `70.0%` | **`3/3`** | `18.48` |
| **`490K`** | **`501,278`** | `374,528 / 126,750` | `3449 -> 2236` | **3,278.4** | `38.9` | **151.1** | `75.9% / 4.07` | `66.7%` | **`3/3`** | `17.79` |

#### 三档模型 `deep_14k` 横向实测规律总结

| 指标（`deep_14k`, 512 行全词表） | `GSQ-RCO-IQ3_XXS` (5,802 槽) | `UD-IQ4_XS` (4,000 槽) | `UD-Q5_K_XL` (3,079 槽) |
| :--- | :--- | :--- | :--- |
| 基线 `PPL`（`v15 int8_fp32`） | `3.4530`（`mid_4k 1.406`） | `3.3375`（`mid_4k 1.272`） | **`3.3345`（`mid_4k 1.249`）** |
| 1-ULP 底噪（`ieee` vs `int8`） | `KLD 0.0050`, `Top-1 97.07%` | `KLD 0.0057`, `Top-1 97.66%` | `KLD 0.0053`, `Top-1 97.07%` |
| **`nvfp4_fp8` vs `v15 int8_fp32`** | `ΔPPL +0.64%`, `KLD 0.0222`, `TV 0.0505`, **`Top-1 95.31%`** | `ΔPPL +1.01%`, `KLD 0.0218`, `TV 0.0510`, **`Top-1 94.53%`** | **`ΔPPL +1.13%`**, `KLD 0.0223`, `TV 0.0520`, **`Top-1 92.97%`** |
| **`nvfp4_fp32` vs `v15 int8_fp32`** | `ΔPPL -0.61%`, `KLD 0.0206`, `Top-1 96.09%` | `ΔPPL +0.22%`, `KLD 0.0227`, `Top-1 94.14%` | **`ΔPPL -0.92%`**, `KLD 0.0236`, `Top-1 93.36%` |
| 490K 存活槽 / 解码 / 3-Needle | `4,950` 槽 / `236.6 tok/s` / **`3/3`** | — | `2,236` 槽 / `151.1 tok/s` / **`3/3`** |

---

### 3.4 `patch/0020`（`Basalt-Ada@e23286199fa8`, `9c1bad94c711`）双几何算子测试扩展解读与全量复验

#### 补丁解读与受影响范围
- **核心修复**：此前上游大部分算子 parity 门禁仅硬编码测试 122B Flash-Next 几何（`n_head=24, n_head_kv=2 -> G=12`、`2560x640 top-10`、`IQ=64`），存在实际部署的 **Qwen4-35B-A3B 几何（`n_head=16, n_head_kv=2 -> G=8`、`2048x512 top-8`、`IQ=4`）** 覆盖盲区，且 `qsa_dec_attn_parity.cpp:351` 存在硬编码 `h / 12`（已修为 `h / (NH / H)`）、`native_grouped_parity.cpp:635` `mess` 模式 `r[9]` 存在 `KK=8` 越界写入（已加 `KK > 9` 保护）。
- **纯测试边界**：仅在 `include/basalt/models/qwen4exp/kernels/qsa.hpp` 新增内联辅助 `qsa_qwen4_35b_shapes()` 并修改 13 个 `tests/.../*.cpp` 测试文件，**零改动任何推理运行态核逻辑**；因此端到端 Stage 2 / 3 / 4 数据无需重跑，受影响范围为 `tests/test-iter15.sh` 的 **Stage 0（20-patch 审计）+ Stage 1（全部双几何算子门禁）**，以及额外新增/扩展的 `qsa_mid_parity` 与默认（非 `--glue`）模式 `native_grouped_parity`。

#### 全量受影响门禁实测结果（`build-v15 --testing`, 49 目标编译 20 s）

- **`tests/test-iter15.sh --skip-bench --skip-http`（Stage 0 + Stage 1）**：**`55/55 PASS`**（耗时 5 分 22 秒，日志 `/tmp/basalt-iter15-results-20261209-032348`）。
- 全部 13 项直接受 `patch/0020` 影响的测试明细：

| 测试门禁 | `patch/0020` 新增/修复覆盖 | 实测结果 | 关键定量证据 |
| :--- | :--- | :---: | :--- |
| `20-patch audit`（Stage 0） | 审计 `patch/0001..0020` + 9 配置 | **`PASS`** | `20 orthogonal topic patches (0001..0020) verified, 0 .tgz` |
| `nvfp4_idx_fp8_host_test` | 新增真实 **`IQ=4`** 4 头索引器对照 `IQ=64` | **`PASS`** | **`IQ=4`: Top-512 recall `97.90%`, mass `99.9813%`, mean rel err `2.057%`**（`IQ=64`: `97.97%`, `99.9848%`, `0.513%`） |
| `qsa_dec_fused_parity`（5 组合） | `G=8` & `G=12`（`int8/q4_0/nvfp4/split/rot`） | **`5/5 PASS`** | 全部 `OK (bitwise, G=8 & G=12)` |
| `qsa_prompt_attn_parity` | `G=8` & `G=12`（`fp16/int8/q4_0/nvfp4`） | **`PASS`** | `FAILURES: 0`；`[G=8] nvfp4 ctx=8192`: **`0.514 ms (7.05x)`** 优于 `int8` (`0.701 ms`) |
| `qsa_dec_attn_parity 20` | `G=8` & `G=12`，修复 `h / 12 -> h / (NH / H)` | **`PASS`** | `OK (bitwise, G=8 & G=12)` |
| `qsa_seg_parity 20` | 新接入 `build-basalt.sh` & Stage 1，`G=8` & `G=12` | **`PASS`** | `S=1/2/5/8` `int8/fp16` 全部 `OK (bitwise, G=8 & G=12)` |
| `qsa_parity --selftest` | `G=8` & `G=12` 全路径 | **`PASS`** | `qsa_parity OK`（`0 failures`） |
| `kv_stream_parity` | `G=8` & `G=12`（含 `launch_qsa_dec_attn_seg_g<8>`） | **`PASS`** | `int8/fp16/q4_0/nvfp4` + 分段流式全部 `PASS (G=8 & G=12)`（`0 failures`） |
| `kv_hybrid_parity` | `G=8` & `G=12`（含 `cudaFree` 泄漏修复） | **`PASS`** | `kv_hybrid_parity (G=8 & G=12): ALL PASS` |
| `dec_moe_parity` | 新增 `--kq --35b`、`--nvfp4 --35b`（`2048x512 top-8`） | **`7/7 PASS`** | `--gsq`、`--kq/--nvfp4`（`35B` + `122B`）、40 层真实 GSQ 权重全部 `all bitwise equal` |
| `dense_tc_parity`（2 模式） | 新增 12 项 35B `q4/kv4/out4`（`Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0`） | **`2/2 PASS`** | 默认与 `BASALT_DTC_TILE=1` 均 `T-columns bitwise: yes`，RMS `9.8e-8 ~ 1.6e-7` |
| `native_grouped_parity`（双模式） | `--glue`（`35B` + `122B`）+ 默认模式新增 4 项 `2048x512` `check()` | **`2/2 PASS`** | 两种模式均 **`0 failures`**（`IQ3_S/IQ4_NL`, `NVFP4`, `Q4_K/Q5_1`, `Q5_K/Q8_0` `2048x512` 全部 `bitwise equal to v1`） |
| `prefill_mmq_kq_test` | 新增 `2048x512 top-8` + 原 `2560x640 top-10` | **`PASS`** | `prefill K-quant MMQ parity passed` |
| `qsa_mid_parity`（额外单独验证） | 新接入 `build-basalt.sh`，`G=8` & `G=12` | **`SKIP (rc=77)`** | `qsa_mid_parity: needs compute capability 9.0+`（Hopper `sm_90+` 专属核，RTX 4070 `sm_89` 预期跳过） |

---

## 4. 关键指标客观评价：`Top-1` / `KLD` / `TV` 数值到底好不好？

结合 `Basalt-Ada/docs/precision/qwen38-flash-next.md` 的官方权重量化标尺（同样 `PPL ≈ 3.3`：Basalt `Q8_0` vs `BF16` 为 `KLD = 0.0200, Top-1 = 95.34%`；`llama.cpp Q8_0` vs `BF16` 为 `KLD = 0.0325, Top-1 = 93.98%`；`NVFP4` 权重 vs `BF16` 为 `KLD = 0.0628, Top-1 = 91.55%`）：

1. **`v15 int8` 路径（全部 `256k` / `dual` 日常主力配置）的 `Top-1` 是真的好**：
   - 仅 `1.1e-7` RMS 的 FP32 累加顺序重排，在 14K + 40 层 MoE + 30 层 GDN 递归上的基底 Top-1 一致率就是 `97.66%`（`12/512` 个近乎平票词元翻面、`TV = 0.026`）。
   - 叠加全部 17 枚主干补丁后，`v15 int8` 对比上游 `int8` 仍有 `96.88%`（仅多翻 4 个词），对比未量化 `fp16 KV` 为 `95.12%`、`ΔPPL = +0.32%`、`max|ΔNLL| = 1.11`，无累积退化。
2. **`nvfp4 + fp8` 的 `Top-1 = 92.97% ~ 95.31%` 属于“中等可感知有损压缩”，不应包装成“近无损”**：
   - 在 14K 深度上，三档模型的 `nvfp4 + fp8` vs `int8` 散度高度恒定（`Mean KLD = 0.0218 ~ 0.0223`、`Mean TV = 0.0505 ~ 0.0520`），相对未量化 `fp16 KV` 为 `KLD = 0.0207 ~ 0.0262 / Top-1 = 93.16% ~ 93.55%`，**大约相当于在原有权重之上再额外叠了一层 `Q8_0` 权重量化的分布偏移**（平均每 14~18 个词元有 1 个 greedy argmax 翻面）。
   - 随着基础权重量化位宽升高（`GSQ -> IQ4 -> Q5_K_XL`），`nvfp4+fp8` 相对 `int8` 的 `ΔPPL` 单调升高（`+0.64% -> +1.01% -> +1.13%`）、`Top-1` 单调下降（`95.31% -> 94.53% -> 92.97%`），在 `UD-Q5_K_XL` 上甚至会将 `deep_14k PPL` 拉至 `3.3723`（略逊于 `UD-IQ4_XS int8` 的 `3.3375`）。
   - 在 4-bit KV 压缩赛道中它依然表现优良：KV+索引显存压缩 **~3.5×**（32K `758.6 -> 261.5 MiB`，512K 压至 `3.1 GiB`），并让单卡 RTX 4070 在 5-bit `UD-Q5_K_XL` 上也能以 `151.1 tok/s` 稳定跑满 512K 490K 三针全中。
3. **`FP8` 索引器与 `NVFP4 KV` 的性价比拆分（现已获得 `IQ=4` 算子级机理解释）**：
   - 三档模型一致显示：纯 `--kv nvfp4 --qsa-idx fp32` 在 `deep_14k` 几乎无 PPL 损失（`GSQ -0.61%`、`IQ4 +0.22%`、`Q5 -0.92%`），而开启 `--qsa-idx fp8` 会稳定额外抬升 `+0.8% ~ +2.0%` PPL，在 512K 仅节省 `460 MiB` 显存（`640 -> 180 MiB`，约 205 个 Q5 槽，远小于 `NVFP4 KV` 省下的 `~2.5 GiB`）。
   - `patch/0020` 新增的 `nvfp4_idx_fp8_host_test (IQ=4)` 揭示了根因：Qwen4 真实索引器仅有 **`IQ=4` 个头**（而非原先测试的 64 头），头间平均效应减弱 `4×`，导致 FP8 E4M3 块得分平均相对误差从 `0.513%` 放大至 **`2.057%`**，在 Top-512 稀疏边界处产生更多选块抖动。

---

## 5. 生产选型与工程后续建议

1. **日常 Coding / 高精度推理（`<= 256K`）**：继续坚持现有默认 `iq4` / `gsq` / `q5` 配置（`--kv int8 --qsa-idx fp32`），**尤其严禁在 `UD-Q5_K_XL` 256K 下开启 `nvfp4 + fp8`**（会直接抵消 5-bit 相对 4-bit 的精度优势）。
2. **512K 超长上下文（`*-512k`）**：`gsq-512k`（490K `236.6 tok/s`, `4,950` 槽）与 `q5-512k`（490K `151.1 tok/s`, `2,236` 槽）均已通过 490K 0-OOM 与 `3/3` 全中验证，保持默认 `--kv nvfp4 --qsa-idx fp8`；若在 `q5-512k` / `iq4-512k` 下对精密代码/推理质量更敏感，可显式覆盖 `--qsa-idx fp32`（仅多花 `460 MiB` 显存即可消除 `IQ=4` FP8 索引器 `2.06%` 误差带来的 `+0.8% ~ +2.0%` 14K PPL 抬升）。
3. **内层引擎修复待办**：建议后续在 `Basalt-Ada/src/program/serve/decode_loop.hpp:174` 将 `a = T - 1;` 修复为 `emit_a = a = T - 1;`（并向上游提交 PR），彻底修复 `ppl_t > 1` 时的重复写行缺陷。
