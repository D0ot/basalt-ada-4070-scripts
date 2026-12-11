# Basalt-Ada 能力防退化与历史根基线（`620095845f86`）回溯验收指南

配套自动化套件：`tests/test-capability-guard.py`

## 1. 设计目标：为什么算子 Parity 通过后仍需能力与历史回溯门禁？

在 35B MoE + 混合注意力（30 层 GDN + 10 层稀疏 QSA）架构中，残差连接与多头冗余具有极强的掩蔽效应：单头尾块掩码偏差、浮点累加树重排（如 `dense_tc`）、次正规数冲零（FTZ `q8_1`）或有损 KV / 稀疏索引压缩（`--kv nvfp4 --qsa-idx fp8`）即使在局部引入分布偏移，模型在常规对话与高显著度简单大海捞针中仍可能“看起来运行正常”，却在**多步数学/代码边界逻辑、中等权重跨段状态追踪**上发生静默能力退化，或在二十轮迭代链式对比中产生“温水煮青蛙”式累积漂移。

`tests/test-capability-guard.py` 从四个正交维度构建闭环防线，并支持通过 `--ref-engine` 直接跨代锚定**零补丁最初上游基线 `kurryn/main@620095845f86`**：

1. **Stage 1 — 贪心词元、并发批处理、投机窗口宽度与 `.bcs` 快照落盘不变性**：
   - **Stage 1A（`batch_identity`）**：固定 `--kv-pool off --expert-cache` 与 `--adapt-swaps 0`（防止弹性 KV 收缩导致 `batch=1` 与 `batch=2` 的 VRAM 驻留专家集合不一致），在 `temperature=0` 下校验 `batch=1` 单跑、`batch=2` 单槽与 `batch=2` 双并发逐词元 `100% IDENTICAL`（自 `patch/0023` 解锁未旋转 `NVFP4` 多槽分段批窗口并在 `iter/v19..v20` 升级至双槽 16 行单拍 `DFlash2` 后，`int8+fp32` 与 `nvfp4+fp32` 双路径均严格满足 `BATCH IDENTICAL`）。
   - **Stage 1B（`spec=0` vs `spec=8` & `.bcs format=36` 冷重启恢复）**：在超过 `QfnRuntime::disk_min_tokens()=8192` 的 `8,400/8,432` 非重复词元流上校验纯自回归与 8 词元投机验证输出逐位一致，并强制将 `8,400` 词元会话驱逐落盘为 `.bcs`（`format=36`），冷重启新引擎进程恢复后续写，严格校验 `live/disk RESUME=8400/8400` 与磁盘恢复日志命中，断言与同进程内存 `RESUME=8400` 续写 `256/256 BIT-IDENTICAL`。
   - **Stage 1C（跨历史版本 `greedy_identity`，传入 `--ref-engine` 时启用）**：在关闭 `DTC/FTZ` 的纯 IEEE MMVQ 路径下校验当前引擎与历史/上游原版引擎的贪心输出逐词元一致性。

2. **Stage 2 — 固定专家槽位的全词表（`248,320` 维 `float32`）PPL 与精确 KL 散度差分（`score_top=0`）**：
   - 直接调用引擎原生 `--serve --ppl-out` 的 `GEN 1 score=<pos> score_top=0 ppl_t=1` 二进制全词表对数概率协议（使用 `ppl_t=1` 规避上游未打补丁 `620095845f86` 中 `decode_loop.hpp:174` 的重复行缺陷），在非重复词元流的两个深度带上进行无截断 `float64` 归约：
     - **`mid_4k`（`pos 4096..4607`）**：跨出 `DFlash2` 局部滑窗的中程稀疏区间；
     - **`deep_14k`（`pos 14336..14847`）**：Top-512 稀疏块选择仅保留 `14.3%` 上下文块的真实高熵深层稀疏区间。
   - 统一锁定 `--kv-pool off --expert-cache` 与 `--adapt-swaps 0` 并校验所有臂加载的 VRAM 槽位数严格一致，同时审计：
     - `nvfp4 + fp32`（生产 `*-512k` / `*-1m` 默认）vs `int8 + fp32`（默认门禁：`NaN/Inf == 0`、`ln(PPL_cand/PPL_ref) <= 0.012`、中位 `KLD <= 0.010`、均值 `KLD <= 0.025 nats`、`p99 KLD <= 0.350`、Top-1 一致率 `>= 92%`）；
     - `nvfp4 + fp8` 与旋转 `BASALT_NVFP4_ROT=1` 消融；
     - `BASALT_DTC_MASK=0 BASALT_HC8_ATTN_Q8=0` 纯 IEEE `native_mmvq` 对照；
     - **Stage 2H（历史根锚点直连，传入 `--ref-engine` 时启用）**：对比当前版本相对最初上游 `620095845f86`（`int8` 或未量化 `fp16` KV）的总散度。

3. **Stage 3 — 严格无损（`rd = 0.0`）同种子可执行 C++20 `g++` 单测与 32K/64K 多跳状态账本 A/B**：
   - 调用 `tests/eval-relaxed-drafting.py --rds 0.0` 在相同随机种子（默认 `42..46`）上对比 `<tier>`（`int8+fp32`）与 `<tier>-nvfp4`（`nvfp4+fp32`）：覆盖 8 道 `g++ -std=c++20 -O2` 实机编译与边界断言测试题、4 道长程多跳状态账本精确匹配题与 2 道 `<think>` 工具调用 JSON 结构校验题。

4. **Stage 4 — `64K -> 192K -> 384K -> 490K` 满 512K（及 `bench-longctx.py` 扩展 `1,013K`）极限稀疏度三针与代码综合**：
   - 在 `<tier>-512k` 上利用单调前缀复用推进至 `501,760` 目标词元（`~490K`），要求全部深度 `3/3` 针 100% 精确命中且零溢出错误（`1M` 流式预设另由 `test-iter17/18.sh` 推进至 `1,013,760` 词元 `36/36` 三针全中）。

---

## 2. 全部 58 枚自研补丁（`0001..0058`）数值等价性分类账本

| 类别 | 覆盖补丁（`patch/0001..0058`） | 数学等价性契约 | 对应锁定门禁 |
| :--- | :--- | :--- | :--- |
| **I. 结构 / 生命周期 / 流式存储与构建** | `0001`, `0006`, `0011`, `0016`, `0017`, `0021`, `0024`, `0026`, `0032`, `0040`(CMake), `0041..0047, 0051..0054`(serve/cache/warnings/gates/active_geometry) | 主干算术零改动；`0011` 修复 `<=512K` 误开 YaRN；`0016..0017` 升级共享 `Q8_0` Direct PLE；`0024/0032` 异步 TTFT 专家归还与 `/v1/trim`；`0026` 1M 流式 KV `SLEEP` 分段加固；`0052..0054` 下沉 `active_geometry` 与静态架构边界门禁 | `platform_env_test`, `v20_fix1_host_test`, `conversation_cache_test`, `qwen4exp_ple_io_test`, `loan_moves_test`, `kv_stream_parity`, Stage 0/1 |
| **II. 投机草稿器（单/双槽 `DFlash2` & `MTP`）** | `0005`, `0009`, `0012`, `0015`(阈值), `0033`, `0035`, `0036`, `0041`(`admit_draft`/sampler), `0044`(`DraftPolicy`), `0047`(`df2_dyn_head`/MTP RAII) | `relaxed-drafting = 0.0` 严格拒绝采样下**数学上 0 比特改变目标分布**；`0033..0036` 引入 3-store 双槽 16 行批量 `DFlash2`、独立 `draft_stream_` 与 `ov_active` 捕获隔离 | `dual_dflash2_plan_test`, `q6k_head_parity`, `q80_vhead_parity`, `sampler_parity --drawn`, Stage 1A |
| **III-A. 逐位全等主干解码核（`0 ULP`）** | `0002`, `0007`, `0008`, `0010`, `0013`, `0015`(预取), `0019`, `0022`, `0023`, `0034`, `0038`, `0039`, `0040`(`hc8`/`bf16`), `0049`(`dm_down_item`/16-row router), `0050`(opt-in `sm_89` TC 默认位级关闭) | 严格保留 IEEE-754 归约树与 `T = 1..16` 逐列位级不变性（含 `0038..0040` 原生单拍 16 行 `q6k_vhead`、`hc8_gr` 双子趟/双流配对宽核、`bf16_mmvf_multi_nr` `NR=2/4`、`353/353` `0 B` 栈帧及 `skip_xq` 逐位等价） | `dec_moe_parity` (`all bitwise equal`, 含 `skip_xq`), `hc8_parity`, `gr_parity`, `q6k_vhead_parity`, `route_window_parity`, `qsa_seg_parity` |
| **III-B. 浮点重排 / FTZ / BF16 预填充核** | `0003`, `0004`, `0014`, `0027`, `0028`, `0029`, `0031`, `0037`, `0040`(`dense_tc`), `0041/0044`(QSA L2/3xTF32), `0048`(1M 4-part FP32 RoPE) | `0004` Half-0 FTZ `q8_1`；`0014/0037/0040` `dense_tc` 1..16 列 Tensor Core 归约（`sm_89` `launch_s` + `PairMat 0 B`，严格 `T=1..16` 列逐位不变）；`0027..0031` Clock-Sweep 预填充、单趟 BF16 MMA 稀疏索引打分与 v2 `2048×512` 融合 IQ 预填充 | `dense_tc_parity`, `qsa_scores_parity 20`, `prefill_fused_iq_test`, Stage 1C & Stage 2 `int8_ieee_mmvq` 对照 |
| **IV. 可选有损 KV 与稀疏索引压缩** | `0018`, `0048` (`--kv nvfp4` 16x V-bias + `--qsa-idx fp8` NaN guard) | 未旋转 NVFP4 KV（`576 B/cell`，生产 `512K/1M` 搭配无损 `fp32` 索引）与可选 `FP8 E4M3` 索引键（`36 B/cell`） | `nvfp4_idx_fp8_host_test`, `qsa_*_parity`, Stage 1–4 全套门禁 |
| **V. 算子单测与栈帧门禁层** | `0020`, `0025`, `0030`, `0051..0058` | 生产核算术零漂移；覆盖 `G=8 & G=12` 双几何、16 行验证边界、`<sm_90` 跳过码、BF16-double 参考校验及 `sm_89` `cuobjdump` 栈帧审计 | `test-iter20.sh` Stage 0–3 全套门禁 |

---

## 3. 一键运行命令手册

### 3.1 日常当前版本（`iter/v20`）全套能力防退化验收

```bash
cd /home/doot/repo/basalt-ada

# 离线数学与故障注入自检（<2 秒）
./tests/test-capability-guard.py --self-test

# 完整四阶段验收（GSQ-RCO 或 UD-IQ4_XS，输出 docs/basalt_ada_capability_guard_v20_gsq.{md,json}）
./tests/test-capability-guard.py --build v20 --tier gsq

# 快速冒烟模式（256 评分词元、2 种子/4 道 C++20 题、64K->384K->490K 三针）
./tests/test-capability-guard.py --build v20 --tier gsq --quick
```

### 3.2 跨代回溯最初上游干净基线 `620095845f86`（`v0-upstream`）与对数二分定位

原版 `620095845f86` 原生支持标准 Unsloth `UD-IQ4_XS`（内嵌 PLE）及 `score_top=0` 协议：

```bash
cd /home/doot/repo/basalt-ada

# 1. 使用独立 git worktree 编译零补丁最初上游 620095845f86（不触碰当前工作树）
git -C Basalt-Ada worktree add /tmp/basalt-v0-src 620095845f86
cmake -S /tmp/basalt-v0-src -B Basalt-Ada/build-v0-upstream -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCUDAToolkit_ROOT=/opt/cuda -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-15 -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 -DWERROR=OFF -DBUILD_TESTING=OFF \
  -DBASALT_MODELS=qwen4exp
cmake --build Basalt-Ada/build-v0-upstream -j"$(nproc)" --target basalt
cp -fp /tmp/basalt-v0-src/bin/basalt Basalt-Ada/build-v0-upstream/basalt
git -C Basalt-Ada worktree remove --force /tmp/basalt-v0-src

# 2. 组合原始 IQ4_XS shard-1 与独立 Q8_0 ngram shard-2 生成临时内嵌 PLE 锚点包（测完即删）
./Basalt-Ada/.venv/bin/python Basalt-Ada/tools/convert/convert.py \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --compat-bf16 \
  --out /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt --force

# 3. 跨代审计 A：对比原版 620095845f86 (int8) vs iter/v20
./tests/test-capability-guard.py --build v20 --tier iq4 \
  --ref-engine Basalt-Ada/build-v0-upstream/basalt \
  --ref-model /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt \
  --ref-embedded-ple --ref-kv int8 --skip-stage3 --skip-stage4

# 4. 跨代审计 B：对比原版 620095845f86 (未量化 fp16 KV 真值) vs iter/v20（端到端审计 0001..0058 总信息损失）
./tests/test-capability-guard.py --build v20 --tier iq4 \
  --ref-engine Basalt-Ada/build-v0-upstream/basalt \
  --ref-model /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt \
  --ref-embedded-ple --ref-kv fp16 --skip-stage1 --skip-stage3 --skip-stage4 \
  --out-md docs/basalt_ada_capability_guard_v20_iq4_vs_build-v0-upstream_fp16.md

# 5. 清理临时锚点包，释放 ~40 GiB 磁盘空间
rm -f /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt
```
