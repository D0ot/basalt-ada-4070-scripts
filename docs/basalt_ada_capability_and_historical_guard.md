# Basalt-Ada 能力防退化与历史根基线（`620095845f86`）回溯验收指南

配套自动化套件：`tests/test-capability-guard.py`

## 1. 设计目标：为什么算子 Parity 通过后仍需能力与历史回溯门禁？

在 35B MoE + 混合注意力（30 层 GDN + 10 层稀疏 QSA）架构中，残差连接与多头冗余具有极强的掩蔽效应：单头尾块掩码偏差、浮点累加树重排（如 `dense_tc`）、次正规数冲零（FTZ `q8_1`）或有损 KV / 稀疏索引压缩（`--kv nvfp4 --qsa-idx fp8`）即使在局部引入分布偏移，模型在常规对话与高显著度简单大海捞针中仍可能“看起来运行正常”，却在**多步数学/代码边界逻辑、中等权重跨段状态追踪**上发生静默能力退化，或在十余轮迭代链式对比中产生“温水煮青蛙”式累积漂移。

`tests/test-capability-guard.py` 从四个正交维度构建闭环防线，并支持通过 `--ref-engine` 直接跨代锚定**零补丁最初上游基线 `kurryn/main@620095845f86`**：

1. **Stage 1 — 贪心词元、并发批处理、投机窗口宽度与 `.bcs` 快照落盘不变性**：
   - **Stage 1A（`batch_identity`）**：固定 `--kv-pool off --expert-cache` 与 `--adapt-swaps 0`（防止弹性 KV 收缩导致 `batch=1` 与 `batch=2` 的 VRAM 驻留专家集合不一致），在 `--kv int8 --qsa-idx fp8` 与 `temperature=0` 下校验 `batch=1` 单跑、`batch=2` 单槽与 `batch=2` 双并发逐词元 `100% IDENTICAL`（`qwen4exp` 批处理窗口仅支持 `int8`/`fp16` KV，`nvfp4` 为单槽模式并在 Stage 1B/2/3/4 覆盖；`QsaSegSlot` 支持 `--qsa-idx fp8`）。
   - **Stage 1B（`spec=0` vs `spec=8` & `.bcs format=36` 冷重启恢复）**：在超过 `QfnRuntime::disk_min_tokens()=8192` 的 `8,400/8,432` 非重复词元流上校验纯自回归与 8 词元投机验证输出逐位一致，并强制将 `8,400` 词元会话驱逐落盘为 `.bcs`（`format=36`），冷重启新引擎进程恢复后续写，严格校验 `live/disk RESUME=8400/8400` 与磁盘恢复日志命中，断言与同进程内存 `RESUME=8400` 续写 `256/256 BIT-IDENTICAL`（剥离全量单块预填充 vs 窗口化续写路径差异，纯测 `.bcs` 序列化/反序列化无损性）。
   - **Stage 1C（跨历史版本 `greedy_identity`，传入 `--ref-engine` 时启用）**：在关闭 `DTC/FTZ` 的纯 IEEE MMVQ 路径下校验当前引擎与历史/上游原版引擎的贪心输出逐词元一致性。

2. **Stage 2 — 固定专家槽位的全词表（`248,320` 维 `float32`）PPL 与精确 KL 散度差分（`score_top=0`）**：
   - 直接调用引擎原生 `--serve --ppl-out` 的 `GEN 1 score=<pos> score_top=0 ppl_t=1` 二进制全词表对数概率协议（使用 `ppl_t=1` 规避上游 `decode_loop.hpp:174` 中 `a = T - 1` 漏设 `emit_a = T - 1` 导致的 `ppl_t > 1` 重复行缺陷，确保未打补丁的 `620095845f86` 与 `v15` 均精确输出 `N` 行；同时支持通过 `--kld-base` 挂载独立 `llama-perplexity` 真值），在非重复词元流（保留 `data/bench/prefill.ids` 前 `5,418` 唯一词元前缀，并拼接由当前 `.basalt` 内置分词器编码的 `Basalt-Ada/docs/**/*.md` 真实技术文档以消除 `prefill.ids` 后半段 3x 原样重复）的两个深度带上进行无截断 `float64` 归约：
     - **`mid_4k`（`pos 4096..4607`）**：跨出 `DFlash2` 2,048 局部滑窗的中程稀疏区间；
     - **`deep_14k`（`pos 14336..14847`）**：Top-512 稀疏块选择仅保留 `14.3%` 上下文块的真实高熵深层稀疏区间。
   - 统一锁定 `--kv-pool off --expert-cache` 与 `--adapt-swaps 0` 并校验所有臂加载的 VRAM 槽位数严格一致（彻底剥离显存槽位数与弹性收缩差异），同时审计（阈值按 40 层 256 专家 Top-8 离散路由噪声底校准：加入 `Median KLD` 直接锁定典型词元分布精度，同时保留 `Mean / p99 KLD` 防止尾部分布偏移）：
     - `nvfp4 + fp32`（生产 `*-512k` 默认）vs `int8 + fp32`（默认门禁：`NaN/Inf == 0`、`ln(PPL_cand/PPL_ref) <= 0.012`、中位 `KLD <= 0.010`、均值 `KLD <= 0.025 nats`、`p99 KLD <= 0.350`、Top-1 一致率 `>= 92%`）；
     - `nvfp4 + fp8` 与旋转 `BASALT_NVFP4_ROT=1` 消融（在真实 Qwen4 Logits 上定量验证 `FP8` 索引器偏移及未旋转 QAT 先验优于 Hadamard 旋转）；
     - `BASALT_DTC_MASK=0 BASALT_HC8_ATTN_Q8=0` 纯 IEEE `native_mmvq` 对照（单独锁定 `patch/0004` + `patch/0014` 非逐位算子的中位 `KLD <= 0.003`、均值 `KLD <= 0.010`、`p99 KLD <= 0.180`、Top-1 一致率 `>= 97%`）；
     - **Stage 2H（历史根锚点直连，传入 `--ref-engine` 时启用）**：同时对比当前 `int8`（隔离审计 `patch/0001..0017`）及当前 `nvfp4+fp32` / `nvfp4+fp8`（端到端审计 `patch/0001..0021`）相对最初上游 `620095845f86`（`int8` 或未量化 `fp16` KV）的总散度。

3. **Stage 3 — 严格无损（`rd = 0.0`）同种子可执行 C++20 `g++` 单测与 32K/64K 多跳状态账本 A/B**：
   - 调用 `tests/eval-relaxed-drafting.py --rds 0.0` 在相同随机种子（默认 `42..46`）上对比 `<tier>`（`int8+fp32`）与 `<tier>-nvfp4`（`nvfp4+fp32`）：覆盖 8 道 `g++ -std=c++20 -O2` 实机编译与边界断言测试题、4 道长程多跳状态账本精确匹配题与 2 道 `<think>` 工具调用 JSON 结构校验题，确认中等注意力权重的推理链未被 `NVFP4` KV 误伤。

4. **Stage 4 — `64K -> 192K -> 384K -> 490K` 满 512K 极限稀疏度（`0.39%` Top-512）三针与代码综合**：
   - 在 `<tier>-512k` 上利用单调前缀复用一路推进至 `501,760` 目标词元（`~490K`，在 `524,288` 上限内留出安全生成余量），要求全部深度 `3/3` 针 100% 精确命中且零溢出错误。

---

## 2. 全部 21 枚自研补丁（`0001..0021`）数值等价性分类账本

| 类别 | 覆盖补丁 | 数学等价性契约 | 对应锁定门禁 |
| :--- | :--- | :--- | :--- |
| **I. 结构/路由/精确存储** | `0001`, `0006`, `0011`, `0016`, `0017`, `0021` | 主干算术零改动；`0011` 修复 `<=512K` 误开 YaRN；`0016` 升级共享 `Q8_0` PLE（PPL `-0.9883%`）并隔离 `.bcs` 指纹；`0017` `27/27` 段 SHA-256 逐位一致；`0021` 修复 `decode_loop.hpp:174` 在 `ppl != nullptr` 下 `emit_a = a = T - 1` | `conversation_cache_test`, `rope_parity`, `ple_io_test`, `verify_pack.py`, Stage 1B |
| **II. 投机草稿器 (`DFlash2`/`MTP`)** | `0005`, `0009`, `0012`, `0015`(双槽阈值) | `relaxed-drafting = 0.0` 严格拒绝采样下**数学上 0 比特改变输出分布**；仅需防异步流与恢复滑窗串扰 | `q6k_head_parity`, `q80_vhead_parity`, Stage 1A/1B, 线上 `acc%` 监控 |
| **III-A. 逐位全等主干核 (`0 ULP`)** | `0002`, `0007`, `0008`, `0010`, `0013`, `0015`(预取), `0019` | 严格保留 IEEE-754 归约树或 0-ULP 寄存器变换（`0019` 与 `0018` 输出误差逐位全等） | 40 层真实权重 `dec_moe_parity` (`all bitwise equal`), `hc8_parity`, `shared_expert_parity`, `qsa_prompt_attn_parity` |
| **III-B. 浮点重排 / FTZ 主干核** | `0003`, `0004`, `0014` | `0003` BF16 路由器与分段 GDN；`0004` Half-0 FTZ `q8_1`（仅 `<2^-126` 次正规数块有差异）；`0014` `dense_tc` Tensor Core 归约（`<1e-3` RMS 且强制 `T=1..8` 列逐位不变性） | `route_window_parity`, `dec_gdn_parity`, `dense_tc_parity`, Stage 1C & Stage 2 `int8_ieee_mmvq` 对照 |
| **IV. 有损 KV 与稀疏索引压缩** | `0018` (`--kv nvfp4 --qsa-idx fp8`) | 唯一主动有损近似（`576 B/cell` 未旋转 NVFP4 KV + `36 B/cell` FP8 E4M3 索引键） | `nvfp4_idx_fp8_host_test`, `qsa_*_parity`, Stage 1–4 全套门禁 |
| **V. 双几何算子单测门禁层** | `0020` (`e23286199`) | 生产核零改动；补齐 `qsa_qwen4_35b_shapes()` (`G=8, IQ=4`) 与 `2048×512 top-8` 双几何循环（修正 `qsa_dec_attn_parity` 草稿参考 `h/12 -> h/(NH/H)`，新增覆盖 `prompt_attn_warp_kernel<2,8>` 2-CTA/SM 并发与 `launch_qsa_dec_attn_seg_g<8>` 流式分段核） | `test-iter15.sh` Stage 1 全量 `G=8 & G=12` 双几何门禁 |

---

## 3. 一键运行命令手册

### 3.1 日常当前版本全套能力防退化验收

```bash
cd /home/doot/repo/basalt-ada

# 离线数学与故障注入自检（<2 秒）
./tests/test-capability-guard.py --self-test

# 完整四阶段验收（GSQ-RCO 或 UD-IQ4_XS，输出 docs/basalt_ada_capability_guard_v15_gsq.{md,json}）
./tests/test-capability-guard.py --build v15 --tier gsq

# 快速冒烟模式（256 评分词元、2 种子/4 道 C++20 题、64K->384K->490K 三针）
./tests/test-capability-guard.py --build v15 --tier gsq --quick
```

### 3.2 跨代回溯最初上游干净基线 `620095845f86`（`v0-upstream`）与对数二分定位

原版 `620095845f86` 原生支持标准 Unsloth `UD-IQ4_XS`（内嵌 PLE）及 `score_top=0` 协议：

```bash
cd /home/doot/repo/basalt-ada

# 1. 使用独立 git worktree 编译零补丁最初上游 620095845f86（不触碰当前工作树，编译后先归档 bin/basalt 再移除 worktree）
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

# 2. 组合原始 IQ4_XS shard-1 与独立 Q8_0 ngram shard-2，并沿用现有 IQ4 包的草稿器段（--sections-from），临时生成统一内嵌 Q8_0 PLE 锚点包（测完即删）
./Basalt-Ada/.venv/bin/python Basalt-Ada/tools/convert/convert.py \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --compat-bf16 \
  --out /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt --force

# 3. 跨代审计 A：对比原版 620095845f86 (int8) vs iter/v15 (隔离审计 0001..0017 主干改造 + 贪心一致性)
./tests/test-capability-guard.py --build v15 --tier iq4 \
  --ref-engine Basalt-Ada/build-v0-upstream/basalt \
  --ref-model /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt \
  --ref-embedded-ple --ref-kv int8 --skip-stage3 --skip-stage4

# 4. 跨代审计 B：对比原版 620095845f86 (未量化 fp16 KV 真值) vs iter/v15 (端到端审计 0001..0021 总信息损失)
./tests/test-capability-guard.py --build v15 --tier iq4 \
  --ref-engine Basalt-Ada/build-v0-upstream/basalt \
  --ref-model /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt \
  --ref-embedded-ple --ref-kv fp16 --skip-stage1 --skip-stage3 --skip-stage4 \
  --out-md docs/basalt_ada_capability_guard_v15_iq4_vs_build-v0-upstream_fp16.md

# 5. 清理临时锚点包，释放 ~40 GiB 磁盘空间
rm -f /mnt/storage/doot/models/basalt/tmp_iq4_anchor_q8ple.basalt
```
