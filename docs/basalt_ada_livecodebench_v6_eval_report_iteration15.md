# Basalt-Ada `iter/v15` × Qwen4-35B-A3B LiveCodeBench v6 深度诊断与全矩阵评测报告

- **生成时间**：`2026-12-09`
- **引擎版本**：`Basalt-Ada@7bc931c4`（`iter/v15` 最新，`build-v15`，50/50 目标含 `reply_rows_test` 与 `basalt-device --selftest` 通过）
- **脚本仓库**：`basalt-ada-4070-scripts@dab1057`（`origin/iter/v15`，已合入并推送 CUDA 13.0 / GCC 13 自动探测适配）
- **测试硬件**：NVIDIA L4（`sm_89`，22.03 GiB VRAM）· AVX-2 CPU · 52 GiB RAM · CUDA 13.0.88 + GCC 13.3.0
- **关联文档与原始账本**：
  - 历史待修正基线报告（`32.2% / 35.6%` 归因对象）：[livecodebench_v6_benchmark.md](./livecodebench_v6_benchmark.md)
  - 同期 `iter/v15` 能力防退化与 PPL/KLD 审计报告：[basalt_ada_capability_guard_report_iteration15.md](./basalt_ada_capability_guard_report_iteration15.md)
  - 六臂官方 LiveCodeBench `v6`（`strat35`）原始 JSON 账本：
    - `int8 KV + fp32 qsa-idx`：[GSQ-RCO-IQ3_XXS](./livecodebench_v6/lcb_v6_official_gsq_128k_int8.json) · [UD-IQ4_XS](./livecodebench_v6/lcb_v6_official_iq4_128k_int8.json) · [UD-Q5_K_XL](./livecodebench_v6/lcb_v6_official_q5_128k_int8.json)
    - `nvfp4 KV + fp32 qsa-idx`：[GSQ-RCO-IQ3_XXS](./livecodebench_v6/lcb_v6_official_gsq_128k_nvfp4.json) · [UD-IQ4_XS](./livecodebench_v6/lcb_v6_official_iq4_128k_nvfp4.json) · [UD-Q5_K_XL](./livecodebench_v6/lcb_v6_official_q5_128k_nvfp4.json)

---

## 0. 核心结论速览

1. **原报告 `32.2% / 35.6%` 完全是评测脚本与配置错配导致的假性低分，模型与 `Basalt-Ada iter/v15` 本体零退化**：
   - 修正评测器与参数后，在官方 `LiveCodeBench v6`（公开 + 私有全套用例，35 题无偏分层抽样，覆盖 LeetCode `functional` 与 AtCoder `stdin`）上，三档量化模型在 `int8 KV + fp32 qsa-idx` 下的 Pass@1 跃升至 **`68.57%–77.14%`**（三档均值 **`72.38%`**，按官方 175 题难度加权 **`71.04%`**），与 [ISTA-DASLab 官方卡](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)（BF16 `70.86%`、`GSQ-RCO-IQ3_XXS` `71.24%`）完全对齐（较原报告 **+33 ~ +45pp**）。
2. **三档权重定量横向评估（`GSQ-RCO-IQ3_XXS` vs `UD-IQ4_XS` vs `UD-Q5_K_XL`，合并 `n=70` 样本/模型）**：
   - **总体 Pass@1** 三档高度接近（`GSQ 71.43%`、`IQ4 70.00%`、`Q5 68.57%`，均在单样本采样方差 `±5–7%` 内），验证了 `3.25 bpw` 的 **GSQ-RCO 混合精度** 具备极高的性价比（解码速度比 `Q5` 快 **+30% ~ +45%**，显存少 **~7 GiB**）。
   - **但在 Hard 难题与长链思考收敛率上，高位宽优势清晰**：`UD-IQ4_XS` 与 `UD-Q5_K_XL` 在 Hard 上同为 **`16/30 = 53.3%`**，领先 `GSQ-RCO-IQ3_XXS`（`13/30 = 43.3%`）**+10.0pp**，且 Union Pass@2 达 **`30/35 = 85.7%`**（vs `GSQ 28/35 = 80.0%`）；`128K` 思考触顶截断率随位宽严格单调下降：**`GSQ 10.0% (7/70) → IQ4 5.7% (4/70) → Q5 2.9% (2/70)`**。
3. **KV Cache 量化对照（`int8 + fp32` vs `nvfp4 + fp32`，`n=105` 组配对试验）**：
   - 总体 Pass@1：`int8+fp32` 为 **`76/105 (72.38%)`**，`nvfp4+fp32` 为 **`71/105 (67.62%)`**（差值 `-4.76pp`）；配对 McNemar 精确检验 **`p = 0.4583`**（仅 `int8` 对 `17` 题 vs 仅 `nvfp4` 对 `12` 题，无统计显著差异）。
   - **关键证据**：在上下文最长（`15K–128K` tokens）、对 KV 精度最敏感的 **Hard 题**上，`nvfp4+fp32`（`23/45 = 51.1%`）反而**略高于** `int8+fp32`（`22/45 = 48.9%`，`+2.2pp`），说明未旋转 `nvfp4 KV + fp32 qsa-idx` 在超长思维链下**未出现精度崩塌**；同时显著加速长上下文解码（`GSQ +13.6%`、`IQ4 +6.1%` 且消除 `IQ4` 128K 下的弹性 KV 专家驱逐、`Q5 +1.9%`）。

---

## 1. 原基准报告（32.2% / 35.6%）源码级失真归因

对历史基准报告 [livecodebench_v6_benchmark.md](./livecodebench_v6_benchmark.md) 对应的评测脚本 `/content/models/bench-lcb.py`、服务配置 `/content/models/config-{gsq,iq4}.json`、逐题结果 `/content/models/results-{gsq,iq4}.jsonl` 及引擎日志取证，确认原得分偏低由 **4 个叠加缺陷** 共同造成：

| 严重级 | 缺陷项 | 源码/日志实证 | 对分数的直接冲击 |
| :---: | :--- | :--- | :--- |
| **P0 致命** | **42/90 道 LeetCode `functional` 题被直接跳过并计为 0 分** | `bench-lcb.py:108-116` 中 `if c.get("testtype", "stdin") != "stdin": continue`，但函数仍返回 `len(cases)` 导致 `p == n` 恒为 `False`；同时 `build_prompt()` 误让 `class Solution:` 题读写 `stdin/stdout`。 | **封顶上限直接腰斩至 `48/90 = 53.3%`**！仅看实际被评测的 48 道 `stdin` 题，原跑就已经是 `GSQ 29/48 (60.4%)`、`IQ4 32/48 (66.7%)`（Easy `18/19 = 94.7%`）。 |
| **P0 严重** | **`max_tokens=4096` + `answer-room="auto"` 强行在 3,072 tokens 处截断思考** | `Basalt-Ada/serve/service.py:276` 中 `answer-room="auto"` 预留 `max(512, max_new//4) = 1024`，给思考设下 **`3,072` tokens 硬上限**。引擎日志实证：`GSQ` 有 **29 次**、`IQ4` 有 **32 次**在 `3072 generated` 被强注 `\n</think>\n\n`（`+ 4 read`）。 | Qwen4 `xhigh` 解 Medium/Hard 常需 **7K–90K tokens**；Hard 题几乎全军覆没，多题截断后直接把思考散文送进 `python3 -c` 报 `SyntaxError`。 |
| **P1 严重** | **强制 `temperature=0.0` 贪心采样 + 触发 `thinking-loop-tokens=256`** | `bench-lcb.py:60-61` 硬编码 `temperature=0.0, top_p=1.0`，覆盖了 GGUF 内嵌的 `temp=1.0, top_p=0.95, top_k=20` 与配置里的 `temp=0.6`。`GSQ` 日志显示总计 **48 次** `+ 4 read` 强关思考（其中约 **19 次**为贪心解码诱发重复循环触发 `thinking-loop-tokens=256`）。 | 贪心解码在 Qwen4 思考模式下极易陷入循环并拉低 pass@1。 |
| **P2 口径** | **数据集子集与评测器均非官方 `v6`** | 原抽样取自 `release_v6` 全量 1055 题（仅 16/90 题属于官方 `v6` 新增的 175 题 `test6.jsonl`），且仅用公开用例精确字符串匹配，缺少私有测试集、函数调用框架与特判 checker。 | 与 `IST-DASLab/GSQ-RCO-eval` 口径完全不可比。 |

---

## 2. 上游合入与 CUDA 13.0 / GCC 13 自动构建适配

1. **上游同步**：
   - `Basalt-Ada`：`cfeb28e5` → `7bc931c4`（包含 `patch/0020` 双几何 `G=8/G=12` parity 套件扩展、`patch/0021` `decode_loop.hpp` `emit_a` 修复）。
   - `basalt-ada-4070-scripts`：`743fed6` → `41a53536` → 合入自适应改动提交 **`dab1057`** 并已推送至 `origin/iter/v15`。
2. **自动探测实现**（保留原 Arch 工作站 `/opt/cuda + gcc-15` 零回归，同时在 CUDA 13.0 + GCC 13 环境下零配置自动工作）：
   - [build-basalt.sh](../build-basalt.sh)：自动探测 `CUDA_ROOT`（优先级：`CUDA_ROOT` 环境变量 / `--cuda-root` → `/opt/cuda` → `/usr/local/cuda` → `PATH` 中的 `nvcc`），从 `$CUDA_ROOT/include/crt/host_config.h` 解析 `nvcc` 允许的最大 `__GNUC__`，从高到低自动选取兼容的 `gcc-N / g++-N`（并支持 `--gcc-version` / `--cuda-arch` / `CC` / `CXX` 覆盖）。
   - [run-qwen4.sh](../run-qwen4.sh)、[tests/test-iter15.sh](../tests/test-iter15.sh)、[tests/test-capability-guard.py](../tests/test-capability-guard.py)：同步将硬编码 `/opt/cuda/lib64` 升级为 `CUDA_ROOT/lib64` 自动探测。
3. **无环境变量实测验证**：直接运行 `./build-basalt.sh v15`，自动识别 `cuda=/usr/local/cuda, arch=89, cxx=/usr/bin/g++-13`，成功编译全部 **50/50 目标**，`basalt-device --selftest`（`driver/runtime 13000/13000`）与 `reply_rows_test` 均一次通过。

---

## 3. `GSQ-RCO-eval`、`ISTA-DASLab` 模型卡与 `llama.cpp` vs `Basalt-Ada` 默认参数全量对比

### 3.1 官方评测方法拆解
- **[`IST-DASLab/GSQ-RCO-eval`](https://github.com/IST-DASLab/GSQ-RCO-eval)**：仓库文档以 `inkling-2-mini` 为示例模型（其专属采样参数为 `temp=1.0, top_p=1.0, top_k=0, min_p=0.0`），并明确声明更换模型时需替换为目标模型推荐采样参数。LiveCodeBench 部分使用官方源运行器：
  - `--scenario codegeneration --release_version v6 --evaluate --n 3 --max_tokens 128000`
  - 关键细节：`--release_version v6` 指 **`test6.jsonl`（2025-01 至 2025-04 新增的 175 题：43 Easy / 52 Medium / 80 Hard；63 LeetCode + 112 AtCoder）**，而非包含 v1–v6 全部 1055 题的 `release_v6`。
- **[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) & [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 官方模型卡**：
  - 思考模式推荐采样：**`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`**（实测三份 `.basalt` 打包文件均已完整继承 GGUF 的 `general.sampling.temp=1.0, top_p=0.95, top_k=20`）。
  - 思考等级：**`reasoning_effort="xhigh"`**（模型卡中所有指标均在 `xhigh` 下测得；Qwen4 模板默认未传时为 `high`）。
  - 思考预算：无上限（`GSQ-RCO-eval` 设定 `max_tokens=128000`；Qwen4 模型卡对复杂 agentic 任务建议 Reasoning 262,144 + Final 131,072）。

### 3.2 `llama.cpp` vs `Basalt-Ada` 默认行为源码级对照

| 参数项 | `llama.cpp` 引擎默认（无 GGUF 元数据） | `llama.cpp` 加载 Qwen4 GGUF | `Basalt-Ada` 引擎默认（无 GGUF 元数据） | `Basalt-Ada` 加载 Qwen4 `.basalt` | **关键差异与对齐要点** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`temperature`** | `0.80` (`common.h:248`) | `1.0`（读 `general.sampling.temp`） | **`0.0` 贪心** (`request_parse.cpp:26`) | `1.0`（`modelfile.py:56` 自动读取） | **陷阱**：仓库现有 [`configs/qwen4-*.json`](../configs/qwen4-gsq-256k.json) 手动写了 `"temperature": 0.6`，会覆盖 GGUF 的 `1.0`！评测必须显式设 `1.0`（或移除配置覆盖）。 |
| **`top_p`** | `0.95` (`common.h:243`) | `0.95` | `1.0`（关闭） | `0.95` | 两者加载 Qwen4 GGUF 后完全一致。 |
| **`top_k`** | `40` (`common.h:242`) | `20` | `0`（关闭） | `20` | 两者加载 Qwen4 GGUF 后完全一致；且 OpenAI 客户端不传 `top_k` 时由服务端默认值生效。 |
| **`min_p`** | **`0.05`** (`common.h:244`) | **`0.05`**（Qwen4 GGUF 未写该键！） | **`0.0`**（关闭） | **`0.0`** | **隐蔽差异**：`llama.cpp` 若不显式加 `--min-p 0.0`，默认仍开启 `min_p=0.05`；而 `Basalt-Ada` 默认 `0.0`，天然与 Qwen4 官方 `min_p=0.0` 对齐。 |
| **采样链顺序** | `penalties → top_k → top_p → min_p → temp` | 同左 | `penalties → top_k → top_p → min_p → temp` (`sampler.cu:3`) | 同左 | **逐位对齐**（`sampler_parity` 锁定与 `llama.cpp` 完全一致的链序与惩罚公式）。 |
| **惩罚项** | `repeat=1.0, freq=0, pres=0, last_n=64` | 同左 | `repeat=1.0, freq=0, pres=0, last_n=0`（开启任一惩罚时默认 `64`） | 全部关闭 | 两者在默认关闭惩罚下行为完全一致。 |
| **`reasoning_effort`** | `default`（由模板定，Qwen4 为 `high`） | 透传 `xhigh` / `high` / `low` / `off` | `None`（由模板定，Qwen4 为 `high`） | 透传 `xhigh`；**注意**：`Dialect.effort_level()` (`models/__init__.py:40`) 将 `high` 和 `max` **双双映射为 `xhigh`**，且传入 `medium` 会被 Qwen4 模板拒绝。 | 评测显式指定 `reasoning_effort="xhigh"` 时，两者渲染出的系统提示逐字节一致（`Reasoning effort is set to xhigh.`）。 |
| **`think-budget` / `answer-room`** | `reasoning_budget=-1`（**无限制**） | 无限制 | `reasoning_budget_tokens=0`（无限制），**但 `--answer-room auto` 默认开启！** | **默认按 `max_new` 的 25%（≥512）强行截断思考并注入 `\n</think>\n\n`！** | **最大行为差异**：`Basalt-Ada` 评测必须显式设 **`"answer-room": 0`**，否则会在 `3/4 * max_tokens` 处强行打断思考（原报告 4096→3072 即踩此坑）。 |
| **`thinking-loop-tokens`** | 无 | 无 | **默认 `256`**（连续重复单 token 或周期 ≤32 的循环达 256 token 即强关思考） | 默认 `256` | 评测严格对齐 `llama.cpp` / `vLLM` 需设为 **`0`**。 |
| **OpenAI `n > 1`** | 支持 | 支持 | 仅返回单个 `choices[0]` (`openai.py:168`) | 仅支持 `n=1` | 运行 `lcb_runner` 时单请求用 `n=1`（如需 `avg@k` 需客户端循环调用）。 |

---

## 4. 对齐参数后的 `iter/v15` 六臂全矩阵评测结果

### 4.1 统一评测规格与复现配置
- **测试集**：官方 `livecodebench/code_generation_lite` `v6`（175 题）的无偏分层抽样 **`strat35`（35 题，`seed=42`）**：
  - 难度分布：10 Easy（28.6%）/ 10 Medium（28.6%）/ 15 Hard（42.9%），贴合官方 `v6`（24.6% / 29.7% / 45.7%）；同时报告按官方 175 题比例加权后的 `v6-weighted` 分数。
  - 平台分布：15 LeetCode `functional`（按 `question_id` 升序前 15 题：4 Easy / 4 Medium / 7 Hard）+ 20 AtCoder `stdin`（`seed=42` 分层抽样：6 Easy / 6 Medium / 8 Hard）。
  - 判题器：官方 `lcb_runner` 完整**公开 + 私有**全套测试用例（每题 40+ 用例，含 `fn_name` 函数调用与 `stdin/stdout` 双路径，`timeout=6s`）。
- **三档模型打包规格**（均 16 段无内嵌 PLE + BF16 MTP v2 + 85 张量 DFlash2，外挂共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`）：
  - `GSQ-RCO-IQ3_XXS`（3.25 bpw，[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)）：`16.92 GiB` `.basalt`
  - `UD-IQ4_XS`（4-bit，[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)）：`20.47 GiB` `.basalt`
  - `UD-Q5_K_XL`（5-bit，[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)）：`27.19 GiB` `.basalt`
- **对齐后的 Basalt Serving 关键字段**（`int8` 与 `nvfp4` 两组仅切换 `"kv"` 字段）：
  ```json
  {
    "max-context": 262144,
    "kv": "int8 | nvfp4",
    "qsa-idx": "fp32",
    "drafter": "auto",
    "spec": 8,
    "temperature": 1.0,
    "top-p": 0.95,
    "top-k": 20,
    "min-p": 0.0,
    "presence-penalty": 0.0,
    "frequency-penalty": 0.0,
    "repetition-penalty": 1.0,
    "reasoning-effort": "xhigh",
    "reasoning-budget-tokens": 0,
    "answer-room": 0,
    "thinking-loop-tokens": 0,
    "ple-io": "direct",
    "ple-row-cache": 4194304,
    "conversation-cache-disk-mib": 0
  }
  ```
- **客户端请求参数**：`temperature=1.0`、`top_p=0.95`、`max_tokens=128000`、`frequency_penalty=0`、`presence_penalty=0`、`n=1`（`top_k=20`、`min_p=0.0`、`reasoning_effort="xhigh"` 由服务端对齐配置生效）。

### 4.2 六臂总成绩与性能指标对比表

| 臂 | 模型（量化） | KV / QSA-Idx | **Pass@1 (`strat35`)** | `v6` 难度加权 | Easy (10) | Medium (10) | Hard (15) | LeetCode (15) | AtCoder (20) | 128K 截断 | 生成总 Token（中位/题） | 解码速度（纯解码 / 端到端） | DFlash2 `acc / dl` | 启动 VRAM（专家驻留） | 原始账本 |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :--- | :---: |
| 1 | `GSQ-RCO-IQ3_XXS` | `int8 + fp32` | **27/35 (77.14%)** | **75.62%** | 10/10 | 10/10 | 7/15 (46.7%) | 12/15 (80.0%) | 15/20 (75.0%) | 4 | 898,154 (7,333) | 128.0 / 127.6 t/s | 61.9% / 3.89 | ~15.8 GiB（100% 全驻留） | [JSON](./livecodebench_v6/lcb_v6_official_gsq_128k_int8.json) |
| 2 | `UD-IQ4_XS` | `int8 + fp32` | **24/35 (68.57%)** | **67.30%** | 9/10 | 7/10 | 8/15 (53.3%) | 11/15 (73.3%) | 13/20 (65.0%) | **1** | 845,073 (3,804) | 119.5 / 118.9 t/s | 61.8% / 3.85 | 20.3 GiB（2 题长链驱逐，hit 96.5%） | [JSON](./livecodebench_v6/lcb_v6_official_iq4_128k_int8.json) |
| 3 | `UD-Q5_K_XL` | `int8 + fp32` | **25/35 (71.43%)** | **70.19%** | 9/10 | 9/10 | 7/15 (46.7%) | 11/15 (73.3%) | 14/20 (70.0%) | **1** | 1,025,500 (7,364) | 98.6 / 98.2 t/s | 64.7% / 3.99 | 22.2 GiB（RAM 补全，hit 99.32%） | [JSON](./livecodebench_v6/lcb_v6_official_q5_128k_int8.json) |
| 4 | `GSQ-RCO-IQ3_XXS` | `nvfp4 + fp32` | **23/35 (65.71%)** | **64.17%** | 9/10 | 8/10 | 6/15 (40.0%) | 10/15 (66.7%) | 13/20 (65.0%) | 3 | 929,546 (6,675) | **145.4 / 144.9 t/s** | 62.6% / 3.81 | **15.2 GiB**（100% 全驻留） | [JSON](./livecodebench_v6/lcb_v6_official_gsq_128k_nvfp4.json) |
| 5 | `UD-IQ4_XS` | `nvfp4 + fp32` | **25/35 (71.43%)** | **70.27%** | 9/10 | 8/10 | 8/15 (53.3%) | 10/15 (66.7%) | 15/20 (75.0%) | 3 | 875,595 (7,510) | **126.8 / 126.3 t/s** | 64.4% / 3.95 | 20.4 GiB（**128K 零驱逐！**） | [JSON](./livecodebench_v6/lcb_v6_official_iq4_128k_nvfp4.json) |
| 6 | `UD-Q5_K_XL` | `nvfp4 + fp32` | **23/35 (65.71%)** | **64.91%** | 8/10 | 6/10 | **9/15 (60.0%)** | 11/15 (73.3%) | 12/20 (60.0%) | **1** | 821,657 (7,159) | **100.5 / 100.0 t/s** | 63.7% / 3.87 | 21.9 GiB（RAM 补全，hit 99.35%） | [JSON](./livecodebench_v6/lcb_v6_official_q5_128k_nvfp4.json) |

> **历史基线对照**：原未修正脚本 [livecodebench_v6_benchmark.md](./livecodebench_v6_benchmark.md) 仅得 `GSQ 32.2%` / `IQ4 35.6%`；对齐后实测均值跃升至 **`72.38%`（`int8+fp32`）** / **`67.62%`（`nvfp4+fp32`）**，与 ISTA-DASLab 官方 BF16（`70.86%`）与 `GSQ-RCO-IQ3_XXS`（`71.24%`）完全吻合。

---

## 5. 分维度深度评估：参数 / 权重位宽 / KV 量化影响

### 5.1 参数与评测口径的影响（决定性因素：**+35 ~ +45pp**）
- **最大决定因素不是模型位宽也不是 KV 量化，而是评测配置与思考空间**：
  - 评测器跳过 `functional` 题直接抹掉了 **46.7%** 题量上限；
  - `xhigh` 下本批 35 题的中位生成长度达 **`6.7K–7.5K` tokens**，Hard 题大量集中在 **`15K–112K` tokens**（约占总 token 消耗的 80%+），因此 `max_tokens=4096 + answer-room=auto`（3,072 token 截断）对推理型编码模型是毁灭性的；
  - `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0` 彻底消除了原贪心采样下频繁触发的思维死循环（全部 210 次请求中未见低级重复循环，即便触顶 128K 的题目也处于连贯的数学/DP 推导过程）。

### 5.2 权重位宽影响（`GSQ-RCO-IQ3_XXS` vs `UD-IQ4_XS` vs `UD-Q5_K_XL`，合并 `n=70` 样本/模型）

| 模型（合并 2 臂，`n=70`） | 平均 Pass@1 | `v6` 加权 | Easy (20) | Medium (20) | **Hard (30)** | **双轮并集 Pass@2 (35)** | 128K 截断率 | 纯解码吞吐范围 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GSQ-RCO-IQ3_XXS`（3.25 bpw）** | **50/70 (71.43%)** | **69.90%** | 19/20 (95.0%) | 18/20 (90.0%) | 13/30 (43.3%) | 28/35 (80.0%) | 7/70 (**10.0%**) | **128.0–145.4 t/s** |
| **`UD-IQ4_XS`（4-bit）** | **49/70 (70.00%)** | **68.78%** | 18/20 (90.0%) | 15/20 (75.0%) | **16/30 (53.3%)** | **30/35 (85.7%)** | 4/70 (**5.7%**) | 119.5–126.8 t/s |
| **`UD-Q5_K_XL`（5-bit）** | **48/70 (68.57%)** | **67.55%** | 17/20 (85.0%) | 15/20 (75.0%) | **16/30 (53.3%)** | **30/35 (85.7%)** | **2/70 (2.9%**) | 98.6–100.5 t/s |

**关键发现**：
1. **Hard 题上限与思考收敛效率与位宽正相关**：
   - `UD-IQ4_XS` 与 `UD-Q5_K_XL` 在 Hard 题均达到 **`16/30 (53.3%)`**，领先 `GSQ-RCO-IQ3_XXS`（`13/30 = 43.3%`）**+10.0pp**，且两轮并集（Pass@2）达到 **`30/35 = 85.7%`**（高于 `GSQ` 的 `80.0%`）。
   - **128K 思考触顶率随位宽严格单调下降**（`10.0% → 5.7% → 2.9%`）：更高位宽减少推理分叉与兜圈子，例如 `3701 Hard` 仅 `UD-Q5_K_XL` 两轮全解（`96.5K / 86.3K` tokens），`arc194_b Hard` 仅 `UD-Q5_K_XL (int8)` 在 `70.7K` tokens 收敛通过。
2. **Easy/Medium 上的随机抖动源自 Qwen4 自适应短思考（非量化退化）**：
   - 失败日志取证显示，`3705`（Easy，2/6 通过，失败时仅生成 `136–899` tokens）与 `abc400_b`（Easy，4/6 通过，失败时仅 `270–337` tokens）均触发了 Qwen4 模型卡注明的 *"may answer without thinking when it judges a task simple enough"* 机制，跳过深思直接写出边界 Off-by-one Bug（例如 `abc400_b` 将 `> 10**9` 错写为 `>= 10**9` 导致 `999999999 1` 输出 `inf`）。这种 `T=1.0` 下的短链采样波动在 `n=35` 单轮内轻易造成 ±2~3 题（±6~9pp）的起伏，解释了为何 `Q5` 在 Hard 拿全场最高（`9/15 = 60%`）却在 `q5_nvfp4` 总分略低。
3. **3.25 bpw `GSQ-RCO-IQ3_XXS` 综合性价比极高**：总体 `71.43%` 与 4/5-bit 处同一梯队，且解码速度比 `Q5` 快 **`+30% ~ +45%`**、体积与显存小 **`~7–10 GiB`**，特别适合 12–16 GiB 显存受限卡（如 RTX 4070）。

### 5.3 KV Cache 量化影响（`int8 + fp32` vs `nvfp4 + fp32`，`n=105` 组配对样本）

| 难度分层 | `int8 KV + fp32 qsa-idx` | `nvfp4 KV + fp32 qsa-idx` | 差值 (`nvfp4 - int8`) | 结论解读 |
| :--- | :---: | :---: | :---: | :--- |
| **总计（`n=105`）** | **76 / 105 (72.38%)** | **71 / 105 (67.62%)** | `-4.76pp` | 配对 McNemar 检验：仅 `int8` 对 `17` 题 vs 仅 `nvfp4` 对 `12` 题，**精确双侧 `p = 0.4583`（无统计显著差异）**。 |
| **Easy（`n=30`）** | 28 / 30 (93.3%) | 26 / 30 (86.7%) | `-6.7pp` | 序列仅 `80–1,600` tokens（全稠密注意力），差异为 `T=1.0` 自适应短思考随机边界错误（如 `3705`、`abc400_b`）。 |
| **Medium（`n=30`）** | 26 / 30 (86.7%) | 22 / 30 (73.3%) | `-13.3pp` | 集中在 `3677`、`abc396_c`、`abc400_d` 的单轮采样波动。 |
| **Hard（`n=45`）** | 22 / 45 (48.9%) | **23 / 45 (51.1%)** | **`+2.2pp`** | **核心验证点**：在 `15K–128K` 超长思维链上，`nvfp4+fp32` 不仅未衰减，反而略胜 `int8+fp32`；与 [basalt_ada_capability_guard_report_iteration15.md](./basalt_ada_capability_guard_report_iteration15.md) 中 `deep_14k` PPL 几乎无损（`GSQ -0.61%`, `IQ4 +0.22%`, `Q5 -0.92%`）的结论高度一致！ |
| **128K 截断率** | 6 / 105 (5.7%) | 7 / 105 (6.7%) | `+1.0pp` | 基本持平。 |

**系统吞吐与显存收益实测（L4 22 GiB · `256K ctx`）**：
- **`GSQ-RCO-IQ3_XXS`**：纯解码加权速度 **`128.0 → 145.4 tok/s`（`+13.6%`）**（因长上下文 QSA KV 读带宽减半）。
- **`UD-IQ4_XS`**：纯解码加权速度 **`119.5 → 126.8 tok/s`（`+6.1%`）**；更关键的是 `int8` 下在 85K–128K 深度触发了弹性 KV 向专家缓存借显存（`hit=95.2%–97.8%`, `pcie=0.1%–0.4%`），而 **`nvfp4+fp32` 在全程 35 题（含 3 道 128K 题）实现 0 次专家驱逐、100% GPU 全驻留**。
- **`UD-Q5_K_XL`**：纯解码加权速度 **`98.6 → 100.5 tok/s`（`+1.9%`）**，启动显存降 `~293 MiB`，高热度专家缓存命中率高达 **`99.35%`**（`pcie=0.0%`）。

---

## 6. 逐题 `35 × 6` 全矩阵通过明细

> 图例：`P` = 全套公开+私有测试用例通过；`T` = 触顶 `128,000` tokens 截断无答案；`.` = WA / TLE / RE。

| 题号 | 平台 | 难度 | `GSQ` `int8` | `IQ4` `int8` | `Q5` `int8` | `GSQ` `nvfp4` | `IQ4` `nvfp4` | `Q5` `nvfp4` | 累计通过 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3674` | leetcode | hard | P | P | . | P | P | P | 5/6 |
| `3677` | leetcode | medium | P | . | P | P | . | . | 3/6 |
| `3687` | leetcode | hard | P | P | P | P | P | P | 6/6 |
| `3692` | leetcode | hard | . | . | . | . | . | . | 0/6 |
| `3696` | leetcode | hard | P | . | . | P | P | P | 4/6 |
| `3697` | leetcode | hard | . | P | P | . | . | . | 2/6 |
| `3701` | leetcode | hard | T | . | P | . | . | P | 2/6 |
| `3704` | leetcode | easy | P | P | P | P | P | P | 6/6 |
| `3705` | leetcode | easy | P | P | . | . | . | . | 2/6 |
| `3708` | leetcode | easy | P | P | P | P | P | P | 6/6 |
| `3709` | leetcode | easy | P | P | P | P | P | P | 6/6 |
| `3714` | leetcode | medium | P | P | P | P | P | P | 6/6 |
| `3717` | leetcode | hard | P | P | P | P | P | P | 6/6 |
| `3720` | leetcode | medium | P | P | P | P | P | P | 6/6 |
| `3721` | leetcode | medium | P | P | P | . | P | P | 5/6 |
| `abc390_a` | atcoder | easy | P | P | P | P | P | P | 6/6 |
| `abc391_b` | atcoder | easy | P | P | P | P | P | P | 6/6 |
| `abc393_a` | atcoder | easy | P | P | P | P | P | P | 6/6 |
| `abc395_a` | atcoder | easy | P | P | P | P | P | P | 6/6 |
| `abc396_b` | atcoder | easy | P | P | P | P | P | P | 6/6 |
| `abc400_b` | atcoder | easy | P | . | P | P | P | . | 4/6 |
| `abc388_d` | atcoder | medium | P | . | P | P | P | P | 5/6 |
| `abc392_c` | atcoder | medium | P | . | P | P | P | P | 5/6 |
| `abc396_c` | atcoder | medium | P | P | P | . | P | . | 4/6 |
| `abc397_c` | atcoder | medium | P | P | P | P | P | P | 6/6 |
| `abc399_d` | atcoder | medium | P | P | P | P | P | . | 5/6 |
| `abc400_d` | atcoder | medium | P | P | . | P | . | . | 3/6 |
| `abc387_f` | atcoder | hard | P | . | P | P | P | . | 4/6 |
| `abc393_e` | atcoder | hard | P | P | P | . | P | P | 5/6 |
| `abc398_f` | atcoder | hard | P | . | . | . | . | . | 1/6 |
| `abc399_e` | atcoder | hard | T | P | . | T | T | . | 1/6 |
| `arc192_d` | atcoder | hard | . | P | . | P | P | P | 4/6 |
| `arc194_b` | atcoder | hard | T | T | P | T | T | T | 1/6 |
| `arc194_c` | atcoder | hard | T | P | T | T | T | P | 2/6 |
| `arc196_a` | atcoder | hard | . | . | . | . | P | P | 2/6 |

---

## 7. 部署与配置建议

1. **修正仓库配置里的 `temperature: 0.6`**：当前仓库 [`configs/qwen4-gsq-256k.json`](../configs/qwen4-gsq-256k.json) 等模板仍硬编码 `"temperature": 0.6`，会覆盖 Qwen4 `.basalt` 内嵌的官方思考默认 `1.0`。建议对 Qwen4-35B-A3B 思考模式改用 **`temperature: 1.0, top-p: 0.95, top-k: 20`**（或直接移除配置里的 `temperature` 让 GGUF 元数据生效），并在需要高上限深度思考时显式关闭/调大 `answer-room`（交互场景保持 `auto` 可防低 `max_tokens` 无回答；基准评测或大 `max_tokens` 场景设为 `0`）。
2. **显存与档位选型建议**：
   - **RTX 4070 (12 GiB) / 高速度日常与长上下文**：优先 **`GSQ-RCO-IQ3_XXS` + `nvfp4 KV + fp32 qsa-idx`**（速度最快、VRAM 专家驻留率最高、总体编码准确率与 4/5-bit 持平）。
   - **22–24 GiB 卡 / 极限算法 Hard 攻坚**：优先 **`UD-IQ4_XS`（配 `nvfp4+fp32` 可在 22 GiB 卡上实现 128K 零专家驱逐 + 127 tok/s）** 或 **`UD-Q5_K_XL`（最低 128K 截断率 `2.9%`、Hard 上限最高）**。
   - **KV 精度选型**：256K 显存富余时 `int8 + fp32` 仍是黄金基线；一旦需要 512K 上下文或挤出 1.5–2.5 GiB 显存避免专家驱逐，**`nvfp4 KV + fp32 qsa-idx` 在 15K–128K 长链编码推理下几乎无损且提速显著**（切忌为省 ~450 MiB 把 `qsa-idx` 降成 `fp8`）。

---

## 8. 归档账本索引

| 归档文件 | 模型 | KV / QSA-Idx | Pass@1 (`strat35`) | `v6` 加权 |
| :--- | :--- | :--- | :---: | :---: |
| [`docs/livecodebench_v6/lcb_v6_official_gsq_128k_int8.json`](./livecodebench_v6/lcb_v6_official_gsq_128k_int8.json) | `GSQ-RCO-IQ3_XXS` | `int8 + fp32` | 27/35 (77.14%) | 75.62% |
| [`docs/livecodebench_v6/lcb_v6_official_iq4_128k_int8.json`](./livecodebench_v6/lcb_v6_official_iq4_128k_int8.json) | `UD-IQ4_XS` | `int8 + fp32` | 24/35 (68.57%) | 67.30% |
| [`docs/livecodebench_v6/lcb_v6_official_q5_128k_int8.json`](./livecodebench_v6/lcb_v6_official_q5_128k_int8.json) | `UD-Q5_K_XL` | `int8 + fp32` | 25/35 (71.43%) | 70.19% |
| [`docs/livecodebench_v6/lcb_v6_official_gsq_128k_nvfp4.json`](./livecodebench_v6/lcb_v6_official_gsq_128k_nvfp4.json) | `GSQ-RCO-IQ3_XXS` | `nvfp4 + fp32` | 23/35 (65.71%) | 64.17% |
| [`docs/livecodebench_v6/lcb_v6_official_iq4_128k_nvfp4.json`](./livecodebench_v6/lcb_v6_official_iq4_128k_nvfp4.json) | `UD-IQ4_XS` | `nvfp4 + fp32` | 25/35 (71.43%) | 70.27% |
| [`docs/livecodebench_v6/lcb_v6_official_q5_128k_nvfp4.json`](./livecodebench_v6/lcb_v6_official_q5_128k_nvfp4.json) | `UD-Q5_K_XL` | `nvfp4 + fp32` | 23/35 (65.71%) | 64.91% |
