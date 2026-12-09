# LiveCodeBench v6 基准报告（Qwen4-35B-A3B · 两档量化对比）

> [!WARNING]
> **历史勘误说明**：本报告保留作为归因基线快照。经源码与引擎日志取证，本文 `32.2% / 35.6%` 得分系评测脚本跳过全部 42 道 LeetCode `functional` 题、`max_tokens=4096` + `answer-room="auto"`（3,072 token 强截断思考）以及 `temperature=0.0` 贪心采样叠加导致的假性低分。完整诊断、参数对齐与六臂官方 LiveCodeBench `v6`（`GSQ-RCO-IQ3_XXS` / `UD-IQ4_XS` / `UD-Q5_K_XL` × `int8+fp32` / `nvfp4+fp32`，实测 `68.6%–77.1%`）评测报告请参阅 **[basalt_ada_livecodebench_v6_eval_report_iteration15.md](./basalt_ada_livecodebench_v6_eval_report_iteration15.md)**。

> 生成时间：2026-12-08
> 环境：NVIDIA L4（sm_89，22 GiB VRAM）· 无 AVX-512（专家核回退 AVX-2）· CUDA 13.0（本地 `/usr/local/cuda`）+ gcc-13 · Basalt-Ada `iter/v15`（`build-v15`）

## 1. 目的

对比 **Qwen4-35B-A3B** 的两档本地量化包在 **LiveCodeBench v6** 上的 pass@1：

| 量化 | 来源 | 打包后 `.basalt` |
| --- | --- | --- |
| `UD-IQ4_XS`（4-bit xs） | `unsloth/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-UD-IQ4_XS.basalt`（20.47 GiB，16 段） |
| `GSQ-RCO-IQ3_XXS`（3-bit xxs） | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`（16.92 GiB，16 段） |

## 2. 权重来源（HuggingFace）

| # | 组件 | 仓库 / 文件 | 大小 |
| --- | --- | --- | --- |
| 1 | 4-bit xs 主干（shard1） | `unsloth/Qwen4-35B-A3B-GGUF` → `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 19.11 GiB |
| 2 | 3-bit xxs 主干 | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` → `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 14.47 GiB |
| 3 | 8-bit ngram 表 | `ISTA-DASLab/…` → `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 20.27 GiB |
| 4 | MTP v2（BF16） | `unsloth/…` → `MTP/mtp-Qwen4-35B-A3B-BF16.gguf` | 3.51 GiB |
| 5 | DFlash2 | `RadixArk/Qwen4-35B-A3B-Dflash2`（`model.safetensors` + `config.json`） | 790 MB |

## 3. 打包流程

纯净主干（无内嵌 PLE，外挂共享 `ngram-Q8_0.gguf` 作 `ple-model`）：

```bash
python3 tools/convert/convert.py \
  --gguf <shard1.gguf> \
  --mtp-source /content/models/gguf/unsloth/MTP/mtp-Qwen4-35B-A3B-BF16.gguf \
  --no-ple --no-vision --compat-bf16 \
  --out <MODEL>.basalt --name "..." --force

python3 tools/convert/convert.py \
  --into <MODEL>.basalt \
  --dflash2 /content/models/gguf/radixark \
  --undo-dir /content/models/undo/undo_<NAME>_dflash2
```

结果：两包均为 **16 段**（`tokenizer/*`×5 + `dense`/`dense.index` + `experts`/`experts.layout` + `gguf` + `mtp/*`×3 + `hc8` + `meta` + `dflash2/data`），85 个 dflash2 张量（514.9 MiB），与 `docs/basalt_ada_implementation_report_iteration14.md` 记录的规格逐字节一致。

## 4. 基准配置

- **KV / 索引**：`kv=int8` + `qsa-idx=fp32`（显式）。
- **思考等级**：`reasoning-effort=xhigh`（最高），请求体同步 `"reasoning_effort": "xhigh"`。
- **磁盘层**：`conversation-cache-disk-mib=0`（关闭 KV cache 落盘，避免 `.bcs` 写入噪声；服务日志 `disk-cache=0MiB`）。
- **采样**：greedy（`temperature=0.0, top_p=1.0`），`max_tokens=4096`。
- **数据集**：`drproduck/livecodebench-v6`（1055 题：322 easy / 383 medium / 350 hard），取分层抽样 **90 题（30/30/30，seed 42）**。
- **评估**：生成代码 → 提取最后一个 ```python 代码块 → 逐公开测试用例 `stdin→stdout` 执行比对，pass@1 = 全部公开用例通过。

## 5. 结果

| 模型（量化） | easy | medium | hard | **总计 pass@1** | 耗时 | 平均/题 |
| --- | --- | --- | --- | --- | --- | --- |
| `GSQ-RCO-IQ3_XXS`（3-bit） | 18/30 = **60.0%** | 7/30 = **23.3%** | 4/30 = **13.3%** | **29/90 = 32.2%** | 1269.7s | 14.1s |
| `UD-IQ4_XS`（4-bit） | 18/30 = **60.0%** | 9/30 = **30.0%** | 5/30 = **16.7%** | **32/90 = 35.6%** | 1410.2s | 15.7s |

**结论**：`UD-IQ4_XS`（4-bit）整体略优，**+3.33pp**（32.2% → 35.6%），领先集中在 medium（+6.7pp）与 hard（+3.3pp）；easy 持平。符合"更高位宽 → 更高精度"的预期。

## 6. 关键说明与局限

1. **评估口径为保守下界**：仅用「公开测试用例 + 精确字符串匹配」，未使用官方私有测试用例与 checker；"任意合法答案"类题目（如"输出任一不等于 A+B 的数字"）会被误判为错，实际 pass@1 会高于此值。
2. **抽样而非全量**：90/1055 题（分层抽样 seed 42），非完整 1055 题。
3. **仅 pass@1**：greedy 单次采样，未做 pass@k。
4. **硬件与文档目标机不同**：本机为 L4（22 GiB）+ 无 AVX-512 CPU（专家核回退 AVX-2），绝对吞吐与 RTX 4070 / Ryzen 9950X 目标工作站不可直接对比；但两模型在同一硬件、同一配置下背靠背，**相对对比有效**。

## 7. 产物位置

- 打包模型：`/content/models/basalt/{Qwen4-35B-A3B-UD-IQ4_XS,Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS}.basalt`
- 配置：`/content/models/config-{iq4,gsq}.json`（iq4→8082，gsq→8083）
- 基准脚本：`/content/models/bench-lcb.py`
- 数据集（精简公开用例）：`/content/models/lcb_v6_public.jsonl`（1055 题）、`lcb_v6_sample90.jsonl`（90 题抽样）
- 逐题结果：`/content/models/results-{iq4,gsq}.jsonl`
