# Qwen4-35B-A3B 多量化五层算子快路径覆盖矩阵（源码直出）

> 本文件由 `Basalt-Ada/tools/audit_pack_fastpaths.py --emit-matrix-md` 从内层 C++/CUDA 源码（`dec_moe.cuh`、`dense_tc.cu`、`native_mmvq.cu`、`moe_fused_iq.cu`、`native_head.cpp`/`record_head.cpp`、`ngram.cpp`）自动解析生成；请勿手改表格。

## 1. 五层核心子系统快路径总表（`sm_89` RTX 4070 · `2048×512` · `NE=256`）

| 子系统层级 | 源码真值位置 | 已编译快路径格式白名单 | 特殊约束 / 未命中行为 |
| :--- | :--- | :--- | :--- |
| **1. 稠密投影、共享专家与 Indexer (`dense_tc` / `sh_hi_`)** | `qwen4exp/kernels/dense_tc.cu` · `shared_expert.cu` · `decode/layer.cpp` | `attn_*`/`ssm_out`: `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`（**9** 种）+ 常驻 `BF16`；`ffn_*_shexp`: `sm_89` 默认全走侧流 `sh_hi_` `native_mmvq`（支持全部 **17** 种量化格式：上述 9 种 + `IQ1_M`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_XXS`, `Q4_0`, `Q5_0`, `Q5_1`；显式 `BASALT_SH_DTC=1` 时前 9 种可切 `dense_tc`）；`indexer.{q,k}_proj`: **仅限 `BF16`** | `ffn_*_shexp.weight` **严禁 `BF16` / `Q2_K`**（`sform_of`/`native_of` 拒绝非 `native_mmvq_supported` 格式）；`indexer.{q,k}_proj.weight` **严禁量化**；`dense_tc` 须 4B 对齐 |
| **2. MoE Decode 融合胶水 (`dec_moe_glue`)** | `qwen4exp/kernels/dec_moe.cuh` (`DM_PAIRS` / `DM_MIX`) | **72** 组同构 `(Gate=Up, Down)` 二元组（见下表）+ **5** 组异构 `Gate!=Up` 三元组 `(Q4_K, Q5_K -> Q4_K)`, `(Q4_K, Q5_K -> Q5_K)`, `(Q5_K, Q4_K -> Q4_K)`, `(Q5_K, Q4_K -> Q5_K)`, `(IQ2_S, IQ2_XXS -> Q2_0)` | `dm_formats_built()` 返回 `false`，静默退回非融合分步路由（每窗多出 80 次启动与跨流事件同步） |
| **3. MoE Prefill 融合核 (`moe_fused_iq`)** | `qwen4exp/prefill/moe_fused_iq.cu` | `v2_kernel` (`cp.async`, Gate/Up 与 Down 独立按 `OR` 准入): Gate/Up `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`，Down 同集合（需 `n_ff % 256 == 0`）+ `IQ4_NL`, `Q2_0`；`native_kernel`: 同构增加 `IQ4_XS` 及异构 `FUSED_MIX` `(IQ2_S, IQ2_XXS)`；其余 `K-quants` 走 `MMQ point_group` | 非 `v2`/`native` 组合自动回退至原位 48 项指针表 `MMQ point_group`（功能无损，但 `IQ2/IQ3` 漏配会损失 `v2` 吞吐） |
| **4. 词表验证头 (`vhead` 1..16 列)** | `decode/native_head.cpp` · `verify/record_head.cpp` | **单拍 `1..16` 列**: `Q6_K`（`q6k_vhead` INT8 TC 粗筛 + 精确重打分 / `q6k_head_mmvq`）；**双拍 `2×8` 列专用核**: `Q5_K`, `Q8_0`（`q80p_vhead` 位平面 / `q5k_head_mmvq`）+ `head_i8`（`i8p_vhead` W8A8 位平面 + `>8` 列 `i8_gemm_ada`） | `NativeHead` 仅接受 `native_mmvq_supported` 的 **17 种量化格式**（**`output.weight` 不支持 `BF16`**）；其余量化格式退回通用双拍 `native_mmvq` |
| **5. 外部共享 Engram 表 (`PleTable`)** | `qwen4exp/kernels/ngram.cpp` (`PleTable::open`) | 支持 `BF16`, `IQ4_NL`, `Q5_0`, `Q5_1`, `Q8_0`（共 **5** 种）；生产主力为共享 `Q8_0`（`136 B/row`，`--ple-io direct` `4M` 行缓存 ≈ `544 MiB`） | `--no-ple` 主干包（`ple.embedded=false`）须挂载同源 `--ple-model`（审计时亦须显式传入 `--ple-model`） |

## 2. `DM_PAIRS` 40 层 `dec_moe_glue` 已编译 `(Gate/Up -> Down)` 二元组明细

| `Gate / Up` 量化类型 | 支持的 `Down` (`n_ff = 512`) 量化类型集合 |
| :--- | :--- |
| **`IQ1_M`** | `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_0`, `Q5_0` |
| **`IQ1_S`** | `IQ2_S`, `IQ2_XXS` |
| **`IQ2_S`** | `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q5_0`, `Q5_1` |
| **`IQ2_XS`** | `IQ2_S`, `IQ2_XS`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q5_0` |
| **`IQ2_XXS`** | `IQ1_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q5_0` |
| **`IQ3_S`** | `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q5_0`, `Q5_1`, `Q8_0` |
| **`IQ3_XXS`** | `IQ2_XS`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q5_0`, `Q5_1` |
| **`IQ4_XS`** | `IQ4_NL`, `Q2_0`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0` |
| **`NVFP4`** | `NVFP4` |
| **`Q2_0`** | `IQ4_NL`, `Q2_0`, `Q5_0` |
| **`Q4_K`** | `Q4_K`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0` |
| **`Q5_K`** | `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` |
| **`Q6_K`** | `Q6_K`, `Q8_0` |
| **`Q8_0`** | `Q8_0` |

## 3. 新量化包入库前必跑审计命令

```bash
python3 Basalt-Ada/tools/audit_pack_fastpaths.py /mnt/storage/doot/models/basalt/NewPack.basalt \
  --ple-model /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf --strict
```
