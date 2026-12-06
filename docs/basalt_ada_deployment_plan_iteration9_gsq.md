# Basalt-Ada Iteration 9-GSQ (`iter/v9-gsq`) — 解锁 GSQ-RCO `DEC_MOE` 专项部署与验证方案

## 1. 分支隔离策略与背景

`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`（含 `IQ2_S`、`Q2_K_XL`、`IQ3_XXS`、`IQ3_S` 四档，`n_embd = 2048, n_ff = 512, n_expert = 256, k = 8`）采用逐层异构 RCO i-quant 专家分配：40 个主干层共涉及 **7 种 Gate/Up 类型**（`16=IQ2_XXS, 17=IQ2_XS, 18=IQ3_XXS, 19=IQ1_S, 21=IQ3_S, 22=IQ2_S, 29=IQ1_M`）与 **6 种 Down 类型**（`16, 17, 18, 19, 21, 22`），合计 **27 组唯一 `(TG, TD)` 配对**（外加 `blk.40` MTP 层的 `(12, 12)` `Q4_K -> Q4_K`）。

为保持 `iter/v9` 已验证收口基线冻结、且不占用预留给 `hc8_gr.cu` 三阶段共享内存分块重构的 `iter/v10`，本专项在内外双仓库同步采用独立版本分支 **`iter/v9-gsq`**：

- 外层脚本仓 `D0ot/basalt-ada-4070-scripts`：`iter/v9-gsq`
- 内层引擎仓 `D0ot/Basalt-Ada`：`iter/v9-gsq`（补丁 `0001`–`0014`）
- 隔离构建目录：`Basalt-Ada/build-v9-gsq/`（通过 `./build-basalt.sh v9-gsq` 自动解析，零 CMake 侵入）

## 2. 底层算子审计与修改清单（`patch/0014`）

所有新增路径**零算术改动**，100% 复用 `iq_kernels.cu` 与 `gu2.cuh` 既有 `Split<T>` / `Fmt2<T>` 核函数，与 `native_expert_grouped` 严格逐比特等价（`relaxed-drafting = 0.0`）：

1. **`src/kernels/cuda/gu2.cuh`**：
   - 在 `gu2::table_grid<TY>()` 补齐 `TY == 19`（`IQ1_S` -> `iq1s_grid_gpu`），与既有 `Fmt2<19>`、`stage_grid<19>` 及 `kGu2<19>` 完整闭环。
2. **`src/models/qwen4exp/kernels/dec_moe.cuh`**：
   - `DM_GU_FMTS` 补齐 `X(19)`（`IQ1_S`）；
   - `DM_D_FMTS` 补齐 256 元素分块的 6 种 i-quant Down 格式 `X(16) X(17) X(18) X(19) X(21) X(22)`（`n_ff = 512` 恰为 `2 x 256` 整块，`dm_down_rows<TD>() = 8` 走通用 `row_dot_multi` 分支）；
   - `DM_PAIRS` 精确注册 GSQ-RCO 四档模型出现的全部 **27 组 `(TG, TD)` 配对**，避免冗余笛卡尔积膨胀 `dec_moe_peer_*.cu` 四个持久化编译单元的 `ptxas` 编译耗时。
3. **`src/models/qwen4exp/kernels/dec_moe_host.cuh`**：
   - `dec_moe_glue_ok()` 与 `dec_moe_glue()` 补齐 `gu_type == 19`（走 `dm_glue_gu_kernel<19>` 双行 `gu2` 路径）与 `gu_type == 29`（`IQ1_M` 56B 块无 `gu2` 双行特化，走 `dm_glue_gu1_kernel<29>`）；
   - 在 `dec_moe_glue_ok()` 与 `dec_moe_formats_ok()` 对 `DM_D_FMTS` 增加 `n_ff % Fmt<T>::qk == 0` 整除守卫，确保 `n_ff = 512` 放行而 `n_ff = 640`（`640 % 256 != 0`）安全拒绝。
4. **`tests/models/qwen4exp/kernels/dec_moe_parity.cpp`**：
   - 修复合成权重 `kq_fix_scales` 对 `IQ1_S (50B)`、`IQ2_XS (74B)` 及 `IQ1_M (56B, byte 55 高半字节指数位)` 的合法有限 `fp16` 缩放初始化，并在每层测试末尾释放设备与映射页内存；
   - 新增 `dec_moe_parity --gsq [layer,...] [--bench]` 合成门禁模式，按 `H=2048, FF=512, NE=256, KK=8` 一次性遍历全部 27 组 `(TG, TD)` 配对（额外覆盖 `gu2=true` 下 `KC=64` 的 `dm_experts` 路径）。

## 3. 工作站一键编译、门禁验证与模型转换命令

### 3.1 拉取分支、隔离编译与运行 27 组逐比特门禁

```bash
cd /home/doot/repo/basalt-ada

# 1. 双仓切至 iter/v9-gsq
git fetch origin && git checkout iter/v9-gsq && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v9-gsq && git pull --ff-only

# 2. 隔离编译到 Basalt-Ada/build-v9-gsq/（不覆盖默认 bin/ 可加 --no-activate）
./build-basalt.sh v9-gsq --testing

# 3. 运行 27 组 GSQ-RCO 逐比特门禁 + 回归门禁
./tests/test-iter9-gsq.sh
```

### 3.2 转换 GSQ-RCO GGUF 为 `.basalt` 包并实测（含 `--compat-bf16`）

GSQ-RCO 主干超连接 `hc_*` 为 `Q8_0`，转换时需加 `--compat-bf16`（若希望同时嫁接现有 Unsloth 包中的 5 层 `DFlash2` 草稿器，可附加 `--sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt`；若对齐 ISTA-DASLab 官方评测基准，则使用仓库自带 `blk.40` MTP 与 `Qwen4-35B-A3B-GSQ-RCO-ngram-BF16.gguf`）：

```bash
Basalt-Ada/.venv/bin/python Basalt-Ada/tools/convert/convert.py \
  --compat-bf16 \
  /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  /path/to/Qwen4-35B-A3B-GSQ-RCO-ngram-BF16.gguf \
  -o /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt

# 对真实 GGUF 与转换后的 .basalt 包执行完整逐比特校验 + seed=42 无损跑分
./tests/test-iter9-gsq.sh \
  --gguf /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --pack /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt
```
