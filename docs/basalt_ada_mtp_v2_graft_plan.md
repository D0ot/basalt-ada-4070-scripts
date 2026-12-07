# Basalt-Ada Qwen4-35B-A3B MTP v2 原位原子嫁接与 A/B 评测实施手册

本手册面向本地 Agent（`agy`）与维护者，定义如何以 **1 份官方 `BF16` 独立 MTP v2 权重（`3.76 GB`）** 在 **不重跑 40 GB 全量打包、不触碰 40 层主干 / `Q8_0` Engram / `DFlash2` 段** 的前提下，3~5 秒原位升级本地全部 3 套 `.basalt` 模型包（`GSQ-RCO-IQ3_XXS`、`UD-IQ4_XS`、`UD-Q5_K_XL`），并产出严谨的 MTP v1 vs MTP v2 单流与双并发（`parallel=2`）A/B 实测报告。

## 1. 架构原理与本地 MTP 头离线量化明细

### 1.1 为什么不能对 `patch_mtp.py` 更新后的主干 GGUF 重跑 `pack-gsq-rco.sh`？

1. **`SourceModel._normalize_qwen4exp()` 自动剥离 `blk.40.*`**：`Basalt-Ada/tools/convert/model_sections.py:153` 只要检测到 `qwen4exp.nextn_predict_layers = 1`（41 层主干 GGUF），就会跳过 `il >= 40` 的所有张量；且 `pack-gsq-rco.sh` 通过 `--sections-from` 从旧基础 `.basalt` 字节拷贝旧 `mtp/*` 段。
2. **一次直出量化优于 `Q4_K -> Q2_0` 二次级联量化**：ISTA `mtp-patch` 内嵌的 `blk.40` 为 `Q4_K`；直接以 [Unsloth `MTP/mtp-Qwen4-35B-A3B-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) 为源执行一次量化（One-Shot Quantization），可消除中间 `Q4_K` 舍入叠加误差。
3. **必须同步重算 `hc8` 段末尾的 8 个 `mtp.*` 超连接矩阵**：`src/models/qwen4exp/decode/mtp/load.cpp:56` 在默认 `hc8_only()` 模式下不从 `mtp/dense` 加载超连接权重，而是通过 `hc8_table_adopt("mtp." + t.name, ...)` 从 `.basalt` 的 `hc8` 段读取 8-bit 副本。因此 `scripts/graft-mtp-v2.py` 将 **`mtp/dense`、`mtp/dense.index`、`mtp/experts`、`hc8`（保持主干 242 个矩阵逐比特不变、仅重算 8 个 `mtp.*` 矩阵）与 `meta`** 作为单一原子事务更新。

### 1.2 本地对 `3.76 GB` `BF16` MTP 头执行的 4 级离线量化（总计压缩至 `~282 MiB`）

在投机采样（`relaxed-drafting = 0.0`）中，草稿器仅负责提议候选词，最终分布由 40 层主干 Verifier **100% 严格无损校验**——对 MTP 头量化**零主干输出质量损失**，同时将 `3.76 GB` 压缩 13 倍至 `~282 MiB`，使 256 个 MTP 专家的热槽常驻 RTX 4070 显存、单步草稿耗时控制在亚毫秒级：

| MTP 张量类别 | 源精度 (`mtp-*-BF16.gguf`) | `.basalt` 目标段与存储精度 | 体积 (`H=2048, FF=512, NE=256`) | 量化算法（`model_sections.py` / `hc8.py`） |
| :--- | :---: | :--- | ---: | :--- |
| **256 个路由专家** (`ffn_{gate,up,down}_exps`) | `BF16` (`~3.00 GiB`) | `mtp/experts`：**`Q2_0`** (`2.25 bpw`) | **`216.00 MiB`** (`226,492,416 B`) | 64 元素/块，17 档网格最小二乘搜索非对称码本 `{-1,0,+1,+2} × fp16_d`，交错平面排布 |
| **10 个稠密主投影** (`fc_emb/hid`, QSA `q/k/v/o`, `index_qk`, 共享专家 `gate/up/down`) | `BF16` (`~114 MiB`) | `mtp/dense`：**`Q8_0`** (`8.5 bpw`) | **`~60.6 MiB`** | 32 元素/块，`fp16 d = amax / 127` 对称舍入 |
| **8 个超连接矩阵** (`hc_head_{down,up}`, `hc_{attn,ffn}_{down,up,inject}`) | `BF16` (`~5.25 MiB`) | `mtp/dense` 存 `BF16`；**运行期实际读取 `hc8` 段 `INT8 + FP16 scale`** | `mtp/dense` 内 `~5.25 MiB`（`hc8` 内 `~2.7 MiB`） | 32 元素/组 `INT8` 码 + 对齐 `FP16` 缩放因子（`hc8_only()` 省去 `BF16` 显存加载） |
| **路由门控与全部归一化层** (`mlp.gate`, `shexp_gate`, 8 个 `*norm*`) | `BF16` / `F32` | `mtp/dense`：**原样 `BF16` + `F32`** | **`< 0.1 MiB`** | 零量化损耗，保证 Top-K 专家路由与 RMSNorm 数值稳定 |

## 2. 本地 Agent (`agy`) 一键执行流程

确认当前没有正在运行的 `basalt serve` 进程后，在仓库根目录直接执行：

```bash
cd /home/doot/repo/basalt-ada

# 1. 先跑全套离线自检 + 下载 MTP v2 BF16 (3.76 GB) + 3 个 .basalt 槽位 Dry-Run（零修改）
./tests/test-mtp-v2.sh --dry-run

# 2. 正式执行：采集嫁接前 MTP v1 基线 -> 原子嫁接 3 套 .basalt -> 采集嫁接后 MTP v2 & gsq-dual 实测报告
./tests/test-mtp-v2.sh --runner agent
```

若希望同时采集 `UD-IQ4_XS`（`iq4` / `iq4-dual`）的 MTP v1 vs v2 对照数据，加上 `--with-iq4-bench`：

```bash
./tests/test-mtp-v2.sh --runner agent --with-iq4-bench
```

## 3. 验收不变量与 0.2 秒逐比特回滚

执行完成后核对生成的 `docs/basalt_ada_mtp_v2_eval_report.md`：

1. **段哈希与几何不变量**：3 套 `.basalt`（`GSQ-RCO`、`UD-IQ4_XS`、`UD-Q5_K_XL`）均为 `grafted_ok`，`8/8` 个 `mtp.*` `hc8` 矩阵已更新，`242/242` 个主干 `hc8` 矩阵逐比特不变，`ModelFile.verify()` 全段 `SHA-256` 校验 100% 通过。
2. **`DFlash2` 单流零扰动门禁**：`gsq_dflash2_v2` 的 `tg struct / conv / prose` 接受率与 `iter/v12` 基线一致，`lossy == none`。
3. **MTP v2 收益观测点**：对比 `gsq_mtp_v1` vs `gsq_mtp_v2`（单流 `--drafter mtp`）以及 `MTP_v1` vs `MTP_v2` 下的 `gsq-dual`（`parallel=2` 双并发聚合吞吐 `agg tok/s` 与平均接受步长 `dl`）。
4. **随时 0.2 秒逐比特无损回滚**：
   ```bash
   ./Basalt-Ada/.venv/bin/python scripts/graft-mtp-v2.py --rollback \
     --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
     --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_v2_gsq
   ```
