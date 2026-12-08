# Basalt-Ada Iteration 14 (`iter/v14`) 实施与终版验收报告（`--ple-model` 共享独立 `Q8_0` Engram 表、无 PLE 三档纯净重打包与全线 `direct + 4M` 收口）

- **终版收口时间**：`2026-12-08T17:12:00+08:00`
- **双仓版本对齐**：
  - 内层引擎 `D0ot/Basalt-Ada`：`iter/v14@2afc12bc0702`（在 `kurryn/main@620095845f86` 之上共 **17 笔正交主题提交** `patch/0001..0017-*.patch`，`git am` 0-byte source tree diff）
  - 外层脚本与配置 `D0ot/basalt-ada-4070-scripts`：`iter/v14`（9 套生产配置、`run-qwen4.sh`、`build-basalt.sh`、`tests/test-iter14.sh` 与 17 补丁栈完全对齐）
- **配套文档与结果账本**：[basalt_ada_deployment_plan_iteration14.md](./basalt_ada_deployment_plan_iteration14.md)、[basalt_ada_test_results_iteration14.md](./basalt_ada_test_results_iteration14.md)
- **硬件与系统基线**：`NVIDIA GeForce RTX 4070 12 GB`（`sm_89`, 46 SMs, Driver `620.85.02`, `11,901 MHz` cap, `200.00 W`, 空闲显存 `11,921 MiB`）+ `AMD Ryzen 9 9950X` + `64 GB DDR5-6000` + `Samsung 990 Pro NVMe`（`Linux 7.3.7-arch1-1 x86_64`, `ulimit -l = 8192`）
- **生产无损不变量**：`relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，`<= 512K` 原生 1M RoPE（零 YaRN），`Seed = 42`

---

## 0. 执行摘要与迭代收口结论

`Iteration 14`（`iter/v14`）完成了 **`--ple-model` 共享独立 `Q8_0` Engram 表、审计缺陷修复（`patch/0017`）、原版 GGUF 三档纯净无 PLE 重打包与全线 `direct + 4M` 的全链路实机验收**。

核心收口成果：

1. **精度无成本跃升（`UD-IQ4_XS` `-0.9883%` PPL、`UD-Q5_K_XL` `-0.1093%` PPL）**：
   - 通过 `--ple-model` 让全部三档主干统一共享单份高精度 **`Q8_0` Engram 表**（`160,003,584` 行 × `136 B` = `20.27 GiB`），在 4,096+ 上下文位置的 511-token 精确自回归评分中，`UD-IQ4_XS` 困惑度从自带 `IQ4_NL` 的 `5.24519` 骤降至 **`5.19335`**（`-0.9883%`，甚至略优于 `UD-Q5_K_XL` 自带 `Q5_1` 的 `5.19475`）；`UD-Q5_K_XL` 进一步降至 **`5.18907`**（三档最优）。
   - 更高精度的 PLE 表也直接提升了 DFlash2 接受率：`UD-IQ4_XS` `tg prose` 在 `basalt-bench` 上达到 **`208.8 tok/s`**（较 `v13` 自带 `IQ4_NL RAM` 的 `196.4` **+6.3%**，较自身 `IQ4_NL Direct` 的 `193.8` **+7.7%**，接受率 `49.3%` vs `46.2%/42.4%`）。
2. **三档主干彻底剥离内嵌 PLE，实打实净省 `46.15 GiB` 磁盘空间**：
   - 新增 `tools/convert/convert.py --no-ple` 与 `verify_pack.py` 自动校验，从原版 shard-1 GGUF + `mtp-Qwen4-35B-A3B-BF16.gguf`（MTP v2 BF16）+ `RadixArk/Qwen4-35B-A3B-Dflash2`（DFlash2）干净重新打包三个主干 `.basalt`：
     - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`：`38.03 →` **`16.92 GiB`**（`-21.11 GiB`）
     - `Qwen4-35B-A3B-UD-IQ4_XS.basalt`：`31.20 →` **`20.47 GiB`**（`-10.73 GiB`）
     - `Qwen4-35B-A3B-UD-Q5_K_XL.basalt`：`41.49 →` **`27.19 GiB`**（`-14.31 GiB`）
   - 三个新包总计 **`64.57 GiB`**（原 `110.72 GiB`），全部 9 套生产配置统一直指现有单份独立 **`/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf`**（`20.27 GiB`，零拷贝复用），`/mnt/storage` 空闲容量由 `114 GiB` 增至 **`160 GiB`**。
   - 全量 `convert.py --verify` 通过 `1021/1021` 张量校验（0 差异），且三档全部 `27/27` 主干/MTP/HC8/DFlash2 段与原包 SHA-256 **逐字节一致**。
3. **全线 `direct + 4M` 行缓存净省 `15.85–16.77 GiB` 进程 RSS 且吞吐零回退**：
   - `GSQ-RCO`：`15.85 GiB` vs `ram` `32.62 GiB`（**`-16.77 GiB` RSS**，启动+首答 `8.5 s` vs `14.6 s`）；
   - `UD-IQ4_XS`：`20.40 GiB` vs `ram` `36.97 GiB`（**`-16.57 GiB` RSS**）；
   - `UD-Q5_K_XL`：`27.12 GiB` vs `ram` `42.97 GiB`（**`-15.85 GiB` RSS**，启动+首答 `14.3 s` vs `21.1 s`）。
4. **严格审计并修复 4 项真实缺陷（`patch/0017` + 外层脚本修复），终版 `40/40` 门禁 + 全链路实测全绿**。

---

## 1. 阶段一代码审计发现与 `patch/0017` 修复明细

在验证上游拉取的 `patch/0016`（`78c44c8b5fac`）及外层 `4daf2151b207` 时，通过静态审查与边界实机测试暴露并修复了以下 4 类真实问题（已提交为 `Basalt-Ada@2afc12bc0702` / `patch/0017` 及外层仓库修复）：

| # | 位置 | 发现问题（实机复现） | 修复方案与验证 |
| :---: | :--- | :--- | :--- |
| 1 | [qfn_run.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/load/qfn_run.cpp#L177-L191) | 用 `GgufModel({ple_src})` 预检 `--ple-model`，导致所有携带 `split.no=1, split.count=2` 的独立 shard-2 Engram GGUF（如 `Qwen4-35B-A3B-ngram-Q8_0.gguf`）直接报错 `is shard 1 of 2, but it was opened as a whole model` 无法启动。 | 改用单文件 `GgufFile(ple_src)` 打开（与 `PleTable::open` 一致），同时兼容虚拟 `.basalt` 视图与独立 shard-2 `.gguf`。已通过全部 9 套配置 + 3 档新包实机验证。 |
| 2 | [ple_io.hpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/load/ple_io.hpp#L22-L47) | 当 `--ple-model` 通过**软链接**或**含 `..` 相对路径**指向 `--model` 自身时，`qfn_run.cpp:79` 因 `same_ple_model_path()` 为真跳过了虚拟视图注册，但 `ple_model_source()` 仍返回未注册别名路径，导致 `gguf_virtual_registry()` 未命中并报 `not a GGUF file (bad magic)`。 | 在 `ple_model_source(o)` 中当 `o.ple_model.empty() || same_ple_model_path(o.ple_model, o.model)` 时规范化返回 `o.model`。已补单测到 [ple_io_test.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/tests/models/qwen4exp/load/ple_io_test.cpp) 并实机验证 symlink + `..` 路径全通过。 |
| 3 | [serve/config.py](file:///home/doot/repo/basalt-ada/Basalt-Ada/serve/config.py#L72-L99) & [convert.py](file:///home/doot/repo/basalt-ada/Basalt-Ada/tools/convert/convert.py) | (a) JSON 配置中若 `"ple-model"` 使用相对路径，不会相对配置文件目录展开；(b) `convert.py` 缺少 `--no-ple` 选项，无法从 shard-1 GGUF 干净生成不含内嵌 PLE 的 `.basalt` 主干。 | (a) 在 `engine_words` 中新增 `ENGINE_CONFIG_PATHS = {"ple-model"}` 相对路径解析；(b) 为 `convert.py` / `model_sections.py` / `verify_pack.py` 新增原生 `--no-ple` 支持（记录 `meta.ple.embedded=false`，`verify_pack` 自动识别校验），并在 `test_convert.py` 新增单测（99/99 Python 单测 PASS）。 |
| 4 | [run-qwen4.sh](file:///home/doot/repo/basalt-ada/run-qwen4.sh#L69) & [tests/test-iter14.sh](file:///home/doot/repo/basalt-ada/tests/test-iter14.sh) | `run-qwen4.sh:69` 帮助示例将环境变量写在命令后；`test-iter14.sh` 残存 `build-v13` / `BASELINE_VER=v12` 旧默认值且跑 `v13` 基线缺 `BASALT_PLE_MODEL=self`，且未适配无内嵌 PLE 的纯净主干包。 | 全部修正：更新 9 套 `configs/qwen4-*.json`、修复 `run-qwen4.sh` 示例，并在 `test-iter14.sh` 新增 `PLE_Q8_GGUF` 与 `pack_has_ple()` 自动判定。 |

---

## 2. 原版 GGUF 纯净重打包与 SHA-256 完整性验证

### 2.1 源材料清单（严格只读、未改动原文件）

- **主干 GGUF（仅读取 shard-1）**：
  - `UD-IQ4_XS`：`/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（`20G`）
  - `UD-Q5_K_XL`：`/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf`（`26G`）
  - `GSQ-RCO-IQ3_XXS`：`/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`（`15G`）
- **共同草稿模型（均打入 3 个 `.basalt`）**：
  - **MTP v2 BF16**：`/mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16.gguf`（`mtp/dense` `66 MiB` + `mtp/experts` `216 MiB` + `hc8` 联动重算）
  - **DFlash2**：`/mnt/storage/doot/models/unsloth/RadixArk/Qwen4-35B-A3B-Dflash2`（`dflash2/data` `514.9 MiB`，85 张量）
- **全局唯一共享 Engram 表（零拷贝外挂直读）**：
  - `/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf`（`21,760,487,616 B = 20.27 GiB`，`data_start = 192`，`need == have == 21,760,487,424 B`）

### 2.2 重打包产物与 27 段 SHA-256 交叉校验结果

| 目标 `.basalt`（`/mnt/storage/doot/models/basalt/`） | 段数 | 原大小 | 新大小 | 净省磁盘 | `convert.py --verify` | 与旧包 9 个共享核心段 SHA-256 比对 |
| :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` | 16 | `38.03 GiB` | **`16.92 GiB`** | `-21.11 GiB` | `1021/1021 OK` (12 s) | `dense / experts / mtp/* / hc8 / dflash2/data` **9/9 MATCH** |
| `Qwen4-35B-A3B-UD-IQ4_XS.basalt` | 16 | `31.20 GiB` | **`20.47 GiB`** | `-10.73 GiB` | `1021/1021 OK` (25 s) | `dense / experts / mtp/* / hc8 / dflash2/data` **9/9 MATCH** |
| `Qwen4-35B-A3B-UD-Q5_K_XL.basalt` | 16 | `41.49 GiB` | **`27.19 GiB`** | `-14.31 GiB` | `1021/1021 OK` (32 s) | `dense / experts / mtp/* / hc8 / dflash2/data` **9/9 MATCH** |
| **合计** | — | **`110.72 GiB`** | **`64.57 GiB`** | **`-46.15 GiB`** | **3063/3063 OK** | **27/27 BIT-EXACT MATCH** |

---

## 3. 实验验证与关键指标分析

> 完整原始数据表格已归档至 [basalt_ada_test_results_iteration14.md](./basalt_ada_test_results_iteration14.md)。

### 3.1 正确性门禁、异常保护与磁盘快照隔离
- **40/40 Stage 0 & Stage 1 单元/CUDA Bitwise 门禁全通过**（在最终提交 `Basalt-Ada@2afc12bc0702` 上重跑确认，含 17 补丁校验、99 项 Python 单测、`ple_reader_test`、`qwen4exp_ple_io_test` 及全部 `sm_89` MoE/GDN/QSA/KV/DFlash2 parity）。
- **异常与边界保护实测全通过**：
  - `--gpu-plan` 配合 `--ple-model` 正常返回（`0.18 s`, `plan_spec=8`）；
  - 缺失文件、空文件、乱码非 GGUF 文件、截断 `.basalt` 魔数文件、无 `--ple-model` 启动无 PLE 新包均以非零码安全退出并输出清晰错误信息；
  - `--ple-io auto` + `--ple-model` 按外部 `Q8_0` 真实表大小 **`20.3 GiB`** 决策（32 GiB reserve 保持 `direct`；4 GiB reserve 用 `4.0 s` 升级到 RAM）。
- **磁盘会话快照指纹隔离实证**（同一 `--conversation-cache-dir` 目录，8,300-token 提示词）：
  - `UD-IQ4_XS`（自带 `IQ4_NL`）：落盘 `.bcs` 前缀 **`f055ab6a07bffb87`**；
  - `UD-IQ4_XS`（外挂 `Q8_0`）：启动报告 **`0 conversations of this model`**（100% 隔离，绝不误恢复旧版 `IQ4_NL` 状态），新落盘前缀 **`770853e3463e981d`**，二次重启准确索引 `1 conversations of this model (0.15 GiB)`；
  - 单文件 `GSQ-RCO` 无论是否传同路径 `--ple-model`，前缀均为 **`551be635eef8e970`**（逐位一致）。

### 3.2 精度提升、吞吐、内存与长上下文综合表现
- **精确 PPL / KLD（`pos 4096..4606`, 511 tokens）**：
  - `UD-IQ4_XS` 共享 `Q8_0` 将 PPL 从 `5.24519` 降至 **`5.19335`**（`-0.9883%`），消除 `IQ4_NL` n-gram 表量化损失；
  - `UD-Q5_K_XL` 共享 `Q8_0` 将 PPL 从 `5.19475` 降至 **`5.18907`**（`-0.1093%`），成为三档中绝对精度最高配置。
- **三档 `basalt-bench` 与实机 HTTP / 双槽表现（终版新包 + 独立 `ngram-Q8_0.gguf`）**：
  - **`GSQ-RCO` (`16.92 GiB`, `7368` slots)**：`pp16384 = 5,157`、`tg conv = 268.9`、`tg struct = 521.8`、`tg prose = 216.8 tok/s`；13.8K HTTP `ms/win = 9.95 ms`（`Norm@2.5 = 251.2 tok/s`, `hit 99.1%`）；双槽 `gsq-dual` 达 **`222.7 tok/s`**（`auto`）。
  - **`UD-IQ4_XS` (`20.47 GiB`, `4927` slots)**：`pp16384 = 5,265`、`tg conv = 238.6`、`tg struct = 472.5`、`tg prose = 204.0 tok/s`；13.8K HTTP **`196.0 tok/s`**（`hit 94.7%`）；双槽 `iq4-dual` 达 **`195.6 tok/s`**（`auto`）。
  - **`UD-Q5_K_XL` (`27.19 GiB`, `3460` slots)**：`pp16384 = 5,031`、`tg conv = 176.5`、`tg struct = 389.2`、`tg prose = 158.8 tok/s`；13.8K HTTP **`169.6 tok/s`**（`acc 54.8% / dl 2.49`）；双槽 `q5-dual` 达 **`140.8 tok/s`**（`auto`）。
- **RSS 内存节省与 9/9 配置实机全通**：
  - `direct + 4M` 将 `RssFile` 由 `17.0–17.9 GiB` 压至 `0.23 GiB`，仅占 `~560 MiB` 有界匿名行缓存，三档总 `VmRSS` 净降 **`15.85–16.77 GiB`**，并消除 `ulimit -l = 8192` 下 `ram` 模式 `1.8–3.9 s` 的启动逐页预热耗时与页缓存回收抖动。
  - `gsq-512k`、`iq4-512k`、`q5-512k`（`k8v4`）均已在新包 + 独立 `ngram-Q8_0.gguf` 下实机启动并完成 `/v1/chat/completions` 对话验收。
- **64K → 192K 3-Needle 长上下文回归**：
  - `UD-IQ4_XS`（64K `3/3` · `5,176 / 314.1 tok/s`；192K `3/3` · `4,721 / 246.1 tok/s`，剩余内存 `24.79 GiB`）与 `GSQ-RCO`（64K `3/3` · `5,116 / 346.4 tok/s`；192K `3/3` · `4,649 / 249.8 tok/s`，剩余内存 `28.67 GiB`）**全部 12/12 针零遗漏命中**。
