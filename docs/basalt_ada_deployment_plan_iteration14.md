# Basalt-Ada Iteration 14 (`iter/v14`) 跨包共享 `Q8_0` Engram 表、无 PLE 纯净主干重打包与全线 `direct + 4M` 架构方案

## 1. 迭代目标与核心交付

在 `Iteration 13`（`Basalt-Ada@45fd3ac94`, `40/40` 门禁全绿，`GSQ-RCO` `522.5 tok/s` / `UD-IQ4_XS` `472.8 tok/s` 全宽度超越 `v12`）收口基线之上，`Iteration 14`（`iter/v14`）落地 **高精度共享 `Q8_0` Engram 表 + 纯净无内嵌 PLE 三档主干打包 + 全线 `--ple-io direct` 低内存化**（`patch/0016..0017` + 3 档纯净主干重打包 + 9 套配置升级）：

- 新增 `--ple-model FILE` 引擎参数（`patch/0016`）并在实机审计后补齐 `patch/0017`（单文件 `GgufFile` 直读独立 shard-2 `.gguf`、`ple_model_source()` 软链接/相对路径指向自身规范化、`serve/config.py` 相对路径展开、`tools/convert/convert.py --no-ple` + `verify_pack.py` 自动化校验）。
- 基于原版 shard-1 GGUF + `mtp-Qwen4-35B-A3B-BF16.gguf`（MTP v2 BF16）+ `RadixArk/Qwen4-35B-A3B-Dflash2`（DFlash2），使用 `--no-ple --no-vision --compat-bf16` 重新打包 3 个不含内嵌 Engram 表的纯净主干 `.basalt`（`GSQ-RCO` `16.92 GiB`、`UD-IQ4_XS` `20.47 GiB`、`UD-Q5_K_XL` `27.19 GiB`，总计 `64.57 GiB` vs 原 `110.72 GiB`，净释放 **`46.15 GiB`** 磁盘空间），统一共享单份独立 **`/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf`**（`[128, 160,003,584]`，`136 B/row`，`20.27 GiB`）。
- 将全部 9 套生产配置（`qwen4-{gsq,iq4,q5}-{256k,512k,dual}.json`）统一升级为 **`"ple-io": "direct"`** + **`"ple-row-cache": 4194304`（`4M` 行 ≈ `544 MiB` RAM）** + `"ple-model": ".../Qwen4-35B-A3B-ngram-Q8_0.gguf"`，彻底免除 `15.85–16.77 GiB` 进程 RSS 占用并使异步预填充 `set_ple_warm` 单次预热容量从 `32K` 翻 4 倍至 **`128K` tokens**（完全覆盖 `65,536` 最大 `--prefill auto` 分块）。
- 在 `conversation_identity()` 中对跨包 `--ple-model` 自动混入外部表文件采样哈希，彻底隔离历史 `IQ4_NL` / `Q5_1` 磁盘会话快照与新 `Q8_0` 快照，同时保持单包自含模式指纹逐位不变。

## 2. `patch/0016..0017` 核心技术设计与安全护栏

| 模块 | 文件路径 | 关键实现与边界防护 |
| :--- | :--- | :--- |
| **CLI 与默认参数** | `include/basalt/models/qwen4exp/options.hpp`, `src/models/qwen4exp/flags.cpp`, `src/program/cli/help.cpp`, `serve/config.py` | 新增 `--ple-model FILE`（被 `serve/config.py` `engine_flags_of` 自动识别并支持按配置文件目录展开相对路径）；将 `Qwen4` 默认 `ple_row_cache` 提升至 `4 << 20` (`4,194,304` 行)。 |
| **多 `.basalt` 并发虚拟视图与独立 shard-2 `.gguf` 直读** | `src/core/model_file.cpp`, `src/models/qwen4exp/kernels/ngram.cpp`, `src/models/qwen4exp/load/qfn_run.cpp`, `src/models/qwen4exp/load/ple_io.hpp` | 当 `--ple-model` 指向另一个 `.basalt` 包时通过 `BASALTMF` 魔数注册虚拟 GGUF 视图；`qfn_run.cpp` 改用单文件 `GgufFile(ple_src)` 打开，原生兼容带 `split.no=1, split.count=2` 的独立 shard-2 `.gguf`（如 `Qwen4-35B-A3B-ngram-Q8_0.gguf`）；`ple_model_source()` 将指向 `--model` 自身的软链接或 `..` 相对路径规范化回 `o.model`，避免虚拟注册表键失配；修复 `ngram.cpp` 单张量断言在虚拟视图上的误判。 |
| **几何维度与 N-gram 哈希常量交叉校验** | `include/basalt/models/qwen4exp/kernels/ngram.hpp`, `src/models/qwen4exp/load/ple_io.hpp`, `src/models/qwen4exp/load/vision.cpp`, `src/models/qwen4exp/load/sessions.cpp` | 启动期强制校验：(1) `ple_table.head_dim() == ple_head_dim()`（拦截 160 维 Qwen3.8 表误配 128 维 Qwen4 主干）；(2) 表行数满足 `ple_rows_compatible`（兼容 128 行对齐填充，拦截截断表或 320M 行跨代表）；(3) 若外部表携带 `qwen4exp.ple.*` 元数据则校验 `ple_consts_equal`；日志明确打印行数、量化格式（`Q8_0`）与源路径。 |
| **磁盘会话快照指纹隔离** | `src/models/qwen4exp/serve/conversation.cpp` | 仅在 `!same_ple_model_path(ple_src, o.model)` 时向 `conversation_identity` 追加 `" ple_model "` 与 `conversation_store_hash_file(ple_src, h)`，隔离外部 `Q8_0` 表快照与旧版自含表快照。 |
| **纯净无 PLE 打包与校验 (`--no-ple`)** | `tools/convert/convert.py`, `tools/convert/model_sections.py`, `tools/convert/verify_pack.py`, `tools/convert/test_convert.py` | 支持 `--no-ple` 仅凭 shard-1 GGUF 生成不含 `per_layer_token_embd.weight` 的 `.basalt` 主干（保留 `blk.1.ple_*` 投影、`qwen4exp.ple.*` 哈希常量、MTP v2 BF16 与 DFlash2），并在 `meta.ple.embedded=false` 标记下自动通过 `convert.py --verify` 逐张量 SHA-256 校验。 |

## 3. 9 套无损生产配置升级矩阵 (`configs/qwen4-*.json`)

全部 9 套配置保持 **`"vision": "off"`**、**`relaxed-drafting = 0.0`** 与 **零 YaRN**，统一指向纯净无内嵌 PLE 主干 + 独立 `Qwen4-35B-A3B-ngram-Q8_0.gguf`，默认启用 NVMe `O_DIRECT` 异步 4 KiB 直读 + `4M` 8 路组相联行缓存：

| 配置文件 | 纯净主干模型 (`model`, 含 MTP v2 + DFlash2) | 独立 Engram 表 (`ple-model`) | `ple-io` / `ple-row-cache` | 进程 RSS 实测 (`direct+4M` vs `ram`) |
| :--- | :--- | :--- | :---: | :---: |
| `qwen4-gsq-{256k,512k,dual}.json` | `GSQ-RCO-IQ3_XXS.basalt` (`16.92 GiB`) | `Qwen4-35B-A3B-ngram-Q8_0.gguf` (`20.27 GiB`) | `direct` / `4,194,304` | **`15.85 GiB`** vs `32.62 GiB` (**`-16.77 GiB`**) |
| `qwen4-iq4-{256k,512k,dual}.json` | `UD-IQ4_XS.basalt` (`20.47 GiB`) | `Qwen4-35B-A3B-ngram-Q8_0.gguf` (`20.27 GiB`) | `direct` / `4,194,304` | **`20.40 GiB`** vs `36.97 GiB` (**`-16.57 GiB`**) |
| `qwen4-q5-{256k,512k,dual}.json` | `UD-Q5_K_XL.basalt` (`27.19 GiB`) | `Qwen4-35B-A3B-ngram-Q8_0.gguf` (`20.27 GiB`) | `direct` / `4,194,304` | **`27.12 GiB`** vs `42.97 GiB` (**`-15.85 GiB`**) |

诊断对照方式：
- 测试全量锁入 RAM：`./run-qwen4.sh iq4-ram` / `./run-qwen4.sh q5-ram` / `./run-qwen4.sh gsq-ram`
- 临时切换外部 PLE 文件（如回测旧表或 BF16 表）：`BASALT_PLE_MODEL=/path/to/other.gguf ./run-qwen4.sh iq4` 或 `./run-qwen4.sh iq4 --ple-model /path/to/other.gguf`
