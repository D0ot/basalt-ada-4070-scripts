# Basalt-Ada Iteration 14 (`iter/v14`) 跨包共享 `Q8_0` Engram 表、原生 `NVFP4` KV + `FP8` Indexer 与 `1M` 上下文架构方案

## 1. 迭代目标与三阶段路线图

在 `Iteration 13`（`Basalt-Ada@45fd3ac94`, `40/40` 门禁全绿，`GSQ-RCO` `522.5 tok/s` / `UD-IQ4_XS` `472.8 tok/s` 全宽度超越 `v12`）收口基线之上，`Iteration 14`（`iter/v14`）围绕 **高精度共享 `Q8_0` Engram 表 + 全线 `--ple-io direct` 低内存化**、**原生未旋转 `NVFP4` KV Cache + `FP8` QSA Indexer** 以及 **单卡 RTX 4070 12 GB + 64 GB DDR5 原生 `1M` (`1,048,576`) 上下文满载落地** 分三阶段推进：

1. **阶段一（已完成 · `patch/0016` + 9 套配置升级）— `--ple-model` 跨包共享 `Q8_0` Engram 表、全线默认 `direct + 4M row cache` 与会话快照指纹隔离**：
   - 新增 `--ple-model FILE` 引擎参数，使 `UD-IQ4_XS`（原内置 `IQ4_NL` PLE）与 `UD-Q5_K_XL`（原内置 `Q5_1` PLE）无需重复转换或额外占用 `20.27 GiB` 磁盘，直接零拷贝共享 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` 中的高精度 **`Q8_0` Engram 表（`[128, 160,003,584]`，`136 B/row`，总计 `20.27 GiB`）**，同时完整支持未来独立单节 `engram` `.basalt` 侧车包或裸 `.gguf` 文件。
   - 将全部 9 套生产配置（`qwen4-{gsq,iq4,q5}-{256k,512k,dual}.json`）统一升级为 **`"ple-io": "direct"`** + **`"ple-row-cache": 4194304`（`4M` 行 ≈ `544 MiB` RAM）**，在彻底免除 `10.7–20.3 GiB` PLE 常驻内存开销（杜绝 5-bit `UD-Q5_K_XL` 与宿主机 IDE/容器争抢内存触发换页）的同时，使异步预填充 `set_ple_warm` 单次预热容量从 `32K` 翻 4 倍至 **`128K` tokens**（完全覆盖 `65,536` 最大 `--prefill auto` 分块）。
   - 在 `conversation_identity()` 中对跨包 `--ple-model` 自动混入外部表文件采样哈希，彻底隔离历史 `IQ4_NL` / `Q5_1` 磁盘会话快照与新 `Q8_0` 快照，同时保持单包 `GSQ-RCO` 既有 `conv_cache_gsq` 指纹逐位不变。
2. **阶段二（待合入 · `patch/0017`）— 原生未旋转 `--kv nvfp4`（基于 `Qwen4` NVFP4 KV 训练先验）+ `FP8 E4M3` QSA 稀疏索引键 (`st.idx_pooled`)**：
   - 结合 vLLM Qwen4 Day-0 技术博客披露的 **Qwen4 10 层 QSA 原生针对 NVFP4 KV Cache 训练** 特性，在上游 `52891c5bb` `block_q4_0` 双 16 值 `E2M1 + E4M3/16` 紧凑布局（`576 B/cell`）基础上支持未旋转原生 `NVFP4`（消除读写两侧 `fwht256` Hadamard 旋转开销与正交扩散误差，使用 `__byte_perm` LUT 解码）并保留 `BASALT_NVFP4_ROT=0/1` A/B 对照开关。
   - 将 `st.idx_pooled`（`128` 维 block-4 QSA 稀疏索引键）从 `FP32`（`512 B/block = 128 B/cell`）无损压缩至 `FP8 E4M3` + `FP16` 块缩放（`~32.5 B/cell`），使每 `1M` 上下文的常驻显存索引体积从 `1.25 GiB` 骤降至 **`~320 MiB`**。
3. **阶段三（待合入 · `patch/0018`）— 单卡 RTX 4070 12 GB + 64 GB DDR5 原生 `1M` (`1,048,576`) 上下文全链路解锁**：
   - 系统审计并消除 `pos * 2048 == 2^31` 处的 32 位有符号整数溢出边界与 `prefill/qsa.cpp` `262,144` 稀疏块的分数缓冲区切片；配合 `--kv nvfp4` + `FP8` Indexer + `--kv-resident 131072`（`320 MiB` 全量索引常驻显存 + `720 MiB` 热 KV 驻显存 + `5.63 GiB` 锁页 DDR5 流式后备），在 `1M` 满上下文深度下仍为 `GSQ-RCO` 保住 **`~6,420` 个显存热专家槽位**！

## 2. `patch/0016` 核心技术设计与安全护栏

| 模块 | 文件路径 | 关键实现与边界防护 |
| :--- | :--- | :--- |
| **CLI 与默认参数** | `include/basalt/models/qwen4exp/options.hpp`, `src/models/qwen4exp/flags.cpp`, `src/program/cli/help.cpp` | 新增 `--ple-model FILE`（被 `serve/config.py` `engine_flags_of` 自动识别为单值引擎参数）；将 `Qwen4` 默认 `ple_row_cache` 提升至 `4 << 20` (`4,194,304` 行)。 |
| **多 `.basalt` 并发虚拟视图与单节侧车兼容** | `src/core/model_file.cpp`, `src/models/qwen4exp/kernels/ngram.cpp`, `src/models/qwen4exp/load/qfn_run.cpp` | 当 `--ple-model` 指向另一个 `.basalt` 包时，通过魔数 `BASALTMF` 识别并调用 `ModelFile::register_gguf_view()` 并行注册到 `gguf_virtual_registry()`（不持有额外 `mmap` 或文件句柄）；允许无 `gguf` 节的纯 `engram` 侧车 `.basalt` 包注册；修复 `ngram.cpp` 中 `alone` 单张量精确大小断言在 `is_virtual()` `.basalt` 视图上的误判以及关闭态 `gather_rows` 边界防护。 |
| **几何维度与 N-gram 哈希常量交叉校验** | `include/basalt/models/qwen4exp/kernels/ngram.hpp`, `src/models/qwen4exp/load/ple_io.hpp`, `src/models/qwen4exp/load/vision.cpp`, `src/models/qwen4exp/load/sessions.cpp` | 启动期强制校验：(1) `ple_table.head_dim() == ple_head_dim()`（拦截 160 维 Qwen3.8 表误配 128 维 Qwen4 主干导致的缓冲区越界）；(2) 表行数满足 `ple_rows_compatible`（兼容 `+90` 行等 128 行对齐填充，拦截截断表或跨代 320M 行表）；(3) 若外部表携带 `qwen4exp.ple.*` 元数据则强制校验 `ple_consts_equal`；启动日志明确打印行数、量化格式（如 `Q8_0`）与实际源文件路径。 |
| **磁盘会话快照指纹隔离** | `src/models/qwen4exp/serve/conversation.cpp` | 仅在 `!same_ple_model_path(ple_src, o.model)`（支持软链接与相对路径规范化等价判定）时向 `conversation_identity` 追加 `" ple_model "` 与 `conversation_store_hash_file(ple_src, h)`：既保证 `UD-IQ4_XS` / `UD-Q5_K_XL` 切换共享 `Q8_0` 表后绝不误恢复旧版 `IQ4_NL` / `Q5_1` 快照，又保证 `GSQ-RCO` 既有 `conv_cache_gsq` 100% 兼容复用。 |

## 3. 9 套无损生产配置升级矩阵 (`configs/qwen4-*.json`)

全部 9 套配置保持 **`"vision": "off"`**、**`relaxed-drafting = 0.0`** 与 **零 YaRN**，统一启用 NVMe `O_DIRECT` 异步 4 KiB 直读 + `4M` 8 路组相联行缓存：

| 配置文件 | 主干模型 (`model`) | Engram 表来源 (`ple-model`) | `ple-io` / `ple-row-cache` | PLE 常驻 RAM 变化 |
| :--- | :--- | :--- | :---: | :---: |
| `qwen4-gsq-{256k,512k,dual}.json` | `GSQ-RCO-IQ3_XXS.basalt` | `<自身内置 Q8_0>`（省略以保持快照指纹不变） | `direct` / `4,194,304` | `20.27 GiB` (`256k`) → **`~0.54 GiB`** |
| `qwen4-iq4-{256k,512k,dual}.json` | `UD-IQ4_XS.basalt` | `GSQ-RCO-IQ3_XXS.basalt` (**共享 `Q8_0`**) | `direct` / `4,194,304` | `10.73 GiB` (`IQ4_NL`) → **`~0.54 GiB` (`Q8_0` 精度升级)** |
| `qwen4-q5-{256k,512k,dual}.json` | `UD-Q5_K_XL.basalt` | `GSQ-RCO-IQ3_XXS.basalt` (**共享 `Q8_0`**) | `direct` / `4,194,304` | `14.31 GiB` (`Q5_1`) → **`~0.54 GiB` (`Q8_0` 精度升级 + 零换页)** |

诊断对照方式：
- 测试全量锁入 RAM：`./run-qwen4.sh iq4-ram` / `./run-qwen4.sh q5-ram` / `./run-qwen4.sh gsq-ram`
- 测试模型自带原始 `IQ4_NL` / `Q5_1` 表与共享 `Q8_0` 表的 A/B 差异：`BASALT_PLE_MODEL=self ./run-qwen4.sh iq4` 或 `BASALT_PLE_MODEL=self ./run-qwen4.sh q5`
