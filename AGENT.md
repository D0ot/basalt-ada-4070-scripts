# Basalt-Ada Local Workspace — AGENT.md

本工作区部署了基于 **[D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)**（跟踪 `KurrynDev13/Basalt-Ada@620095845f86` + 本地 `sm_89` **58 枚正交纯文本主题补丁栈 `patch/0001..0058-*.patch`**）的本地 **Qwen4-35B-A3B（`UD-IQ4_XS` / `UD-Q5_K_XL` / `GSQ-RCO-IQ3_XXS` + 独立共享 `Q8_0` Engram 表 + 原生 `MTP v2` + 单/双槽 5 层 `DFlash2`）** 严格无损推理环境，面向单卡 **RTX 4070 12 GB + Ryzen 9 9950X + 64 GB DDR5-6000** 工作站的 Coding Agent、超长上下文研究与日常双并发 Agent（Hermes Agent）推理。

用户向启动与调用说明见 [README.md](./README.md)；本文件面向本地自动化 Agent 与维护者，记录**双仓库版本对齐红线、隔离版本化构建规范**、58 枚正交补丁栈维护规程、确定性测试规程、**12 套正交配置矩阵**（`256K / 512K / 1M / dual`，全程保持 `"vision": "off"`、`relaxed-drafting = 0.0`、`"ple-io": "direct"` + `4M` 行缓存、原生 1M 上下文 `<=512K` 禁止误启 YaRN）与安全红线。

## 1. 双仓库 1:1 版本分支与隔离构建目录规范（强制红线）

外层脚本与配置仓库（`D0ot/basalt-ada-4070-scripts`，本地路径 `/home/doot/repo/basalt-ada`）与内层引擎仓库（`D0ot/Basalt-Ada`，本地路径 `/home/doot/repo/basalt-ada/Basalt-Ada`）**必须严格遵守带版本号的 1:1 分支与构建目录映射规则**：

1. **双仓库分支名必须带版本号且 1:1 严格对应**：
   - 每一轮迭代在**两个仓库中同时使用完全相同的分支名 `iter/v<N>`**（例如 `iter/v18`、`iter/v19`、`iter/v20`）。
   - 双仓库的 `main` 分支仅在最新 `iter/v<N>` 完成全量硬件门禁验证后通过 **`git merge --ff-only`** 快进对齐（严禁使用 `--no-ff` 生成额外合并提交破坏提交哈希与 `patch/*.patch` 的 1:1 映射）；历史线性 43 补丁栈完整保留在 `iter/v11` 与标签 `archive/iter-v11-linear43`（`0ec0d28efe1d`）。
   - **禁止**在无版本号分支上直接堆叠新引擎补丁，也禁止出现外层与内层迭代号不一致的状态。
2. **不侵入修改构建输出目录，通过外层 `./build-basalt.sh` 实现 CMake 构建目录与二进制版本化**：
   - **严禁为了改输出路径而侵入修改 `Basalt-Ada` 的输出路径约定**，内层补丁纯粹聚焦于引擎、算子与单元测试修复。
   - 每一轮 `iter/v<N>` 必须通过外层脚本 `./build-basalt.sh v<N> --testing` 编译到独立的 **`Basalt-Ada/build-v<N>/`** 目录（如 `Basalt-Ada/build-v20/`、`Basalt-Ada/build-v20-fix3/`，共 87 个构建与 CUDA Parity 目标，支持 `--basalt-version <VER>` 向 CMake 透传 `-DBASALT_VERSION`），同时强制通过 `check_kernel_stack.cmake` 单卡 `<= 288 B` 栈帧红线。
   - `./build-basalt.sh` 自动将 `{basalt, basalt-bench, basalt-probe, basalt-vision}` 与 `basalt-device`、`BUILD_INFO.txt` 归档进 `Basalt-Ada/build-v<N>/`；`./run-qwen4.sh` 支持 `--build v20`（或 `BASALT_BUILD=v20`），未显式指定时自动优先匹配当前 `iter/v<N>` 或最高已构建目录 `build-v20`。当双仓切回 `main` 分支时，运行 `./build-basalt.sh --use v20` 同步激活 `Basalt-Ada/bin/`，在 `main` 上重编则传 `./build-basalt.sh v20 --allow-mismatch`。
3. **语义化正交主题提交栈（Conventional Commits，纯文本 `patch/*.patch` 归档）**：
   - 自 `iter/v12` 起，内层 `Basalt-Ada` 以 `kurryn/main@620095845f868e4cb618fd3e092905a35fe31ecb` 为干净上游锚点维护线性正交主题提交栈。至 `iter/v20` 全栈共 **58 枚纯文本 `patch/0001..0058-*.patch`**（严禁归档 `.tgz` 压缩包），从 `620095845f86` 顺序执行 `git am --3way patch/*.patch` 必须零冲突且与内层 `iter/v20` HEAD 零字节差异（`REPLAY_58_PATCH_DIFF_BYTES = 0`）。
4. **人工与本地 Agent 执行等价性红线（每轮必须归档 `./tests/test-iter<N>.sh`）**：
   - 本地测试同时面向**用户手动运行**与**本地 Agent 自动运行**，执行主体不同**绝不能影响任何测试指标或结论**。
   - 每一轮 `iter/v<N>` 必须在 `tests/` 下归档自包含、固定随机种子（`--seed 42`）、自动启停服务并自动产出完整 Markdown 结果报告的脚本 `./tests/test-iter<N>.sh`。
   - **性能与测试报告归档及双仓哈希命名红线**：`v15` 之前的全部历史方案与报告统一归档在 `./docs/archive/`；后续生成的所有测试与性能报告必须统一输出至 **`./docs/reports/`**，并以 **`_<scripts_sha12>_<basalt_sha12>.md`**（外层 `scripts` 仓库 commit hash 前 12 位 + 内层 `Basalt-Ada` 仓库 commit hash 前 12 位，如 `docs/reports/basalt_ada_test_results_iteration20_f99cab019227_483a7d59daed.md`）作为后缀命名，杜绝无哈希报告同名互相覆盖。

### 当前版本映射表（`v7` → `v20`）

| 迭代版本 | 外层仓库 `basalt-ada-4070-scripts` | 内层引擎仓库 `Basalt-Ada` | 本地隔离构建目录 | 状态与核心内容 |
| :---: | :--- | :--- | :--- | :--- |
| **`v7`–`v10`** | `iter/v7`..`iter/v10-gsq` | `3d2d653bc778`..`83a056cd8998` | `build-v7..v10-gsq/` | 早期无损基线（`DEC_MOE`、`G=8 QSA`、`Listed DFlash2`、`hc8_gr` `uint4` 零冲突分块、GSQ-RCO 27 段打包） |
| **`v11`** | `iter/v11` (`e74ca46b3297`) | `iter/v11` (`0ec0d28efe1d`, tag `archive/iter-v11-linear43`) | `build-v11/` | 历史 43 份线性补丁收口栈（`64K->480K` 28 组 100% 3-Needle 通过） |
| **`v12`** | `iter/v12` (`8db4c3b7ea97`) | `iter/v12` (`8bec11f02581`, `+11` patches) | `build-v12/` | 收敛为 `0001..0011` 正交主题栈：单 CTA 多 warp 路由、32 行 `sub8` Down、自适应 `4/7` 列草稿头、Half-1 内联 IEEE `q8_1` + 40 层 `dec_moe_glue`、原生 1M `orig_ctx` |
| **`v13`** | `iter/v13` (`2b4fa6893891`) | `iter/v13` (`45fd3ac949be`, `+15` patches) | `build-v13/` | `0012..0015`：Monolithic 多宽度 DFlash2 CUDA Graph、共享专家门控融合、`dense_tc` `IQ3_S/IQ4_NL` 解锁、窄窗 `gu2/sub8` 预取 |
| **`v14`** | `iter/v14` (`0ab5f7e5a264`) | `iter/v14` (`2afc12bc0702`, `+17` patches) | `build-v14/` | `0016..0017`：独立外部共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`（`--ple-model`）+ `4M` Direct 行缓存（省 `14–20 GiB` RAM）+ `.bcs` 快照指纹隔离 |
| **`v15`** | `iter/v15` (`77f755baef07`) | `iter/v15` (`7bc931c43c3f`, `+21` patches) | `build-v15/` | `0018..0021`：原生未旋转 `NVFP4` KV（`512K` 省 `1,210 MiB`）+ `FP8 E4M3` 索引键 + `cp.async` 双缓冲预填充 + `G=8 & G=12` 双几何门禁 + `test-capability-guard.py` |
| **`v16`** | `iter/v16` (`01b6d1a86b5c`) | `iter/v16` (`ce1740a01f85`, `+25` patches) | `build-v16/` | `0022..0025`：多槽未旋转 `NVFP4` 分段批窗口、原位分裂 GDN、共享单流 Graph、异步 TTFT 专家借调归还、`POST /v1/trim` 与 `0 B` 栈帧门禁初建 |
| **`v17`** | `iter/v17` (`2d4d14362673`) | `iter/v17` (`d85b6d816ce5`, `+27` patches) | `build-v17/` | `0026..0027`：新增 3 份 `*-1m.json`（扩为 **12 套正交配置**），`1M`（`1,048,576`）双层流式 `nvfp4+fp32` KV（`128K` 热窗）+ Clock-Sweep 直通预填充 + `SLEEP` 分段加固（`1,013K` 36/36 哨兵全中） |
| **`v18`** | `iter/v18` (`a7d332d3de8d`) | `iter/v18` (`ee303709d516`, `+32` patches) | `build-v18/` | `0028..0032`：单趟 BF16 MMA 稀疏索引打分 + 分区基数 Top-K + `2048×512` v2 融合 IQ2/IQ3 预填充 + 异步归还期推迟 `adapt_fast`（`pp16384` 跃升至 `7,166 tok/s`，`1,013K` 冷预填充 `2,916 tok/s`） |
| **`v19`** | `iter/v19` (`2af2408d6897`) | `iter/v19` (`c60f47a2b09c`, `+36` patches) | `build-v19/` | `0033..0036`：3-store 双槽 16 行批量无损 `DFlash2` + `kVerifyMaxT=8 / kBatchVerifyMaxT=16` 双常量单流 `+0 B` 显存隔离 + 独立 `draft_stream_` 与 `ov_active` 图捕获隔离（双并发吞吐翻倍至 `~642–732 tok/s`） |
| **`v20`** | `iter/v20` / `main` | `iter/v20` (`483a7d59daed`, **`+58` patches**) | `build-v20/` | **`0037..0058`（当前主线）**：`sm_89` 原生单拍 `1..16` 行验证核 + `1M` 4 段 FP32 RoPE + `16x` NVFP4 V-bias + 可选 `sm_89` Tensor Core QSA/BF16 投影 + 静态架构与 16 行微算子全矩阵门禁；**`353/353` 受检核严格 `0 B` 栈帧**，`gsq-dual` 达 HTTP `652.4` / 引擎 `720.1 tok/s` |
| **`v20-fix3`** | `iter/v20-fix3` | `iter/v20-fix3` (`dbb309db855b`) | `build-v20-fix3/` | **当前分支修补（基于 `iter/v20`）**：统一跨平台锁存环境变量 `basalt::platform::env`（涵盖 `BASALT_QSA_PREFILL_FP32`、`BASALT_NVFP4_VBIAS`、`BASALT_BF16_MMA`、`BASALT_QSA_DEC_TC` 等全量开关）+ 启动活跃覆盖日志 + `-DBASALT_VERSION` / `--version` CLI；解耦 `BASALT_DEC_MOE_GLUE` 与 `DmRouteArgs::skip_xq` 正交 Half-1 FFN 消融；同步双仓帮助、注释、脚本与文档卫生 |

## 2. 硬件与工具链基线

| 组件 | 实测规格 / 版本 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4070（`12,282 MiB` VRAM，Ada Lovelace `sm_89`，46 SMs，36 MiB L2，硬件解锁 2× `FP16/BF16/TF32 -> FP32` Tensor Core 管线 [`200 W` 稳态 `BF16` `89.82 TFLOPS`]，显存 `11,901 MHz` 实测上限 `548 GB/s`，Driver `620.85.02`，PCIe 4.0 x16 H2D `26.8 GB/s`） |
| **CPU / RAM** | AMD Ryzen 9 9950X（16C/32T，`avx512f/bw/vl/dq/vnni/vbmi/bf16 + bmi2`，RAM 读速 `76.6 GB/s`）/ 64 GB DDR5-6000 + 2× Samsung 990 Pro NVMe，`Linux 7.3.8-arch1-1 x86_64` |
| **CUDA / 编译器** | CUDA Toolkit `13.2`（`/opt/cuda/bin/nvcc`）+ `gcc-15` / `g++-15`（`15.3`）+ `cmake` + `ninja` |
| **Python 环境** | `uv` + 独立虚拟环境 `Basalt-Ada/.venv`（`CPython 3.12`） |
| **引擎基线** | `KurrynDev13/Basalt-Ada@620095845f86` + 本地 58 枚正交纯文本补丁栈 `patch/0001..0058-*.patch`（单卡最大栈帧 `280 B <= 288 B`，生产默认 `relaxed-drafting = 0.0`, `"vision": "off"`） |

## 3. 目录与关键交付物索引

| 路径 | 角色与状态 |
| :--- | :--- |
| `build-basalt.sh` | **版本化构建与切换脚本**（默认 `--testing` 编译含 `platform_env_test`、`dense_tc_parity`、`q6k_vhead_parity`、`hc8_parity`、`gr_parity`、`route_window_parity`、`qsa_seg_parity`、`dec_moe_parity` 在内的全部 **87 个目标**，支持 `--basalt-version <VER>`、`--use v20` 与 `--list`） |
| `run-qwen4.sh` | **统一服务启动脚本**（面向 Coding / GSQ 超长上下文 / Q5 调研 / Hermes 双并发路由 **12 套正交 v2 JSON 配置**及 `*-nvfp4`、`*-dual-nvfp4`、`*-1m-256k`、`*-1m-fp8` 零文件 CLI 叠加态，自动优先选用当前分支构建目录） |
| `configs/qwen4-{iq4,gsq,q5}-{256k,512k,1m,dual}.json` | **12 套精简正交 v2 生产配置**（全部锁定 `"vision": "off"`、`rd=0.0` 严格无损、共享 `Q8_0` Direct PLE + `4M` 行缓存） |
| `patch/0001..0058-*.patch` | `iter/v20` 相对 `kurryn/main@620095845f86` 的 **58 份正交纯文本 `git format-patch` 序列**（`0` 个 `.tgz`，`git am --3way` 零冲突重放 0 字节差异） |
| `docs/reports/*_<scripts12>_<basalt12>.md` | **双仓 12 位提交哈希绑定的测试与性能报告归档目录**（最新全量 `69/69` 账本：`docs/reports/basalt_ada_test_results_iteration20_f99cab019227_483a7d59daed.md`） |
| `docs/basalt_ada_{deployment_plan,implementation_report}_iteration20.md` | **Iteration 20 方案规划与微架构/测试体系闭环报告（`patch/0037..0058`）** |
| `docs/archive/` | **`v15` 之前（`v1`–`v14`）全部历史部署规划、实施报告与专题评测冷归档** |
| `tests/test-iter20.sh` | **Iteration 20 四阶段确定性门禁套件**（Stage 0 配置、58 补丁、静态架构与 126 模块 Python / 12 二进制主机单测、Stage 1 全量微算子与 `353` 核 `0 B` 栈帧审计、Stage 2A `10/10` 双槽贪心逐位等价 + Stage 2B 单流 `512K` `+0 B` 隔离、Stage 3 实盘双并发 + `ov_active` + `SLEEP/WAKE`） |
| `tests/test-capability-guard.py`、`docs/basalt_ada_capability_and_historical_guard.md` | **跨代能力防退化与最初上游 `620095845f86` 全词表 KLD/PPL 回溯验收套件与手册** |
| `tests/bench-longctx.py`、`tests/eval-relaxed-drafting.py` | `64K -> 1,013K` 增量前缀缓存超长上下文 3-Needle 评测套件与有损投机 `relaxed-drafting` 独立编译级精度评估套件 |
| `container/` | **无根 Podman + NVIDIA CDI 双容器隔离方案**（`basalt-ada-dev` 交互开发容器与 `basalt-ada-guest` 访客只读密钥 SSH 沙箱，已同步支持全部 12 套 `qwen4-*.json` 预设） |

## 4. 版本化编译与确定性回归标准流程

```bash
cd /home/doot/repo/basalt-ada

# 1. 双仓库同步切换到 iter/v20（或已快进对齐的 main）
git fetch origin && git checkout iter/v20 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v20 && git -C Basalt-Ada pull --ff-only

# 2. 编译到独立的 Basalt-Ada/build-v20/（含全部 87 个构建与 CUDA Parity 目标；若在 main 分支下重编加 --allow-mismatch）
./build-basalt.sh v20 --testing

# 3. 运行 Iteration 20 离线门禁或完整四阶段硬件验收
./tests/test-iter20.sh --stage0-only
./tests/test-iter20.sh

# 4. 日常启动服务
./run-qwen4.sh                 # 默认 Coding Agent (UD-IQ4_XS 256K int8, Direct Q8_0 PLE)
./run-qwen4.sh gsq-512k        # 512K 高吞吐主力 (GSQ-RCO nvfp4+fp32, 7,549 槽)
./run-qwen4.sh gsq-1m          # 1M 双层流式主力 (GSQ-RCO 128K 热窗, ~5,818 槽)
./run-qwen4.sh gsq-dual        # 高吞吐双并发 Agent (16 行单拍 DFlash2, 峰值 652/720 tok/s)
./run-qwen4.sh hermes          # Coding 双并发 Agent (UD-IQ4_XS parallel=2, 峰值 567/632 tok/s)
```

## 5. 离线校验全部 12 套 JSON 配置（不占用 GPU）

```bash
/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python -c "
import sys, glob
sys.path.insert(0, '/home/doot/repo/basalt-ada/Basalt-Ada')
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
from serve.engine.flags import flag_value
known = engine_flags_of('/home/doot/repo/basalt-ada/Basalt-Ada/build-v20/basalt')
cfgs = [x for x in sorted(glob.glob('/home/doot/repo/basalt-ada/configs/*.json')) if not x.endswith('.totals.json')]
assert len(cfgs) == 12, f'Expected 12 configs, got {len(cfgs)}'
for p in cfgs:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ['--config', p])[0]
    if known is not None:
        check_engine_flags(file_eng, known, p)
    print('OK:', p.split('/')[-1], 'alias=', a.alias, 'ctx=', flag_value(file_eng, '--max-context'), 'kv=', flag_value(file_eng, '--kv'), 'vision=', a.vision, 'parallel=', a.parallel)
"
```

## 6. 关键约束与安全红线（给所有 Agent / 维护者）

1. **100% 严格无损默认 + Vision 关闭 + 单流显存零增量隔离**：所有生产预设 `configs/*.json` 与标准性能门禁必须保持 `relaxed-drafting = 0.0`（不传 `--relaxed-drafting`）、`"vision": "off"`、`"ple-io": "direct"` + `4M` 行缓存；单流 `o.batch <= 1` 严格锁定 `kVerifyMaxT = 8`（`+0 B` 显存增量），仅双槽 `batch == 2` 启用 `kBatchVerifyMaxT = 16`。
2. **CUDA 栈帧硬红线**：单卡 `sm_89` 全体核函数栈帧必须 `<= 288 B`（当前实测 `280 B`），所有新增或修改的热路径内核必须通过 `cuobjdump -res-usage` 严格 **`0 B` 栈帧**审计。
3. **绝不修改原始权重与显卡功耗/频率设置**：`/mnt/storage/doot/models/` 全程只读；严禁覆盖系统已配置的显存频率（`11,901 MHz` 上限 / `200 W` 功耗墙）。
4. **启动推理前必查显存占用且不擅自注册常驻守护进程**：任何跑分或启动服务前必须先检查 `nvidia-smi` 空闲显存（需 `>= 11,000 MiB`），切勿在用户未同意时强杀运行中进程，保持手动按需启动（不注册 `systemd --user` 常驻服务）。
5. **Git 仓库边界与补丁卫生**：外层 `/home/doot/repo/basalt-ada` 仅跟踪脚本、12 套正交 JSON、测试套、纯文本 `patch/0001..0058-*.patch` 与文档（严禁提交 `.tgz` 包）；内层 `Basalt-Ada/` 保持在 `.gitignore` 中，双仓始终维护一一对应的 `iter/v<N>` 分支并在验收后通过 `--ff-only` 快进对齐 `main`。
