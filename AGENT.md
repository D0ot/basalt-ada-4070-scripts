# Basalt-Ada Local Workspace — AGENT.md

本工作区部署了基于 **[D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)**（跟踪上游 `KurrynDev13/Basalt-Ada` `5d0151ade4ef`）的本地 **Qwen4-35B-A3B (`Unsloth UD-IQ4_XS` & `UD-Q5_K_XL` + 原生 `MTP` + 5 层 `DFlash2`)** 严格无损推理环境，面向单卡 **RTX 4070 12 GB + Ryzen 9 9950X + 64 GB DDR5** 工作站的长上下文 Coding Agent 推理。

用户向启动与调用说明见 [README.md](./README.md)；本文件面向本地自动化 Agent（`agy`）与维护者，记录**双仓库版本对齐红线、隔离版本化构建规范**、权重转换流水线、配置校验与安全红线。

---

## 1. 双仓库 1:1 版本分支与隔离构建目录规范（强制红线）

外层脚本与配置仓库（`D0ot/basalt-ada-4070-scripts`，本地路径 `/home/doot/repo/basalt-ada`）与内层引擎仓库（`D0ot/Basalt-Ada`，本地路径 `/home/doot/repo/basalt-ada/Basalt-Ada`）**必须严格遵守带版本号的 1:1 分支与构建目录映射规则**，彻底杜绝无版本分支名（如历史遗留的 `local/sm89-qwen4-patches`）与外层 `main` 错位或 `bin/` 二进制互相覆盖的问题：

1. **双仓库分支名必须带版本号且 1:1 严格对应**：
   - 每一轮迭代在**两个仓库中同时使用完全相同的分支名 `iter/v<N>`**（例如 `iter/v7`、`iter/v8`、`iter/v9`）。
   - 开始任何新一轮实验前，必须在两个仓库同步基于上一轮已验证基线切出 `iter/v<N>`；外层 `basalt-ada-4070-scripts` 的 `main` 分支仅跟踪当前最新通过门禁的 `iter/v<N>`。
   - **禁止**在无版本号分支上直接堆叠新补丁，也禁止出现外层与内层迭代号不一致的状态。
2. **不修改 `Basalt-Ada` 构建系统，通过外层 `./build-basalt.sh` 实现 CMake 构建目录与二进制版本化**：
   - **严禁为了改输出路径而侵入修改 `Basalt-Ada` 的 `CMakeLists.txt` 或 `cmake/platform.cmake`**，保持内层仓库补丁纯粹聚焦于引擎与 CUDA 算子。
   - 每一轮 `iter/v<N>` 必须通过外层脚本 `./build-basalt.sh v<N>` 编译到独立的 **`Basalt-Ada/build-v<N>/`** 目录（如 `Basalt-Ada/build-v7/`、`Basalt-Ada/build-v8/`）。
   - `./build-basalt.sh` 会在编译前自动保护现有 `Basalt-Ada/bin/`，并在链接完成后将 `{basalt, basalt-bench, basalt-probe, basalt-vision}` 与 `basalt-device`、`BUILD_INFO.txt` 完整归档进 `Basalt-Ada/build-v<N>/`：
     - 因为 `Basalt-Ada/build-v<N>/basalt` 距离仓库根目录恰好两级，`platform::install_root()` 原生解析回 `Basalt-Ada/`（`serve/`、`.venv/`、`data/profiles/`、`data/bench/` 100% 正常工作）。
     - `basalt-bench` 与 `basalt-probe` 的 `default_engine()` 原生优先查找同目录 `basalt`，因此直接运行 `./Basalt-Ada/build-v7/basalt-bench` 与 `./Basalt-Ada/build-v8/basalt-bench` 即可随时进行零重编 A/B 回归对比。
     - `./run-qwen4.sh` 支持 `--build v7` / `--build v8`（或环境变量 `BASALT_BUILD=v8`），未显式指定时自动匹配当前 `iter/v<N>` 对应的 `Basalt-Ada/build-v<N>/basalt`。

3. **人工与本地 Agent 执行等价性红线（每轮必须交付确定性一键测试脚本 `./test-iter<N>.sh`）**：
   - 本地测试同时面向**用户手动运行**（当本地 Agent 不可用或忙碌时）与**本地 Agent 自动运行**，执行主体不同**绝不能影响任何测试指标或结论**。
   - 每一轮 `iter/v<N>` 必须在仓库根目录配套提供自包含、固定随机种子（`--seed 42`）、固定上下文提示词与采样温度（`0.6` / `1.0`）、自动启停服务并自动产出完整 Markdown 结果表的脚本 `./test-iter<N>.sh`（例如 `./test-iter8.sh` -> 自动生成 `docs/basalt_ada_test_results_iteration8.md`）。
   - 严禁依赖口头临时拼凑的不同 Prompt 或未固定种子的散乱手工 curl 命令做跨版本对比。

### 当前版本映射表

| 迭代版本 | 外层仓库 `basalt-ada-4070-scripts` | 内层引擎仓库 `Basalt-Ada` | 本地隔离构建目录 | 状态与核心内容 |
| :---: | :--- | :--- | :--- | :--- |
| **`v7`** | `iter/v7` (`575a868`) | `iter/v7` (`3d2d653bc778`) | `Basalt-Ada/build-v7/` | Iteration 7 冻结基线（`0001`–`0009`，含 `q80p` `Listed` `DFlash2`） |
| **`v8`** | `iter/v8`（同步 `main`） | `iter/v8` (`f530d79`) | `Basalt-Ada/build-v8/` | Iteration 8 严格无损优化栈（`0001`–`0012`：256-CTA 权重共享 Verify Router + `cm_` 异步事件序 + `Q6_K` `Listed` 草稿头） |

---

## 2. 硬件与工具链基线

| 组件 | 实测规格 / 版本 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4070（`12,282 MiB` VRAM，Ada Lovelace `sm_89`，46 SMs，显存上限 `11,901 MHz`，Driver `620.73.04` / CUDA 13.5，PCIe 4.0 x16 H2D `26.8 GB/s`，200 W 功耗墙） |
| **CPU / RAM** | AMD Ryzen 9 9950X（16C/32T，`avx512f/bw/vl/dq/vnni/vbmi/bf16 + bmi2`，RAM 读速 `76.6 GB/s`）/ 64 GB DDR5-6000 + 16 GiB ZRAM |
| **CUDA / 编译器** | CUDA Toolkit `13.2.51`（`/opt/cuda/bin/nvcc`）+ `gcc-15` / `g++-15`（`15.3.0`，规避系统 GCC 16 不兼容）+ `cmake 4.5.1` + `ninja 1.13.2` |
| **Python 环境** | `uv 0.13.10` + 独立虚拟环境 `Basalt-Ada/.venv`（`CPython 3.12.12`，已装 `requirements.txt` 全部锁版本依赖） |
| **引擎基线** | 上游 `5d0151ade4ef` + 本地 `sm_89` 严格无损补丁栈 `patch/0001..0012-*.patch`（`relaxed-drafting = 0.0`） |

---

## 3. 目录与关键资产索引

| 路径 | 角色与状态 |
| :--- | :--- |
| `build-basalt.sh` | **版本化构建与切换脚本**（支持 `./build-basalt.sh v8 --testing`、`--snapshot-bin v7`、`--use v7|v8`、`--list`，强制校验双仓库 `iter/v<N>` 一致性） |
| `run-qwen4.sh` | **统一服务启动脚本**（支持 `--build v8|v7` 或 `BASALT_BUILD=v8` 选择版本化二进制，支持 `q5` / `iq4` 等全部预设） |
| `patch/0001..0012-*.patch` | 当前 `iter/v8` 相对上游 `5d0151ade4ef` 的 12 份可重放 `git format-patch` 序列（打包备份于 `iteration8_patches.tgz`） |
| `configs/basalt-qwen4-*.json` | 16 套生产预设配置（`UD-IQ4_XS` 12 套 + `UD-Q5_K_XL` 4 套，每个预设具备独立量化/上下文后缀 `alias`） |
| `docs/basalt_ada_deployment_plan_iteration8.md` | **Iteration 8 本地测试与 A/B 验证执行指南** |
| `Basalt-Ada/build-v7/`、`Basalt-Ada/build-v8/` | 各迭代独立 CMake 构建目录与完整可执行二进制归档（`basalt`、`basalt-bench`、`basalt-probe`、`basalt-vision`、`basalt-device`、`BUILD_INFO.txt`） |
| `/mnt/storage/doot/models/unsloth/` | **只读原始权重**（`UD-IQ4_XS`、`UD-Q5_K_XL`、MTP 与 `DFlash2` GGUF） |
| `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt` | 4-bit `.basalt` v2 单文件包（含 `Q8_0` MTP 与 5 层 `DFlash2`） |
| `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt` | 5-bit `.basalt` v2 单文件包（`41.490 GiB`，16 sections，含 `Q8_0` MTP 与 5 层 `DFlash2`） |
| `/mnt/storage/doot/models/basalt/conv_cache/` | Basalt-Ada 三级 NVMe `.bcs` 块级去重会话缓存目录 |

---

## 4. 版本化编译、快照归档与 A/B 切换标准流程

```bash
cd /home/doot/repo/basalt-ada

# 1. 若当前 Basalt-Ada/bin/ 仍存放旧版 v7 产物且尚未归档 build-v7，可一键无损快照保留：
./build-basalt.sh --snapshot-bin v7

# 2. 双仓库同步检出目标版本分支（以 iter/v8 为例）
git checkout iter/v8
git -C Basalt-Ada fetch origin
git -C Basalt-Ada checkout iter/v8

# 3. 编译到独立的 Basalt-Ada/build-v8/（首次验证带 --testing 编译全部 Parity 门禁）
./build-basalt.sh v8 --testing

# 4. 查看本机已归档的全部版本化构建产物
./build-basalt.sh --list

# 5. 同机零重编 A/B 对比（v7 vs v8）
./Basalt-Ada/build-v7/basalt-bench --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv int8 --max-context 262144 --drafter dflash2 --spec 8 --resident-experts --ple-io ram
./Basalt-Ada/build-v8/basalt-bench --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv int8 --max-context 262144 --drafter dflash2 --spec 8 --resident-experts --ple-io ram

# 6. 指定版本启动 HTTP 服务
./run-qwen4.sh --build v8 q5
./run-qwen4.sh --build v7 iq4 --port 8081
```

---

## 5. 权重转换与校验流水线

1. **`qwen4exp` 转换要点**：使用 `--mtp-source`（以及 `--dflash-source` 打包 5 层 `DFlash2` 草稿器）并附加 `--compat-bf16`；`--verify` 校验正常输出所有段 `sha256 ok`、所有源张量 `0 differ`。
2. **离线校验全部 JSON 配置（不占用 GPU）**：

```bash
/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python -c "
import sys, glob
sys.path.insert(0, '/home/doot/repo/basalt-ada/Basalt-Ada')
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
known = engine_flags_of('/home/doot/repo/basalt-ada/Basalt-Ada/build-v8/basalt')
for p in [x for x in sorted(glob.glob('/home/doot/repo/basalt-ada/configs/basalt-qwen4-*.json')) if not x.endswith('.totals.json')]:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ['--config', p])[0]
    check_engine_flags(file_eng, known, p)
    print('OK:', p.split('/')[-1], 'alias=', a.alias, 'parallel=', a.parallel, 'flags=', len(file_eng))
"
```

---

## 6. 关键约束与安全红线（给所有 Agent / 维护者）

1. **100% 严格无损原则**：所有生产预设与标准评测必须保持 `relaxed-drafting = 0.0`（不传 `--relaxed-drafting`），严禁将有损投机混入无损基准结果。
2. **绝不修改原始权重与显卡超频设置**：`/mnt/storage/doot/models/unsloth/` 全程只读；严禁覆盖系统已配置的显存频率（`11,901 MHz` 上限 / `200 W` 功耗墙）。
3. **启动推理前必查显存占用**：本机可能同时运行其他推理进程或占用 `8080` 端口。任何测试、跑分或启动服务前必须先检查 `nvidia-smi` 空闲显存（需 ≥ 11,000 MiB），切勿在用户未同意的情况下强杀运行中的进程。
4. **不擅自注册后台守护服务**：保持手动按需启动，不自动注册 `systemd --user` 常驻服务。
5. **客户端采样温度与锁页内存提示**：
   - Qwen4 GGUF 元数据默认 `temperature = 1.0`（`serve/engine/modelfile.py`）；若 Agent 客户端请求体未显式传 `temperature`（如 `0.6`），服务端会按 `1.0` 高熵采样，导致无损投机接受率自然下降约 `15%–20%`。对比测试时须固定请求 `temperature`。
   - 若交互 Shell `ulimit -l` 仅为 `8192` KiB，`--ple-io ram` 会打印 `PLE table lock incomplete (mlock failed)` 并回退到普通可换出页（在 64 GB + ZRAM 压力下可能偶发轻微抖动）；建议在 `/etc/security/limits.d/99-memlock.conf` 配置 `@wheel soft/hard memlock unlimited` 使 `PLE` 表 100% 物理锁页。
6. **Git 仓库边界**：外层 `/home/doot/repo/basalt-ada` 仅跟踪脚本、预设 JSON、补丁归档与文档；内层 `Basalt-Ada/` 保持在 `.gitignore` 中，但两个仓库必须始终维护一一对应的 `iter/v<N>` 分支。
