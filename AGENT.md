# Basalt-Ada Local Workspace — AGENT.md

本工作区部署了基于 **[D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)**（跟踪 `KurrynDev13/Basalt-Ada` `620095845f86` + `jesdga95/basalt` 精选无损移植 + 本地 `sm_89` 11 主题正交补丁栈 `patch/0001..0011-*.patch`）的本地 **Qwen4-35B-A3B (`UD-IQ4_XS` / `UD-Q5_K_XL` / `GSQ-RCO-IQ3_XXS + Q8_0 Engram` + 原生 `MTP` + 5 层 `DFlash2`)** 严格无损推理环境，面向单卡 **RTX 4070 12 GB + Ryzen 9 9950X + 64 GB DDR5** 工作站的 Coding Agent、技术调研/深度学习与日常多任务 Agent（Hermes Agent）推理。

用户向启动与调用说明见 [README.md](./README.md)；本文件面向本地自动化 Agent（`agy`）与维护者，记录**双仓库版本对齐红线、隔离版本化构建规范**、11 主题正交补丁栈维护规程、确定性测试规程、9 套正交配置矩阵（当前保持 `"vision": "off"`、原生 1M 上下文 `<=512K` 禁止误启 YaRN）与安全红线。

## 1. 双仓库 1:1 版本分支与隔离构建目录规范（强制红线）

外层脚本与配置仓库（`D0ot/basalt-ada-4070-scripts`，本地路径 `/home/doot/repo/basalt-ada`）与内层引擎仓库（`D0ot/Basalt-Ada`，本地路径 `/home/doot/repo/basalt-ada/Basalt-Ada`）**必须严格遵守带版本号的 1:1 分支与构建目录映射规则**：

1. **双仓库分支名必须带版本号且 1:1 严格对应**：
   - 每一轮迭代在**两个仓库中同时使用完全相同的分支名 `iter/v<N>`**（例如 `iter/v10`、`iter/v11`、`iter/v12`）。
   - 外层 `basalt-ada-4070-scripts` 的 `main` 分支仅在最新 `iter/v<N>` 完成全量硬件门禁验证后通过 `--ff-only` 快进对齐；历史线性 43 补丁栈完整保留在 `iter/v11` 与标签 `archive/iter-v11-linear43`（`0ec0d28efe1d`）。
   - **禁止**在无版本号分支上直接堆叠新补丁，也禁止出现外层与内层迭代号不一致的状态。
2. **不修改 `Basalt-Ada` 构建系统，通过外层 `./build-basalt.sh` 实现 CMake 构建目录与二进制版本化**：
   - **严禁为了改输出路径而侵入修改 `Basalt-Ada` 的 `CMakeLists.txt` 或 `cmake/platform.cmake`**，保持内层仓库补丁纯粹聚焦于引擎与 CUDA 算子。
   - 每一轮 `iter/v<N>` 必须通过外层脚本 `./build-basalt.sh v<N>` 编译到独立的 **`Basalt-Ada/build-v<N>/`** 目录（如 `Basalt-Ada/build-v11/`、`Basalt-Ada/build-v12/`）。
   - `./build-basalt.sh` 自动将 `{basalt, basalt-bench, basalt-probe, basalt-vision}` 与 `basalt-device`、`BUILD_INFO.txt` 归档进 `Basalt-Ada/build-v<N>/`；`./run-qwen4.sh` 支持 `--build v11` / `--build v12`（或 `BASALT_BUILD=v12`），未显式指定时自动优先匹配当前 `iter/v<N>` 或 `build-v12`。
3. **语义化正交主题提交栈（Conventional Commits，纯文本 `patch/*.patch` 归档）**：
   - 自 `iter/v12` 起，内层 `Basalt-Ada` 以 `kurryn/main`（`620095845f868e4cb618fd3e092905a35fe31ecb`）为干净上游锚点，将历史 43 份线性补丁零字节等价收敛为 **6 笔正交基础主题提交 (`0001..0006`)**，并在其上叠加 **5 笔 `iter/v12` 性能与 RoPE 修复提交 (`0007..0011`)**，全栈仅 **11 份**纯文本 `patch/0001..0011-*.patch`（严禁归档 `.tgz` 压缩包）。
4. **人工与本地 Agent 执行等价性红线（每轮必须归档 `./tests/test-iter<N>.sh`）**：
   - 本地测试同时面向**用户手动运行**与**本地 Agent 自动运行**，执行主体不同**绝不能影响任何测试指标或结论**。
   - 每一轮 `iter/v<N>` 必须在 `tests/` 目录下归档自包含、固定随机种子（`--seed 42`）、自动启停服务并自动产出完整 Markdown 结果报告的脚本 `./tests/test-iter<N>.sh`（如 `./tests/test-iter12.sh` -> 自动生成 `docs/basalt_ada_test_results_iteration12.md`）。

### 当前版本映射表

| 迭代版本 | 外层仓库 `basalt-ada-4070-scripts` | 内层引擎仓库 `Basalt-Ada` | 本地隔离构建目录 | 状态与核心内容 |
| :---: | :--- | :--- | :--- | :--- |
| **`v7`–`v9`** | `iter/v7`..`iter/v9` | `iter/v7`..`iter/v9` | `Basalt-Ada/build-v7..v9/` | 早期无损基线（`DEC_MOE`、`G=8 QSA`、`Listed DFlash2`、256-CTA Router、2048 维融合 GDN） |
| **`v10` / `v10-gsq`** | `iter/v10` / `iter/v10-gsq` | `e39cb2166704` / `83a056cd8998` | `Basalt-Ada/build-v10{,-gsq}/` | `hc8_gr.cu` `uint4` 零冲突分块 + 27 组 GSQ-RCO 异构 `DEC_MOE` + `Q8_0` Engram 侧车打包流水线 |
| **`v11`** | `iter/v11` (`e74ca46b3297`) | `iter/v11` (`0ec0d28efe1d`, tag `archive/iter-v11-linear43`) | `Basalt-Ada/build-v11/` | 统一无损与 `64K-480K` 超长上下文验证栈（43 份历史线性补丁：共享 QSA 恒等页表、`IQ1_M gu2`、Half-0 `hc8_up_q8`、`<think>` `<tool_call>` 修复、`64K->480K` 全 28 组 100% 3-Needle 通过） |
| **`v12`** | `iter/v12` | `iter/v12` (`8bec11f02`, `kurryn/main` + 11 commits) | `Basalt-Ada/build-v12/` | **Iteration 12 精简 11 主题栈 + 冲击 `dl=2.5 -> 250 tok/s` 无损优化与 RoPE 审计修复栈**：`0001..0006` 与 `iter/v11` 树 0 字节等价；新增 `0007` 单 CTA 多 warp 路由、`0008` `n_ff=512` 32 行 `sub8` Down + 共享 `s_hq` + `IQ3_S` 共享 LUT、`0009` 多宽度 `DFlash2` Head CUDA Graph + 自适应 `4/7` 列门控（`BASALT_DF2_DYN_HEAD`）、`0010` Half-1 FFN 内联 IEEE `q8_1` 融合 + 40 层 `NE=256` `dec_moe_glue`（`BASALT_HC8_FFN_Q8`）、`0011` 传递原生 1M `orig_ctx` + `build_rope_table` 外提 `std::pow` + 消除未读取的 `128 MiB` `cos_tab`/`sin_tab` 死表分配（480K 净增 `+110~113` 热槽）+ `eval-relaxed-drafting.py` & 上游 PR 路线图（全配置保持 `"vision": "off"`、512K 原生 RoPE 无 YaRN） |

## 2. 硬件与工具链基线

| 组件 | 实测规格 / 版本 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4070（`12,282 MiB` VRAM，Ada Lovelace `sm_89`，46 SMs，显存上限 `11,901 MHz` = `571.2 GB/s`，Driver `620.73.04`，PCIe 4.0 x16 H2D `26.8 GB/s`，200 W 功耗墙） |
| **CPU / RAM** | AMD Ryzen 9 9950X（16C/32T，`avx512f/bw/vl/dq/vnni/vbmi/bf16 + bmi2`，RAM 读速 `76.6 GB/s`）/ 64 GB DDR5-6000 + 16 GiB ZRAM |
| **CUDA / 编译器** | CUDA Toolkit `13.2.51`（`/opt/cuda/bin/nvcc`）+ `gcc-15` / `g++-15`（`15.3.0`）+ `cmake 4.5.1` + `ninja 1.13.2` |
| **Python 环境** | `uv 0.13.10` + 独立虚拟环境 `Basalt-Ada/.venv`（`CPython 3.12.12`） |
| **引擎基线** | `KurrynDev13/Basalt-Ada@620095845f86` + 本地 11 主题正交补丁栈 `patch/0001..0011-*.patch`（生产默认 `relaxed-drafting = 0.0`, `"vision": "off"`） |

## 3. 目录与关键交付物索引

| 路径 | 角色与状态 |
| :--- | :--- |
| `build-basalt.sh` | **版本化构建与切换脚本**（支持 `./build-basalt.sh v12 --testing` 编译含 `hc8_parity`、`dec_moe_parity`、`route_window_parity` 在内的全部 29 个构建目标） |
| `run-qwen4.sh` | **统一服务启动脚本**（面向 Coding / GSQ 超长上下文 / Q5 调研 / Hermes 双并发路由 9 套正交 v2 JSON 配置，默认优先使用 `build-v12`） |
| `configs/qwen4-{iq4,gsq,q5}-{256k,512k,dual}.json` | **9 套精简正交 v2 生产配置**（全部保持 `"vision": "off"` 与 `rd=0.0` 严格无损，内置 `temp=0.6, top-p=0.95, top-k=20, kv-pool=true, answer-room=auto, conversation-cache-eviction=value`） |
| `patch/0001..0011-*.patch` | `iter/v12` 相对 `kurryn/main@620095845f86` 的 **11 份正交主题 `git format-patch` 序列**（`0001..0006` 0-diff 等价于 `iter/v11`，`0007..0010` 为 `iter/v12` 无损加速，`0011` 为 `qwen4exp` 原生 1M `orig_ctx` 与移除 `128 MiB` 死 RoPE 表修复） |
| `docs/basalt_ada_deployment_plan_iteration12.md` | **Iteration 12 架构优化、`dl=2.5 -> 250 tok/s` 时延预算拆解、10 主题补丁映射与实施手册** |
| `docs/upstream_pr_roadmap_v12.md` | **上游 `jesdga95/basalt` 同步策略与 P0/P1/P2 PR 拆分提交路线图** |
| `tests/test-iter12.sh` | **Iteration 12 五阶段自动化门禁、`BASALT_HC8_FFN_Q8` / `BASALT_DF2_DYN_HEAD` ABBA 消融、`v11` vs `v12` 对标与报告合成脚本** |
| `tests/eval-relaxed-drafting.py` | **有损投机 `relaxed-drafting` 独立精度评估套件**（C++20 `g++ -std=c++20 -O2` 编译级 `Pass@1`/`Pass@5` + 64K 多跳状态账本 + `<tool_call>` 零放行校验，支持 `--self-test`） |
| `tests/bench-longctx.py`、`tests/test-iter11.sh` | `64K->480K` 增量前缀缓存超长上下文 3-Needle 交叉评测套件与 Iteration 11 回归脚本 |
| `scripts/graft-mtp-v2.py`、`tests/test-mtp-v2.sh` | **MTP v2 原位原子嫁接与 A/B 对照套件**（以 `mtp-Qwen4-35B-A3B-BF16.gguf` 为源一次性更新 `mtp/*` + `hc8` + `meta`，支持 `--selftest`、`--dry-run`、0.2 秒逐比特 `--rollback` 及双并发 `*-dual` 评测） |
| `docs/basalt_ada_mtp_v2_graft_plan.md`、`docs/basalt_ada_mtp_v2_eval_report.md` | **MTP v2 原位原子嫁接实施手册与 `11,901 MHz` A/B 实测报告**（3 套包全段 SHA-256 与 0.85 s 回滚通过；单流 `tg struct +48.3%~+50.7%`，单流 `DFlash2` 仍快 `+11%~+40%` 且零扰动，`parallel=2` 满槽持平并附串行草稿源码级归因） |

## 4. 版本化编译与确定性回归标准流程

```bash
cd /home/doot/repo/basalt-ada

# 1. 双仓库同步切换到 iter/v12（注意：iter/v12 在 Basalt-Ada 上已重写收敛为 kurryn/main + 10 笔正交提交）
git fetch origin && git checkout iter/v12 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout -B iter/v12 origin/iter/v12

# 2. 编译到独立的 Basalt-Ada/build-v12/（含全部 29 个构建与 CUDA Parity 目标）
./build-basalt.sh v12 --testing

# 3. 一键运行 Iteration 12 全自动门禁 + ABBA 消融 + dl≈2.5 思考链实测（Agent 加 --runner agent）
./tests/test-iter12.sh

# 4. （可选）评估 relaxed-drafting {0.0, 0.40, 0.35, 0.30, 0.20} × 5 seeds 实际任务精度与提速曲线
./Basalt-Ada/.venv/bin/python ./tests/eval-relaxed-drafting.py --mode gsq --build v12

# 5. 日常启动服务
./run-qwen4.sh                 # 默认 Coding Agent (UD-IQ4_XS 256K)
./run-qwen4.sh gsq             # 高驻留高吞吐主力 (GSQ-RCO-IQ3_XXS 256K, 7,360 槽)
./run-qwen4.sh gsq-lowram      # 高驻留省内存模式 (NVMe Direct PLE, 省 ~20.3 GiB RAM)
./run-qwen4.sh hermes          # 日常双并发 Agent / Hermes Agent (parallel=2)
```

## 5. 离线校验全部 9 套 JSON 配置（不占用 GPU）

```bash
/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python -c "
import sys, glob
sys.path.insert(0, '/home/doot/repo/basalt-ada/Basalt-Ada')
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
known = engine_flags_of('/home/doot/repo/basalt-ada/Basalt-Ada/build-v12/basalt')
for p in [x for x in sorted(glob.glob('/home/doot/repo/basalt-ada/configs/*.json')) if not x.endswith('.totals.json')]:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ['--config', p])[0]
    check_engine_flags(file_eng, known, p)
    print('OK:', p.split('/')[-1], 'alias=', a.alias, 'vision=', a.vision, 'parallel=', a.parallel)
"
```

## 6. 关键约束与安全红线（给所有 Agent / 维护者）

1. **100% 严格无损默认 + Vision 暂不开启**：所有生产预设 `configs/*.json` 与标准性能门禁必须保持 `relaxed-drafting = 0.0`（不传 `--relaxed-drafting`）且 `"vision": "off"`；有损投机仅允许在独立的 `tests/eval-relaxed-drafting.py` 中专项量化。
2. **绝不修改原始权重与显卡超频设置**：`/mnt/storage/doot/models/` 全程只读；严禁覆盖系统已配置的显存频率（`11,901 MHz` 上限 / `200 W` 功耗墙）。
3. **启动推理前必查显存占用**：任何测试、跑分或启动服务前必须先检查 `nvidia-smi` 空闲显存（需 ≥ 11,000 MiB），切勿在用户未同意的情况下强杀运行中的进程。
4. **不擅自注册后台守护服务**：保持手动按需启动，不自动注册 `systemd --user` 常驻服务。
5. **Git 仓库边界与补丁卫生**：外层 `/home/doot/repo/basalt-ada` 仅跟踪脚本、9 套正交 JSON、测试套、纯文本 `patch/0001..0011-*.patch` 与文档（严禁提交 `.tgz` 包）；内层 `Basalt-Ada/` 保持在 `.gitignore` 中，双仓始终维护一一对应的 `iter/v<N>` 分支。
