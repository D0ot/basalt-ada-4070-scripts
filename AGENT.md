# Basalt-Ada Local Workspace — AGENT.md

本工作区部署了基于 **[D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)**（跟踪上游 `KurrynDev13/Basalt-Ada` `5d0151ade4ef` + `jesdga95/basalt` `v0.7.1` 精选移植）的本地 **Qwen4-35B-A3B (`UD-IQ4_XS` / `UD-Q5_K_XL` / `GSQ-RCO-IQ3_XXS + Q8_0 Engram` + 原生 `MTP` + 5 层 `DFlash2`)** 严格无损推理环境，面向单卡 **RTX 4070 12 GB + Ryzen 9 9950X + 64 GB DDR5** 工作站的 Coding Agent、技术调研/深度学习与日常多任务 Agent（Hermes Agent）推理。

用户向启动与调用说明见 [README.md](./README.md)；本文件面向本地自动化 Agent（`agy`）与维护者，记录**双仓库版本对齐红线、隔离版本化构建规范**、确定性测试规程、精简后 9 套正交配置矩阵与安全红线。

## 1. 双仓库 1:1 版本分支与隔离构建目录规范（强制红线）

外层脚本与配置仓库（`D0ot/basalt-ada-4070-scripts`，本地路径 `/home/doot/repo/basalt-ada`）与内层引擎仓库（`D0ot/Basalt-Ada`，本地路径 `/home/doot/repo/basalt-ada/Basalt-Ada`）**必须严格遵守带版本号的 1:1 分支与构建目录映射规则**：

1. **双仓库分支名必须带版本号且 1:1 严格对应**：
   - 每一轮迭代在**两个仓库中同时使用完全相同的分支名 `iter/v<N>`**（例如 `iter/v7`、`iter/v8`、`iter/v9`）。
   - 开始任何新一轮实验前，必须在两个仓库同步基于上一轮已验证基线切出 `iter/v<N>`；外层 `basalt-ada-4070-scripts` 的 `main` 分支仅跟踪当前最新通过门禁的 `iter/v<N>`。
   - **禁止**在无版本号分支上直接堆叠新补丁，也禁止出现外层与内层迭代号不一致的状态。
2. **不修改 `Basalt-Ada` 构建系统，通过外层 `./build-basalt.sh` 实现 CMake 构建目录与二进制版本化**：
   - **严禁为了改输出路径而侵入修改 `Basalt-Ada` 的 `CMakeLists.txt` 或 `cmake/platform.cmake`**，保持内层仓库补丁纯粹聚焦于引擎与 CUDA 算子。
   - 每一轮 `iter/v<N>` 必须通过外层脚本 `./build-basalt.sh v<N>` 编译到独立的 **`Basalt-Ada/build-v<N>/`** 目录（如 `Basalt-Ada/build-v8/`、`Basalt-Ada/build-v9/`）。
   - `./build-basalt.sh` 自动将 `{basalt, basalt-bench, basalt-probe, basalt-vision}` 与 `basalt-device`、`BUILD_INFO.txt` 归档进 `Basalt-Ada/build-v<N>/`；`./run-qwen4.sh` 支持 `--build v8` / `--build v9`（或 `BASALT_BUILD=v9`），未显式指定时自动匹配当前 `iter/v<N>`。
3. **语义化原子提交规范（Conventional Commits，禁止细碎 bisect 微提交）**：
   - 所有后续提交必须按**语义自包含的原子单元**组织，遵循社区 Conventional Commits 规范（`feat(scope): ...`、`perf(scope): ...`、`fix(scope): ...`、`docs(scope): ...`、`test(scope): ...`），禁止为潜在 bisect 人为拆出零碎微提交。
4. **人工与本地 Agent 执行等价性红线（每轮必须归档 `./tests/test-iter<N>.sh`）**：
   - 本地测试同时面向**用户手动运行**与**本地 Agent 自动运行**，执行主体不同**绝不能影响任何测试指标或结论**。
   - 每一轮 `iter/v<N>` 必须在 `tests/` 目录下归档自包含、固定随机种子（`--seed 42`）、固定提示词与采样温度（`0.6` / `1.0`）、自动启停服务并自动产出完整 Markdown 结果报告的脚本 `./tests/test-iter<N>.sh`（例如 `./tests/test-iter9.sh` -> 自动生成 `docs/basalt_ada_test_results_iteration9.md`），如实记录单次触发主体（`manual` 或 `agent`）。

### 当前版本映射表

| 迭代版本 | 外层仓库 `basalt-ada-4070-scripts` | 内层引擎仓库 `Basalt-Ada` | 本地隔离构建目录 | 状态与核心内容 |
| :---: | :--- | :--- | :--- | :--- |
| **`v7`** | `iter/v7` (`575a868`) | `iter/v7` (`3d2d653bc778`) | `Basalt-Ada/build-v7/` | Iteration 7 冻结基线（`0001`–`0009`，含 `q80p` `Listed` `DFlash2`） |
| **`v8`** | `iter/v8` (`afbbe2e`) | `iter/v8` (`f530d79f170c`) | `Basalt-Ada/build-v8/` | Iteration 8 严格无损优化栈（`0001`–`0012`：256-CTA 权重共享 Verify Router + `cm_` 异步事件序 + `Q6_K` `Listed` 草稿头） |
| **`v9`** | `iter/v9` | `iter/v9` (`495ff3f9daf0`) | `Basalt-Ada/build-v9/` | Iteration 9 严格无损收口栈（`0001`–`0013`：解锁 30 层 2048 维融合 GDN 递推 + `z` 侧流并发 `gdnf=3` + `sm_89` `dec_gdn_parity` + 6 套正交 v2 JSON 配置矩阵；`hc8` 共享内存分块重构顺延至 `iter/v10`） |
| **`v10`** | `iter/v10` | `iter/v10` (`e39cb2166704`) | `Basalt-Ada/build-v10/` | Iteration 10 严格无损优化栈（基于 `iter/v9` 新增 19 个独立可 bisect 原子提交：同步 `KurrynDev13/Basalt-Ada` 8 提交 + `jesdga95/basalt` 65K 预填充上限 / `value` 价值淘汰会话缓存 / 分段零溢出 GDN 批递推 / `DFlash2` BF16 尾融合与 `LM Head` 并发早提交 + `dense_ops_parity` `sm_89` cluster 守卫 + `hc8_gr.cu` `uint4` 多行复用 & 零 Bank 冲突 8-lane 重构；`UD-IQ4_XS` `tg struct` 达 `420.5 tok/s`） |
| **`v10-gsq`** | `iter/v10-gsq` | `iter/v10-gsq` (`83a056cd8998`) | `Basalt-Ada/build-v10-gsq/` | Iteration 10-GSQ 专项栈（同步 `iter/v10` 全部无损优化 + 3 笔语义化提交 `0033..0035`：解锁 27 组 GSQ-RCO 异构 i-quant `DEC_MOE`、支持 QSA 常驻 `BF16` `attn_k/v` 投影、`convert.py --sections-from` 单遍嫁接 `dflash2/data` 并原生接纳独立 `Q8_0` Engram 侧车 GGUF + `scripts/pack-gsq-rco.sh` 8 项不变量密码学审计流水线 + `qwen4-gsq-{256k,512k,dual}.json`） |
| **`v11`** | `iter/v11` | `iter/v11` (`0ec0d28efe1d`) | `Basalt-Ada/build-v11/` | **Iteration 11 统一无损与超长上下文优化栈**（合流 `iter/v10` + `iter/v10-gsq` 并新增 6 笔语义化提交 `0038..0043`：全显存 QSA 共享单份恒等页表 + 移除单卡冗余 CPU-miss 二次 staging；解耦 `dm_experts_gu/down` 消除 69 路笛卡尔积膨胀并加固 `prompt_split` 检查点；为 `IQ1_M` (`type 29`) 新增 `gu2::Fmt2<29>` 双行共享内存 LUT 内核；在 40 层 Half-0 与 `output_hc` 融合 `hc8_up_q8_kernel` 内联 FTZ PTX `block_q8_1` 量化（每窗口省 41 次 launch，实测纯 `T=1` `+2.17%` / `T=2..4` `-0.8%~-0.9%` / `T=8` 零退化，保留 `BASALT_HC8_ATTN_Q8=1` 默认）；修复 `<think>` 内嵌 `<tool_call>` `#1391` 与 Codex `additional_tools` 及 `sm_89` TMA/stream 守卫 + `tests/bench-longctx.py` & `tests/test-iter11.sh` `64K-480K` 全 28 组 100% 3-Needle 交叉实测通过） |

## 2. 硬件与工具链基线

| 组件 | 实测规格 / 版本 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4070（`12,282 MiB` VRAM，Ada Lovelace `sm_89`，46 SMs，显存上限 `11,901 MHz`，Driver `620.73.04` / CUDA 13.5，PCIe 4.0 x16 H2D `26.8 GB/s`，200 W 功耗墙） |
| **CPU / RAM** | AMD Ryzen 9 9950X（16C/32T，`avx512f/bw/vl/dq/vnni/vbmi/bf16 + bmi2`，RAM 读速 `76.6 GB/s`）/ 64 GB DDR5-6000 + 16 GiB ZRAM |
| **CUDA / 编译器** | CUDA Toolkit `13.2.51`（`/opt/cuda/bin/nvcc`）+ `gcc-15` / `g++-15`（`15.3.0`）+ `cmake 4.5.1` + `ninja 1.13.2` |
| **Python 环境** | `uv 0.13.10` + 独立虚拟环境 `Basalt-Ada/.venv`（`CPython 3.12.12`） |
| **引擎基线** | 上游 `5d0151ade4ef` + 本地 `sm_89` 严格无损补丁栈 `patch/0001..0043-*.patch`（`iteration11_patches.tgz`，`relaxed-drafting = 0.0`） |

## 3. 目录与 9 套正交配置矩阵索引

| 路径 | 角色与状态 |
| :--- | :--- |
| `build-basalt.sh` | **版本化构建与切换脚本**（支持 `./build-basalt.sh v10 --testing` 编译含 `hc8_parity`、`gdn_seg_split_parity`、`dense_ops_parity`、`dec_gdn_parity` 在内的全部 25 个构建目标 / 22 项门禁测试） |
| `run-qwen4.sh` | **统一服务启动脚本**（面向 3 大日常场景路由 6 套正交 v2 JSON 配置与零文件 CLI 诊断覆盖） |
| `configs/qwen4-{iq4,q5}-{256k,512k,dual}.json` | **6 套精简正交 v2 生产配置**（区分量化 `alias`：`qwen4-35b-a3b-ud-iq4_xs` 与 `qwen4-35b-a3b-ud-q5_k_xl`，全程 `rd=0.0` 严格无损，内置 `temp=0.6, top-p=0.95, top-k=20, kv-pool=true, answer-room=auto, conversation-cache-eviction=value`） |
| `tests/test-iter8.sh`、`tests/test-iter9.sh`、`tests/test-iter10.sh` | 各轮确定性一键回归与 A/B 实测脚本（`seed=42`） |
| `patch/0001..0043-*.patch` | 当前 `iter/v11` 相对上游 `5d0151ade4ef` 的 43 份可重放 `git format-patch` 序列（打包备份于 `iteration11_patches.tgz`） |
| `docs/basalt_ada_deployment_plan_iteration10.md` | **Iteration 10 架构演进、17 笔原子提交 bisect 映射表与本地 Agent 标准实施手册** |
| `docs/basalt_ada_implementation_report_iteration10.md` | **Iteration 10 实测验证与实施总结报告**（全 22 项门禁 + `v9` vs `v10` 严格无损 A/B 对标） |
| `scripts/pack-gsq-rco.sh` | **GSQ-RCO + INT8 (`Q8_0`) Engram 五阶段可审计打包与 `--verify` 回读脚本**（自动产出 `docs/basalt_ada_gsq_model_prep_{manifest.json,report.md}`） |
| `configs/qwen4-gsq-{256k,512k,dual}.json` | **GSQ-RCO-IQ3_XXS (`qwen4-35b-a3b-gsq-rco-iq3_xxs`) 三套无损预设配置**（独立 `conv_cache_gsq` 与 `qwen4exp-gsq-iq3xxs.prof` 保存路径） |
| `tests/test-iter10-gsq.sh`、`docs/basalt_ada_deployment_plan_iteration10_gsq.md` | **Iteration 10-GSQ 确定性门禁/A-B-C 跑分套件与本地 Agent 模型处理/试验方案** |
| `tests/bench-longctx.py`、`tests/test-iter11.sh`、`docs/basalt_ada_deployment_plan_iteration11.md` | **Iteration 11 统一门禁、`BASALT_HC8_ATTN_Q8=0/1` 消融与 `64K->480K` 增量前缀缓存超长上下文交叉评测套件** |
| `docs/basalt_ada_implementation_report_iteration11.md` | **Iteration 11 实测验证与实施总结报告**（全 27 项门禁 + Commit 3/4 消融保留判定 + `64K->480K` 100% 3-Needle 交叉实测） |

## 4. 版本化编译与确定性回归标准流程

```bash
cd /home/doot/repo/basalt-ada

# 1. 双仓库同步快进拉取 iter/v11 版本
git fetch origin && git checkout iter/v11 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v11 && git -C Basalt-Ada pull --ff-only

# 2. 编译到独立的 Basalt-Ada/build-v11/（含 hc8_parity、qsa_parity、kv_hybrid_parity、dec_moe_parity 等 29 个构建目标）
./build-basalt.sh v11 --testing

# 3. 一键运行 Iteration 11 全自动门禁 + Commit-4 消融 + 64K-480K 超长上下文评测（Agent 加 --runner agent）
./tests/test-iter11.sh

# 4. 日常启动服务
./run-qwen4.sh                 # 默认 Coding Agent (UD-IQ4_XS 256K)
./run-qwen4.sh q5-lowram       # 技术调研高精省内存模式 (UD-Q5_K_XL 256K + Direct PLE)
./run-qwen4.sh hermes          # 日常双并发 Agent / Hermes Agent (UD-IQ4_XS parallel=2)
```

## 5. 离线校验全部 9 套 JSON 配置（不占用 GPU）

```bash
/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python -c "
import sys, glob
sys.path.insert(0, '/home/doot/repo/basalt-ada/Basalt-Ada')
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
known = engine_flags_of('/home/doot/repo/basalt-ada/Basalt-Ada/build-v11/basalt')
for p in [x for x in sorted(glob.glob('/home/doot/repo/basalt-ada/configs/*.json')) if not x.endswith('.totals.json')]:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ['--config', p])[0]
    check_engine_flags(file_eng, known, p)
    print('OK:', p.split('/')[-1], 'alias=', a.alias, 'parallel=', a.parallel, 'kv_pool=', a.kv_pool, 'temp=', a.temperature)
"
```

## 6. 关键约束与安全红线（给所有 Agent / 维护者）

1. **100% 严格无损原则**：所有生产预设与标准评测必须保持 `relaxed-drafting = 0.0`（不传 `--relaxed-drafting`），严禁将有损投机混入无损基准结果。
2. **绝不修改原始权重与显卡超频设置**：`/mnt/storage/doot/models/unsloth/` 全程只读；严禁覆盖系统已配置的显存频率（`11,901 MHz` 上限 / `200 W` 功耗墙）。
3. **启动推理前必查显存占用**：任何测试、跑分或启动服务前必须先检查 `nvidia-smi` 空闲显存（需 ≥ 11,000 MiB），切勿在用户未同意的情况下强杀运行中的进程。
4. **不擅自注册后台守护服务**：保持手动按需启动，不自动注册 `systemd --user` 常驻服务。
5. **锁页内存提示**：若交互 Shell `ulimit -l` 仅为 `8192` KiB，`--ple-io ram` 会回退到可换出页；可在 `/etc/security/limits.d/99-memlock.conf` 配置 `@wheel soft/hard memlock unlimited` 使 `PLE` 表 100% 物理锁页，或直接使用 `./run-qwen4.sh q5-lowram`（`--ple-io direct`）。
6. **Git 仓库边界**：外层 `/home/doot/repo/basalt-ada` 仅跟踪脚本、6 套正交 JSON、测试套、补丁归档与文档；内层 `Basalt-Ada/` 保持在 `.gitignore` 中，两个仓库始终维护一一对应的 `iter/v<N>` 分支。
