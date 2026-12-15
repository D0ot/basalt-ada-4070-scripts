# Basalt-Ada Local Workspace (`Qwen4-35B-A3B` 全量化 · 解锁版 `sm_89` 2×TC)

本工作区面向本地工作站（**NVIDIA GeForce RTX 4070 12 GB [`sm_89`, 46 SMs, 36 MiB L2, `gpu_unlock` 双倍 FP32-acc Tensor Core `~89.82 TFLOPS @ 200W`, `11,901 MHz` GDDR6X] + AMD Ryzen 9 9950X + 64 GB DDR5-6000**），提供 [D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)（CUDA 13.2 / GCC 15.3）的隔离版本化构建、确定性验收套件与 **12 套正交无损场景预设**（`256K / 512K / 1M / dual`）。全线锁定 `"vision": "off"`、**100% 严格无损 `relaxed-drafting = 0.0`**，并统一挂载外部共享 `Q8_0` Engram 表（`"ple-io": "direct"` + `"ple-row-cache": 4194304` 约 `544 MiB` 行缓存，单包节省 `~14–20 GiB` 主机内存且零解码退化）：

- **`GSQ-RCO-IQ3_XXS + 共享 Q8_0 Engram`**（API 别名 `qwen4-35b-a3b-gsq-rco-iq3_xxs`）：高驻留超长上下文与双并发主力包（3.25-bpw RCO 异构专家）。
  - 单流 `512K`（`nvfp4 + fp32` 索引）：常驻 **`7,549` 个显存热专家槽**，`pp16384 = 7,161 tok/s`，严格无损 `tg struct = 529.2` / `conv = 277.4` / `prose = 225.8 tok/s`。
  - 单流 `1M`（`1,048,576` 双层流式 `nvfp4 + fp32` + `128K` 热窗）：全程锁定 **`5,818` 个显存热专家槽**，`64K -> 1,013K` 渐进 `36/36` 三针全中（冷预填充 `6,541 -> 2,916 tok/s`，`1,013K` 多轮解码 `246.1 tok/s`）。
  - 双流并发 `gsq-dual`（`parallel=2`，`7,090` 槽）：搭载 **3-store 双槽 16 行无损 `DFlash2` + 原生单拍 16 行 `sm_89` 验证核**，实测 `struct+struct` 达 **HTTP `652.4` / 引擎 `720.1 tok/s`**，`code+code` 达 **HTTP `413.2` / 引擎 `477.1 tok/s`**，支持 `ov_active` 长提示词后台重叠预填充。
- **`UD-IQ4_XS + 共享 Q8_0 Engram`**（API 别名 `qwen4-35b-a3b-ud-iq4_xs`）：高吞吐 Coding Agent 默认主力包（4.25-bpw）。
  - 单流 `512K`（`nvfp4 + fp32` 索引）：常驻 **`5,057` 个显存热专家槽**，`pp16384 = 6,883 tok/s`，严格无损 `tg struct = 459.6–476.8` / `conv = 223.2–241.2` / `prose = 202.7 tok/s`；`1M` 流式常驻 **`3,969` 槽**（`1,013K` 三针全中，多轮解码 `221.5 tok/s`）。
  - 双流并发 `iq4-dual` / `hermes`（`parallel=2`，`4,770` 槽）：原生单拍 16 行 `DFlash2` 下 `struct+struct` 达 **HTTP `567.0` / 引擎 `631.8 tok/s`**，`code+code` 达 **HTTP `297.0` / 引擎 `372.4 tok/s`**。
- **`UD-Q5_K_XL + 共享 Q8_0 Engram`**（API 别名 `qwen4-35b-a3b-ud-q5_k_xl`）：5-bit 高精度技术调研与深度学习主力包。支持 `256K`（`int8`）、`512K`（`nvfp4 + fp32`，14K PPL `-0.92%`）、`1M` 双层流式（`~2,852` 显存热槽，`0` SSD 溢出）与 `q5-dual` 双并发（`3,336` 槽，`struct+struct` `207.2 / 274.8 tok/s`，`code+code` `178.6 / 221.4 tok/s`，`conv+conv` `154.6 tok/s`）。

<!-- BEGIN AUTO-STATE -->
| 实时同步维度（`sync-iter.py` 单一事实源） | 当前核验状态 |
| :--- | :--- |
| **内层引擎基线 / 上游根锚点** | `Basalt-Ada@ee485a6da39a`（相对 `KurrynDev13/Basalt-Ada@620095845f86` 线性栈 **78 笔提交**，双仓 `1:1` 同名分支对齐；子系统索引见 [commit_catalog.md](docs/active/commit_catalog.md)） |
| **提交粒度与仓库边界** | **外层已彻底移除 `patch/`**（不再放置任何 `.patch`）；内外双仓均执行**按功能/修复细粒度拆分且单 Commit 自身完整不 broken** |
| **隔离构建目标 (`build_targets_qwen4.txt`)** | **88 个目标**（5 个核心可执行程序 + 83 个 C++20/AVX-512 与 `sm_89` CUDA Parity 测试） |
| **生产无损配置矩阵 (`configs/`)** | **12 套正交 v2 JSON**（`iq4 / gsq / q5` × `256k / 512k / 1m / dual`，锁死 `rd=0.0`, `vision="off"`, `ple-io="direct"`） |
| **硬件与量化覆盖真值表** | `RTX 4070 12GB` (`sm_89`, 46 SMs, 36 MiB L2, `gpu_unlock` 2× FP32-acc MMA) · [量化快路径矩阵](docs/active/quant_support_matrix.md) · [八大不变量](docs/active/invariants_and_sm89.md) |
<!-- END AUTO-STATE -->

核心文档导航（完整冷热分层索引见 **[docs/INDEX.md](./docs/INDEX.md)**）：
- **Agent 开发宪章与双仓协同红线**：[AGENTS.md](./AGENTS.md)（兼容软链 `AGENT.md` / `CLAUDE.md`）
- **现行有效技术真值（`docs/active/`）**：
  - [Qwen4 多量化 × 解锁版 RTX 4070 八大隐形假设与不变量](./docs/active/invariants_and_sm89.md)
  - [Qwen4 多量化五层算子快路径白名单矩阵（C++ 宏自动提取）](./docs/active/quant_support_matrix.md)
  - [内层引擎提交栈按子系统分组速查目录](./docs/active/commit_catalog.md)
  - [当前主线综合实施摘要](./docs/active/current_iteration.md) · [微架构 AB/Profile 剖析摘要](./docs/active/current_results.md) · [双仓哈希实测账本归档目录（最新账本以目录内最新 `*_iteration20_*.md` 为唯一事实源）](./docs/reports/)
- **常青指南与容器隔离（`docs/guides/` & `container/`）**：
  - [从零读懂 Qwen4-35B-A3B 架构、Basalt-Ada 与 CUDA 推理引擎演进的学习手册（按历史 `0001..0058` 补丁栈讲解；外层 `patch/` 已退役）](./docs/guides/qwen4_from_zero_guide.md)
  - [跨代能力防退化与最初上游锚点 KLD/PPL 回溯手册](./docs/guides/capability_and_historical_guard.md)
  - [GSQ-RCO + 共享 Q8_0 Engram 打包与校验报告](./docs/guides/gsq_model_prep_report.md) · [上游 PR 拆分路线图](./docs/guides/upstream_pr_roadmap.md)
  - [无根 Podman 双容器隔离开发与访客 GPU 共享指南](./container/README.md)
- **历史迭代归档（`docs/archive/iterations/v01..v20/`）**：详见 [docs/INDEX.md](./docs/INDEX.md)

## 1. 快速开始

```bash
cd /home/doot/repo/basalt-ada

# 1. 日常 Coding Agent 主力默认（UD-IQ4_XS · 256K int8 · DFlash2 Listed · Direct Q8_0 PLE）
./run-qwen4.sh
./run-qwen4.sh iq4-512k         # 512K 未旋转 nvfp4 + fp32 索引（5,057 热槽，原生 1M RoPE）
./run-qwen4.sh iq4-1m           # 1M (1,048,576) 流式 nvfp4 + 128K 热显存窗（~3,969 热槽）

# 2. 高驻留超长上下文 / 极速主力（GSQ-RCO-IQ3_XXS · 3.25-bpw RCO + 共享 Q8_0 Engram）
./run-qwen4.sh gsq              # 256K int8 + DFlash2 Listed（~7,333 显存热槽）
./run-qwen4.sh gsq-512k         # 512K 未旋转 nvfp4 + fp32 索引（7,549 热槽，省 1,210 MiB 显存）
./run-qwen4.sh gsq-1m           # 1M 流式 nvfp4 + 128K 热显存窗（~5,818 热槽，1,013K 实测通过）
./run-qwen4.sh gsq-dual         # parallel=2 双并发（16 行无损 DFlash2 单拍核，峰值 652 / 720 tok/s）

# 3. 技术调研与深度学习（UD-Q5_K_XL · 5-bit 高精无损）
./run-qwen4.sh q5               # 256K int8 + Direct Q8_0 PLE（省 ~14–20 GiB RAM）
./run-qwen4.sh q5-512k          # 512K 未旋转 nvfp4 + fp32 索引（-0.92% 14K PPL）
./run-qwen4.sh q5-1m            # 1M 流式 nvfp4 + 128K 热显存窗（~2,852 热槽，0 SSD 溢出）

# 4. 日常多任务并发 Agent / Hermes Agent（parallel=2 · 双槽 16 行无损 DFlash2）
./run-qwen4.sh hermes           # UD-IQ4_XS 双并发（等价于 iq4-dual，4,770 槽）
./run-qwen4.sh q5-dual          # UD-Q5_K_XL 高精双并发（3,336 槽）
./run-qwen4.sh gsq-dual-nvfp4   # 零文件 CLI 叠加态：双槽 256K + 未旋转 nvfp4（额外省 1,205 MiB KV 显存）
```

服务就绪后检查健康状态、模型别名以及弹性内存/显存接口：

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/status
```

## 2. 12 套正交场景化配置矩阵（`configs/`）

全部 **12 份正交 Basalt v2 JSON 配置**全程强制 **`"vision": "off"`**、**100% 严格无损 `relaxed-drafting = 0.0`**、统一外部共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`（`"ple-io": "direct"` + `"ple-row-cache": 4194304`），内置采样缺省值（`temperature: 0.6, top-p: 0.95, top-k: 20`）、`kv-pool: true`、`answer-room: "auto"`、`idle-sleep: 1800`、`conversation-cache-eviction: "value"` 及三级 NVMe `.bcs` 会话去重缓存：

| 日常核心场景 | 启动命令（`./run-qwen4.sh ...`） | 配置文件（`configs/`） | API 模型别名 (`alias`) | 关键规格 |
| :--- | :--- | :--- | :--- | :--- |
| **Coding Agent 默认主力** | *(无参默认)* / `iq4` / `code` | `qwen4-iq4-256k.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 256K `int8` · `DFlash2` `T=8` · `ple-io=direct` (4M) |
| **超长仓库 Coding (IQ4)** | `iq4-512k` / `512k` | `qwen4-iq4-512k.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 512K 未旋转 `nvfp4+fp32` · `5,057` 槽 · 原生 1M RoPE |
| **百万上下文 Coding (IQ4)** | `iq4-1m` / `1m` | `qwen4-iq4-1m.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 1M 流式 `nvfp4+fp32` (`kv-resident=128K`) · `~3,969` 槽 |
| **双并发 Agent (IQ4)** | `iq4-dual` / `hermes` / `dual` | `qwen4-iq4-dual.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=2` · 共享 256K `int8` 池 · 双槽 16 行单拍 `DFlash2` (`4,770` 槽) |
| **高驻留高吞吐主力 (GSQ)** | `gsq` / `iq3` / `gsq-256k` | `qwen4-gsq-256k.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=1` · 256K `int8` · `DFlash2` `T=8` · `~7,333` 槽 |
| **512K 高吞吐主力 (GSQ)** | `gsq-512k` | `qwen4-gsq-512k.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=1` · 512K 未旋转 `nvfp4+fp32` · `7,549` 槽 (`tg struct 529 tok/s`) |
| **百万上下文主力 (GSQ)** | `gsq-1m` / `iq3-1m` | `qwen4-gsq-1m.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=1` · 1M 流式 `nvfp4+fp32` (`kv-resident=128K`) · `~5,818` 槽 |
| **高吞吐双并发 Agent (GSQ)** | `gsq-dual` / `gsq-hermes` | `qwen4-gsq-dual.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=2` · 共享 256K `int8` 池 · 双槽 16 行单拍 `DFlash2` (`7,090` 槽) |
| **技术调研 / 深度学习 (Q5)** | `q5` / `research` | `qwen4-q5-256k.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 256K `int8` · `DFlash2` `T=8` · `ple-io=direct` (4M) |
| **超长文献精读 (Q5)** | `q5-512k` | `qwen4-q5-512k.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 512K 未旋转 `nvfp4+fp32` · 原生 1M RoPE (`-0.92%` PPL) |
| **百万上下文精读 (Q5)** | `q5-1m` / `research-1m` | `qwen4-q5-1m.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 1M 流式 `nvfp4+fp32` (`kv-resident=128K`) · `~2,852` 槽 |
| **高精双并发 Agent (Q5)** | `q5-dual` / `q5-hermes` | `qwen4-q5-dual.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=2` · 共享 256K `int8` 池 · 双槽 16 行单拍 `DFlash2` (`3,336` 槽) |

## 3. 版本化构建、同源同步门禁、量化快路径审计与能力评测

```bash
# 1. 编译 iter/v20 到隔离目录 Basalt-Ada/build-v20/（共读 configs/build_targets_qwen4.txt 全部 88 个目标，可选 --basalt-version <VER>）
#    构建末尾自动运行 basalt-device --selftest（含 sm_89 gpu_unlock 2x FP32-acc MMA 吞吐探针）
./build-basalt.sh v20 --testing
./Basalt-Ada/build-v20/basalt-device --require-2x-tc

# 2. 双仓元数据、内层提交目录、AUTO-STATE 状态块与 Markdown 链接完整性一键校验（<2 秒，不占 GPU）
./scripts/sync-iter.py --check

# 3. 审计任意 Qwen4-35B-A3B .basalt/.gguf 量化包是否 100% 命中五层算子快路径
python3 ./Basalt-Ada/tools/audit_pack_fastpaths.py /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --ple-model /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf --strict

# 4. 跨代能力防退化与全词表 KLD/PPL 验收 / 有损 relaxed-drafting 独立精度评测
./tests/test-capability-guard.py --self-test
./tests/test-capability-guard.py --build v20 --tier gsq
python3 ./tests/eval-relaxed-drafting.py --mode gsq --build v20
```
