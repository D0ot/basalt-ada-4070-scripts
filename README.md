# Basalt-Ada Local Workspace (`Qwen4-35B-A3B` · `iter/v20`)

本目录为本地工作站（**NVIDIA GeForce RTX 4070 12 GB [`sm_89`, 46 SMs, `11,901 MHz` GDDR6X] + AMD Ryzen 9 9950X + 64 GB DDR5-6000**）部署的 [D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)（CUDA 13.2 / GCC 15.3，基于 `KurrynDev13/Basalt-Ada@620095845f86` + **Iteration 20 收敛的 58 枚正交纯文本主题补丁栈** `patch/0001..0058`）统一启动脚本、确定性验收套件与 **12 套正交场景化预设配置**（`256K / 512K / 1M / dual`）。全线默认锁定 `"vision": "off"`、**100% 严格无损 `relaxed-drafting = 0.0`**，以及统一外部共享 `Q8_0` Engram 表（`"ple-io": "direct"` + `"ple-row-cache": 4194304` 约 `544 MiB` 行缓存，单包省 `~14–20 GiB` 主机内存且零解码退化）：

- **`GSQ-RCO-IQ3_XXS + 共享 Q8_0 Engram`**（API 别名 `qwen4-35b-a3b-gsq-rco-iq3_xxs`）：高驻留超长上下文、开放思考与双并发主力包（3.25-bpw RCO 异构专家）。
  - 单流 `512K`（`nvfp4 + fp32` 索引）：常驻 **`7,549` 个显存热专家槽**，`pp16384 = 7,161 tok/s`，严格无损 `tg struct = 529.2` / `conv = 277.4` / `prose = 225.8 tok/s`。
  - 单流 `1M`（`1,048,576` 双层流式 `nvfp4 + fp32` + `128K` 热窗）：全程锁定 **`5,818` 个显存热专家槽**，`64K -> 1,013K` 渐进 `36/36` 三针全中（冷预填充 `6,541 -> 2,916 tok/s`，`1,013K` 多轮解码 `246.1 tok/s`）。
  - 双流并发 `gsq-dual`（`parallel=2`，`7,090` 槽）：搭载 **3-store 双槽 16 行无损 `DFlash2` + `iter/v20` 原生单拍 16 行 `sm_89` 验证核**，背靠背实测 `struct+struct` 达 **HTTP `652.4` / 引擎 `720.1 tok/s`**，`code+code` 达 **HTTP `413.2` / 引擎 `477.1 tok/s`**，并原生支持 `ov_active` 长提示词后台重叠预填充。
- **`UD-IQ4_XS + 共享 Q8_0 Engram`**（API 别名 `qwen4-35b-a3b-ud-iq4_xs`）：高吞吐 Coding Agent 默认主力包（4.25-bpw）。
  - 单流 `512K`（`nvfp4 + fp32` 索引）：常驻 **`5,057` 个显存热专家槽**，`pp16384 = 6,883 tok/s`，严格无损 `tg struct = 459.6–476.8` / `conv = 223.2–241.2` / `prose = 202.7 tok/s`；`1M` 流式常驻 **`3,969` 槽**（`1,013K` 三针全中，多轮解码 `221.5 tok/s`）。
  - 双流并发 `iq4-dual` / `hermes`（`parallel=2`，`4,770` 槽）：原生单拍 16 行 `DFlash2` 下 `struct+struct` 达 **HTTP `567.0` / 引擎 `631.8 tok/s`**，`code+code` 达 **HTTP `297.0` / 引擎 `372.4 tok/s`**。
- **`UD-Q5_K_XL + 共享 Q8_0 Engram`**（API 别名 `qwen4-35b-a3b-ud-q5_k_xl`）：5-bit 高精度技术调研与深度学习主力包。支持 `256K`（`int8`）、`512K`（`nvfp4 + fp32`，14K PPL `-0.92%`）、`1M` 双层流式（`~2,852` 显存热槽，`0` SSD 溢出）与 `q5-dual` 双并发（`3,336` 槽，`struct+struct` `207.2 / 274.8 tok/s`，`code+code` `178.6 / 221.4 tok/s`，`conv+conv` `154.6 tok/s`）。

相关文档索引：
- 开发构建、双仓版本对齐规范与维护红线：[AGENT.md](./AGENT.md)
- 从零读懂 Qwen4-35B-A3B 架构、Basalt-Ada 与 `0001..0058` CUDA 补丁栈学习手册：[docs/qwen4_basalt_from_zero_guide.md](./docs/qwen4_basalt_from_zero_guide.md)
- 能力防退化与最初上游根基线（`620095845f86`）跨代 KLD/PPL 回溯验收指南：[docs/basalt_ada_capability_and_historical_guard.md](./docs/basalt_ada_capability_and_historical_guard.md)
- 无根 Podman 双容器隔离开发与访客 GPU 共享指南：[container/README.md](./container/README.md)
- **Iteration 20 (`iter/v20`) `sm_89` 原生单拍 16 行验证核与微架构深调**：[方案规划](./docs/basalt_ada_deployment_plan_iteration20.md) · [实施与缺陷闭环报告](./docs/basalt_ada_implementation_report_iteration20.md) · [最新 `69/69` 实测账本 (`f99cab019227_483a7d59daed`)](./docs/reports/basalt_ada_test_results_iteration20_f99cab019227_483a7d59daed.md) · [初版官测账本](./docs/basalt_ada_test_results_iteration20.md)
- 近期核心迭代归档：
  - **Iter 19**（双槽 16 行无损 `DFlash2` 并发解码）：[方案](./docs/basalt_ada_deployment_plan_iteration19.md) · [报告](./docs/basalt_ada_implementation_report_iteration19.md) · [结果](./docs/basalt_ada_test_results_iteration19.md)
  - **Iter 18**（单趟 BF16 MMA 稀疏打分 + 2048×512 v2 融合 MoE 预填充）：[方案](./docs/basalt_ada_deployment_plan_iteration18.md) · [结果](./docs/basalt_ada_test_results_iteration18.md)
  - **Iter 17**（原生 `1M` 双层流式 KV + 128K 热窗）：[方案](./docs/basalt_ada_deployment_plan_iteration17.md) · [结果](./docs/basalt_ada_test_results_iteration17.md)
  - **Iter 16**（多槽未旋转 NVFP4 批窗口 + 异步 TTFT 归还）：[方案](./docs/basalt_ada_deployment_plan_iteration16.md) · [报告](./docs/basalt_ada_implementation_report_iteration16.md) · [结果](./docs/basalt_ada_test_results_iteration16.md)
  - **Iter 15**（原生未旋转 NVFP4 KV + `cp.async` 预填充 + 能力守卫）：[方案](./docs/basalt_ada_deployment_plan_iteration15.md) · [报告](./docs/basalt_ada_implementation_report_iteration15.md) · [能力报告](./docs/basalt_ada_capability_guard_report_iteration15.md)
  - **`v15` 前历史归档（`./docs/archive/`）**：
    - **Iter 14**（独立共享 `Q8_0` Engram 表 + `4M` Direct 行缓存）：[方案](./docs/archive/basalt_ada_deployment_plan_iteration14.md) · [报告](./docs/archive/basalt_ada_implementation_report_iteration14.md)
    - **Iter 13**（窄窗 `gu2/sub8` 预取 + Monolithic DFlash2 Graph）：[方案](./docs/archive/basalt_ada_deployment_plan_iteration13.md) · [报告](./docs/archive/basalt_ada_implementation_report_iteration13.md)
    - **早期归档（`v1`–`v12`）**：[Iter 12](./docs/archive/basalt_ada_implementation_report_iteration12.md) · [MTP v2 实测](./docs/archive/basalt_ada_mtp_v2_eval_report.md) · [Iter 11](./docs/archive/basalt_ada_implementation_report_iteration11.md) · [Iter 10-GSQ](./docs/archive/basalt_ada_implementation_report_iteration10_gsq.md) · [Iter 10](./docs/archive/basalt_ada_implementation_report_iteration10.md) · [Iter 9](./docs/archive/basalt_ada_implementation_report_iteration9.md) · [Iter 8](./docs/archive/basalt_ada_implementation_report_iteration8.md) · [Iter 7](./docs/archive/basalt_ada_implementation_report_iteration7.md) · [Iter 1 初始归档](./docs/archive/basalt_ada_implementation_report.md) · [上游 PR 路线图](./docs/archive/upstream_pr_roadmap_v12.md)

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

## 3. 版本化构建、确定性门禁与能力回溯评测

```bash
# 1. 编译当前迭代到隔离目录（含全部 87 个引擎与 CUDA Parity 目标，可选 --basalt-version <VER> 注入版本号）
#    注：若双仓已切至 main 分支，重编时附加 --allow-mismatch，或直接执行 ./build-basalt.sh --use v20
./build-basalt.sh --testing

# 2. 运行 Iteration 20 四阶段确定性门禁（全量微算子/0B 栈审计 + 10 组双槽贪心逐位 + 单流 512K + 实盘 HTTP 双并发）
./tests/test-iter20.sh --stage0-only   # 仅跑离线配置、58 补丁审计、静态架构门禁与 Python/C++20 主机单测（不占 GPU）
./tests/test-iter20.sh                 # 完整四阶段硬件验收（自动合成 docs/reports/basalt_ada_test_results_iteration20_<scripts12>_<engine12>.md）

# 3. 跨代能力防退化与全词表 KLD/PPL 验收 / 有损 relaxed-drafting 独立精度评测
./tests/test-capability-guard.py --self-test
./tests/test-capability-guard.py --build v20 --tier gsq
python3 ./tests/eval-relaxed-drafting.py --mode gsq --build v20
```
