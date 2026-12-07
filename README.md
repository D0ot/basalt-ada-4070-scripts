# Basalt-Ada Local Workspace (`Qwen4-35B-A3B`)

本目录为本地工作站（**RTX 4070 12 GB + AMD Ryzen 9 9950X + 64 GB DDR5**）部署的 [D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)（`sm_89` / CUDA 13.2，基于上游 `5d0151a` + 本地 **Iteration 11 统一无损补丁栈** `iter/v11`）启动脚本、确定性测试套件与 **9 套正交场景化预设配置**，支持三套本地 `Qwen4-35B-A3B` 单文件 `.basalt` 模型包（均内嵌原生 `Q8_0` MTP 与 5 层 `DFlash2` 块扩散草稿器）：

- **`UD-IQ4_XS`**（`31.20 GiB`，API 别名 `qwen4-35b-a3b-ud-iq4_xs`）：高吞吐 Coding Agent 默认主力包，`DFlash2 Listed` 草稿头（`Q6_K` 多行内核）+ **`4,921` 个显存常驻热专家槽**，在 Iteration 10 中 `basalt-bench` 严格无损达 `pp16384 = 5,250 tok/s`、`tg struct = 420.5`（热 `420.8`） / `conv = 215.8`（热 `226.4`） / `prose = 187.9`（热 `188.5`）`tok/s`。
- **`UD-Q5_K_XL`**（`41.49 GiB`，API 别名 `qwen4-35b-a3b-ud-q5_k_xl`）：高精度技术调研与深度学习包，`DFlash2 Listed` 草稿头（`q80p_mmvq_rows_multi`）+ **`3,456` 个显存常驻热专家槽**，在 Iteration 10 中 `basalt-bench` 严格无损达 `tg struct = 328.6`（热 `329.2`） / `conv = 163.9`（热 `167.6`） / `prose = 145.6`（热 `146.7`）`tok/s`，支持 `256K`、`q5-lowram`（NVMe Direct PLE 省 ~14.3 GiB 内存）、`512K` 与 `parallel=2` 弹性双并发。
- **`GSQ-RCO-IQ3_XXS + Q8_0 Engram`**（`37.45 GiB`，API 别名 `qwen4-35b-a3b-gsq-rco-iq3_xxs`）：高驻留超长上下文与多并发包，3.25-bpw RCO 异构专家 + INT8 Engram 表 + **`7,333` 个显存常驻热专家槽**（较 `UD-IQ4_XS` 多 `+2,411` 槽 / `+49%`），支持 `gsq`（RAM PLE）、`gsq-lowram`（NVMe Direct PLE 省 ~20.3 GiB 内存）、`gsq-512k` 与 `gsq-dual`。

相关文档索引：
- 从零读懂 Qwen4-35B-A3B 架构、Basalt-Ada 与 CUDA 补丁栈学习手册：[docs/qwen4_basalt_from_zero_guide.md](./docs/qwen4_basalt_from_zero_guide.md)
- 开发构建、双仓版本对齐规范与维护红线：[AGENT.md](./AGENT.md)
- 无根 Podman 容器化开发与推理指南：[container/README.md](./container/README.md)
- Iteration 11 (`iter/v11`) 架构优化、上游审计与 64K–480K 超长上下文交叉评测计划：[docs/basalt_ada_deployment_plan_iteration11.md](./docs/basalt_ada_deployment_plan_iteration11.md)
- Iteration 10-GSQ (`GSQ-RCO-IQ3_XXS` + `INT8` Engram) 模型打包审计与试验方案：[docs/basalt_ada_deployment_plan_iteration10_gsq.md](./docs/basalt_ada_deployment_plan_iteration10_gsq.md)
- Iteration 10 架构演进、原子提交映射与 Agent 实施手册：[docs/basalt_ada_deployment_plan_iteration10.md](./docs/basalt_ada_deployment_plan_iteration10.md)
- Iteration 9 架构、配置重构与复盘：[docs/basalt_ada_deployment_plan_iteration9.md](./docs/basalt_ada_deployment_plan_iteration9.md)
- 历轮实测报告归档：[Iter 11](./docs/basalt_ada_implementation_report_iteration11.md) · [Iter 10-GSQ](./docs/basalt_ada_implementation_report_iteration10_gsq.md) · [Iter 10](./docs/basalt_ada_implementation_report_iteration10.md) · [Iter 9](./docs/basalt_ada_implementation_report_iteration9.md) · [Iter 8](./docs/basalt_ada_implementation_report_iteration8.md) · [Iter 7](./docs/basalt_ada_implementation_report_iteration7.md) · [Iter 6](./docs/basalt_ada_implementation_report_iteration6.md) · [Iter 5](./docs/basalt_ada_implementation_report_iteration5.md)

## 1. 快速开始

```bash
cd /home/doot/repo/basalt-ada

# 1. 日常 Coding Agent 主力默认（UD-IQ4_XS · 256K int8 · 100% 无损 DFlash2 Listed）
./run-qwen4.sh

# 2. 技术调研与深度学习（UD-Q5_K_XL · 5-bit 高精无损）
./run-qwen4.sh q5               # 256K int8 + RAM PLE（独占推理最快）
./run-qwen4.sh q5-lowram        # 256K int8 + NVMe Direct PLE（省 ~14.3 GiB RAM，与 IDE/容器共存推荐）
./run-qwen4.sh q5-auto          # 256K int8 + 自适应 PLE（内存充裕锁页，紧张自动切 NVMe 直读）
./run-qwen4.sh q5-512k          # 512K k8v4 + YaRN 2x（超长论文集 / 跨仓库调研）

# 3. 日常多任务并发 Agent / Hermes Agent（parallel=2 · kv-pool 弹性共享 256K 池）
./run-qwen4.sh hermes           # UD-IQ4_XS 双并发（等价于 iq4-dual）
./run-qwen4.sh q5-dual          # UD-Q5_K_XL 高精双并发（自动 Direct PLE 保 64 GB 内存宽裕）

# 4. 超长仓库全量审计（512K k8v4 + YaRN 2x）
./run-qwen4.sh iq4-512k
```

服务就绪后检查状态与当前加载的模型别名：

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
```

## 2. 精简后 6 套正交场景化配置矩阵（`configs/`）

旧版 16 份历史演进配置已精简收敛为 **6 份正交的 Basalt v2 JSON 配置**（全程 **100% 严格无损 `relaxed-drafting = 0.0`**），统一内置 Qwen4 最佳思考与代码采样缺省值（`temperature: 0.6, top-p: 0.95, top-k: 20`，仅在客户端请求未显式传参时生效）、`kv-pool: true`、`answer-room: "auto"`、`thinking-loop-tokens: 256` 及三级 NVMe `.bcs` 会话去重缓存：

| 日常核心场景 | 启动命令（`./run-qwen4.sh ...`） | 配置文件（`configs/`） | API 模型别名 (`alias`) | 关键规格 |
| :--- | :--- | :--- | :--- | :--- |
| **Coding Agent 主力** | *(无参默认)* / `iq4` / `code` | `qwen4-iq4-256k.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 256K `int8` · `DFlash2 Listed` · `ple-io=ram` |
| **超长仓库 Coding Agent** | `iq4-512k` / `512k` | `qwen4-iq4-512k.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 512K `k8v4` + `YaRN 2x` · `DFlash2 Listed` · `ple-io=ram` |
| **日常并发 / Hermes Agent** | `iq4-dual` / `hermes` / `dual` | `qwen4-iq4-dual.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=2` · 共享 256K `int8` KV 池 · 无损 `MTP spec=8` |
| **技术调研 / 深度学习** | `q5` / `research`（或 `q5-lowram`） | `qwen4-q5-256k.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 256K `int8` · `DFlash2 Listed` · `ram`（`q5-lowram` 自动覆盖 `direct`） |
| **超长文献 / 架构精读** | `q5-512k` | `qwen4-q5-512k.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 512K `k8v4` + `YaRN 2x` · `DFlash2 Listed` · `ple-io=direct` |
| **高精并发 / Hermes Agent** | `q5-dual` / `q5-hermes` | `qwen4-q5-dual.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=2` · 共享 256K `int8` KV 池 · 无损 `MTP spec=8` · `ple-io=direct` |

此外，`run-qwen4.sh` 提供 3 个零冗余文件的 CLI 诊断覆盖模式：`iq4-lowram`（`--ple-io direct`）、`iq4-mtp`（`--drafter mtp`）与 `iq4-nomtp`（`--spec 0 --suffix-draft 0` 纯自回归基线）。

## 3. 客户端接入（OpenAI & Anthropic 原生双协议）

服务启动后在同一端口同时提供 OpenAI Chat Completions（`/v1/chat/completions`）、OpenAI Responses（`/v1/responses`）与 Anthropic Messages（`/v1/messages`）三种协议；模型 ID 按当前加载量化包严格区分：
- `UD-IQ4_XS` 模式：`qwen4-35b-a3b-ud-iq4_xs`
- `UD-Q5_K_XL` 模式：`qwen4-35b-a3b-ud-q5_k_xl`

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-ud-iq4_xs",
    "messages": [{"role": "user", "content": "用 C++20 写一个 15 行以内的编译期斐波那契实现。"}],
    "max_tokens": 512
  }'
```

## 4. 版本化构建与一键回归测试

```bash
# 编译当前 iter/v11 到隔离目录 Basalt-Ada/build-v11/（含 29 个构建与 CUDA Parity 目标）
./build-basalt.sh v11 --testing

# 运行 Iteration 11 门禁、消融与 64K-480K 超长上下文交叉评测
./tests/test-iter11.sh
```
