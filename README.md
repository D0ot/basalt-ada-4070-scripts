# Basalt-Ada Local Workspace (`Qwen4-35B-A3B`)

本目录为本地工作站（**RTX 4070 12 GB + AMD Ryzen 9 9950X + 64 GB DDR5**）部署的 [D0ot/Basalt-Ada](https://github.com/D0ot/Basalt-Ada)（`sm_89` / CUDA 13.2，基于 `KurrynDev13/Basalt-Ada` `620095845` + **Iteration 12 精简 11 主题无损补丁栈** `iter/v12`）启动脚本、确定性测试套件与 **9 套正交场景化预设配置**（默认保持 `"vision": "off"` 与 `relaxed-drafting = 0.0` 100% 严格无损），支持三套本地 `Qwen4-35B-A3B` 单文件 `.basalt` 模型包（均已原位升级至 BF16 一次量化的 `MTP v2` 与 5 层 `DFlash2` 块扩散草稿器）：

- **`UD-IQ4_XS`**（`31.20 GiB`，API 别名 `qwen4-35b-a3b-ud-iq4_xs`）：高吞吐 Coding Agent 默认主力包，`DFlash2 Listed` 草稿头（`Q6_K` 多行内核）+ **`4,921` 个显存常驻热专家槽**，在 `iter/v11` 无损实测达 `tg struct = 419.8` / `conv = 208.5` / `prose = 189.3 tok/s`，`iter/v12` 进一步解锁 40 层 `dec_moe_glue` + 32 行 `sub8` Down + 自适应 `4/7` 列草稿头。
- **`UD-Q5_K_XL`**（`41.49 GiB`，API 别名 `qwen4-35b-a3b-ud-q5_k_xl`）：高精度技术调研与深度学习包，`DFlash2 Listed` 草稿头（`q80p_mmvq_rows_multi`）+ **`3,456` 个显存常驻热专家槽**，支持 `256K`、`q5-lowram`（NVMe Direct PLE 省 ~14.3 GiB 内存）、`512K` 与 `parallel=2` 弹性双并发。
- **`GSQ-RCO-IQ3_XXS + Q8_0 Engram`**（`38.03 GiB`，API 别名 `qwen4-35b-a3b-gsq-rco-iq3_xxs`）：高驻留超长上下文、开放思考与双并发主力包，3.25-bpw RCO 异构专家 + INT8 Engram 表 + **`7,360` 个显存常驻热专家槽**（较 `UD-IQ4_XS` 多 `+2,439` 槽 / `+49.6%`），`iter/v12` 针对 `dl ≈ 2.5` 思考链瓶颈专项解锁 40 层 `dec_moe_glue`、`IQ3_S` 共享内存 LUT + 32 行 `sub8` Down、单 CTA 多 warp 路由与 `DFlash2` 自适应 `4/7` 列草稿头，冲击 `dl ≈ 2.5` 严格无损 `~250 tok/s`。

相关文档索引：
- 从零读懂 Qwen4-35B-A3B 架构、Basalt-Ada 与 CUDA 补丁栈学习手册：[docs/qwen4_basalt_from_zero_guide.md](./docs/qwen4_basalt_from_zero_guide.md)
- 开发构建、双仓版本对齐规范与维护红线：[AGENT.md](./AGENT.md)
- 无根 Podman 容器化开发与推理指南：[container/README.md](./container/README.md)
- Iteration 12 (`iter/v12`) 冲击 `dl=2.5 -> 250 tok/s` 无损方案、10 主题补丁收敛与 `relaxed-drafting` 精度评测计划：[docs/basalt_ada_deployment_plan_iteration12.md](./docs/basalt_ada_deployment_plan_iteration12.md)
- 上游 `jesdga95/basalt` & `KurrynDev13/Basalt-Ada` 持续同步策略与 P0/P1/P2 PR 路线图：[docs/upstream_pr_roadmap_v12.md](./docs/upstream_pr_roadmap_v12.md)
- Iteration 11 (`iter/v11`) 架构优化、上游审计与 64K–480K 超长上下文交叉评测计划：[docs/basalt_ada_deployment_plan_iteration11.md](./docs/basalt_ada_deployment_plan_iteration11.md)
- Iteration 10-GSQ (`GSQ-RCO-IQ3_XXS` + `INT8` Engram) 模型打包审计与试验方案：[docs/basalt_ada_deployment_plan_iteration10_gsq.md](./docs/basalt_ada_deployment_plan_iteration10_gsq.md)
- Iteration 10 架构演进、原子提交映射与 Agent 实施手册：[docs/basalt_ada_deployment_plan_iteration10.md](./docs/basalt_ada_deployment_plan_iteration10.md)
- MTP v2 原位原子嫁接手册与 `11,901 MHz` A/B 实测报告（MTP v1 vs v2 vs DFlash2）：[计划](./docs/basalt_ada_mtp_v2_graft_plan.md) · [实测报告](./docs/basalt_ada_mtp_v2_eval_report.md)
- 历轮实测报告归档：[Iter 12](./docs/basalt_ada_implementation_report_iteration12.md) · [Iter 11](./docs/basalt_ada_implementation_report_iteration11.md) · [Iter 10-GSQ](./docs/basalt_ada_implementation_report_iteration10_gsq.md) · [Iter 10](./docs/basalt_ada_implementation_report_iteration10.md) · [Iter 9](./docs/basalt_ada_implementation_report_iteration9.md) · [Iter 8](./docs/basalt_ada_implementation_report_iteration8.md) · [Iter 7](./docs/basalt_ada_implementation_report_iteration7.md)

## 1. 快速开始

```bash
cd /home/doot/repo/basalt-ada

# 1. 日常 Coding Agent 主力默认（UD-IQ4_XS · 256K int8 · 100% 无损 DFlash2 Listed）
./run-qwen4.sh

# 2. 高驻留超长上下文 / 高吞吐主力（GSQ-RCO-IQ3_XXS + Q8_0 Engram · 7,360 显存热槽）
./run-qwen4.sh gsq              # 256K int8 + RAM Q8_0 PLE（独占推理与长上下文最快）
./run-qwen4.sh gsq-lowram       # 256K int8 + NVMe Direct PLE（省 ~20.3 GiB RAM，零解码退化）
./run-qwen4.sh gsq-512k         # 512K k8v4（原生 1M RoPE，无需 YaRN；480K 深度仍保持高吞吐）
./run-qwen4.sh gsq-dual         # parallel=2 双并发（无损 MTP v2，聚合 ~223–235 tok/s）

# 3. 技术调研与深度学习（UD-Q5_K_XL · 5-bit 高精无损）
./run-qwen4.sh q5               # 256K int8 + RAM PLE
./run-qwen4.sh q5-lowram        # 256K int8 + NVMe Direct PLE（省 ~14.3 GiB RAM）
./run-qwen4.sh q5-512k          # 512K k8v4（原生 1M RoPE，无需 YaRN）

# 4. 日常多任务并发 Agent / Hermes Agent（parallel=2 · kv-pool 弹性共享 256K 池）
./run-qwen4.sh hermes           # UD-IQ4_XS 双并发（等价于 iq4-dual）
./run-qwen4.sh q5-dual          # UD-Q5_K_XL 高精双并发
```

服务就绪后检查状态与当前加载的模型别名：

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
```

## 2. 9 套正交场景化配置矩阵（`configs/`）

全部 **9 份正交 Basalt v2 JSON 配置**全程强制 **`"vision": "off"`** 与 **100% 严格无损 `relaxed-drafting = 0.0`**，统一内置 Qwen4 最佳思考与代码采样缺省值（`temperature: 0.6, top-p: 0.95, top-k: 20`）、`kv-pool: true`、`answer-room: "auto"`、`conversation-cache-eviction: "value"` 及三级 NVMe `.bcs` 会话去重缓存：

| 日常核心场景 | 启动命令（`./run-qwen4.sh ...`） | 配置文件（`configs/`） | API 模型别名 (`alias`) | 关键规格 |
| :--- | :--- | :--- | :--- | :--- |
| **Coding Agent 默认主力** | *(无参默认)* / `iq4` / `code` | `qwen4-iq4-256k.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 256K `int8` · `DFlash2 Listed` · `ple-io=ram` |
| **超长仓库 Coding (IQ4)** | `iq4-512k` / `512k` | `qwen4-iq4-512k.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=1` · 512K `k8v4`（原生 1M RoPE）· `DFlash2 Listed` · `ple-io=ram` |
| **双并发 Agent (IQ4)** | `iq4-dual` / `hermes` / `dual` | `qwen4-iq4-dual.json` | `qwen4-35b-a3b-ud-iq4_xs` | `parallel=2` · 共享 256K `int8` KV 池 · 无损 `MTP spec=8` |
| **高驻留高吞吐主力 (GSQ)** | `gsq` / `iq3`（或 `gsq-lowram`） | `qwen4-gsq-256k.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=1` · 256K `int8` · `DFlash2 Listed` · 7,360 槽 |
| **480K 超长上下文主力 (GSQ)** | `gsq-512k` | `qwen4-gsq-512k.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=1` · 512K `k8v4`（原生 1M RoPE）· `ple-io=direct` |
| **高吞吐双并发 Agent (GSQ)** | `gsq-dual` / `gsq-hermes` | `qwen4-gsq-dual.json` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `parallel=2` · 共享 256K `int8` KV 池 · `ple-io=direct` |
| **技术调研 / 深度学习 (Q5)** | `q5` / `research`（或 `q5-lowram`） | `qwen4-q5-256k.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 256K `int8` · `DFlash2 Listed` · `ple-io=ram` |
| **超长文献精读 (Q5)** | `q5-512k` | `qwen4-q5-512k.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=1` · 512K `k8v4`（原生 1M RoPE）· `ple-io=direct` |
| **高精双并发 Agent (Q5)** | `q5-dual` / `q5-hermes` | `qwen4-q5-dual.json` | `qwen4-35b-a3b-ud-q5_k_xl` | `parallel=2` · 共享 256K `int8` KV 池 · `ple-io=direct` |

## 3. 版本化构建、ABBA 消融与 `relaxed-drafting` 精度评测

```bash
# 1. 编译当前 iter/v12 到隔离目录 Basalt-Ada/build-v12/（含全部 29 个构建与 CUDA Parity 目标）
./build-basalt.sh v12 --testing

# 2. 运行 Iteration 12 确定性门禁、BASALT_HC8_FFN_Q8 / BASALT_DF2_DYN_HEAD ABBA 消融与 dl≈2.5 实测
./tests/test-iter12.sh

# 3. 独立运行有损投机 relaxed-drafting {0.0, 0.40, 0.35, 0.30, 0.20} C++20 编译级 Pass@k + 64K 状态追踪评测
python3 ./tests/eval-relaxed-drafting.py --self-test
python3 ./tests/eval-relaxed-drafting.py --mode gsq --build v12
```
