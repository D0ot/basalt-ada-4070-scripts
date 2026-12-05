# Basalt-Ada Local Workspace (`Qwen4-35B-A3B`)

本目录为本地工作站（**RTX 4070 12 GB + AMD Ryzen 9 9950X + 64 GB DDR5**）部署的 [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)（`sm_89` / CUDA 13.2）启动脚本与场景化配置集合，当前默认加载本地打包的 `Qwen4-35B-A3B`（Unsloth `UD-IQ4_XS` + `Q8_0` MTP）。

- 开发构建、权重转换、约束红线与维护指南请见：[AGENT.md](./AGENT.md)
- 部署计划与实测验收报告：[basalt_ada_deployment_plan.md](./basalt_ada_deployment_plan.md)、[basalt_ada_implementation_report.md](./basalt_ada_implementation_report.md)、[basalt_ada_implementation_report_iteration2.md](./basalt_ada_implementation_report_iteration2.md)、[basalt_ada_implementation_report_iteration3.md](./basalt_ada_implementation_report_iteration3.md)

---

## 1. 快速开始

```bash
cd /home/doot/repo/basalt-ada

# 默认启动 256k-fast 单流综合最优配置（监听 127.0.0.1:8080）
./run-qwen4.sh

# 查看全部预设模式与覆盖选项
./run-qwen4.sh --help
```

服务就绪后检查状态：

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/status
```

> **提示**：如同时在本机运行 `Strata`（同占 12 GB 显存与 `8080` 端口），启动前请先停止另一套服务释放显存（`nvidia-smi` 确认空闲显存 ≥ 11,000 MiB）。

---

## 2. 预设配置模式

通过 `./run-qwen4.sh [MODE] [extra basalt serve args...]` 切换：

| 模式别名 | 对应配置文件（位于 `configs/`） | 核心配置 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`q5`** / `q5-256k` / `q5kxl` | `configs/basalt-qwen4-ud-q5-k-xl-256k.json` | `UD-Q5_K_XL` 256K `int8` KV、`DFlash2`、`spec=8`、`ple-io=ram`、独立 `conv_cache_q5` | **5-bit 高精度无损单流**：`266 tok/s` struct / `177.5 tok/s` 11K 代码 |
| **`q5-lowram`** / `q5-direct` | `configs/basalt-qwen4-ud-q5-k-xl-256k-lowram.json` | 同 `q5`，`ple-io=direct`（NVMe 直读 PLE） | **5-bit 日常桌面推荐**：立省 `14.3 GiB` 内存，Prefill/Decode 近零损耗 |
| **`q5-512k`** / `q5-agent` | `configs/basalt-qwen4-ud-q5-k-xl-512k.json` | `UD-Q5_K_XL` 512K `k8v4` 弹性 KV + `YaRN 2x` + `DFlash2` + `ple-io=direct` | **5-bit 超长上下文（512K 无损）**：大仓库长会话，弹性 KV 不占日常槽位 |
| **`q5-dual`** / `q5-p2` | `configs/basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json` | `UD-Q5_K_XL` `parallel=2`、131K `int8`、`MTP`、紧致 RAM 缓存 | **5-bit 64 GB 安全双并发**：双路 `11K` 聚合 `175–177 tok/s` |
| **`iq4`** / `256k` / `256k-fast` / `default`（默认） | `configs/basalt-qwen4-ud-iq4-xs-256k.json` | 256K `int8` KV、`DFlash2`、`vram-reserve=450`、`top-k=20`、6G RAM + 32G NVMe `.bcs` 缓存 | **UD-IQ4_XS 100% 严格无损**：`337.6 tok/s` struct / `201.5 tok/s` 11K 代码 |
| **`256k-mtp`** / `mtp-fast` | `configs/basalt-qwen4-ud-iq4-xs-256k-mtp-fast.json` | 256K `int8` KV、`drafter=mtp`、`spec=8`、`.bcs` 缓存 | **无损 MTP 对照档** |
| **`256k-lossy`** / `lossy-exp` | `configs/basalt-qwen4-ud-iq4-xs-256k-lossy-exp.json` | 同 `256k` + `relaxed-drafting=0.3` | **有损实验档**（仅离线跑分参考） |
| **`512k`** / `mtp-512k` / `agent` | `configs/basalt-qwen4-ud-iq4-xs-512k.json` | 512K `k8v4` 弹性 KV、`YaRN 2x`、`spec=8`、`ple-io=ram`、4G RAM + 32G SSD 会话缓存 | **超长上下文 Coding Agent（无损）** |
| **`512k-fast`** / `fast-512k` | `configs/basalt-qwen4-ud-iq4-xs-512k-fast.json` | 512K `k8v4`、`vram-reserve=450`、`DFlash2`、`spec=8`、32G SSD 会话缓存 | **极速 512K 交互编码档（无损）** |
| **`parallel`** / `p2` | `configs/basalt-qwen4-ud-iq4-xs-parallel.json` | `parallel=2` 双并发槽位、256K `int8` KV、`spec=8`、`ple-io=ram` | **多并发 Agent（无损）** |
| **`dual-cache`** / `dual` | `configs/basalt-qwen4-ud-iq4-xs-dual-cache.json` | `parallel=2`、256K `int8`、`top-k=20`、6G RAM + 32G NVMe `.bcs` 三级缓存 | **UD-IQ4_XS 双流 + 跨重启缓存（无损）** |
| **`64k`** / `mtp-64k` / `fast` | `configs/basalt-qwen4-ud-iq4-xs-64k.json` | 64K `int8` KV、`spec=8`、`ple-io=ram`、2G RAM + 16G SSD 会话缓存 | **轻量极速** |
| **`direct`** / `lowram` | `configs/basalt-qwen4-ud-iq4-xs-direct.json` | 256K `int8` KV、`spec=8`、`ple-io=direct`、16G SSD 会话缓存 | **UD-IQ4_XS 低内存 / NVMe 直读** |
| **`nomtp`** / `no-mtp` | `configs/basalt-qwen4-ud-iq4-xs-nomtp.json` | 256K `int8` KV、`spec=0`、`suffix-draft=0`、`ple-io=ram` | **纯自回归基准 / 排障** |

所有预设均默认开启：
- `resident-experts: true`（非显存专家 100% 锁页常驻系统内存，零 SSD 读取）
- `idle-sleep: 1800`（空闲 30 分钟自动释放 12 GB 显存，保留内存中的冷专家以便秒级唤醒）
- `expert-profile-save`（每 10 分钟及正常退出时保存专家热度表 `.prof`，重启自动加载提升显存命中率）
- `fit-max-tokens: true`（自动将超限 `max_tokens` 截断到剩余上下文空间而非返回 400）

---

## 3. 常见参数覆盖与用法示例

### 3.1 命令行直接覆盖 JSON 配置

`basalt serve` 遵循 **命令行 > JSON 配置文件 > 引擎默认值** 优先级。若第一个参数以 `-` 开头，脚本自动选中默认 `256k` 模式并透传所有参数：

```bash
# 改用 8081 端口（默认 256k 模式）
./run-qwen4.sh --port 8081

# 使用 512k 模式并指定端口、默认高思考深度和单行请求日志
./run-qwen4.sh 512k --port 8081 --reasoning-effort high --request-lines

# 局域网监听（监听非回环地址时必须显式提供 --api-key 或 --api-key-file）
./run-qwen4.sh 256k --host 0.0.0.0 --api-key "your-secret-key"

# 临时关闭空闲休眠或切换 PLE 表为直读模式
./run-qwen4.sh 256k --idle-sleep 0 --ple-io direct

# 调试日志（打印每条请求详情与原始模型文本）
./run-qwen4.sh 256k --debug
```

### 3.2 常用环境变量

```bash
# 端口 / 地址快捷覆盖
PORT=8081 ./run-qwen4.sh 256k

# 将标准输出与错误日志同步写入文件
LOG_FILE=./basalt-256k.log ./run-qwen4.sh 256k

# 无需修改 JSON，直接用任意预设测试新的高精度 .basalt 模型包
BASALT_MODEL=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt ./run-qwen4.sh 256k
BASALT_MODEL=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt ./run-qwen4.sh direct
```

---

## 4. 客户端接入（OpenAI & Anthropic 原生双协议）

服务启动后在同一地址原生提供三种 API 协议，模型 ID 统一为 **`qwen4-35b-a3b`**：

| 协议 | 端点 | 典型客户端 |
| :--- | :--- | :--- |
| **OpenAI Chat Completions** | `http://127.0.0.1:8080/v1/chat/completions` | OpenCode、`pi`、通用 OpenAI SDK |
| **OpenAI Responses** | `http://127.0.0.1:8080/v1/responses` | 支持 Responses API 的 Agent 工具 |
| **Anthropic Messages** | `http://127.0.0.1:8080/v1/messages` | Claude Code、Anthropic SDK |

快速冒烟测试：

```bash
# OpenAI 协议
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用 C++20 写一个 15 行以内的编译期斐波那契实现。"}],
    "max_tokens": 512
  }'

# Anthropic 协议
curl -s http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Reply with PONG."}]
  }'
```

---

## 5. 本机实测性能速览（`UD-IQ4_XS` · Iteration 3 补丁后）

| 指标 | 实测数据 | 备注 |
| :--- | :--- | :--- |
| **Prefill (`pp16384`)** | **5,192 tok/s** | `256K int8`（`512K k8v4` 为 `4,321 tok/s`） |
| **Decode (`tg struct`)** | **179.6 tok/s** | `DEC_MOE` + `gu2 KC=64` + `rd=0.3`（`dl=2.69`） |
| **Decode (`tg conv` / `tg prose`)** | **147.0 / 136.2 tok/s** | 零 PCIe 尾阻塞（`pcie=0.0%`），零 SSD 专家读取 |
| **11K 真实 C++ 代码上下文** | **160.9 tok/s**（多轮追问 **169.7 tok/s**，峰值 **178.1**） | 叠加 `qsa_dec_attn (G=8)` 融合注意力，11K 冷启动 TTFT `2.2 s` |
| **双流并发 (`dual-cache`)** | 聚合批解码 **193.6 tok/s** | `parallel=2`，常驻 4,637 专家槽；冷重启恢复 10.4K 上下文仅 **49.0 ms**（TTFT `0.4 s`） |
| **功耗 / 温度** | 峰值 **145.1 W** / **66 °C** | 均值 88.8 W / 54.4 °C（用户 NVML 显存偏移 `11,651 MHz`） |
