# Basalt-Ada Local Workspace (`Qwen4-35B-A3B`)

本目录为本地工作站（**RTX 4070 12 GB + AMD Ryzen 9 9950X + 64 GB DDR5**）部署的 [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)（`sm_89` / CUDA 13.2）启动脚本与场景化配置集合，当前默认加载本地打包的 `Qwen4-35B-A3B`（Unsloth `UD-IQ4_XS` + `Q8_0` MTP）。

- 开发构建、权重转换、约束红线与维护指南请见：[AGENT.md](./AGENT.md)
- 部署计划与实测验收报告：[basalt_ada_deployment_plan.md](./basalt_ada_deployment_plan.md)、[basalt_ada_implementation_report.md](./basalt_ada_implementation_report.md)、[basalt_ada_implementation_report_iteration2.md](./basalt_ada_implementation_report_iteration2.md)

---

## 1. 快速开始

```bash
cd /home/doot/repo/basalt-ada

# 默认启动 256K 主力配置（监听 127.0.0.1:8080）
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

| 模式别名 | 对应配置文件 | 核心配置 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`256k`** / `mtp-256k` / `default`（默认） | `basalt-qwen4-ud-iq4-xs-256k.json` | 256K `int8` 无损 KV、`spec=8`、`ple-io=ram`、`prefill-cpu-share=0.5`、4G RAM + 16G SSD 会话缓存 | **日常主力推荐**：无损 256K 窗口 + 高速解码 + 跨回合前缀复用 |
| **`512k`** / `mtp-512k` / `agent` | `basalt-qwen4-ud-iq4-xs-512k.json` | 512K `k8v4` 弹性 KV、`YaRN 2x`、`spec=8`、`ple-io=ram`、4G RAM + 32G SSD 会话缓存 | **超长上下文 Coding Agent（无损采样）**：大仓库长对话与深度代码分析 |
| **`512k-fast`** / `fast-512k` | `basalt-qwen4-ud-iq4-xs-512k-fast.json` | 512K `k8v4`、`vram-reserve=450`、`relaxed-drafting=0.3`、`spec=8`、32G SSD 会话缓存 | **极速 512K 交互编码档**：显存常驻 5,105 专家槽（50%），采样对话解码再提速 +6%（`temp=0` 与工具调用仍 100% 精确） |
| **`parallel`** / `p2` | `basalt-qwen4-ud-iq4-xs-parallel.json` | `parallel=2` 双并发槽位、256K `int8` KV、`spec=8`、`ple-io=ram`、RAM/SSD 会话缓存 | **多并发 Agent / Subagent**：Claude Code / OpenCode 并行子任务 |
| **`64k`** / `mtp-64k` / `fast` | `basalt-qwen4-ud-iq4-xs-64k.json` | 64K `int8` KV、`spec=8`、`ple-io=ram`、2G RAM + 16G SSD 会话缓存 | **轻量极速**：降低 KV 显存占用，留出更多专家缓存槽位 |
| **`direct`** / `lowram` | `basalt-qwen4-ud-iq4-xs-direct.json` | 256K `int8` KV、`spec=8`、`ple-io=direct`、16G SSD 会话缓存 | **低内存 / NVMe 直读**：PLE 表不常驻内存（RAM 降至 ~19 GiB），可直接作为后续 `UD-Q6_K_XL` 模板 |
| **`nomtp`** / `no-mtp` | `basalt-qwen4-ud-iq4-xs-nomtp.json` | 256K `int8` KV、`spec=0`、`suffix-draft=0`、`ple-io=ram` | **基准对照 / 排障**：关闭投机解码与后缀草稿 |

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

## 5. 本机实测性能速览（`UD-IQ4_XS` + `256k int8`）

| 指标 | 实测数据 | 备注 |
| :--- | :--- | :--- |
| **Prefill (`pp16384`)** | **5,193 tok/s** | `basalt-bench`（wall 5,138 tok/s） |
| **Decode (`tg conv`)** | **127.1 tok/s** | MTP 接受率 75.6%，VRAM 专家命中率 95.3% |
| **Decode (`tg struct`)** | **157.5 tok/s** | MTP 接受率 83.2%，VRAM 专家命中率 98.9% |
| **Decode (`tg prose`)** | **125.1 tok/s** | MTP 接受率 67.4%，VRAM 专家命中率 97.7% |
| **显存 / 内存占用** | 峰值 **11,384 MiB** VRAM / **30.1 GiB** RAM | RTX 4070 常驻 4,904 专家槽位，零 SSD 专家读取 |
| **功耗 / 温度** | 峰值 **155.75 W** / **65 °C** | 均值 99.2 W / 55.0 °C（功耗墙 200 W） |
