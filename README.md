# Basalt-Ada Local Workspace (`Qwen4-35B-A3B`)

本目录为本地工作站（**RTX 4070 12 GB + AMD Ryzen 9 9950X + 64 GB DDR5**）部署的 [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)（`sm_89` / CUDA 13.2，基于上游 `5d0151a` / `d7b6213` + 本地 **Iteration 7 全无损 9 补丁栈** `3d2d653`）启动脚本、容器环境与场景化预设配置集合，同时支持两套本地已验证的 `Qwen4-35B-A3B` 单文件 `.basalt` 模型包（均内嵌原生 `Q8_0` MTP 与 5 层 `DFlash2` 块扩散草稿器）：

- **`UD-Q5_K_XL`**（`41.49 GiB`）：高精度主力包，Iteration 7 已通过 `q80p_mmvq_rows_multi` 解锁 `DFlash2` `Listed` 裁剪词表草稿头（`42,304 / 248,320` 行）与全窗口动态新词登记，常驻 `3,461` 个显存热专家槽，支持 `256K`、`512K`、`lowram` 与 `parallel=2` 双并发。
- **`UD-IQ4_XS`**（`31.20 GiB`）：高吞吐默认包，`q6k_vhead` 二阶段草稿头 + `4,937` 个显存热专家槽，`./run-qwen4.sh` 无参启动默认使用其 100% 严格无损 `256k` 预设。

相关文档索引：
- 开发构建、权重转换、约束红线与维护指南：[AGENT.md](./AGENT.md)
- 无根 Podman 容器化开发与推理指南：[container/README.md](./container/README.md)
- 最新实测报告（Iteration 7）：[basalt_ada_implementation_report_iteration7.md](./basalt_ada_implementation_report_iteration7.md)（历史归档：[Iter 1](./basalt_ada_implementation_report.md) · [Iter 2](./basalt_ada_implementation_report_iteration2.md) · [Iter 3](./basalt_ada_implementation_report_iteration3.md) · [Iter 4](./basalt_ada_implementation_report_iteration4.md) · [Iter 5](./basalt_ada_implementation_report_iteration5.md) · [Iter 6](./basalt_ada_implementation_report_iteration6.md)）
- 可重放补丁栈：`patch/0001~0009*.patch` 及归档包 `iteration7_patches.tgz`（全 9 提交 `git bisect` 独立编译通过）

---

## 1. 快速开始

```bash
cd /home/doot/repo/basalt-ada

# 默认启动 UD-IQ4_XS 256K 100% 严格无损 DFlash2 配置（监听 127.0.0.1:8080）
./run-qwen4.sh

# 启动高精度 UD-Q5_K_XL（100% 严格无损 + DFlash2 Listed 草稿头）
./run-qwen4.sh q5           # 256K int8 + ple-io=ram（后台独占服务器推荐）
./run-qwen4.sh q5-lowram    # 256K int8 + ple-io=direct（日常桌面推荐，省 ~12~14 GiB 内存，冷载 11.6 s）
./run-qwen4.sh q5-512k      # 512K k8v4 + YaRN 2x + ple-io=direct（超长上下文 Agent）
./run-qwen4.sh q5-dual      # parallel=2 双并发（131K int8 + MTP，64 GB RAM 安全余量 ~15 GiB）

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

全部生产预设统一存放于 [`configs/`](./configs/)（Basalt v2 JSON 格式；除明确标注的 `256k-lossy` 外，其余全部为 **100% 严格无损**，无 `relaxed-drafting` 字段），通过 `./run-qwen4.sh [MODE] [extra basalt serve args...]` 切换：

### 2.1 `UD-Q5_K_XL` 高精度预设（4 套）

| 模式别名 | 对应配置文件（`configs/`） | 核心配置 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`q5`** / `q5-256k` / `q5kxl` / `q5-fast` / `q5-dflash2` | `basalt-qwen4-ud-q5-k-xl-256k.json` | 256K `int8` KV、`drafter=auto`（`DFlash2 Listed`）、`spec=8`、`top-k=20`、`ple-io=ram`、4G RAM + 32G NVMe `conv_cache_q5` | **5-bit 高精度无损单流**：`pp16384` 热态 `5,011 tok/s`、`tg struct 264` / `conv 137` / `prose 122 tok/s`、`T=1.0 <think>` 协程代码 `126.6 tok/s`（代码段 `147.9`） |
| **`q5-lowram`** / `q5-direct` | `basalt-qwen4-ud-q5-k-xl-256k-lowram.json` | 同 `q5`，`ple-io=direct`（NVMe 直读 PLE） | **5-bit 日常桌面推荐**：`VmRSS = 26.97 GiB`（零 PLE 页缓存占压，冷载 `11.6 s`），`3,461` 显存槽无损保留 |
| **`q5-512k`** / `q5-agent` | `basalt-qwen4-ud-q5-k-xl-512k.json` | 512K `k8v4` 弹性 KV + `YaRN 2x`、`DFlash2 Listed`、`spec=8`、`ple-io=direct`、4G checkpoint + 4G RAM + 32G NVMe `conv_cache_q5` | **5-bit 超长上下文（512K 无损）**：大型代码库长会话，弹性 KV 按需借槽 |
| **`q5-dual`** / `q5-dual-cache` / `q5-p2` / `q5-parallel` | `basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json` | `parallel=2`、131K `int8`、`drafter=auto`（自动切 `MTP`）、`spec=8`、`ple-io=ram`、1.5G checkpoint + 2G RAM + 32G NVMe `conv_cache_q5` | **5-bit 64 GB 安全双并发**：双路 `12.5K` 并发批解码聚合 `159.1 tok/s`（`187.2 rows/s`），宿主机余 `15.0 GiB` RAM |

### 2.2 `UD-IQ4_XS` 高吞吐预设（10 个模式 / 12 份配置）

| 模式别名 | 对应配置文件（`configs/`） | 核心配置 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`iq4`** / `256k` / `256k-fast` / `dflash2` / `default`（默认） | `basalt-qwen4-ud-iq4-xs-256k.json` | 256K `int8` KV、`drafter=auto`（`DFlash2` + `q6k_vhead`）、`spec=8`、`top-k=20`、`vram-reserve=450`、6G RAM + 32G NVMe `conv_cache` | **UD-IQ4_XS 100% 严格无损主力**：`pp16384 = 5,249 tok/s`、`tg struct 316` / `conv 171` / `prose 153 tok/s`、12.5K Warm `T=0.6` `191.1 tok/s` |
| **`256k-mtp`** / `256k-mtp-fast` / `mtp-fast` | `basalt-qwen4-ud-iq4-xs-256k-mtp-fast.json` | 同 `256k`，`drafter=mtp` | **无损 MTP 对照档** |
| **`256k-lossy`** / `lossy` / `lossy-exp` | `basalt-qwen4-ud-iq4-xs-256k-lossy-exp.json` | 同 `256k` + `relaxed-drafting=0.3` | **有损实验档**（仅离线跑分参考） |
| **`512k-fast`** / `fast-512k` | `basalt-qwen4-ud-iq4-xs-512k-fast.json` | 512K `k8v4`、`vram-reserve=450`、`drafter=auto`（`DFlash2`）、`spec=8`、6G RAM + 32G NVMe `conv_cache` | **极速 512K 交互编码档（无损）** |
| **`512k`** / `mtp-512k` / `agent` | `basalt-qwen4-ud-iq4-xs-512k.json` | 512K `k8v4` 弹性 KV + `YaRN 2x`、`spec=8`、`vram-reserve=700`、4G RAM + 32G SSD 会话缓存 | **超长上下文 Coding Agent（无损）** |
| **`dual-cache`** / `dual` | `basalt-qwen4-ud-iq4-xs-dual-cache.json` | `parallel=2`、256K `int8`、`drafter=auto`（`MTP`）、`top-k=20`、`vram-reserve=560`、6G RAM + 32G NVMe `conv_cache` | **UD-IQ4_XS 双流 + 跨重启缓存（无损）** |
| **`parallel`** / `p2` | `basalt-qwen4-ud-iq4-xs-parallel.json` | `parallel=2` 双并发槽位、256K `int8` KV、`spec=8`、`vram-reserve=700` | **多并发 Agent（无损基础档）** |
| **`64k`** / `mtp-64k` / `fast` | `basalt-qwen4-ud-iq4-xs-64k.json` | 64K `int8` KV、`spec=8`、2G RAM + 16G SSD 会话缓存 | **轻量低上下文档** |
| **`direct`** / `lowram` | `basalt-qwen4-ud-iq4-xs-direct.json` | 256K `int8` KV、`spec=8`、`ple-io=direct`、16G SSD 会话缓存 | **UD-IQ4_XS 低内存 / NVMe 直读** |
| **`nomtp`** / `no-mtp` | `basalt-qwen4-ud-iq4-xs-nomtp.json` | 256K `int8` KV、`spec=0`、`suffix-draft=0`、`ple-io=ram` | **纯自回归基准 / 排障** |

*(兼容保留：`configs/basalt-qwen4-ud-iq4-xs-256k-fast.json` 与 `basalt-qwen4-ud-iq4-xs-256k-dflash2-fast.json` 与 `basalt-qwen4-ud-iq4-xs-256k.json` 等价。)*

所有预设均默认开启：
- `resident-experts: true`（非显存专家 100% 锁页常驻系统内存，零 SSD 专家读取、`pcie=0.0%`）
- `idle-sleep: 1800`（空闲 30 分钟自动释放 12 GB 显存，保留内存中的冷专家以便秒级唤醒）
- `expert-profile-save`（每 10 分钟及正常退出时保存专属热专家表 `.prof`，重启自动预填充显存槽位）
- `fit-max-tokens: true`（自动将超限 `max_tokens` 截断到剩余上下文空间而非返回 400）

---

## 3. 常见参数覆盖与用法示例

### 3.1 命令行直接覆盖 JSON 配置

`basalt serve` 遵循 **命令行 > JSON 配置文件 > 引擎默认值** 优先级。若第一个参数以 `-` 开头，脚本自动选中默认 `256k` 模式并透传所有参数：

```bash
# 改用 8081 端口（默认 256k 模式）
./run-qwen4.sh --port 8081

# 使用 q5-lowram 模式并指定端口、单行请求日志与高思考深度
./run-qwen4.sh q5-lowram --port 8081 --reasoning-effort high --request-lines

# 局域网监听（监听非回环地址时必须显式提供 --api-key 或 --api-key-file）
./run-qwen4.sh q5 --host 0.0.0.0 --api-key "your-secret-key"

# 临时关闭空闲休眠或切换草稿器 / PLE 直读模式
./run-qwen4.sh q5 --idle-sleep 0 --ple-io direct
./run-qwen4.sh q5 --drafter mtp

# 调试日志（打印每条请求详情与原始模型文本）
./run-qwen4.sh q5 --debug
```

### 3.2 常用环境变量

```bash
# 端口 / 地址快捷覆盖
PORT=8081 ./run-qwen4.sh q5-lowram

# 将标准输出与错误日志同步写入文件
LOG_FILE=./basalt-q5.log ./run-qwen4.sh q5

# 无需修改 JSON，直接用任意预设测试新的高精度 .basalt 模型包
BASALT_MODEL=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt ./run-qwen4.sh q5-lowram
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

## 5. 本机实测性能速览（Iteration 7 · 全程 100% 严格无损 `rd = 0.0`）

基线硬件：RTX 4070 12 GB（NVML 显存偏移 `11,901 MHz` / `200.00 W`）+ Ryzen 9 9950X + 64 GB DDR5-6000，全部实测全程 `pcie = 0.0%`、零 SSD 专家读盘、零 OOM：

| 指标（100% 严格无损 `DFlash2`） | `UD-Q5_K_XL`（`q5` / `q5-lowram`） | `UD-IQ4_XS`（`iq4`） | 关键说明 |
| :--- | :--- | :--- | :--- |
| **显存常驻热专家槽 / `DFlash2` VRAM** | **`3,461` 槽** / **`336.2 MiB`** | **`4,937` 槽** / `341.6 MiB` | `UD-Q5_K_XL` 激活 `Listed`（42,304 行，`q80p_mmvq_rows_multi`），省 `5.4 MiB` 显存 |
| **Prefill (`pp16384`, `basalt-bench`)** | **`4,886 ± 216`**（热 **`5,011 tok/s`**） | **`5,249 ± 13`**（峰值 **`5,264 tok/s`**） | Ada `sm_89` 零拷贝 MMQ + 融合 SwiGLU 量化 + `NV=2` Prompt Router |
| **Decode (`tg struct` / `conv` / `prose`)** | **`264 ± 3`** / **`137 ± 4`** / **`122 ± 3 tok/s`** | **`316 ± 2`** / **`171 ± 7`** / **`153 ± 3 tok/s`** | `UD-Q5_K_XL` `Listed` 相对 `Whole` 在 `prose` 热态净提速 `+13.7%`（`124.6 tok/s`） |
| **12.5K C++20 真实代码（Warm `T=0.6`）** | **`158.6 tok/s`**（`q5-lowram`: **`150.0 tok/s`**） | **`191.1 tok/s`**（`<think>` 预填充 `5,213 tok/s`） | 缓存命中 TTFT `0.0 ~ 0.1 s` |
| **日常 `T=1.0 + <think>` 重度任务** | R2 协程线程池 **`126.6 tok/s`**（代码段 **`147.9`**）；R1 中文散文正文 **`111.2 tok/s`** | — | 较 Iter 6 R2 整体 `+8.1%`、`<think>` & R1 正文均 `+9.7%` |
| **双并发 `parallel=2` (`q5-dual`)** | 热双路 12.5K 聚合 **`159.1 tok/s`**（`187.2 rows/s`） | — | `3,280 -> 2,950` 弹性让渡槽位，余 `15.0 GiB` `MemAvailable` |
| **内存占用（`VmRSS` / 宿主机余量）** | `q5`: `38.85 GiB`（余 `14.66 GiB`）<br>`q5-lowram`: **`26.97 GiB`**（余 `14.51 GiB`, `VmSwap=0`） | `28.06 GiB`（余 `23.75 GiB`, `VmSwap=0`） | `q5-lowram` 冷加载仅 `11.6 s`，64 GB 内存全程安全 |
