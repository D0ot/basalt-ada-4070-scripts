# Basalt-Ada 本地工作站部署实施报告

> **实施日期**：2026-12-05  
> **参考方案**：[basalt_ada_deployment_plan.md](./basalt_ada_deployment_plan.md)  
> **实施状态**：阶段一（零下载复用 `UD-IQ4_XS` 编译、转换、验证、基准测试与双协议联调）**已完成**；阶段二（高精度权重升级）因权重仍在下载中暂缓；Step 7（`systemd --user` 服务注册）按用户要求跳过。

---

## 1. 总体完成度总览

| 阶段 / 步骤 | 目标内容 | 状态 | 备注 |
| :--- | :--- | :--- | :--- |
| **Step 1** | 目录规划与前置环境自检 | **已完成** | 工具链、显存、磁盘、端口全部达标；捕获 `ulimit -l = 8192` |
| **Step 2** | 拉取源码、`sm_89` 编译与 `.venv` 配置 | **已完成** | 422 个构建目标零错误通过，`basalt-device --selftest` 退出码 `0` |
| **Step 3** | 阶段一本地 `UD-IQ4_XS` 权重打包、校验与 MTP 嵌入 | **已完成** | 15 个段 `sha256 ok`，1,022/1,022 源张量 `0 differ`，`Q8_0` MTP 已内嵌 |
| **Step 4** | 阶段二高精度模型下载与升级（`UD-Q5_K_XL` / `UD-Q6_K_XL`） | **暂缓** | 用户高精度权重仍在下载中，待完成后执行 |
| **Step 5** | 编写生产级 `basalt_config.json` | **已完成** | 通过引擎 v2 严格配置校验 |
| **Step 6** | 硬件探测、`basalt-bench` 跑分与双协议 API 联调 | **已完成** | OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 均通过，临时服务已关闭并释放显存 |
| **Step 7** | 注册 `systemd --user` 守护服务 | **已跳过** | 按用户要求不注册后台服务 |

---

## 2. 环境基线与资产核验结果

### 2.1 软硬件实测环境

| 维度 | 实测值 | 说明 |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 9950X (16C/32T) | 已验证支持 `avx512f/bw/vl/dq/vnni/vbmi/bf16` + `bmi2` |
| **GPU** | NVIDIA GeForce RTX 4070 (`sm_89`, 46 SMs) | 显存总量 `12,282 MiB`，空闲 `11,922 MiB`，功耗墙 `200.00 W` |
| **驱动 / CUDA** | Driver `620.73.04` (CUDA 13.5) / Toolkit `13.2.51` | `/opt/cuda/bin/nvcc` |
| **编译工具链** | `gcc-15 / g++-15 (15.3.0)`、`cmake 4.5.1`、`ninja 1.13.2` | 严格绑定 GCC 15 作为主机与 CUDA 宿主编译器 |
| **Python 环境** | `uv 0.13.10` + 独立 `.venv` (`CPython 3.12.12`) | 已安装 `requirements.txt` 全部 9 个锁版本依赖包 |
| **存储空间** | `/mnt/storage` 总计 906 GB，转换前剩余 196 GB | 满足 `.basalt` 打包空间门禁 |
| **端口与锁页** | `127.0.0.1:8080` 空闲；当前会话 `ulimit -l = 8192` KiB | 详见第 6 节说明 |

### 2.2 硬件带宽基线（`basalt-bench --hardware`）

- **RAM 读取带宽**：`76.6 GB/s`
- **GPU PCIe 4.0 x16 Host-to-Device 带宽**：`26.8 GB/s`
- **RTX 4070 显存带宽（`basalt-probe`）**：`493 GB/s`

---

## 3. 源码编译与产物清单

- **源码目录**：`/home/doot/repo/basalt-ada/Basalt-Ada`
- **检出版本**：`f6b27767fd4d04d6336fcb8596477fc5be25007d`（`2026-12-04 21:57:38 +0800`，*docs: update README for Basalt-Ada models, conversion guide, and sm_89 benchmarks*）
- **源码改动**：无（零 patch，工作树仅新增配置文件）
- **CMake 构建参数**：
  ```bash
  cmake -S /home/doot/repo/basalt-ada/Basalt-Ada \
    -B /home/doot/repo/basalt-ada/Basalt-Ada/build-ada -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCUDAToolkit_ROOT=/opt/cuda \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-15 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 \
    -DWERROR=OFF \
    -DBUILD_TESTING=OFF \
    "-DBASALT_MODELS=qwen4exp;inkling2"

  cmake --build /home/doot/repo/basalt-ada/Basalt-Ada/build-ada -j 32
  ```
- **构建耗时与结果**：422/422 目标全部成功（2 分 19 秒）。
- **核心二进制产物**：
  - `/home/doot/repo/basalt-ada/Basalt-Ada/bin/basalt`（141 MB）
  - `/home/doot/repo/basalt-ada/Basalt-Ada/bin/basalt-bench`（898 KB）
  - `/home/doot/repo/basalt-ada/Basalt-Ada/bin/basalt-probe`（436 KB）
  - `/home/doot/repo/basalt-ada/Basalt-Ada/bin/basalt-vision`（1.3 MB）
  - `/home/doot/repo/basalt-ada/Basalt-Ada/build-ada/basalt-device`（233 KB，`--selftest` 输出 `basalt-device selftest OK`，退出码 `0`）

---

## 4. 阶段一模型转换与校验详情

### 4.1 输入与输出资产

- **源主模型 GGUF（本地复用）**：
  - `/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（20 GB）
  - `/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`（11 GB）
- **源 MTP 草稿模型（本地复用）**：
  - `/mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf`（1.9 GB，32 个 `qwen4exp` `blk.40.*` 张量）
- **视觉投影器**：本地目录无 `mmproj-BF16.gguf`，阶段一按计划使用 `--no-vision`
- **最终输出包**：
  - `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt`（**30.689 GiB**，32,952,353,731 字节，15 个段）

### 4.2 与原方案命令的差异修正（已按实测适配）

1. **小型投影张量格式兼容（`--compat-bf16`）**：源 Unsloth GGUF 中的 `hc_attn_*`、`hc_ffn_*`、`ssm_alpha/beta` 等小型投影张量为 `Q8_0`，引擎要求 `BF16`，按方案兜底策略追加 `--compat-bf16` 成功转换。
2. **`qwen4exp` MTP 嵌入方式修正**：原方案中 `--into ... --mtp-gguf ...` 仅适用于 `bailingmoe3` 架构（要求 `meta` 中预先存在 `mtp.layers`）。经核查 `tools/convert/model_sections.py` 中的 `MtpFromGguf` 实现，`qwen4exp` 架构应在主转换阶段直接传入 `--mtp-source /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf`，由转换器一次性构建 `mtp/dense`（64 MiB）、`mtp/dense.index`、`mtp/experts`（211 MiB）并将其纳入 `hc8`（351 MiB）计算。

实际执行的完整转换与校验命令：

```bash
/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python \
  /home/doot/repo/basalt-ada/Basalt-Ada/tools/convert/convert.py \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mtp-source /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --no-vision --compat-bf16 --force \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --name "Qwen4-35B-A3B UD-IQ4_XS"

/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python \
  /home/doot/repo/basalt-ada/Basalt-Ada/tools/convert/convert.py \
  --verify /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

### 4.3 `--verify` 校验结果

- **段级 SHA-256**：全部 **15 / 15 段 `sha256 ok`**（含 `tokenizer/*`、`dense`、`experts`、`gguf`、`mtp/dense`、`mtp/experts`、`hc8`、`meta`）
- **张量级校验**：**1,022 / 1,022 checked，0 differ**
- **非阻塞元信息提示**：`FAIL meta.license has no text`（因源 Unsloth GGUF 未携带许可证正文，不影响权重精度与推理）

---

## 5. 配置文件与基准测试结果

### 5.1 生产配置文件

路径：`/home/doot/repo/basalt-ada/Basalt-Ada/basalt_config.json`

```json
{
  "version": 2,
  "models": [
    {
      "model": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt",
      "alias": "qwen4-35b-a3b",
      "gpu": "0",
      "max-context": 262144,
      "kv": "int8",
      "vision": "off",
      "spec": 8,
      "ple-io": "ram",
      "fit-max-tokens": true,
      "idle-sleep": 1800,
      "expert-profile-save": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt.prof",
      "expert-profile-save-every": 10
    }
  ],
  "engine": {
    "resident-experts": true,
    "ram-reserve-mib": 6144,
    "vram-reserve-mib": 700,
    "prefill": "auto"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

### 5.2 `basalt-probe` 硬件与自适应层探测

执行命令（注意：引擎参数须置于 `--` 之后）：
```bash
./bin/basalt-probe --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv int8 --max-context 262144 --spec 8 --resident-experts --ple-io ram
```

- **冷启动解码（400 tokens/项）**：`conv` **118.5 tok/s**、`struct` **154.2 tok/s**、`prose` **119.8 tok/s**
- **自适应专家层对比**：默认 `1/96/0.85` 综合 **130.6–131.5 tok/s**（优于 `64/256/0.70` 的 113.4 tok/s 与 `1/12/0.85` 的 126.5 tok/s）
- **Prefill CPU/GPU 切分探测（8192-token chunk）**：
  - `prefill-cpu-share = 0.00`（全 GPU 流式）：4,708 tok/s
  - `prefill-cpu-share = 1.00`（全 CPU 算）：4,390 tok/s
  - `prefill-cpu-share = 0.60`（默认）：4,666–4,876 tok/s
  - `prefill-cpu-share = 0.50`（平衡点）：**4,859–5,042 tok/s**（较默认 +3.8%，因未达 8% 阈值 `probe` 不强制要求修改）

### 5.3 `basalt-bench` 标准基准跑分（`UD-IQ4_XS`）

执行命令：
```bash
./bin/basalt-bench --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv int8 --max-context 262144 --spec 8 --resident-experts --ple-io ram
```

| 测试项 | 速率 (tok/s) | MTP 接受率 | 平均草稿长度 | VRAM 专家命中率 | 备注 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **pp16384** (Prefill) | **5,193**（wall 5,138） | — | — | 81.3%（尾段 32 tok 解码） | 16,676 tokens / 3.21 s |
| **tg conv** (对话解码) | **127.1** | **75.6%** | 1.35 | **95.3%** | 1,049 tokens |
| **tg struct** (结构化解码) | **157.5** | **83.2%** | 2.20 | **98.9%** | 7,230 tokens |
| **tg prose** (长文解码) | **125.1** | **67.4%** | 1.26 | **97.7%** | 1,200 tokens |

### 5.4 资源占用与 GPU 遥测（跑分全程 100 次采样）

| 监控维度 | 实测数据 |
| :--- | :--- |
| **显存分布** | 峰值显存 `11,384 MiB` / `12,282 MiB`（常驻 **4,904** 专家槽位 = 7.78 GiB，保留 ~711 MiB 空闲余量；256K 弹性 KV 上限 `262,144` cells） |
| **系统内存占用** | 引擎 RSS **29.90 GiB**（含 16.86 GiB `cudaHostRegister` 锁页专家 + 10.73 GiB PLE 表）+ Python 服务端 **0.23 GiB** ≈ **30.1 GiB**（宿主机剩余 ~25.4 GiB 可用内存） |
| **SSD 专家读取** | **0 blobs / 0.0 MB**（全程零 SSD 专家溢出） |
| **RTX 4070 功耗** | 峰值 **155.75 W** / 均值 **99.2 W**（未触及 200 W 功耗墙） |
| **RTX 4070 温度与频率** | 峰值 **65 °C** / 均值 **55.0 °C**；峰值核心频率 **2,595 MHz** |

### 5.5 HTTP 双协议冒烟测试

启动服务 `./bin/basalt serve --config basalt_config.json` 后实测：

- **`GET /health`**：返回 `{"status": "ok", "max_context": 262144, "model": "qwen4-35b-a3b", "loaded": true, ...}`
- **`GET /v1/status`**：确认开放 `/v1/chat/completions`、`/v1/messages`、`/v1/responses`，支持 `json_object` 与 `json_schema` 引擎内语法约束解码。
- **`POST /v1/chat/completions`（OpenAI 协议）**：成功返回 C++20 `constexpr` 斐波那契 13 行实现及 `reasoning_content`，解码 **123.2 tok/s**（MTP 143/185 = 77.3%）。
- **`POST /v1/messages`（Anthropic 协议）**：成功返回标准 `thinking` + `text` 分块响应，解码 **105.2 tok/s**（MTP 11/14 = 78.6%）。

---

## 6. 已知细节与待办事项

1. **PLE 表 `mlock` 告警说明**：
   - 非显存专家 Arena 通过 NVIDIA 驱动 `cudaHostRegister` 已 100% 锁页成功（`pinned 16.86 GiB`），不受当前会话 `ulimit -l = 8192` KiB 限制。
   - 仅 10.73 GiB 的 PLE 表调用 POSIX `mlock()` 时因 `ulimit -l` 较低打印 `PLE table lock incomplete (mlock failed (raise ulimit -l)): touching its pages instead`，引擎自动退回为触页预热常驻内存，实测未造成性能损失。如后续希望完全消除该告警，可在 `/etc/security/limits.conf` 为用户放开 `memlock unlimited`（或后续改用带 `LimitMEMLOCK=infinity` 的 systemd 服务启动）。
2. **手动启动服务命令**：
   ```bash
   cd /home/doot/repo/basalt-ada/Basalt-Ada
   ./bin/basalt serve --config basalt_config.json
   ```
3. **后续高精度模型升级（待下载完成后执行）**：
   - 使用 `tools/convert/convert.py` 并传入 `--gguf <00001分片> --mtp-source /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf`（若同时下载了 `mmproj-BF16.gguf`，替换 `--no-vision` 为 `--mmproj <路径>`，按需加 `--compat-bf16`）。
   - 若升级为 `UD-Q5_K_XL`，`basalt_config.json` 可继续保持 `"ple-io": "ram"`；若升级为 `UD-Q6_K_XL`，将 `"ple-io"` 改为 `"direct"`；打包视觉投影器后将 `"vision"` 改为 `"dynamic"`。
