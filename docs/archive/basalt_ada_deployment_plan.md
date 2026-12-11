# Basalt-Ada 本地工作站部署与迁移执行方案（面向 `agy` Agent）

本文档为自动化编码代理（`agy`）提供在当前 Arch Linux 工作站上从零编译、转换权重、验证调优并部署 [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) 的可执行规范。执行过程中请严格以本机实测输出为准，遇到阶段性门禁（如大体积新权重下载、覆盖端口）须先向用户确认。

## 1. 目标主机软硬件基线与约束条件

执行前需结合以下已知硬件边界控制并发、编译参数与显存水位：

| 维度 | 当前工作站规格 | 对 Basalt-Ada 部署的直接约束 |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 9950X (16C/32T, Zen 5, 512-bit AVX-512) | 原生满足 `AVX512F/BW/VL/VNNI/VBMI + BMI2`，`pool-workers` 自动分配 15 核处理冷专家 |
| **GPU** | NVIDIA RTX 4070 12GB (`AD104-250`, `sm_89`, ReBAR 16GB, 200W 锁功耗) | 必须显式指定 `-DCMAKE_CUDA_ARCHITECTURES=89`；预填充满载会触及 200W 功耗墙（留意 Hotspot 温度） |
| **系统内存** | 64GB (2x32GB DDR5-6000 CL32, 1:1 UCLK, tREFI 50000) | 足以将 `UD-IQ4_XS` / `UD-Q5_K_XL` / `UD-Q6_K_XL` 的非显存专家 **100% 锁页常驻内存**，零 SSD 专家溢出 |
| **系统与工具链** | Arch Linux (`7.3.x`), Driver `620.73.04`, CUDA `13.2.51`, `gcc 16.2` + `gcc-15` (`15.3.0`), Python `3.14`, `uv` | CUDA 13.2 不支持 GCC 16 作为主机编译器，CMake 必须绑定 `/usr/bin/gcc-15` 与 `/usr/bin/g++-15`；Python 服务端使用 `uv` 创建独立 `3.12` `.venv` |
| **现有模型资产** | `/mnt/storage/doot/models/`（含 Strata 在用的 `Qwen4-35B-A3B` `UD-IQ4_XS` + Q8 MTP 及 `Inkling 2 Mini`） | **阶段一严禁重复下载权重**，直接复用本地现有 GGUF 分片转换 `.basalt` 完成同精度 A/B 对比 |

## 2. 目录规划与前置环境自检（Step 1）

统一与现有 `/home/doot/repo/strata/Strata` 保持同级目录结构：

- **源码与构建目录**：`/home/doot/repo/basalt-ada/Basalt-Ada`
- **转换后模型包目录**：`/mnt/storage/doot/models/basalt`
- **配置文件路径**：`/home/doot/repo/basalt-ada/Basalt-Ada/basalt_config.json`

执行以下只读预检，确认工具链、磁盘空间、显存空闲度以及 Linux 锁页内存上限（`memlock` 对 `cudaHostRegister` 锁页 20–36 GiB 专家内存至关重要）：

```bash
set -euo pipefail

# 1. 工具链与驱动核查
/opt/cuda/bin/nvcc --version
gcc-15 --version
g++-15 --version
cmake --version
ninja --version
uv --version
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,power.limit --format=csv

# 2. 检查 memlock 限制（若非 unlimited 或小于 40GB，后续需通过 systemd LimitMEMLOCK=infinity 或 limits.conf 放开）
ulimit -l

# 3. 盘点现有模型文件（定位 Qwen4-35B-A3B GGUF 分片、MTP、mmproj 与 Inkling 2 Mini）
find /mnt/storage/doot/models -maxdepth 4 \( -iname "*.gguf" -o -iname "*.safetensors" -o -iname "*inkling*" -o -iname "*qwen4*" \) -exec ls -lh {} +
df -h /mnt/storage
```

**门禁检查**：
1. 若 `nvidia-smi` 显示空闲显存低于 `11000 MiB`（例如 `Strata` 正在后台驻留），先停止占用显存的推理进程（切勿强杀不相关的桌面进程）。
2. 确保 `/mnt/storage` 可用空间大于目标 `.basalt` 包体积的 1.2 倍（转换 `UD-IQ4_XS` 需至少 38 GB 空闲空间）。

## 3. 拉取源码与针对 `sm_89` + CUDA 13.2 编译（Step 2）

上游 `CMakeLists.txt` 在 x86-64 下默认构建 `sm_120`，且 Linux CI 默认开启的 `-DWERROR=ON` 会因新编译器告警中断构建。请严格使用以下参数构建 `qwen4exp`（覆盖 `Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`）和 `inkling2`（覆盖 `Inkling 2 Mini`）：

```bash
mkdir -p /home/doot/repo/basalt-ada
cd /home/doot/repo/basalt-ada

if [ ! -d Basalt-Ada ]; then
  git clone https://github.com/KurrynDev13/Basalt-Ada.git
fi
cd Basalt-Ada

cmake -S . -B build-ada -G Ninja \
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

cmake --build build-ada -j "$(nproc)"
```

构建完成后，核查产物并配置仓库根目录下的 `.venv`（`./bin/basalt serve` 会自动探测同级父目录下的 `.venv/bin/python`，使用 Python 3.12 可确保锁死版本的二进制 Wheel 直接安装）：

```bash
ls -lh bin/basalt bin/basalt-bench bin/basalt-probe bin/basalt-vision

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# GPU 运行时与 sm_89 设备代码自检（必须返回 0）
./bin/basalt-device --selftest
```

**编译异常兜底策略（仅在构建报错时触发）**：
- 若上游最新提交因 Windows MSVC 开发环境遗留微小 GCC 15 兼容问题（如缺少标准库头文件 `<cstdint>` / `<cstring>`），仅在对应报错源文件做最小化头文件补齐并记录 `git diff`，严禁修改算子数学逻辑。
- 若后续还需运行 `Qwen3.6-35B-A3B-MTP` 或 `Ling-3.2-Air`，将 `-DBASALT_MODELS` 扩展为 `"qwen4exp;qwen35moe;bailingmoe3;inkling2"` 增量重编即可。

## 4. 阶段一：零下载复用本地 `UD-IQ4_XS` 权重打包验证（Step 3）

Basalt-Ada 原生支持 `IQ4_XS`（GGML 类型 23）的 `sm_89` 解码/MMQ 预填充核与 CPU `AVX-512` 点积。先将 `/mnt/storage/doot/models/` 下现有的 `Qwen4-35B-A3B` `UD-IQ4_XS` 转为 `.basalt` v2 单文件包，同精度对比 Strata。

```bash
mkdir -p /mnt/storage/doot/models/basalt
cd /home/doot/repo/basalt-ada/Basalt-Ada

# 将以下变量替换为 Step 1 盘点出的实际路径（分片 GGUF 只需传入 00001-of-00002，其余分片自动发现）
GGUF_SHARD1="/mnt/storage/doot/models/<实际子目录>/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MTP_GGUF="/mnt/storage/doot/models/<实际子目录>/<实际MTP文件名-Q8_0>.gguf"
OUT_PACK="/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt"

# 1. 转换主模型：
#    - 若本地已有 mmproj-BF16.gguf，将 --no-vision 替换为 --mmproj "/path/to/mmproj-BF16.gguf"
#    - 若转换器提示部分小型投影张量（如非 Q2_0/Q8_0 的 ple_key）需舍入为 BF16，追加 --compat-bf16 重试
.venv/bin/python tools/convert/convert.py \
  --gguf "$GGUF_SHARD1" \
  --no-vision \
  --out "$OUT_PACK" \
  --name "Qwen4-35B-A3B UD-IQ4_XS"

# 2. 逐张量 SHA-256 比特级校验（必须在嵌入 MTP 前执行）
.venv/bin/python tools/convert/convert.py \
  --verify "$OUT_PACK" \
  --gguf "$GGUF_SHARD1"

# 3. 原地嵌入 Q8_0 MTP 草稿模型（--undo-dir 必须指向尚不存在的新路径，用于保存回滚元数据）
.venv/bin/python tools/convert/convert.py \
  --into "$OUT_PACK" \
  --mtp-gguf "$MTP_GGUF" \
  --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_iq4xs
```

*附：`Inkling 2 Mini` 转换方式*：
- 若本地 `Inkling 2 Mini` 为 GGUF：同样使用 `--gguf <文件> --no-vision --out /mnt/storage/doot/models/basalt/Inkling-2-Mini.basalt`（若有视觉投影器则传 `--mmproj`）。
- 若本地为 Hugging Face Safetensors 目录：使用 `--checkpoint <HF目录> [--dflash2 <DFlash2目录>] --out /mnt/storage/doot/models/basalt/Inkling-2-Mini.basalt`。

## 5. 阶段二（需用户确认后执行）：升级更高精度模型方案（Step 4）

> **Agent 执行红线**：下载 42GB–52GB 新权重前，必须先完成阶段一的基准测试并向用户汇报结果，由用户选择采用以下哪一档高精度方案后再拉取文件。

基于 `12GB VRAM + 64GB DDR5-6000` 的精确内存账本，共有两档高精度升级甜点（均来自 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)）：

| 方案档位 | 磁盘总包体积与内置 Engram 表 | 推荐 `--ple-io` 模式 | 系统 RAM 占用预估 | 特性与适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **方案 A：`UD-Q5_K_XL` 全内存零读盘版** | 41.83 GiB（含 15.36 GB `Q5_1` 表，RMSE 0.0377） | `"ram"`（或 `"direct"`） | 约 36 GiB（`ram`）/ 约 20 GiB（`direct`） | **速度与寿命双优**：64GB 内存可同时装下全部冷专家 + 整张 1.6 亿行 Engram 表，推理期 **NVMe 零读取**，短文解码约 90–98 tok/s |
| **方案 B：`UD-Q6_K_XL` 高精度编码版** | 50.03 GiB（含 21.76 GB `Q8_0` 表，RMSE 0.0053） | `"direct"` | 约 23–26 GiB（冷专家全锁页） | **复杂重构与推理首选**：命中 `sm_89` 原生 `Q6_K` 解码核与多 Token `kq256` CPU 核，且享有与 `Q8_0` 完全一致的高精度 Engram 表 |

用户确认升级后，使用 `hf` CLI 拉取对应分片、视觉投影器与 `Q8_0` MTP 并转换（以 `UD-Q6_K_XL` 为例，`UD-Q5_K_XL` 仅需替换目录名）：

```bash
# 仅在用户明确批准后执行
uvx --from "huggingface_hub[cli]" hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q6_K_XL/*" "mmproj-BF16.gguf" "mtp*Q8_0*.gguf" \
  --local-dir /mnt/storage/doot/models/Qwen4-35B-A3B-GGUF

cd /home/doot/repo/basalt-ada/Basalt-Ada
.venv/bin/python tools/convert/convert.py \
  --gguf /mnt/storage/doot/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --mmproj /mnt/storage/doot/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --name "Qwen4-35B-A3B UD-Q6_K_XL"

.venv/bin/python tools/convert/convert.py \
  --verify /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --gguf /mnt/storage/doot/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf

.venv/bin/python tools/convert/convert.py \
  --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --mtp-gguf /mnt/storage/doot/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_q6kxl
```

## 6. 编写生产级 `basalt_config.json`（Step 5）

Basalt v2 配置文件对字段所属层级校验极严（放错层级或拼错键名会直接拒绝启动，`api-key` 仅限命令行传入）。在 `/home/doot/repo/basalt-ada/Basalt-Ada/basalt_config.json` 写入以下配置：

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

**关键参数调优法则**：
1. **`vision` 字段**：阶段一若使用 `--no-vision` 打包，必须设为 `"off"`；阶段二打包了 `mmproj-BF16.gguf` 后改为 `"dynamic"`（平时占 0 MiB 显存，仅发图时借用专家槽位）。
2. **`max-context` 与 `kv` 联动**：
   - 日常 256K 无损精度：`"max-context": 262144` + `"kv": "int8"`（同时支持多并发槽位 `"parallel": 2`）。
   - 超长 512K 窗口 + 动态视觉：`"max-context": 524288` + `"kv": "k8v4"`（INT8 Key + Walsh-Hadamard 旋转 Q4_0 Value，单请求 `"parallel": 1`）。
3. **`ple-io` 选择**：跑 `UD-IQ4_XS` 或 `UD-Q5_K_XL` 时可设为 `"ram"`（彻底消除 SSD 读取）；升级到 `UD-Q6_K_XL` 时改为 `"direct"`（将 21.76 GB `Q8_0` Engram 表留在 NVMe 走异步 Direct I/O，保住 35+ GiB 空闲系统内存）。
4. **`idle-sleep: 1800`（Linux 专属特性）**：空闲 30 分钟自动释放 12GB 显存给桌面或其他 CUDA 任务，同时保留系统 RAM 中的冷专家副本，下次请求到达时秒级唤醒恢复。
5. **端口避让**：若希望与 Strata 双开对比，先用 `ss -tlnp | grep 8080` 检查端口，冲突时将 `"port"` 改为 `8081`。

## 7. 硬件探测、基准跑分与双协议联调（Step 6）

按顺序执行探测、基准跑分与 API 冒烟测试，并采集功耗/温度曲线：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada

# 1. 硬件传输率与线程池自检（核验 PCIe H2D 带宽、AVX-512 识别、推荐 pool-workers 与冷启动解码速率）
./bin/basalt-probe /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --kv int8 --max-context 262144 --spec 8 --resident-experts

# 2. 标准内置 Fixture 基准测试（同时采样后台 GPU 功耗与温度峰值）
nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,clocks.current.graphics,memory.used \
  --format=csv -l 2 > /tmp/basalt_gpu_telemetry.csv &
TELEM_PID=$!

./bin/basalt-bench /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --kv int8 --max-context 262144 --spec 8 --resident-experts

kill "$TELEM_PID" || true
tail -n 20 /tmp/basalt_gpu_telemetry.csv
```

验证 HTTP 服务端（原生同时兼容 **OpenAI `/v1/chat/completions`**、**`/v1/responses`** 与 **Anthropic `/v1/messages`** 协议，可直接接入 Claude Code / Hermes / OpenCode 等 Agent 客户端）：

```bash
./bin/basalt serve --config basalt_config.json &
SRV_PID=$!

# 等待模型完成加载（轮询 /health 直至 load.percent 达到 100）
until curl -sf http://127.0.0.1:8080/health | grep -q '"ok"'; do
  curl -s http://127.0.0.1:8080/health || true
  sleep 3
done

# OpenAI 协议与工具调用语法约束冒烟测试
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用 C++20 写一个 15 行以内的编译期斐波那契实现。"}],
    "max_tokens": 512
  }'

# Anthropic /v1/messages 协议冒烟测试
curl -s http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Reply with PONG and state your active context limit."}]
  }'

kill "$SRV_PID"
wait "$SRV_PID" || true
```

*专家热度表自学习说明*：配置中的 `expert-profile-save` 会在服务运行满 10 分钟及正常退出时将实际编码负载下的高频路由专家写入 `<pack>.basalt.prof`；后续重启会自动加载同名 `.prof`，进一步提升 12GB 显存槽位命中率。

## 8. 配置 `systemd --user` 守护服务（Step 7，可选）

确认跑分达标后，可注册用户态 systemd 服务，并通过 `LimitMEMLOCK=infinity` 确保 `cudaHostRegister` 锁页内存不受会话默认上限约束：

```bash
mkdir -p ~/.config/systemd/user

cat << 'EOF' > ~/.config/systemd/user/basalt-ada.service
[Unit]
Description=Basalt-Ada Local LLM Inference Server (sm_89)
After=network.target

[Service]
Type=simple
WorkingDirectory=/home/doot/repo/basalt-ada/Basalt-Ada
ExecStart=/home/doot/repo/basalt-ada/Basalt-Ada/bin/basalt serve --config /home/doot/repo/basalt-ada/Basalt-Ada/basalt_config.json
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
# 暂不默认设为开机自启，以免与 Strata 抢显存；按需启动：
# systemctl --user start basalt-ada.service
# journalctl --user -u basalt-ada.service -f
```

## 9. `agy` 交付验收清单（执行完毕后向用户汇报）

- [ ] **编译校验**：`bin/basalt`、`bin/basalt-bench`、`bin/basalt-probe`、`bin/basalt-vision` 均以 `sm_89` + `gcc-15` + CUDA 13.2 构建通过，`./bin/basalt-device --selftest` 退出码为 `0`。
- [ ] **锁页与硬件通道**：启动日志确认 `AVX-512` 算子路径激活，且非显存专家 Arena 成功完成 `cudaHostRegister` 锁页（未降级为普通 4KB 匿名页）。
- [ ] **无损转换校验**：`convert.py --verify` 逐张量哈希比对 100% 通过，`Q8_0` MTP 已嵌入。
- [ ] **同精度 A/B 实测数据汇总**：记录并向用户输出 `UD-IQ4_XS` 在 `basalt-bench` 下的 **Prefill (tok/s)**、**Decode (tok/s)**、**MTP 接受率 (%)**、**VRAM 专家命中率 (%)**、**系统 RAM 实际占用 (GiB)** 以及 **RTX 4070 峰值功耗/温度**，供用户决策是否继续拉取 `UD-Q5_K_XL` 或 `UD-Q6_K_XL`。
