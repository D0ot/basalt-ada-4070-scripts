# Basalt-Ada 深度调优、同口径对标与高精度升级操作方案（Iteration 2 · 面向 `agy` Agent）

本文档承接第一阶段实施报告（[docs/archive/basalt_ada_implementation_report.md](./basalt_ada_implementation_report.md)），指导本地 `agy` Agent 在已编译就绪的 `/home/doot/repo/basalt-ada/Basalt-Ada` 基础上完成 **解码性能极限挖掘（对标 Strata 10K 上下文 170 tok/s）**、**视觉投影器原地挂载**、**阶段二高精度权重（`UD-Q5_K_XL` / `UD-Q6_K_XL`）打包验证** 以及 **多档生产配置落盘**。

## 1. Iteration 1 实测复盘与性能矛盾根因定性

第一阶段实测数据揭示了当前工作站（Ryzen 9 9950X + RTX 4070 12GB + 64GB DDR5-6000）的真实物理边界：

| 指标维度 | Iteration 1 实测值 (`UD-IQ4_XS`) | 对照现象与物理根因定性 |
| :--- | :--- | :--- |
| **硬件通道带宽** | RAM `76.6 GB/s` · PCIe H2D `26.8 GB/s` · VRAM `493 GB/s` | 双通道 DDR5-6000 有效率达 80%；但 CUDA 计算触发驱动 **P2 状态自动降频**（显存由 10501 MHz 降至 10251 MHz），损失约 2.4% 标称带宽 |
| **预填充 (Prefill)** | `pp16384` = **5,193 tok/s**（`0.5` 切分可达 **5,042+ tok/s**） | 9950X AVX-512 分担流式专家后反超官方 RTX 4070 SUPER 基准，大幅领先 Strata（通常 2,000–2,750 tok/s） |
| **解码速率与显存命中** | `struct` **157.5** · `conv` **127.1** · `prose` **125.1 tok/s**（VRAM 命中 **95.3%–98.9%**） | 4,904 个常驻槽位已装下近半数专家，10K 短文几乎不走系统内存，此时单流解码完全取决于 **投机草稿平均接受步长** 与 **GDDR6X 显存带宽** |
| **与 Strata 170 tok/s 的差异** | 用户实测 Strata 在 ~10K 上下文（512K 上限）达 **170 tok/s** | ① Basalt-Ada 默认执行严格无损拒绝采样（非零温度下平均草稿步长仅 `1.26–1.35`）且 MTP 专家压缩为 `211 MiB Q2_0`；② `basalt-bench` 短提示缺少 10K 真实代码上下文的高后缀重复率加成 |
| **GPU 功耗与热余量** | 均值 **99.2 W** · 峰值 **155.75 W** · 峰值 **65 °C** | 距离 200.0 W 功耗墙仍有 **44 W–100 W 巨大余量**，具备安全的显存频率补偿空间 |

## 2. Iteration 2 执行边界与安全门禁（Agent 必读）

1. **跳过重复编译**：`/home/doot/repo/basalt-ada/Basalt-Ada/bin/` 下全部 4 个核心二进制已在 commit `f6b2776` 零错误构建通过，本轮**严禁无故清空 `build-ada` 重编**。
2. **特权操作（`sudo`）确认门禁**：Step 2 中的系统 `memlock` 配置写入与 NVML 显存频率偏移调用需要 `sudo`（`CAP_SYS_ADMIN`）。`agy` 必须先完成 Step 1 纯用户态调优并记录跑分；若当前会话无免密权限或需提权，先向用户展示拟执行的特权命令并等待确认，且测试完毕必须支持一键恢复默认频率偏移（`0`）。
3. **下载完整性门禁**：执行 Step 3 转换高精度权重前，必须检查 `/mnt/storage/doot/models/` 下是否存在 `.part`、`.aria2`、`.incomplete` 临时文件或活跃下载进程（`pgrep -af "hf|curl|wget|aria2c"`），未彻底落盘前严禁启动转换。
4. **命令行语法规范**：调用 `basalt-probe` 与 `basalt-bench` 时，模型路径通过 `--model <FILE>` 指定，所有引擎标志必须置于 `--` 分隔符之后。

## 3. Step 1：纯用户态解码极限调优与 10K 真实代码上下文同口径对标

在保持零特权改动的前提下，通过以下 4 项软件层优化对齐 Strata 的 512K 上下文工况并拉升投机采样接受率：

- **`--kv k8v4 --max-context 524288`**：将上下文上限从 256K 翻倍至 **512K**（与 Strata 对齐），同时每位置 KV 体积从 `int8` 的 1,056 B 降至 **816 B**（节省 23%）。
- **`--vram-reserve-mib 450`**：将主卡预留显存从默认 700 MiB 收紧至 450 MiB（Iteration 1 实测峰值仅用 11,384 / 12,282 MiB），释放约 250 MiB 显存多塞入约 150+ 个常驻专家槽位。
- **`--prefill-cpu-share 0.5`**：显式锁定 Iteration 1 `basalt-probe` 探测出的最佳 CPU/GPU 预填充平衡点。
- **`--relaxed-drafting 0.3`（对照测试 `0.5`）**：采样模式下当目标模型赋予 MTP 草稿概率不低于 `0.3` 时直接采纳，消除随机抽样尾部截断；**贪婪解码（`temperature=0`）、`json_schema` 与工具调用标签区间自动保持 100% 比特级精确**。

### 3.1 标准 `basalt-bench` 对照测试

```bash
set -euo pipefail
cd /home/doot/repo/basalt-ada/Basalt-Ada
PACK="/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt"

# 对照组 A：512K k8v4 + 显存收紧 + 0.5 预填充切分（严格无损采样）
./bin/basalt-bench --model "$PACK" \
  -- --kv k8v4 --max-context 524288 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --resident-experts --ple-io ram

# 实验组 B：叠加 relaxed-drafting 0.3（观察 tg conv 与 tg prose 跃升幅度）
./bin/basalt-bench --model "$PACK" \
  -- --kv k8v4 --max-context 524288 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --resident-experts --ple-io ram
```

### 3.2 10K 真实代码上下文同口径对标测试（复现 Strata 10K 工况）

`basalt-bench` 内置解码提示极短（不足 400 tokens），无法触发真实编码场景下的 10K 上下文后缀匹配（`--suffix-draft`）与代码高可预测性。请编写并运行以下临时评测脚本，使用仓库自身 C++ 源码拼接约 **10,000 tokens** 上下文，分别测试 **`temperature=0.0`（Coding Agent 推荐贪婪态）** 与 **`temperature=0.6`（开启 `relaxed-drafting: 0.3` 交互态）** 的真实解码 TPS：

```bash
cat << 'EOF' > /tmp/bench_basalt_10k_coding.py
import glob, json, time, urllib.request

# 拼接本地 C++ 源码构造约 10K tokens (~36KB) 真实代码上下文
files = sorted(glob.glob("/home/doot/repo/basalt-ada/Basalt-Ada/src/core/*.cpp"))
buf = []
total_chars = 0
for fp in files:
    txt = open(fp, encoding="utf-8", errors="ignore").read()
    buf.append(f"// FILE: {fp}\n{txt}")
    total_chars += len(txt)
    if total_chars >= 36000:
        break
code_ctx = "\n\n".join(buf)[:36000]

prompt = (
    f"Below is a C++20 codebase excerpt:\n\n```cpp\n{code_ctx}\n```\n\n"
    "Based strictly on the code style and data structures above, implement a complete, "
    "self-contained C++20 lock-free ring buffer and an accompanying unit test suite (~800 tokens of code) "
    "with brief inline comments. Do not omit lines."
)

def run_case(label: str, temp: float):
    payload = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 1024,
        "chat_template_kwargs": {"reasoning_effort": "low"}
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    usage = body.get("usage", {})
    print(f"[{label}] wall={dt:.2f}s | prompt_tok={usage.get('prompt_tokens')} | "
          f"comp_tok={usage.get('completion_tokens')} | raw_usage={usage}")

# 轮次 1: 冷启动 (含 10K Prefill + Decode)
run_case("Cold 10K + Decode (temp=0.0)", 0.0)
# 轮次 2: 命中 KV 前缀缓存后的纯 Decode 测速 (temp=0.0 贪婪代码态)
run_case("Warm KV 10K Decode (temp=0.0)", 0.0)
# 轮次 3: 命中 KV 前缀缓存后的纯 Decode 测速 (temp=0.6 + relaxed-drafting)
run_case("Warm KV 10K Decode (temp=0.6)", 0.6)
EOF
```

启动临时服务端（带 `--request-lines` 以便直接从服务端标准输出捕获精确引擎级 `pp` 与 `tg` `tok/s` 速率）执行该脚本，记录日志行中的精确 `pp` / `tg` / `hit` 数值后关闭临时服务端：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
./bin/basalt serve "$PACK" \
  --port 8080 --request-lines \
  --max-context 524288 --kv k8v4 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 \
  --resident-experts --ple-io ram > /tmp/basalt_10k_srv.log 2>&1 &
SRV_PID=$!

until curl -sf http://127.0.0.1:8080/health | grep -q '"loaded": *true'; do
  sleep 2
done

.venv/bin/python /tmp/bench_basalt_10k_coding.py
grep -E "done|tok/s|pp|tg" /tmp/basalt_10k_srv.log | tail -n 15 || tail -n 25 /tmp/basalt_10k_srv.log

kill "$SRV_PID"
wait "$SRV_PID" || true
```

## 4. Step 2（需用户授权 `sudo`）：解除 `memlock` 限制与 GDDR6X P2 显存频率补偿

> **门禁提醒**：本节涉及系统配置与 NVML 硬件频率接口。执行前请向用户确认是否授权执行 `sudo`；若用户选择跳过硬件超频，直接进入 Step 3。

### 4.1 永久消除 PLE 表 `mlock` 告警

Iteration 1 中 `ulimit -l = 8192` 导致 10.73 GiB 的 PLE 表触发 `mlock failed` 降级触页。写入以下配置使后续会话彻底支持全内存硬锁页：

```bash
sudo tee /etc/security/limits.d/99-basalt-memlock.conf << 'EOF'
doot soft memlock unlimited
doot hard memlock unlimited
EOF
```
*注：PAM `limits.d` 对新登录会话生效；当前已打开的终端若需立即生效，可通过 `sudo prlimit --pid $$ --memlock=unlimited:unlimited` 动态提权当前 shell。*

### 4.2 Wayland 兼容的 NVML GDDR6X 显存频率补偿（`+1600` MT/s）

RTX 4070 采用美光 `D8BZC`（21 Gbps）颗粒，在 NVML 中允许 `[-2000, +6000]` MT/s 偏移。设定保守的 **`+1600` MT/s** 可抵消 CUDA P2 态自动降频（`-500` MT/s）并将有效速率温和推至 ~22.1 Gbps（显存带宽预计由 `493 GB/s` 升至 `~530 GB/s`，全程无需 Xorg `nvidia-settings`）：

```bash
cat << 'EOF' > /home/doot/repo/basalt-ada/Basalt-Ada/tools/set_vram_offset.py
#!/usr/bin/env python3
"""Set or reset RTX 4070 memory transfer rate offset via libnvidia-ml.so.1 (works on Wayland/TTY)."""
import ctypes, sys

offset = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if not (-1000 <= offset <= 2400):
    raise SystemExit(f"Refusing unsafe offset {offset} MT/s (allowed guard range: [-1000, 2400])")

nvml = ctypes.CDLL("libnvidia-ml.so.1")
def chk(code, name):
    if code != 0:
        raise RuntimeError(f"{name} failed with NVML error code {code}")

chk(nvml.nvmlInit_v2(), "nvmlInit_v2")
try:
    handle = ctypes.c_void_p()
    chk(nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)), "GetHandle")
    chk(nvml.nvmlDeviceSetMemClkVfOffset(handle, ctypes.c_int(offset)), "SetMemClkVfOffset")
    cur = ctypes.c_int()
    chk(nvml.nvmlDeviceGetMemClkVfOffset(handle, ctypes.byref(cur)), "GetMemClkVfOffset")
    print(f"OK: GPU 0 MemClkVfOffset is now {cur.value:+d} MT/s")
finally:
    nvml.nvmlShutdown()
EOF
chmod +x /home/doot/repo/basalt-ada/Basalt-Ada/tools/set_vram_offset.py

# 应用 +1600 MT/s 显存偏移并复测带宽与跑分
sudo /home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python \
  /home/doot/repo/basalt-ada/Basalt-Ada/tools/set_vram_offset.py 1600

# 验证显存带宽是否由 493 GB/s 提升至 ~530 GB/s，并跑一次 basalt-bench 监控温度/功耗
cd /home/doot/repo/basalt-ada/Basalt-Ada
./bin/basalt-bench --hardware
./bin/basalt-bench --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv k8v4 --max-context 524288 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --resident-experts --ple-io ram

# 如用户测试后希望恢复出厂默认，随时执行：
# sudo /home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python /home/doot/repo/basalt-ada/Basalt-Ada/tools/set_vram_offset.py 0
```

## 5. Step 3：视觉投影器原地挂载与阶段二高精度模型转换验证

### 5.1 盘点下载完成情况

先检查 `/mnt/storage/doot/models/` 下高精度 GGUF（`UD-Q5_K_XL` 或 `UD-Q6_K_XL`）与 `mmproj-BF16.gguf` 是否已完整落盘且无活跃下载进程：

```bash
pgrep -af "hf|huggingface|curl|wget|aria2" || echo "No active downloads"
find /mnt/storage/doot/models -maxdepth 4 \( -iname "*Q5_K*" -o -iname "*Q6_K*" -o -iname "*mmproj*" -o -iname "*.part" -o -iname "*.incomplete" \) -exec ls -lh {} +
```

### 5.2 给现有 `UD-IQ4_XS.basalt` 秒级原地补装视觉投影器（免重转 30.7 GiB）

若检测到 `mmproj-BF16.gguf` 已就位，直接利用 `convert.py` 的 `add_vision_mmproj` 分支原地追加 `vision/mmproj` 段（耗时仅数秒）：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
MMPROJ_GGUF="/mnt/storage/doot/models/unsloth/mmproj-BF16.gguf"   # 按实测路径替换

if [ -f "$MMPROJ_GGUF" ]; then
  .venv/bin/python tools/convert/convert.py \
    --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
    --mmproj "$MMPROJ_GGUF" \
    --undo-dir /mnt/storage/doot/models/basalt/undo_mmproj_iq4xs
fi
```

### 5.3 打包并校验高精度模型（采用 Iteration 1 验证通过的 `--mtp-source` 单步语法）

对所有已完整下载的高精度版本（`UD-Q5_K_XL` 和/或 `UD-Q6_K_XL`），统一采用 Iteration 1 修正后的 **`--mtp-source` + `--compat-bf16` 单步打包流程**（切勿对 `qwen4exp` 使用 `--into --mtp-gguf`）：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
MTP_GGUF="/mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf"

# 示例：以 UD-Q6_K_XL 为例（若下载的是 UD-Q5_K_XL，将下方路径与名称对应替换为 UD-Q5_K_XL）
HI_SHARD1="/mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
HI_OUT="/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt"
VISION_ARGS=(--no-vision)
[ -f "$MMPROJ_GGUF" ] && VISION_ARGS=(--mmproj "$MMPROJ_GGUF")

.venv/bin/python tools/convert/convert.py \
  --gguf "$HI_SHARD1" \
  --mtp-source "$MTP_GGUF" \
  "${VISION_ARGS[@]}" \
  --compat-bf16 --force \
  --out "$HI_OUT" \
  --name "Qwen4-35B-A3B UD-Q6_K_XL"

.venv/bin/python tools/convert/convert.py \
  --verify "$HI_OUT" \
  --gguf "$HI_SHARD1"
```

### 5.4 高精度包跑分验证（重点关注长上下文稳态与内存水位）

根据模型体积匹配最优 `--ple-io` 策略执行 `basalt-bench` 与 10K 代码测试：
- **若为 `UD-Q5_K_XL`（约 41.8 GiB）**：使用 `--ple-io ram`（冷专家 ~20 GiB + `Q5_1` PLE 表 ~14.3 GiB ≈ 总 RSS ~36 GiB，64GB 内存完全容纳，**实现 100% 零 SSD 读取**）。
- **若为 `UD-Q6_K_XL`（约 50.0 GiB）**：使用 `--ple-io direct`（冷专家 ~25 GiB 100% 锁页常驻 RAM，21.76 GB `Q8_0` PLE 表走 NVMe 异步 Direct I/O，保留 >30 GiB 空闲系统内存）。

```bash
# UD-Q6_K_XL 实测命令示例（若跑 UD-Q5_K_XL，将 --ple-io direct 改为 --ple-io ram）
./bin/basalt-bench --model "$HI_OUT" \
  -- --kv k8v4 --max-context 524288 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 \
  --resident-experts --ple-io direct
```

## 6. Step 4：落盘三档生产配置预设与双引擎协同规范

在 `/home/doot/repo/basalt-ada/Basalt-Ada/configs/` 下创建已创建的 `.basalt` 模型包对应的配置预设，并将主力配置复制为 `basalt_config.json`：

```bash
mkdir -p /home/doot/repo/basalt-ada/Basalt-Ada/configs
```

1. **极速 512K 编码档（`configs/iq4xs_512k_fast.json`）**——对标高 TPS 交互：
```json
{
  "version": 2,
  "models": [
    {
      "model": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt",
      "alias": "qwen4-35b-a3b",
      "gpu": "0",
      "max-context": 524288,
      "kv": "k8v4",
      "vision": "off",
      "spec": 8,
      "relaxed-drafting": 0.3,
      "ple-io": "ram",
      "prefill-cpu-share": 0.5,
      "fit-max-tokens": true,
      "idle-sleep": 1800,
      "expert-profile-save": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt.prof",
      "expert-profile-save-every": 10
    }
  ],
  "engine": {
    "resident-experts": true,
    "ram-reserve-mib": 6144,
    "vram-reserve-mib": 450,
    "prefill": "auto"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```
*(若已按 5.2 挂载 `mmproj`，将该文件中的 `"vision": "off"` 改为 `"dynamic"`。)*

2. **零读盘均衡甜点档（`configs/q5kxl_zero_ssd.json`，仅当 `UD-Q5_K_XL.basalt` 存在时生成）**——将 `"model"` 与 `"expert-profile-save"` 指向 `Qwen4-35B-A3B-UD-Q5_K_XL.basalt`，保持 `"ple-io": "ram"`，`"vision": "dynamic"`（若有 `mmproj`）。
3. **最高精度重构档（`configs/q6kxl_high_precision.json`，仅当 `UD-Q6_K_XL.basalt` 存在时生成）**——将 `"model"` 与 `"expert-profile-save"` 指向 `Qwen4-35B-A3B-UD-Q6_K_XL.basalt`，将 `"ple-io"` 设为 `"direct"`，`"vision": "dynamic"`（若有 `mmproj`）。

每个生成的配置档都必须调用 `serve.config` 内部解析器与 `--gpu-plan` 执行一次无显存加载的严格校验：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
for cfg in configs/*.json; do
  echo "Validating $cfg ..."
  PYTHONPATH=. .venv/bin/python -c "
from serve.config import load_config_file, build_parser, check_engine_flags, engine_flags_of
known = engine_flags_of('bin/basalt')
cf = load_config_file('$cfg', build_parser())
for m in cf.models:
    check_engine_flags(m.shared_words + m.own_words, known, '$cfg')
print('  Schema & engine flags OK')
"
done
```

### 双引擎日常分工建议（写入本地 `AGENTS.md` 备查）

| 任务形态 | 推荐引擎与配置档 | 选择依据 |
| :--- | :--- | :--- |
| **10K–32K 轻量单轮问答 / 快速补全** | **Strata** (`UD-IQ4_XS`) 或 **Basalt-Ada** (`iq4xs_512k_fast.json`) | 专家几乎全驻显存，短上下文峰值解码可达 `160–180+ tok/s` |
| **大型代码库多轮 Agent / 重构 / 调试** | **Basalt-Ada** (`q5kxl_zero_ssd.json` 或 `q6kxl_high_precision.json`) | `5,193 tok/s` 极速预填充大幅压缩首字延迟；6-bit 权重 + `Q8_0` Engram 提升复杂代码一次通过率；内置 `json_schema` 约束与 `/v1/messages` 原生协议 |
| **带浏览器/UI 截图的视觉联调** | **Basalt-Ada** (`vision: "dynamic"`) | 平时占 `0 MiB` 显存，发图时仅借用专家槽位约 300ms 完成编码 |

## 7. `agy` Iteration 2 实施报告输出清单

全部完成后，请生成 `basalt_ada_implementation_report_iteration2.md` 并向用户汇总以下核心对比表：

- [ ] **调优前后梯队对比**：汇总 `UD-IQ4_XS` 在 ① Iteration 1 基线、② 512K `k8v4` + `vram-reserve 450`、③ 叠加 `relaxed-drafting 0.3`、④ 叠加 `+1600 MT/s` 显存偏移（若授权执行）四档下的 `pp16384`、`tg struct`、`tg conv`、`tg prose` 以及 **10K 真实代码上下文实测 Decode `tok/s`**（直接与 Strata `170 tok/s` 横向对比）。
- [ ] **高精度模型实测表现**：汇报新打包的 `UD-Q5_K_XL` / `UD-Q6_K_XL` 的 `--verify` 校验结果、常驻 VRAM 槽位数、命中率、RSS 内存水位、NVMe 读写量及 `pp`/`tg` 吞吐。
- [ ] **收尾清理**：确保测试期间拉起的后台 `basalt` 服务与遥测采样进程全部干净退出，显存释放回桌面基线（并将是否保留 NVML 显存频率偏移的状态明确告知用户）。
