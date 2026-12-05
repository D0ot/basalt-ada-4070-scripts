# Basalt-Ada Local Workspace — AGENT.md

本工作区部署了基于 **[KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`engine 0.5.7`, commit `f6b27767fd`)** 的本地 **Qwen4-35B-A3B (`Unsloth UD-IQ4_XS` + `Q8_0` MTP)** 推理环境，面向单卡 **RTX 4070 12 GB + Ryzen 9 9950X + 64 GB DDR5** 工作站的长上下文 Coding Agent 推理。

用户向启动与调用说明见 [README.md](./README.md)；本文件面向自动化 Agent 与维护者，记录编译规范、权重转换流水线、配置校验、性能调优依据与操作红线。

---

## 1. 硬件与工具链基线

| 组件 | 实测规格 / 版本 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4070（`12,282 MiB` VRAM，Ada Lovelace `sm_89`，46 SMs，Driver `620.73.04` / CUDA 13.5，PCIe 4.0 x16 H2D `26.8 GB/s`，200 W 功耗墙） |
| **CPU / RAM** | AMD Ryzen 9 9950X（16C/32T，`avx512f/bw/vl/dq/vnni/vbmi/bf16 + bmi2`，RAM 读速 `76.6 GB/s`）/ 64 GB DDR5-6000（可用 59.4 GiB） |
| **CUDA / 编译器** | CUDA Toolkit `13.2.51`（`/opt/cuda/bin/nvcc`）+ `gcc-15` / `g++-15`（`15.3.0`，规避系统 GCC 16 不兼容）+ `cmake 4.5.1` + `ninja 1.13.2` |
| **Python 环境** | `uv 0.13.10` + 独立虚拟环境 `Basalt-Ada/.venv`（`CPython 3.12.12`，已装 `requirements.txt` 全部 9 个锁版本依赖） |
| **引擎基线** | `Basalt-Ada/` 检出 `f6b27767fd4d04d6336fcb8596477fc5be25007d` + **Iteration 3 本地 `sm_89` 性能补丁**（解锁 `DEC_MOE`、`gu2 KC=64`、`qsa_dec_attn G=8`，全部通过比特级 Parity 验证） |

---

## 2. 目录与关键资产索引

| 路径 | 角色与状态 |
| :--- | :--- |
| `run-qwen4.sh` | 统一启动脚本（默认 `256k-fast`，支持模式切换、参数透传、`BASALT_MODEL` / `PORT` / `LOG_FILE` 覆盖） |
| `patch/0001..0003-*.patch` | 3 份可重放 `git format-patch` 补丁（`DEC_MOE+gu2 KC=64`、`qsa_dec_attn G=8`、`dec_moe_parity sm_89/geometry`），上游升级后可在 `Basalt-Ada/` 内 `git am ../patch/*.patch` 复现 |
| `basalt-qwen4-ud-iq4-xs-*.json` | 9 套生产预设配置（`256k-fast` / `256k` / `512k-fast` / `512k` / `dual-cache` / `parallel` / `64k` / `direct` / `nomtp`），v2 格式 |
| `Basalt-Ada/configs/iq4xs_256k_fast.json` | Iteration 3 单流综合最优档（`256K int8 + rd=0.3 + top-k=20 + .bcs`，同步覆盖 `Basalt-Ada/basalt_config.json`） |
| `Basalt-Ada/configs/iq4xs_512k_fast.json` | Iteration 3 极速 512K 配置档（`512K k8v4 + rd=0.3 + top-k=20 + .bcs`） |
| `Basalt-Ada/configs/iq4xs_256k_dual_cache.json` | Iteration 3 双流并发（`parallel: 2`）+ 三级 `.bcs` 缓存生产配置（对应 `./run-qwen4.sh dual-cache`） |
| `Basalt-Ada/` | 上游源码仓库与构建产物（已在 `.gitignore` 中忽略，由其自身 Git 管理） |
| `Basalt-Ada/bin/basalt` | 主推理引擎与 `serve` 启动入口（141 MB） |
| `Basalt-Ada/bin/basalt-bench` / `basalt-probe` / `basalt-vision` | 基准测试、硬件探测与视觉辅助二进制 |
| `Basalt-Ada/build-ada/basalt-device` | GPU 运行时自检工具（**位于 `build-ada/` 而非 `bin/`**） |
| `Basalt-Ada/basalt_config.json` | 阶段一原始测试配置（保留兼容；日常统一以根目录预设 JSON 为准） |
| `/mnt/storage/doot/models/unsloth/` | **只读原始权重**（`UD-IQ4_XS` shard1/shard2、`mtp-Qwen4-35B-A3B-Q8_0.gguf` 等） |
| `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt` | 阶段一已校验 15 段 `.basalt` v2 单文件包（30.689 GiB，含 `Q8_0` MTP，无视觉） |
| `/mnt/storage/doot/models/basalt/conv_cache/` | Basalt-Ada 三级 NVMe `.bcs` 块级去重会话缓存目录（跨重启 49 ms 恢复 10K+ 上下文） |
| `/mnt/storage/doot/models/basalt/conversation-cache/` | 旧版预设会话缓存目录（兼容保留） |
| `basalt_ada_deployment_plan.md` | 初始部署执行方案（归档参考） |
| `basalt_ada_deployment_plan_iteration2.md` | Iteration 2 深度调优与对标方案（归档参考） |
| `basalt_ada_deployment_plan_iteration3.md` | Iteration 3 源码级 `DEC_MOE` 解锁与双流缓存方案（归档参考） |
| `basalt_ada_implementation_report.md` | 阶段一完整实施报告与实测数据归档 |
| `basalt_ada_implementation_report_iteration2.md` | Iteration 2 调优对标与 10K 代码实测报告 |
| `basalt_ada_implementation_report_iteration3.md` | Iteration 3 源码补丁、Parity 校验、179.6 tok/s 突破与 `.bcs` 落盘实测报告 |

---

## 3. 编译与重编规范

上游默认针对 `sm_120` 构建；本机必须显式指定 `sm_89` 并绑定 `gcc-15`/`g++-15`：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada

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

cmake --build build-ada -j 32

# 设备代码自检（须返回 0）
./build-ada/basalt-device --selftest
```

- 如需扩展支持 `Qwen3.6-35B-A3B-MTP` 或 `Ling-3.2-Air`，将 `-DBASALT_MODELS` 改为 `"qwen4exp;qwen35moe;bailingmoe3;inkling2"` 增量重编即可。
- 更新 Python 依赖：
  ```bash
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  ```

---

## 4. 权重转换与校验流水线（含阶段二升级模板）

### 4.1 `qwen4exp` 架构转换要点（实测修正）

1. **必须使用 `--mtp-source` 而非 `--into --mtp-gguf`**：
   - `convert.py --into ... --mtp-gguf ...` 仅适用于 `bailingmoe3`（要求 `meta.mtp.layers` 预存在）。
   - 对于 `qwen4exp`（`Qwen4-35B-A3B`），直接在主转换命令传入 `--mtp-source /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf`，由 `tools/convert/model_sections.py` 的 `MtpFromGguf` 一次性生成 `mtp/dense`、`mtp/dense.index`、`mtp/experts` 并纳入 `hc8` 计算。
2. **小型投影张量兼容 `--compat-bf16`**：
   - Unsloth GGUF 中的 `hc_attn_*`、`hc_ffn_*`、`ssm_alpha/beta` 等小型投影为 `Q8_0`，引擎要求 `BF16`，需附加 `--compat-bf16`。
3. **`--verify` 校验结果解读**：
   - 正常输出应为所有段 `sha256 ok`、所有源张量 `0 differ`。
   - 自转换 Unsloth GGUF 会报告 1 条非阻塞告警 `FAIL meta.license has no text`（源 GGUF 无许可证正文），不影响权重完整性。

### 4.2 后续高精度权重转换模板（`UD-Q5_K_XL` / `UD-Q6_K_XL`）

待用户高精度 GGUF 下载完成后执行（若有 `mmproj-BF16.gguf`，将 `--no-vision` 替换为 `--mmproj <路径>`，并在对应 JSON 中把 `"vision"` 改为 `"dynamic"`）：

```bash
PY=/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python
CONV=/home/doot/repo/basalt-ada/Basalt-Ada/tools/convert/convert.py

# 1. 打包（示例：UD-Q6_K_XL；UD-Q5_K_XL 替换路径与名称即可）
"$PY" "$CONV" \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --mtp-source /mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --no-vision --compat-bf16 \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --name "Qwen4-35B-A3B UD-Q6_K_XL"

# 2. 逐张量 SHA-256 校验
"$PY" "$CONV" \
  --verify /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
```

- **`UD-Q5_K_XL`（41.83 GiB）**：64 GB 内存可全常驻，推荐 `"ple-io": "ram"`（约占 36 GiB RAM，零 NVMe 读取）。
- **`UD-Q6_K_XL`（50.03 GiB）**：内置 21.76 GB `Q8_0` Engram 表，推荐 `"ple-io": "direct"`（约占 23–26 GiB RAM，复用 `direct` 预设）。

---

## 5. 配置校验与基准测试命令

### 5.1 离线校验全部 JSON 配置（不占用 GPU）

```bash
/home/doot/repo/basalt-ada/Basalt-Ada/.venv/bin/python -c "
import sys, glob
sys.path.insert(0, '/home/doot/repo/basalt-ada/Basalt-Ada')
from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
known = engine_flags_of('/home/doot/repo/basalt-ada/Basalt-Ada/bin/basalt')
for p in [x for x in sorted(glob.glob('/home/doot/repo/basalt-ada/basalt-qwen4-*.json') + glob.glob('/home/doot/repo/basalt-ada/Basalt-Ada/configs/*.json')) if not x.endswith('.totals.json')]:
    ap = build_parser()
    a, extra, file_eng, cli_eng = model_settings(ap, ['--config', p])[0]
    check_engine_flags(file_eng, known, p)
    print('OK:', p.split('/')[-1], 'parallel=', a.parallel, 'flags=', len(file_eng))
"
```

### 5.2 硬件基线、探测与基准跑分

> **CLI 语法注意**：`basalt-probe` 与 `basalt-bench` 需使用 `--model <PACK>`，所有引擎参数必须放在 `--` 之后。

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada

# 纯硬件带宽测量（不加载模型）
./bin/basalt-bench --hardware

# 硬件传输率 + 自适应层 + prefill-cpu-share 探测
./bin/basalt-probe --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv int8 --max-context 262144 --spec 8 --resident-experts --ple-io ram

# 标准基准跑分（pp16384 + tg conv/struct/prose）
./bin/basalt-bench --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  -- --kv int8 --max-context 262144 --spec 8 --resident-experts --ple-io ram
```

---

## 6. 关键约束与红线（给所有 Agent / 维护者）

1. **绝不修改原始权重**：`/mnt/storage/doot/models/unsloth/` 全程只读；转换与产物只写入 `/mnt/storage/doot/models/basalt/`。
2. **启动推理前必查显存占用**：本机同时部署了 `/home/doot/repo/strata/`，可能正在占用 RTX 4070 显存与 `8080` 端口。任何测试、跑分或启动服务前必须先检查 `nvidia-smi` 空闲显存（需 ≥ 11,000 MiB），切勿在用户未同意的情况下强杀运行中的推理进程。
3. **不擅自注册后台守护服务**：用户明确要求暂不注册 `systemd --user` 服务，保持手动按需启动。
4. **Basalt v2 配置文件严格校验**：
   - `server` 块仅放服务端选项（`host`、`port` 等）；`models[*]` 放模型条目与引擎选项；`engine` 放全局引擎选项。放错层级或拼写错误会直接拒启。
   - `api-key` / `api-key-file` 禁止写入 JSON，只能通过命令行传入。
   - 开启 `parallel > 1` 时，`qwen4exp` **强制要求 `kv: "int8"`**（`k8v4` / `q4_0` 会被拒绝）。
   - 使用 `kv: "k8v4"`（如 `512k` 预设）时不能与 `kv-resident` 混用；依赖 Basalt-Ada 原生弹性 KV（elastic KV）按需向专家缓存借槽。
   - 若模型包未打包视觉投影器（`--no-vision`），`vision` 必须保持 `"off"`。
5. **锁页内存（`ulimit -l`）已知现象**：
   - 当前交互会话 `ulimit -l = 8192` KiB，但不影响 NVIDIA 驱动通过 `cudaHostRegister` 100% 锁页专家 Arena（实测 `16.86 GiB pinned`，零 SSD 读盘）。
   - 仅 `--ple-io ram` 下的 10.73 GiB PLE 表走 POSIX `mlock()` 时会报 `PLE table lock incomplete (mlock failed (raise ulimit -l)): touching its pages instead` 并自动退回触页常驻内存，属正常现象。
6. **`prefill-cpu-share` 调优依据**：
   - 控制长 Prompt 预填充期间未命中 VRAM 的流式冷专家交由 CPU（AVX-512）计算的比例，保持固定值以确保确定性输出。
   - 本机 9950X + RTX 4070（PCIe 4.0 x16）实测 `0.5` 为平衡点（`5,042 tok/s`，较默认 `0.6` 提升 `+3.8%`），已写入全部预设 JSON。
7. **Iteration 2 & 3 关键源码补丁与调优结论**：
   - **本地 CUDA 补丁（`Basalt-Ada/` 共 7 文件，切勿在未评估前 `git reset --hard`）**：
     - `gu2.cuh` / `iq_kernels.cu` / `dec_moe.cuh` / `dec_moe_host.cuh`：补齐 `KC=64`（2048 维）、`DM_D_FMTS X(12)`、`DM_PAIRS X(23,12) X(12,12)`，彻底解锁 `DEC_MOE`（`the device-planned MoE tail is off` 告警归零，`pcie=0.0%`）。
     - `qsa_dec_attn.cu`：将硬编码 `G=12` 模板化支持 `G=8`（Qwen4-35B-A3B `16 Q / 2 KV`）与 `G=12`，同时解锁 `parallel: 2`（`qsa_dec_attn_seg`）与 3.13x 融合 QSA 注意力。
     - 三项 Parity 门禁（`native_grouped_parity --glue`、`dec_moe_parity ... 0,1 --bench`、`qsa_dec_attn_parity 5`）全部 100% 比特级通过。
   - **实测极值**：`256K int8 + rd=0.3` 达 `pp16384 = 5,192 tok/s`、`tg struct = 179.6 tok/s`、`11K 纯代码直出 = 160.9 tok/s`、`10.8K 追问 = 169.7 tok/s`（峰值 `178.1 tok/s`）；`parallel: 2` 聚合批解码达 `193.6 tok/s`，跨重启 `.bcs` 恢复 10,411 tokens 仅需 `49.0 ms`（TTFT `0.4 s`）。
   - **不要开启 `--route-tail-skip 8`**：在高显存命中率（94–99%）下会削弱 MTP 步长（`tg struct` 反降 8.7 tok/s）。
8. **Git 仓库边界**：
   - 外层 `/home/doot/repo/basalt-ada` 仅跟踪本工作区的脚本、预设 JSON、文档与配置；上游源码目录 `Basalt-Ada/` 保持在 `.gitignore` 中，避免嵌套仓库与大体积编译产物污染提交。

---

## 7. 双引擎日常分工建议（Basalt-Ada vs Strata）

| 任务形态 | 推荐引擎与配置档 | 选择依据 |
| :--- | :--- | :--- |
| **10K–32K 轻量单轮问答 / 极致解码补全** | **Strata** (`UD-IQ4_XS` `mtp-512k`) 或 **Basalt-Ada** (`512k-fast`) | Strata 10K 代码解码峰值可达 ~170 tok/s；Basalt-Ada `512k-fast` 代码段 144 tok/s + `struct` 160 tok/s |
| **大型代码库多轮 Agent / 重构 / 调试** | **Basalt-Ada**（`256k` / `512k-fast`，后续升级 `UD-Q5_K_XL` / `UD-Q6_K_XL`） | `4,170–5,193 tok/s` 极速预填充大幅压缩长上下文 TTFT（11K 冷启动仅 2.6 s）；原生 `/v1/messages` + `json_schema` 约束解码 + `parallel=2` 并发槽位 |
| **带浏览器 / UI 截图的视觉联调** | **Basalt-Ada**（挂载 `mmproj` 后设 `"vision": "dynamic"`） | 平时占 `0 MiB` 显存，发图时临时借用专家槽位快速完成视觉编码 |
