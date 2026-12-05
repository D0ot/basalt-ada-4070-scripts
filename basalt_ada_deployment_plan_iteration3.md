# Basalt-Ada 源码级 `DEC_MOE` 解锁、双流并发与三级 Cache 落盘实操方案（Iteration 3 · 面向 `agy` Agent）

本文档承接 `basalt_ada_implementation_report_iteration2.md`，指导本地 `agy` Agent 在保持当前硬件基线（RTX 4070 显存运行频率 `11,651 MHz` 不变）的前提下，完成三项核心任务：
1. **源码级性能破局**：补齐 `dec_moe` 与 `gu2` 内核针对 `Qwen4-35B-A3B`（`n_embd=2048, n_ff=512`）与 `UD-IQ4_XS`（`gate/up=IQ4_XS[23], down=Q4_K[12]`）遗漏的分发分支，彻底消除 `the device-planned MoE tail is off` 降级，向 Strata 的 `170 tok/s` 发起正面对标；
2. **双流并发与三级 Cache 落盘落地**：部署并实测 `"parallel": 2`（双槽位并发）+ 内存挂起池 + NVMe 块级去重落盘（`.bcs` 容器，跨重启持久化）；
3. **高精度权重收尾衔接**：若后台下载的 `UD-Q5_K_XL` / `UD-Q6_K_XL` / `mmproj-BF16.gguf` 已落盘则顺带完成打包验证，未完成则安全跳过。

## 1. 攻坚背景与源码根因定位（Agent 上下文对齐）

在确认 Iteration 1 与 Iteration 2 硬件状态完全相同（显存活跃频率均为 `11,651 MHz`）后，定位到阻碍 `UD-IQ4_XS` 解码突破 `170 tok/s` 的三处精确技术瓶颈：

| 瓶颈编号 | 现象与 Iteration 2 日志证据 | 源码级根因定位 | 本轮修复动作 |
| :--- | :--- | :--- | :--- |
| **瓶颈 1：`DEC_MOE` 关闭** | 启动打印 `warning: the device-planned MoE tail is off: an expert format the kernels do not cover` | `UD-IQ4_XS` 全部 40 层主干为 `gate/up = 23 (IQ4_XS)`、`down = 12 (Q4_K)`（因 `Qwen4` 的 `n_ff=512` 首次可被 `256` 整除）；而 `dec_moe.cuh` 的 `DM_D_FMTS` 漏了 `X(12)`、`DM_PAIRS` 漏了 `X(23, 12)`，导致退回主机逐层握手且关闭了跨层 L2 预取（`GdnLazyPf`） | 在 `dec_moe.cuh` 补齐 `X(12)` 与 `X(23, 12) X(12, 12)` |
| **瓶颈 2：`gu2` 与 `glue` 未命中 `2048` 维** | `IQ4_XS` 未进入单 Warp 双行融合核 `native_gu2_kernel` 与最快粘合核 `dm_glue_gu_kernel` | `src/kernels/cuda/gu2.cuh` 硬编码了 `static_assert(KC == 80 \|\| KC == 160)`（对应 `2560` 与 `5120` 维），漏掉了 `Qwen4-35B-A3B` 的 `KC = 64`（`32 * 64 = 2048` 维，恰好 2 个完整 Warp 轮次且 `Fmt2<23>` 早已实现） | 放开 `KC == 64` 断言并在 `gu2` / `dec_moe` 分发链补齐 `gu2_usable(L, 64)` |
| **瓶颈 3：词表头筛选与思考词元口径** | 11K 测试中 512 个思考词元（`119–123 tok/s`）拉低了纯代码段（`144.3 tok/s`）均值 | ① 未在配置固定 `top-k: 20` 时部分请求可能全量扫描 `248,320` 词表而非两阶段筛选（`K=20` 仅算 ~301 行）；② 对标 Strata 时需同时单列 `reasoning_effort="none"` 纯代码直出速率 | 配置固定 `"top-k": 20`，对标脚本单列纯代码直出与带思考双模态 |

## 2. 执行红线与安全门禁

1. **比特级精度红线**：修改 CUDA 分发宏与 `KC=64` 模板后，**必须先编译并运行官方 `dec_moe_parity` 与 `native_grouped_parity` 单元测试**，在真实 `UD-IQ4_XS` GGUF 分片上通过逐比特（Bitwise）一致性校验后，才允许进入跑分与配置落盘；若任一 parity 单测报错，立即 `git checkout -- .` 回退并汇报错误详情。
2. **严禁触碰硬件频率与后台进程**：保持用户当前已生效的 NVML 显存偏移原样不动（不重置、不加压）；不停止正在下载模型的后台进程。
3. **只增编必要目标**：使用 Ninja 增量编译指定 target，无需 `clean` 全量重编。

## 3. Step 1：应用 `DEC_MOE` + `gu2 (KC=64)` 源码补丁并执行比特级校验

进入 `/home/doot/repo/basalt-ada/Basalt-Ada`，先备份工作树状态（`git status` / `git diff`），再对以下 4 个头文件做最小化精确修改：

### 3.1 修改清单（共 4 个文件，纯模板/宏分发扩展，不改动算子数学公式）

1. **`src/kernels/cuda/gu2.cuh`**：
   - 在 `rows2` 函数内，将：
     ```cpp
     static_assert(KC == 80 || KC == 160, "a row is 2560 or 5120 values");
     ```
     修改为：
     ```cpp
     static_assert(KC == 64 || KC == 80 || KC == 160, "a row is 2048, 2560 or 5120 values");
     ```
   - 在 `kGu2` 定义处（约第 251 行），将 `TG == 23` 纳入支持列表（`Fmt2<23>` 在同文件上方已完整定义）：
     ```cpp
     template<int TG> inline constexpr bool kGu2 = TG == 16 || TG == 17 || TG == 18 || TG == 19 || TG == 21 || TG == 22 || TG == 23;
     ```

2. **`src/kernels/cuda/iq_kernels.cu`**：
   - 在 `launch_gu` 函数的 `if constexpr (kGu2Q2<TG>)` 分支（约第 3186 行），增加 `gu2_usable(L, 64)` 分发：
     ```cpp
     if (allow_mma && g_gu2 && !g_old_kernels && (gu2_usable(L) || gu2_usable(L, 64) || gu2_usable(L, 160))) {
         const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), grid.y);
         if (gu2_usable(L)) native_gu2_kernel<TG><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
         else if (gu2_usable(L, 64)) native_gu2_kernel<TG, TG, 64><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
         else native_gu2_kernel<TG, TG, 160><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
         return;
     }
     ```

3. **`src/models/qwen4exp/kernels/dec_moe.cuh`**：
   - 在 `dm_glue_gu_kernel` 末尾调用 `gu2::pair_gu` 处，按 `L.n_embd == 2048` 分发 `KC = 64`：
     ```cpp
     if (row < 2 * L.n_ff) {
         if (L.n_embd == 2048)
             gu2::pair_gu<TG, TU, 64>((const uint8_t*) s_ptr[g], row, s_start[g], s_start[g + 1], s_tok, xq, L, gate, up,
                                      s_grid, lane);
         else
             gu2::pair_gu<TG, TU>((const uint8_t*) s_ptr[g], row, s_start[g], s_start[g + 1], s_tok, xq, L, gate, up,
                                  s_grid, lane);
     }
     ```
   - 在 `dm_experts` 函数内判定 `g2` 与调用 `gu2::pair_gu` 处（约第 992–1008 行），同步兼容 `gu2_usable(L, 64)`：
     ```cpp
     const bool g2 = K2 && gu2 && (gu2_usable(L) || gu2_usable(L, 64));
     ```
     并在其 `if (g2)` 分支内同样按 `L.n_embd == 2048` 分别调用 `gu2::pair_gu<TG, TU, 64>(...)` 与 `gu2::pair_gu<TG, TU>(...)`。
   - 在 `DM_D_FMTS` 与 `DM_PAIRS` 宏定义处（约第 1066–1072 行），补齐 `Q4_K (12)` 下投影及 `(23, 12)`、`(12, 12)` 组合：
     ```cpp
     #define DM_D_FMTS(X) X(20) X(42) X(40) X(7) X(6) X(8) X(12) X(13) X(14)
     ```
     并在 `DM_PAIRS(X)` 末尾追加 `X(23, 12) X(12, 12)`。

4. **`src/models/qwen4exp/kernels/dec_moe_host.cuh`**：
   - 在 `dec_moe_glue_ok(const NativeExpertLayout& L)` 返回条件中（约第 50 行），将 `(t1 || gu2_usable(L))` 扩展为：
     ```cpp
     (t1 || gu2_usable(L) || gu2_usable(L, 64))
     ```

### 3.2 增量编译与真实权重比特级（Bitwise）Parity 检验

开启 `-DBUILD_TESTING=ON` 仅增量构建核心引擎与两项 MoE 算子一致性测试程序：

```bash
set -euo pipefail
cd /home/doot/repo/basalt-ada/Basalt-Ada

cmake -S . -B build-ada -DBUILD_TESTING=ON
cmake --build build-ada --target basalt basalt-bench basalt-probe native_grouped_parity dec_moe_parity -j 32

# 1. 合成权重全格式粘合核一致性检验（必须 0 fail）
./build-ada/native_grouped_parity --glue

# 2. 直接读取本地真实 Qwen4-35B-A3B UD-IQ4_XS 第 0、1 层权重做 DEC_MOE 全链路比特级校验 + 微基准测速！
./build-ada/dec_moe_parity \
  /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  0,1 --bench
```

**门禁判定**：确认上述两条测试输出无任何 `FAIL` 且退出码均为 `0`，再继续执行 Step 2。

## 4. Step 2：补丁生效后的极限解码复测（对标 Strata 170 tok/s）

无需重新转换 `.basalt` 模型文件，直接复测补丁前后的同参数表现，检验 `the device-planned MoE tail is off` 告警是否已彻底消失：

### 4.1 `basalt-bench` 前后同参复测（含无损路由与尾部跳过对比）

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
PACK="/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt"

# 1. 与 Iteration 2 实验组 B 完全相同的 512K k8v4 参数复测（对比 159.8 / 133.0 / 124.6 tok/s）
./bin/basalt-bench --model "$PACK" \
  -- --kv k8v4 --max-context 524288 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --resident-experts --ple-io ram

# 2. 切回 256K int8 复测（同时验证 5,193 tok/s 满血 Prefill + 新激活的 DEC_MOE 解码增益）
./bin/basalt-bench --model "$PACK" \
  -- --kv int8 --max-context 262144 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --resident-experts --ple-io ram

# 3. 探索组：现 DEC_MOE 已激活，测试 --route-tail-skip 8（仅当最末位专家未命中显存时跳过，消除最后 ~2% PCIe 尾延迟）
./bin/basalt-bench --model "$PACK" \
  -- --kv int8 --max-context 262144 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --route-tail-skip 8 --resident-experts --ple-io ram
```

### 4.2 11K 真实 C++ 代码同口径复测（区分“纯代码直出”与“带思考段”）

更新测试脚本 `/tmp/bench_basalt_10k_iter3.py`，加入 `top_k: 20`（强制走两阶段极速词表头筛选）并分别统计 **`reasoning_effort: "none"`（纯代码直出，排除 512 个思考词元拖累，严格对齐纯生成测速）** 与 **`reasoning_effort: "low"`**：

```bash
cat << 'EOF' > /tmp/bench_basalt_10k_iter3.py
import glob, json, time, urllib.request

files = sorted(glob.glob("/home/doot/repo/basalt-ada/Basalt-Ada/src/core/*.cpp"))
buf, total_chars = [], 0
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

def run_case(label: str, temp: float, effort: str):
    payload = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 1024,
        "chat_template_kwargs": {"reasoning_effort": effort}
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
    u = body.get("usage", {})
    comp = u.get("completion_tokens", 0)
    print(f"[{label}] wall={dt:.2f}s | prompt={u.get('prompt_tokens')} | comp={comp} | wall_tps={comp/dt:.1f}")

run_case("1. Cold Prefill + Pure Code (effort=none, temp=0.0)", 0.0, "none")
run_case("2. Warm KV Pure Code Greedy (effort=none, temp=0.0)", 0.0, "none")
run_case("3. Warm KV Pure Code Sampled (effort=none, temp=0.6, rd=0.3)", 0.6, "none")
run_case("4. Warm KV Reasoning+Code (effort=low, temp=0.6, rd=0.3)", 0.6, "low")
EOF
```

分别在 `256K int8`（及可选叠加 `--route-tail-skip 8`）下启动临时服务端运行 `/tmp/bench_basalt_10k_iter3.py`，从服务端 `[server] s0 done` 日志提取精确 `pp`、`tg`、`acc`、`dl` 与确认无 `device-planned MoE tail is off` 告警后关闭临时服务。

## 5. Step 3：双流并发（`parallel: 2`）与三级 Cache 落盘（`.bcs`）部署及验证

### 5.1 初始化 NVMe 会话缓存目录并落盘双流生产配置

创建专用落盘目录 `/mnt/storage/doot/models/basalt/conv_cache`，并在 `/home/doot/repo/basalt-ada/Basalt-Ada/configs/iq4xs_256k_dual_cache.json` 写入双流 + 三级缓存配置（同时在单流极速档 `configs/iq4xs_512k_fast.json` 中补齐 `"top-k": 20` 与相同的 `conversation-cache-*` 落盘字段）：

```bash
mkdir -p /mnt/storage/doot/models/basalt/conv_cache
```

`configs/iq4xs_256k_dual_cache.json` 完整内容（注意 `parallel: 2` 必须搭配 `"kv": "int8"`；引擎初始仅按 `kElasticKvBaseBatch = 4096` 单元分配每槽底池，不挤占常驻专家显存）：

```json
{
  "version": 2,
  "models": [
    {
      "model": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt",
      "alias": "qwen4-35b-a3b",
      "gpu": "0",
      "parallel": 2,
      "max-context": 262144,
      "kv": "int8",
      "vision": "off",
      "spec": 8,
      "relaxed-drafting": 0.3,
      "top-k": 20,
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
    "vram-reserve-mib": 560,
    "prefill": "auto",
    "prompt-cache": 6,
    "checkpoint-pool-mib": 4096,
    "conversation-cache-mib": 6144,
    "conversation-cache-slots": 6,
    "conversation-cache-min-free-mib": 4096,
    "conversation-cache-disk-mib": 32768,
    "conversation-cache-dir": "/mnt/storage/doot/models/basalt/conv_cache"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```
*(同步将该档接入外层 `/home/doot/repo/basalt-ada/run-qwen4.sh` 启动脚本的 `dual-cache` 子项，并执行 `serve.config` 静态语法校验。)*

### 5.2 双流并发吐字与跨重启 NVMe `.bcs` 落盘恢复实测

编写并执行自动化联调测试（测完自动关闭临时服务）：
1. **双流并发验证**：启动 `configs/iq4xs_256k_dual_cache.json`，使用两个并发线程同时发送携带不同 `x-session-id`（`sess-alpha` 与 `sess-beta`）且上下文均超 `9,000 tokens`（跨过 `8,192 tokens` 落盘门槛！）的代码生成请求，记录两路各自耗时与双流总聚合 `tok/s`。
2. **退出落盘与冷重启秒级恢复验证**：
   - 正常发送 `SIGTERM` 关闭 `basalt` 服务（触发退出落盘），执行 `ls -lh /mnt/storage/doot/models/basalt/conv_cache` 核验已生成 `.bcs` 会话清单、4K KV 块（`-b*.bcs`）与 GDN 循环状态文件（`-s*.bcs`）；
   - 重新拉起 `basalt` 服务，发送携带相同 9K+ 前缀与 `x-session-id: sess-alpha` 的第二轮追问，从服务端日志核验 `restored ... tokens` 磁盘恢复耗时及 `pp=<总长>/<已缓存>c` 命中表现，随后干净停止服务释放显存。

## 6. Step 4（条件触发）：高精度权重与 `mmproj` 收尾检查

检查 `/mnt/storage/doot/models/` 下高精度分片（`UD-Q5_K_XL` / `UD-Q6_K_XL`）或 `mmproj-BF16.gguf` 是否已完整下载且无活跃下载进程：
- **若已下载完成**：按 Iteration 2 方案第 5 节执行 `mmproj` 原地挂载及 `--mtp-source` 单步转换 + `--verify`，并在补丁后的新引擎上跑一次 `basalt-bench`（注意 `UD-Q5_K_XL` / `UD-Q6_K_XL` 若同时启用双流与 6 GiB 会话缓存，将 `"ple-io"` 设为 `"direct"` 以免超出 64GB 内存上限）。
- **若仍在下载或未下载**：直接跳过本步并在报告注明即可。

## 7. `agy` Iteration 3 实施报告交付清单

执行完毕后，请输出 `basalt_ada_implementation_report_iteration3.md`，重点汇报：

- [ ] **补丁与比特级一致性证明**：附上 4 个修改文件的精简 `git diff --stat`，报告 `native_grouped_parity --glue` 与真实分片 `dec_moe_parity ... 0,1 --bench` 的通过结果、MoE 微基准耗时（`us` / `GB/s`），确认启动日志中 `the device-planned MoE tail is off` 已彻底消失。
- [ ] **冲击 170 tok/s 实测成绩单**：对比补丁前（Iter 2）与补丁后（Iter 3：`512K k8v4`、`256K int8`、`256K int8 + route-tail-skip 8`）的 `basalt-bench` 全项数据，以及 **11K C++ 上下文在 `effort=none`（纯代码直出）与 `effort=low` 下的实测 Decode `tok/s`**，明确是否已追平或超越 Strata 的 `170 tok/s`（若 `effort=none` 仍低于 `165 tok/s`，附上瓶颈日志以便评估是否需要升级 `211 MiB Q2_0` MTP 草稿层精度）。
- [ ] **双流 + NVMe `.bcs` 落盘实测数据**：汇报 `parallel: 2` 常驻专家槽位数、双并发流单路/合计 `tok/s`、`conv_cache/` 目录落盘 `.bcs` 文件体积，以及重启服务后跨会话恢复 `9K+` 上下文的实测恢复毫秒数与首字延迟（TTFT）。
- [ ] **环境还原确认**：确认临时测试进程全部退出，显存归零释放，用户手动设置的 NVML 显存频率偏移原样保留。
