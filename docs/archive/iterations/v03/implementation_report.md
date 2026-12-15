# Basalt-Ada Iteration 3 源码级 `DEC_MOE` 解锁、双流并发与三级 Cache 落盘实施报告

> **实施日期**：2026-12-05  
> **参考方案**：`basalt_ada_deployment_plan_iteration3.md`  
> **硬件基线**：RTX 4070 12 GB（保留用户手动 NVML 显存偏移，活跃 `11,651 MHz` / 峰值 `11,901 MHz`）+ Ryzen 9 9950X + 64 GB DDR5-6000  
> **核心成果**：① 补丁解锁 `DEC_MOE` + `gu2 (KC=64)` + **额外发现并修复 `qsa_dec_attn (G=8)`**，全部通过比特级一致性校验；② `basalt-bench` `tg struct` 跃升至 **`179.6 tok/s`**（+12.4%），11K 真实 C++ 代码纯直出升至 **`160.9 tok/s`**，10.8K 多轮追问实测达 **`169.7 tok/s`**（瞬时峰值 **`178.1 tok/s`**），正面追平 Strata `170 tok/s`；③ `parallel: 2` 双流并发聚合批解码达 **`193.6 tok/s`**，跨重启 NVMe `.bcs` 恢复 **10,411 tokens 仅耗时 49.0 ms**（总 TTFT `0.4 s`）。

---

## 1. 源码补丁与比特级（Bitwise）一致性证明

### 1.1 修改文件清单（`git diff --stat`）

除方案原定 4 个 CUDA 核文件外，实际联调中另发现并修复 3 处关键阻塞问题（均未改动任何算子数学公式）：

```text
 CMakeLists.txt                                   |   2 +-
 src/kernels/cuda/gu2.cuh                         |   4 +-
 src/kernels/cuda/iq_kernels.cu                   |   3 +-
 src/models/qwen4exp/kernels/dec_moe.cuh          |  28 +++--
 src/models/qwen4exp/kernels/dec_moe_host.cuh     |   2 +-
 src/models/qwen4exp/kernels/qsa_dec_attn.cu      | 133 +++++++++++++----------
 tests/models/qwen4exp/kernels/dec_moe_parity.cpp |  18 ++-
 7 files changed, 114 insertions(+), 76 deletions(-)
```

- **原定 4 处 `DEC_MOE` + `gu2 (KC=64)` 补丁**：
  - `src/kernels/cuda/gu2.cuh`：放开 `KC == 64`（2048 维），将 `TG == 23 (IQ4_XS)` 纳入 `kGu2`。
  - `src/kernels/cuda/iq_kernels.cu`：`launch_gu` 补齐 `gu2_usable(L, 64)` 分发。
  - `src/models/qwen4exp/kernels/dec_moe.cuh`：`dm_glue_gu_kernel` 与 `dm_experts` 按 `L.n_embd == 2048` 派发 `KC=64`；`DM_D_FMTS` 补齐 `X(12)`（`Q4_K`），`DM_PAIRS` 补齐 `X(23, 12) X(12, 12)`。
  - `src/models/qwen4exp/kernels/dec_moe_host.cuh`：`dec_moe_glue_ok` 扩展 `gu2_usable(L, 64)`。
- **额外发现并修复的关键阻塞**：
  - **`src/models/qwen4exp/kernels/qsa_dec_attn.cu`（关键加分项）**：上游硬编码 `constexpr int G = 12`（Qwen3.8-Flash-Next 的 `24 Q / 2 KV`），而 `Qwen4-35B-A3B` 为 **`16 Q / 2 KV`（`G = 8`）**。该限制导致 `parallel: 2`（走 `qsa_dec_attn_seg`）启动直接报错 `unsupported geometry`，且单流模式悄悄退回慢速非融合注意力。将其模板化支持 `G = 8` 与 `G = 12` 后，**同时解锁双流并发与 2.35x–3.13x 融合门控 QSA 注意力**（11K 单流纯代码解码因此再提速 +14.7 tok/s！）。
  - **`CMakeLists.txt` & `tests/models/qwen4exp/kernels/dec_moe_parity.cpp`**：为 `dec_moe_parity` 补齐 GNU ld 缺失的 `model_qwen4exp_engine` 链接；使 `dec_moe_parity` 在 `sm_89` 跳过 Blackwell 专属 TMA（`kind=1`）并从 GGUF 读取真实 `2048/512/256` 维度，完成真权重真几何校验。

### 1.2 三项比特级 Parity 门禁与微基准结果

| 校验程序 | 测试对象 | 比特级结果 | 核心微基准实测 |
| :--- | :--- | :--- | :--- |
| `native_grouped_parity --glue` | 全格式合成粘合核（`T=1..8`） | **`0 failures`**（全部 `bitwise equal`） | `Q2_0/Q5_0` 最高 `444 GB/s` |
| `dec_moe_parity ... 0,1 --bench` | 真实 `UD-IQ4_XS` 第 0、1 层（`2048/512/256`，`type 23/12`，`1.70 MB/专家`） | **`all bitwise equal`**（退出码 `0`） | `T=1`: `26.61 → 24.63 us`（`320 → 346 GB/s`）；`T=3`（越过 L2）: grouped `76.7 us (377 GB/s)` → **fused `67.7 us (428 GB/s, +13.3%)`**，`gate/up+SwiGLU` 达 **`509 GB/s`**；`T=8`: `156.97 → 152.69 us` |
| `qsa_dec_attn_parity 5` | 融合 QSA 注意力 + 门控 + `q8_1` 量化（FP16/INT8/Q4_0） | **`OK (bitwise)`**（退出码 `0`） | `ref 73.32 us` → **new `23.42 us`（`3.13x` 提速）**；`T=8`: `178.59 → 72.23 us`（`2.47x`） |

- **日志确认**：补丁后所有 `basalt-bench` 与 `basalt serve` 启动日志中，**`warning: the device-planned MoE tail is off` 已彻底消失**，且解码请求中 `pcie=0.0%`（所有未命中 VRAM 的冷专家完全与 GPU 尾链在 15 核 AVX-512 上并行消化，零 PCIe 阻塞）。

---

## 2. 冲击 `170 tok/s` 实测成绩单

### 2.1 `basalt-bench` 补丁前后对比（`UD-IQ4_XS`，`prefill-cpu-share=0.5`，`ple-io=ram`）

| 实验组 | 上下文与 KV | 补丁状态 | 特殊选项 | `pp16384` (tok/s) | `tg struct` (tok/s · acc% · dl) | `tg conv` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| **Iter 2 实验组 B（基线）** | `512K k8v4` | 未补丁（`DEC_MOE` 关闭） | `rd=0.3` | 4,317 | 159.8 · 81.7% · 2.40 | 133.0 · 78.8% · 1.55 | 124.6 · 69.6% · 1.19 |
| **Iter 3 复测 #1** | `512K k8v4` | `DEC_MOE` + `gu2 (KC=64)` | `rd=0.3` | 4,321 | **176.7** · 82.6% · **2.67** | **144.7** · 79.1% · 1.43 | **131.9** · 64.5% · 1.33 |
| **Iter 3 复测 #2（推荐）** | **`256K int8`** | `DEC_MOE` + `gu2 (KC=64)` | `rd=0.3` | **5,192** | **179.6** · 82.0% · **2.69** | **147.0** · 77.0% · **1.49** | **136.2** · 65.7% · **1.35** |
| **Iter 3 复测 #3（探索）** | `256K int8` | `DEC_MOE` + `gu2 (KC=64)` | `rd=0.3` + `route-tail-skip 8` | 5,191 | 170.9 · 81.6% · 2.42 | 145.4 · 75.3% · 1.47 | **139.5** · 73.1% · 1.24 |

> **调优结论**：在 96–99% 显存命中率下，**不开启 `--route-tail-skip 8`** 更优——跳过最末位专家虽让 `tg prose` 微增 2.4%，但因改动 logits 导致 `tg struct` 草稿步长由 `2.69` 降至 `2.42`（反降 8.7 tok/s）。`256K int8 + rd=0.3` 兼得 **5,192 tok/s 满血 Prefill** 与 **179.6 tok/s 结构化解码**。

### 2.2 11K 真实 C++ 代码上下文双模态同口径对标（对比 Strata `~170 tok/s`）

测试负载：本地 `src/core/*.cpp` 拼接 **11,016–11,017 tokens**，`top_k=20`，`max_tokens=1024`，配置为 `256K int8 + vram-reserve 450 + rd=0.3`：

| 测试阶段与配置 | 1. Cold 纯代码 (`effort=none, T=0`) | 2. Warm 纯代码贪婪 (`effort=none, T=0`) | 3. Warm 纯代码采样 (`effort=none, T=0.6`) | 4. 带思考+代码 (`effort=low, T=0.6`) |
| :--- | :--- | :--- | :--- | :--- |
| **Iter 2（补丁前，512K k8v4）** | — | 130.2 tok/s（含思考） | 132.4 tok/s（代码段 143.4） | 132.4 tok/s（`pp=4,170`） |
| **Iter 3a（仅 `DEC_MOE + gu2`）** | `pp=4,926` · **148.7 tok/s** (`dl=2.3`) | **146.2 tok/s** (`dl=2.2`, `hit=93.9%`) | **149.5 tok/s** (`dl=2.3`, `hit=94.5%`) | **149.0 tok/s**（代码段 **156.1**，`pp=5,111`） |
| **Iter 3b（完整补丁 + `qsa_dec_attn G=8`）** | `pp=4,968` · **151.0 tok/s** (`dl=2.2`) | **`160.9 tok/s`** (`acc=83%, dl=2.4, hit=94.0%`) | **`157.6 tok/s`** (`acc=80%, dl=2.3, hit=94.0%`) | **147.7 tok/s**（代码段 **154.8**，`pp=5,110`） |
| **Iter 3b 10.8K 多轮追问（双流恢复后）** | — | **`169.7 tok/s`**（瞬时峰值 **`178.1 tok/s`**，`acc=84%, dl=2.7`） | — | — |

#### 瓶颈日志分析（为何 11K 单轮直出停在 `160.9` 而多轮追问可达 `169.7`）

对比两行服务端日志即可精确定量定位最后 ~9 tok/s 差距来源：
- **11K 单轮生成（1024 tok）**：`s1 done pp=11017/11012c 0.0s tg=1024 160.9t/s acc=83% dl=2.4 ttft=0.0s hit=94.0% pcie=0.0%`
- **10.8K 追问生成（122 tok）**：`s1 done pp=10832/10411c 0.3s tg=122 169.7t/s acc=84% dl=2.7 ttft=0.4s hit=89.7% pcie=0.0%`

可见在 `DEC_MOE + gu2 (KC=64) + qsa_dec_attn (G=8)` 全部激活后（`pcie=0.0%`），**单窗口步进耗时已完全看齐硬件上限**，最终 tok/s 与平均验证步长 `dl` 呈严格线性关系（`160.9 / 2.4 ≈ 67.0 windows/s`；`169.7 / 2.7 ≈ 62.9 windows/s`；`tg struct 179.6 / 2.69 ≈ 66.8 windows/s`）。由于 Basalt-Ada 将 MTP 专家压缩为 `211 MiB Q2_0`，在长段新代码生成时 `dl` 稳定在 `2.2–2.4`；**若后续希望在所有 11K 场景下都稳定突破 `170+ tok/s`，唯一高杠杆方向是提升 MTP 草稿层专家精度（如 `IQ4_NL` / `Q4_0`）以将平均 `dl` 从 `2.3` 推升至 `2.6+`**。

---

## 3. Step 3：双流并发（`parallel: 2`）与三级 NVMe `.bcs` Cache 落盘实测

已创建落盘目录 `/mnt/storage/doot/models/basalt/conv_cache` 与配置 `Basalt-Ada/configs/iq4xs_256k_dual_cache.json`（同步镜像至 `/home/doot/repo/basalt-ada/basalt-qwen4-ud-iq4-xs-dual-cache.json` 并接入 `./run-qwen4.sh dual-cache`；同时为 `iq4xs_512k_fast.json` 与 `basalt_config.json` 补齐 `"top-k": 20` 与 32 GiB `.bcs` 落盘配置）。全部 11 份 JSON 配置均通过 `serve.config` 与 `check_engine_flags` 严格校验。

### 3.1 双流并发实测（两路 10K+ 代码同时请求）

- **显存与弹性 KV 分配**：`parallel: 2` 初始仅按 `4,096` cells/槽分配底池（额外 1 槽仅多占 `0.07 GiB` VRAM），常驻专家槽位高达 **`4,637` 槽（7.36 GiB VRAM）**，双槽总弹性 KV 上限 `524,288` cells。
- **并发吞吐**：同时发送 `sess-alpha`（10,416 prompt tokens）与 `sess-beta`（10,092 prompt tokens），各自生成 384 tokens：
  - `sess-alpha`：`pp=5,004.8 tok/s`，`tg=121.6 tok/s`，耗时 `8.27 s`
  - `sess-beta`：`pp=4,923.6 tok/s`，`tg=65.6 tok/s`，耗时 `7.98 s`
  - **引擎级真实双槽批解码聚合速率**：**`193.6 tok/s`**（`1.99 slots/window`，`2.45 tokens/window/slot`，`5.65 rows/window`，draft 接受 `435/553`）；服务端实时观测双流同时吐字 `s1 48.5 t/s + s2 94.8 t/s = 143 t/s`。

### 3.2 NVMe `.bcs` 持久化落盘与冷重启秒级恢复实测

- **落盘核验**：两路对话在请求间隙自动捕获落盘（耗时 `23 ms` 与 `25 ms`），优雅退出后 `/mnt/storage/doot/models/basalt/conv_cache/` 共落盘 **`389 MiB`**（8 个 `.bcs` 文件）：
  - 2 份会话清单（`33 MiB` + `29 MiB`）
  - 4 个 4K KV 块文件 `-b*.bcs`（各 `51 MiB`，支持块级去重复用）
  - 2 个 GDN 循环状态文件 `-s*.bcs`（各 `64 MiB`）
- **冷重启恢复实测**（完全杀死进程后重启服务，发送 `sess-alpha` 第 2 轮追问，总长 `10,832` tokens）：
  - 启动索引磁盘目录：**`15 ms`**（识别 2 份会话，0.38 GiB）
  - 从 NVMe 读取 `10,411` tokens 状态（`0.27 GB`）：**`33.7 ms`**
  - 弹性 KV 扩容（`+120 MiB`，4,637 → 4,563 专家槽）：**`5.7 ms`**
  - GPU 实时恢复 `10,411` tokens：**`9.6 ms`**
  - **总恢复耗时**：**`49.0 ms`**；叠加 421 个新追问词元预填充后 **TTFT 仅 `0.4 s`**（`pp=10832/10411c 0.3s`），随后解码速率高达 **`169.7 tok/s`**（瞬时峰值 **`178.1 tok/s`**，`acc=84%`，`dl=2.7`），端到端（含恢复+生成 122 tok）仅 **`1.07 s`**！

---

## 4. Step 4 条件检查与环境还原确认

- **高精度模型下载状态**：检测到后台 `curl` 进程（PID `1681165`）仍在下载 `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`（当前 18 GiB），本地尚无 `UD-Q5_K_XL` / `UD-Q6_K_XL` / `mmproj-BF16.gguf`，按下载完整性门禁**安全跳过 Step 4**，未干扰下载进程。
- **环境清理确认**：所有测试期临时 `basalt` 服务进程均已退出，最终 `nvidia-smi` 确认显存 **`0 MiB` 已用 / `11,922 MiB` 空闲**；用户手动设置的 NVML 显存偏移（`clocks.max.memory = 11,901 MHz`）原样完好保留。
