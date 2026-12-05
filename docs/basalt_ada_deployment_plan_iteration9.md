# Basalt-Ada Iteration 9 底层算子优化、配置矩阵精简与验证计划

## 1. 背景与目标

在 Iteration 8（`iter/v8@f530d79f170c`）完成 256-CTA 融合 Verify Router、`cm_` 异步提交事件定序与 `UD-IQ4_XS` `Q6_K` `Listed` 草稿头后，本机 RTX 4070 12 GB（`sm_89`）在 100% 严格无损（`relaxed-drafting = 0.0`）下的 `basalt-bench` 已推进至 `UD-IQ4_XS` `tg conv 196.4 / struct 345.7 / prose 153.7 tok/s` 与 `UD-Q5_K_XL` `tg conv 139.4 / struct 269.1 / prose 118.0 tok/s`。

Iteration 9（`iter/v9`）聚焦于以下两项核心任务：

1. **解锁 `N=2048` 剩余两大验证窗口串行算子瓶颈（`0013` + `0014`）**：
   - **P1（`0013`）**：解锁 30 层 GDN 解码融合递推（`dec_gdn_rec_split` + `dec_gdn_rec_norm`）与 `z` 投影侧流并发（`gdnf = 3`），消除每窗 `30 x 3 = 90` 次多余算子启动与中间全局内存往返，并升级 `dec_gdn_parity` 支持 `sm_89` 下 `<2048, 16, 32>` 与 `<2560, 16, 48>` 全套逐比特校验。
   - **P2（`0014`）**：升级 81 次/窗的 8-bit 超连接读取 `hc8_gr_read_multi`，引入 `MAX_T` / `MAX_LR` 模板特化、零误差 `__byte_perm` 解码、`UP_COLS = 32` 合并写回与**双半区内联 `Q8_1` 输出量化**（同时覆盖 Attn/GDN/QSA 半区的 `v_.xq_` 与 FFN `shared_expert` 半区的 `sh_xq_`），每窗再消除 **80 次** `native_quantize_q8_1` 算子启动（其中 40 次位于高优先级侧流 `sh_hi_`，不再抢占主验证流 `fused_router` 的 SM），并升级 `hc8_parity` 覆盖 `<2048, 4, 256>` 与内联 `Q8_1` 逐字节一致性校验。
2. **精简收敛场景化配置矩阵（16 -> 6 套正交 v2 JSON 配置）**：
   - 围绕 **Coding Agent**、**技术调研与深度学习**、**日常多任务 Agent（Hermes Agent）** 三大核心工作负载，将历史堆叠的 16 份 JSON 配置收敛为 **6 份正交、100% 严格无损的 v2 JSON 配置**，保留区分量化的模型别名（`qwen4-35b-a3b-ud-iq4_xs` 与 `qwen4-35b-a3b-ud-q5_k_xl`），并注入最优缺省采样与防思考死循环参数。

## 2. 底层算子改动与边界安全性审计清单

### 2.1 P1（`0013`）：30 层 GDN `2048` 维融合递推 + 侧流 `z` 重叠

- **修改文件**：
  - `src/kernels/cuda/gdn_window.cu`
  - `src/models/qwen4exp/kernels/verify_kernels.cu`
  - `src/models/qwen4exp/decode/verify/record_gdn.cpp`
  - `tests/models/qwen4exp/kernels/dec_gdn_parity.cpp`
- **已验证并加固的边界点**：
  1. **动态共享内存与 SM 驻留**：`N=2048, HK=16, HV=32` 下 `smem_rec = (2048*T + 64*T + 6144) * 4 B`（`T=8` 为 `92,160 B < 99 KiB` Ada opt-in 上限），16 个 Key Head CTA 恰好分布在 46 个 SM 上，余下 30 个 SM 供侧流 `sh_cs_` 并发执行 `attn_gate (z)` 投影（`gdnf = 3`）。
  2. **`cp.async` 16B 对齐守卫**：在 `dec_gdn_rec_split` 与 `record_gdn.cpp` 双重校验 `w_alpha`、`w_beta`、`x` 的 16 字节对齐，若非对齐自动无损回退。
  3. **次正规数（Subnormal）FTZ 逐字节对齐**：`norm_q8` 采用 `abs.ftz.f32` 计算 `amax`，与 `--use_fast_math` 编译的 `native_mmvq.cu` 在次正规数、极小正规数（`1.175e-38 <= amax < 1.49e-36`）及常规浮点数上 100% 逐字节一致。
  4. **`NJ=8` 展开版 `gdn_ab_multi`**：补齐 `n_embd == 2048`（`32 * 8 * 8`）的寄存器预取展开分支，加速 `batch_rec_`（`parallel=2`）与非融合回退路径。
  5. **`dec_gdn_parity` `sm_89` 门禁解锁**：检测 `cudaDevAttrClusterLaunch`，在 `sm_89` 上完整运行 `gdnf=2,3`、`parity_seg`、`parity_wide`（`T=1..16`）、次正规数 `Q8_1` 与 `--bench` 30 层 CUDA Graph 微基准。

### 2.2 P2（`0014`）：`hc8_gr_read_multi` 双半区内联 `Q8_1` 量化与 32 列尾声

- **修改文件**：
  - `include/basalt/models/qwen4exp/kernels/fused_gr.hpp`
  - `src/models/qwen4exp/kernels/hc8_gr.cu`
  - `src/models/qwen4exp/kernels/fused_gr.cu`
  - `include/basalt/models/qwen4exp/kernels/shared_expert.hpp`
  - `src/models/qwen4exp/kernels/shared_expert.cu`
  - `src/models/qwen4exp/decode/verify/record_layer.cpp`
  - `tests/models/qwen4exp/kernels/hc8_parity.cpp`
- **关键机制**：
  1. **`UP_COLS = 32` 整块对齐**：每个 `hc8_up_kernel` CTA 负责全部 `HC=4` 流上的连续 `32` 列（`N=2048` 共 `64` 个 CTA），`lo` 共享内存读取次数减半，尾声由 `T` 个 Warp 并行完成 `32` 列合并写出，并在同一寄存器内通过 `hc8_q8_1_store_native`（`abs.ftz` / `max.ftz` / `add.ftz` / `div.approx.ftz`）直接写出 `Q8_1` 块。
  2. **双半区全覆盖（每窗省 80 次 `native_quantize_q8_1`）**：
     - `half == 0`（Attn/GDN/QSA 前置读取）：内联写出 `v_.xq_`，省去 30 层 GDN + 10 层 QSA 主流上的 40 次 `native_quantize_q8_1`。
     - `half == 1`（FFN 前置读取）：在 `ev_fork_` 记录前内联写出 `sh_fork ? v_.sh_xq_ : v_.xq_`，配合 `shared_expert_multi(..., x_q8_ready = true)` 省去高优先级侧流 `sh_hi_` 上的 40 次 `native_quantize_q8_1`，避免 `sh_hi_` 抢占主流 `fused_router` 的 SM。

## 3. 精简后 6 套正交 v2 配置矩阵

| 配置文件 | 启动命令 | API `alias` | `parallel` / KV | `ple-io` | 设计目标 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `qwen4-iq4-256k.json` | `./run-qwen4.sh` (`iq4` / `code`) | `qwen4-35b-a3b-ud-iq4_xs` | `1` · `256K int8` | `ram` | Coding Agent 日常极速主力 |
| `qwen4-iq4-512k.json` | `./run-qwen4.sh iq4-512k` | `qwen4-35b-a3b-ud-iq4_xs` | `1` · `512K k8v4` (`YaRN 2x`) | `ram` | 超长代码库全仓审计 |
| `qwen4-iq4-dual.json` | `./run-qwen4.sh hermes` (`iq4-dual`) | `qwen4-35b-a3b-ud-iq4_xs` | `2` · `256K int8` (`kv-pool`) | `ram` | Hermes Agent / 双路并发子任务 |
| `qwen4-q5-256k.json` | `./run-qwen4.sh q5`（或 `q5-lowram`） | `qwen4-35b-a3b-ud-q5_k_xl` | `1` · `256K int8` | `ram` (`lowram`: `direct`) | 技术调研、架构学习、数学/算法精推 |
| `qwen4-q5-512k.json` | `./run-qwen4.sh q5-512k` | `qwen4-35b-a3b-ud-q5_k_xl` | `1` · `512K k8v4` (`YaRN 2x`) | `direct` | 超长文献集深度综述（64 GB 内存安全） |
| `qwen4-q5-dual.json` | `./run-qwen4.sh q5-dual` | `qwen4-35b-a3b-ud-q5_k_xl` | `2` · `256K int8` (`kv-pool`) | `direct` | 高精双路并发 Agent（省 ~14.3 GiB PLE 内存） |

## 4. 本地编译与验证步骤（人工或本地 Agent 完全通用）

```bash
cd /home/doot/repo/basalt-ada

# 1. 双仓同步检出 iter/v9
git fetch origin && git checkout iter/v9 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v9 && git -C Basalt-Ada pull --ff-only

# 2. 编译隔离构建目录 Basalt-Ada/build-v9/（含全部 15 个门禁测试目标）
./build-basalt.sh v9 --testing

# 3. 执行一键确定性验证（自动运行 Stage 0..3 并产出 docs/basalt_ada_test_results_iteration9.md）
./tests/test-iter9.sh
```
