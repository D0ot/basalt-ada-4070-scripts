# Basalt-Ada Iteration 9 底层算子优化、配置矩阵精简与验证计划

## 1. 背景与收口范围

在 Iteration 8（`iter/v8@f530d79f170c`）完成 256-CTA 融合 Verify Router、`cm_` 异步提交事件定序与 `UD-IQ4_XS` `Q6_K` `Listed` 草稿头后，本机 RTX 4070 12 GB（`sm_89`）在 100% 严格无损（`relaxed-drafting = 0.0`）下的 `basalt-bench` 已推进至 `UD-IQ4_XS` `tg conv 196.4 / struct 345.7 / prose 153.7 tok/s` 与 `UD-Q5_K_XL` `tg conv 139.4 / struct 269.1 / prose 118.0 tok/s`。

Iteration 9（`iter/v9@495ff3f9daf0`，代码树与 `316763bb` 逐字节一致）最终锁定并收口以下两项核心交付：

1. **解锁 30 层 GDN `2048` 维解码融合递推与侧流 `z` 并发（`0013`）**：
   - 启用 `N=2048, HK=16, HV=32` 下的融合递推核（`dec_gdn_rec_split` + `dec_gdn_rec_norm`）与 `z` 投影侧流并发（`gdnf = 3`），消除每窗 `30 x 3 = 90` 次多余算子启动与全局内存往返（实测 `T=8` 单层由 `136.15 us` 降至 `130.83 us`，全窗口宽度 `T=1..8` 零回退）。
   - 升级 `dec_gdn_parity` 支持 `sm_89` 下 `<2048, 16, 32>` 与 `<2560, 16, 48>` 全套逐比特校验与 CUDA Graph 微基准。
2. **精简收敛场景化配置矩阵（16 -> 6 套正交 v2 JSON 配置）**：
   - 围绕 **Coding Agent**、**技术调研与深度学习**、**日常多任务 Agent（Hermes Agent）** 三大核心工作负载，将历史堆叠的 16 份 JSON 配置收敛为 **6 份正交、100% 严格无损的 v2 JSON 配置**，保留区分量化的模型别名（`qwen4-35b-a3b-ud-iq4_xs` 与 `qwen4-35b-a3b-ud-q5_k_xl`），并内置 `temperature: 0.6, top-p: 0.95, top-k: 20, kv-pool: true, answer-room: "auto", thinking-loop-tokens: 256`。

## 2. 底层算子审计与实验复盘（`iter/v10` 预备路线）

### 2.1 已合入收口：30 层 GDN `2048` 维融合递推（`0013`）

- **修改文件**：
  - `src/kernels/cuda/gdn_window.cu`
  - `src/models/qwen4exp/kernels/verify_kernels.cu`
  - `src/models/qwen4exp/decode/verify/record_gdn.cpp`
  - `tests/models/qwen4exp/kernels/dec_gdn_parity.cpp`
- **已验证并加固的边界点**：
  1. **动态共享内存与 SM 驻留**：`N=2048, HK=16, HV=32` 下 `smem_rec = (2048*T + 64*T + 6144) * 4 B`（`T=8` 为 `92,160 B`，低于 99 KiB Ada opt-in 上限），16 个 Key Head CTA 驻留在 46 个 SM 上，余下 30 个 SM 供侧流 `sh_cs_` 并发执行 `attn_gate (z)` 投影（`gdnf = 3`）。
  2. **`cp.async` 16B 对齐守卫**：在 `dec_gdn_rec_split` 与 `record_gdn.cpp` 双重校验 `w_alpha`、`w_beta`、`x` 的 16 字节对齐，若非对齐自动无损回退。
  3. **次正规数（Subnormal）FTZ 逐字节对齐**：`norm_q8` 采用 `abs.ftz.f32` 计算 `amax`，与 `--use_fast_math` 编译的 `native_mmvq.cu` 在次正规数、极小正规数及常规浮点数上 100% 逐字节一致。
  4. **`NJ=8` 展开版 `gdn_ab_multi`**：补齐 `n_embd == 2048`（`32 * 8 * 8`）寄存器预取展开分支，加速 `batch_rec_`（`parallel=2`）与非融合回退路径。

### 2.2 实验复盘与 `iter/v10` 路线：`hc8_gr_read_multi` 三阶段共享内存分块重构

在本轮实验分支（原 `0014`–`0016`，已回退顺延至 `iter/v10`）中，通过 `hc8_parity --bench` 冷 L2 实测定位了超连接读取的真实瓶颈：

1. **独立 `native_quantize_q8_1` 实测仅耗时 `1.51 ~ 1.68 us`**：为内联省去该启动而将 `hc8_up` 缩减为 `UP_COLS = 32`（`N=2048` 仅 `64` 个 CTA）会导致 RTX 4070（`46` SM）出现严重波次尾块不均（18 个 SM 执行 2 个 CTA、28 个 SM 空转半程，有效利用率跌至 `69.6%`），在 `T=6, 8` 反而造成每窗 `+0.2 ~ +0.4 ms` 回退。
2. **真正的性能金矿在 `hc8_down` 的非合并访存**：`N=2048` 的 `hc8`（`4.5 MB` INT8 权重）在 `T=8` 耗时 `90.17 us`（有效带宽仅 `50 GB/s`），甚至慢于 `N=2560` `fused_gr.cu` 读取 `13.1 MB` BF16 权重的 `89.25 us`（`148 GB/s`），根因是 `hc8_down` 按每线程 `col0 = g * 32`（相邻 lane 跨度 128 字节）读取 `R_out` 引发 8 倍 L2 扇区放大。
3. **`iter/v10` 优化靶点**：按 `fused_gr.cu` 的三阶段高带宽架构重写 `hc8_gr.cu`（`hc8_norm` 一次写出 `xn_scratch` + `hc8_down` `1 warp / 输出行` 共享内存分块搬运 `xn` 与合并 INT8 权重读取 + `hc8_up` 保持 `256` CTA 均衡网格），目标将 `T=8` 单次读取从 `90 us` 压至 `25 ~ 32 us`。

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

# 1. 双仓同步快进拉取 iter/v9 收口版本
git fetch origin && git checkout iter/v9 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v9 && git -C Basalt-Ada pull --ff-only

# 2. 编译隔离构建目录 Basalt-Ada/build-v9/（含全部 15 个门禁测试目标）
./build-basalt.sh v9 --testing

# 3. 执行一键确定性验证（自动运行 Stage 0..3 并产出 docs/basalt_ada_test_results_iteration9.md）
./tests/test-iter9.sh
```
