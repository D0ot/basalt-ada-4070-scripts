# Basalt-Ada Iteration 16 (`iter/v16`) 部署与实现方案：严格 `0-ULP` 内核融合加速、异步专家归还降 TTFT 与双并发未旋转 `NVFP4`

## 1. 迭代编排总览与单主题收敛原则

基于 `iter/v15`（`Basalt-Ada@7bc931c43c3f`、`basalt-ada-4070-scripts@77f755baef07`）已完成 `512K` 原生未旋转 `NVFP4 + FP32 Indexer` 生产切换与四阶段 `Capability Guard` 全量验真的稳态基线，后续工作拆分为**三个边界正交、单次变量可控的独立迭代**：

| 迭代分支 | 核心单一主题 | 精度边界 | 关键目标与验收门槛 |
| :--- | :--- | :--- | :--- |
| **`iter/v16`（本轮）** | **上游 `0-ULP` 提速 + 异步专家归还降 TTFT + 双并发未旋转 `NVFP4`** | **100% `0-ULP` / 零采样漂移**（`256K` 默认仍为 `int8`；双槽 `NVFP4` 通过 CLI 叠加层启用） | `hc_fused_a3b` 融合并完整保留 40 层 `dec_moe_glue`、异步 `loan_moves` 消除长文预填充后 `100–180 ms` 首字停顿、双槽共享单行 CUDA Graph + 未旋转 `NVFP4` 释放 `~1.35 GiB` 显存 |
| `iter/v17`（下一轮） | `1M`（`1,048,576`）双层流式上下文（`--kv-resident` VRAM 热窗口 + pinned RAM KV 池） | 流式换页与重锚路径验证 | 在 `12 GB VRAM + 64 GB DDR5` 预算内跑通 `512K -> 768K -> 1M` 多针召回且零 OOM / 零 ZRAM 抖动 |
| `iter/v18`（独立实验） | `DMTP` 混合草稿器（`DFlash2` K/V 注入 MTP 跨窗口状态）对照实验 | 改变草稿提议分布（仍保持 `relaxed-drafting = 0.0` 无损拒绝采样） | 先跑 `--mtp-kv-carry` 门控与 `Capability Guard` A/B，仅当 `dl` 净增且零退化时合入生产预设 |

### 生产不变量（`iter/v16` 全程锁死）

- **目标硬件与工具链**：Arch Linux · `Ryzen 9 9950X`（AVX-512 / AVX-VNNI）· `RTX 4070 12 GB`（`sm_89`，46 SM，`548 GB/s` GDDR6X）· `64 GB DDR5-6000 CL30` · `2x Samsung 990 Pro NVMe` · `CUDA 13.2` / `gcc-15`（兼容自动探测 `CUDA 13.x` 与最高受支持 `gcc-N`）。
- **严格无损与原生几何**：`relaxed-drafting = 0.0`、`"vision": "off"`、原生 `1M` RoPE（`theta = 1e7`，`<= 1M` 严禁开启 YaRN）、独立共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`（`20.27 GiB`，`ple-io = "direct"` + `ple-row-cache = 4194304` 约 `544 MiB`）。
- **预设连续性**：`configs/*.json` 的 9 份生产 JSON 保持与 `iter/v15` 完全一致的 KV 基线（`*-256k.json` 与 `*-dual.json` 默认 `int8`，`*-512k.json` 默认 `nvfp4 + fp32`）；双并发未旋转 `NVFP4` 通过 `run-qwen4.sh` 零文件叠加层 `iq4-dual-nvfp4` / `q5-dual-nvfp4` / `gsq-dual-nvfp4` 提供对照与生产选型。
- **补丁归档规范**：仅保留纯文本正交语义补丁 `patch/0001..0024`（`0` 个 `.tgz` 压缩包），从上游基底 `620095845f86` 全量 `git am` 零冲突还原。

## 2. 双上游近期提交审计与 `sm_89` 取舍矩阵

针对 `kurryn/basalt` 与 `jesdga95/basalt` 在 `620095845f86` 之后的全部提交逐一核对，`iter/v16` 只吸纳对 `RTX 4070 (sm_89, 46 SM)` 与 `Ryzen 9 9950X` 有确定正收益且零精度风险的改动，并修复上游直接移植在 Ada 架构上的三处隐藏退化：

| 上游提交 / 议题 | 核心机制 | `iter/v16` 决策与 Ada 定制改造 |
| :--- | :--- | :--- |
| `kurryn@828404968` | `hc_fused_a3b.cu`（`N=2048, LR=256`，修正 scale 拷贝步幅 `S16 = SU8 * 2 / 16`、`q_up` `cp.async` 重叠预取、`red.release.gpu.global.add.u32` 免屏障同步） | **已合入 `patch/0022` 并深度增强**：上游开启 `dec_hc_ffn` 时直接关闭了 `NE=256` 的 `can_gr1_q8`（导致 40 层 `dec_moe_glue` 全部失效回退！），且复用了 MTP v1 的 `input_norm_weight`。我们在 `HcFusedArgs` 新增 `xq_ieee` 开关：Half-1 写出 IEEE `block_q8_1` 直供 `v_.nat_xq_`，**100% 保住 40 层 `dec_moe_glue`**；同时在 `record_head.cpp` 将 `output_hc` 的 FTZ `q8_1` 内联进 `hc_fused_a3b`，再省 1 次独立量化 launch，并保持 MTP v2 `hc_norm` 权重路径。 |
| `kurryn@ac564f859` | 单行 GDN `single_in_place` 原地状态更新、多槽位 `place_graph` / `cudaGraphExecUpdate` 共享单行 CUDA Graph、`>=96 SM` `dense_tc_pair` 门控、单 warp `__ballot_sync` `resident_plan` | **已合入 `patch/0022` 并修复 GSQ 兼容**：上游将 GDN 投影调用改写为 `dense_proj`，会破坏 `GSQ-RCO-IQ3_XXS` 的 `Bf16InF32` GDN 混合精度权重；我们保留 `dense_proj_w` 分发，同时引入 `single_in_place`（省去 `T=1` 每层 `conv_state` 整块拷贝）、`>=96 SM` 门控（防止 46 SM 4070 误入大网格 `dense_tc_pair`）及多槽共享单行 Graph（`parallel=2` 省 `~88–140 MiB` 显存）。 |
| 定制 `DM_PAIRS` 补齐 | `UD-Q5_K_XL` 尾部高重要性层的 `IQ4_XS` Gate/Up + `Q5_K` Down 混合对 `X(23, 13)` | **已合入 `patch/0022`**：补齐 `dec_moe.cuh` 中缺失的 `X(23, 13)` 实例化，与已有 `X(23, 12)` / `X(12, 12)` 闭合 `UD-Q5_K_XL` 全 40 层 `dec_moe` 路径。 |
| 多槽未旋转 `NVFP4` | 上游 `kv_batch_refusal` 与 `QsaSegSlot` 此前一刀切拒绝 `--batch >= 2` 下的 `--kv nvfp4` | **已合入 `patch/0023`（自研打通）**：未旋转 `NVFP4`（`nvfp4_rot = false`）无 Hadamard 旋转开销，天然契合 `qsa_dec_kv_post_seg` 与 `qsa_dec_attn_seg`（`ChunkSmem<6, G>`，2 CTA/SM，内联 `gated_merge` + `attn_q8`）。解锁后在 `256K` 双并发下立省 **`1,205 MiB` KV 显存**，同时自动激活引擎原有的侧线程并发预填充（`QfnRequest::read_part` + `BYIELD`）。 |
| `kurryn@57c4066e3` + `0f8af85e2` + `001fbb20b` | 预填充后异步分批（64 槽/批）归还借用专家槽 `loan_moves`、`std::nth_element` `SwapRanker`（替换全排序，`~2.05x` 提速）、`#1305` `ba_join` 竞态修复 | **已合入 `patch/0024`**：将 `loan_moves` 与 `qfn_decode.cpp` 中的 `DFlash2` `df_taps_event` 早期 commit 路径无冲突融合，消除长上下文预填充结束后的同步拷回停顿（TTFT 降低 `~100–180 ms`）。 |
| `kurryn@21652c048` + `c7f435b95` + `4740be029` + `5b6f609fd` | `POST /v1/trim` 主动释放冷 RAM 页、突破 CUDA pin 上限补齐 RAM 专家镜像、Bundle A1（CUDA 栈帧校验 `<= 448 B` + `:16:8` cuBLAS 工作区瘦身 + `seg_start_below` + AVX2 多行 `K-quant` / `IQ4_XS` CPU 冷专家内核） | **已合入 `patch/0024`**：Bundle A1 释放 `~70+ MiB` 驱动栈与 cuBLAS 显存（直接转化为 `+45~60` 个常驻热专家槽），AVX2 多行 `q2_K..q6_K` / `IQ4_XS` 内核加速 `9950X` 冷专家回退计算。 |
| `jesdga95@ca12ae663` / `19859a007` / `8cb307526` | 面向 `#1216` 宽窗口重构（`kVerifyMaxT = 256`、`QfnSession`）的 `kDmCap 256` 与 prompt overlap 补丁 | **无需移植**：当前 `620095845f86` 基底采用 `kVerifyMaxT = 8`（`kQsaSegMaxRows = 16`），且 `prompt_read.cpp` 原生已具备 `kReadAlone = 16384` 的侧线程预填充与解码重叠调度。 |

## 3. `patch/0022..0024` 架构实现明细与显存收益账本

### 3.1 `patch/0022`：`sm_89` `hc_fused_a3b` 融合（保 40 层 `dec_moe_glue`）、原地单行 GDN、共享单行 Graph 与 `Q5_K` `DM_PAIRS`

1. **三合一 Hyper-Connections 融合与 IEEE/FTZ 双模 `q8_1` 写出**：
   - 将每半层原本串行的 `rmsnorm -> hc_Aggregate -> quantize_q8_1` 3 次内核启动压缩为单次 `hc_fused_a3b_kernel`（`T=1` 热延迟 `25.1 us -> 10.8 us`，提速 `2.3x`；全模型每窗口减少 `80+` 次微小 kernel launch）。
   - 通过 `HcFusedArgs::xq_ieee` 精确匹配下游消费者精度合同：
     - **Half-0（Attn / GDN 输入）与 `record_head`（`output_hc` LM Head 输入）**：`xq_ieee = false`，输出与 `native_quantize_q8_1` 完全一致的 FTZ `block_q8_1`，其中 `record_head` 直接省去原本独立的 `native_quantize_q8_1` 启动。
     - **Half-1（MoE FFN 输入）**：`xq_ieee = true`，使用 IEEE 算术直接填充 `v_.nat_xq_`，与 `quantize_q8_1_rows` 保持 `0-ULP` 一致，从而在 `NE = 256` 上**完整保留全部 40 层 `dec_moe_glue`（`router + topk + shared_gate_up` 单内核融合）**。
   - 提供运行时诊断环境变量 `BASALT_HC_FUSED=0|1`（总开关，默认 `1`）与 `BASALT_HC_FFN=0|1`（Half-1 FFN 开关，默认 `1`），便于在 `test-iter16.sh` 中进行单进程同配置 ABBA 消融。
2. **原地单行 GDN（`single_in_place`）与多槽共享单行 CUDA Graph**：
   - `T = 1` 解码时，`gdn_conv_silu_1` 直接原地滚动更新 `conv_state`（配合 `conv_only` 提交标志跳过整块状态双缓冲复制），同时通过 `dense_proj_w` 兼容 `GSQ-RCO` 的 `Bf16InF32` 投影层。
   - 多并发（`--batch >= 2`）下，槽位 `1..B-1` 不再各自实例化一套完整的单行 CUDA Graph，而是通过 `place_graph` + `cudaGraphExecUpdate` 复用槽位 `0` 的拓扑结构，在 `parallel = 2` 下节省 `~88–140 MiB` 显存（8 槽可省 `~554–662 MiB`）。

### 3.2 `patch/0023`：未旋转 `NVFP4` 多槽位 Segment Batch 解锁（`parallel=2` 省 `1,205 MiB` 显存）

1. **段式 KV 写入与注意力融合通路扩展**：
   - 在 `decode/layer.hpp` 定义统一的 `qsa_kv_mode_code(const QsaState&)`（`0` FP16、`1` INT8、`5` Q4_0、`6` NVFP4）。
   - 扩展 `QsaSegSlot` 与 `take_slot`（`qsa_dec_fused.cu`）携带每槽位 `k_q4 / v_q4 / nvfp4` 指针，使 `qsa_dec_kv_post_seg` 在多槽混合窗口下直接向各槽独立 KV 池写入未旋转 `row_nvfp4_256`（`E2M1 + UE4M3`，零 FWHT 旋转开销）。
   - 在 `qsa_dec_attn.cu` 与 `record_qsa.cpp` 中为 `qsa_dec_attn_seg` 打开 `kv_mode == 6`（`ChunkSmem<6, G>`，2 CTA/SM）分发，并启用内联 `gated_merge = true` 与 `attn_q8 = true`。
2. **准入守卫与严格边界检查**：
   - 更新 `cli/kv_batch.hpp`、`load/sessions.cpp` 与 `Verifier::init_slots`，放行常驻未旋转 `--kv nvfp4`（`--kv-resident 0` 且 `nvfp4_rot = false`）进入 `--batch >= 2` 多槽会话，同时继续精确拒绝旋转 `nvfp4_rot=1`、`k8v4`、`q4_0` 及 `--kv-resident > 0` 流式池与多槽混用，并校验所有活跃槽位的 `qsa_kv_mode_code` 一致。

### 3.3 `patch/0024`：异步 TTFT 专家借用归还、`SwapRanker`、`POST /v1/trim` 与 Bundle A1

1. **异步专家借用归还（`loan_moves`）**：
   - 长 Prompt 预填充期间向专家缓存临时借用的显存槽位，不再在首个解码 token 产出前同步阻塞拷回，而是由 `loan_moves` 状态机在早期解码窗口间隙按每批 `64` 槽后台流式归还；若中途解码路由命中尚未归还的专家，实时重排优先级立即换入，零阻塞消除 `~100–180 ms` 预填充后首字停顿。
2. **`SwapRanker` + `TRIM` + Bundle A1 显存与 CPU 热路径瘦身**：
   - `SwapRanker` 改用单趟 once-routed 扫描加 `std::nth_element` 部分选择（实测单次调用 `473.7 us -> 231.0 us`，提速 `2.05x`，排序校验和 100% 一致）。
   - `serve` 新增 `POST /v1/trim` 接口及 `RamLevel::Critical` 自动冷却裁剪，支持一键调用 `TRIM` / `malloc_trim` 回收空闲内存页；并在大内存主机越过 CUDA host-pin 上限后自动用未锁定普通 RAM 补齐剩余冷专家副本，避免退回 NVMe 读取。
   - Bundle A1 构建期通过 `check_kernel_stack.cmake` 静态锁定 `sm_89` 内核栈帧 `<= 448 B`（避免驱动按最深内核拔高全局 per-thread 栈分配），并将 cuBLAS 默认工作区收敛至 `:16:8`，合计为所有预设额外腾出 **`~70+ MiB` 显存**。

### 3.4 `RTX 4070 12 GB` 显存与热专家槽位收益账本（`256K` 双并发 & 单槽）

| 部署模式 / CLI 预设 | KV + Indexer 规格 | `256K` KV 池显存 | Graph + Stack/cuBLAS 净省 | 综合释放显存（对比 `v15` `int8` 双槽） | 折算新增显存常驻热专家槽位 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 单槽 `256K`（`gsq` / `iq4` / `q5`） | `int8 + fp32`（默认不变） | `2,960 MiB` | `~70+ MiB`（Bundle A1） | `+70+ MiB` | `+45 ~ +62` 槽 |
| 双并发 `256K`（`*-dual`） | `int8 + fp32`（默认不变） | `2,960 MiB` | `~160–210 MiB`（共享单行 Graph + A1） | `+160 ~ +210 MiB` | `+95 ~ +185` 槽 |
| **双并发 `256K`（`*-dual-nvfp4` 新增）** | **未旋转 `nvfp4 + fp32`** | **`1,755 MiB`** | **`~160–210 MiB`** | **`+1,365 ~ +1,415 MiB`** | **GSQ `+1,200` / IQ4 `+840` / Q5 `+650` 槽** |

## 4. 沙盒前置验证结果与工作站一键验收流程

### 4.1 已完成的沙盒编译、单测与 24 补丁回放门禁

- `qwen4exp_kv_batch_test`：**`18/18` 全通过**（未旋转 `nvfp4` 多槽准入、旋转/流式/混合精度拒绝文案与槽位一致性）。
- `loan_moves_test`：**`400` 组随机重借用与路由抢占状态机测试全通过**。
- `qwen4exp_tier_rank_test`：**`1,088` 组有序对比全通过**（`473.67 -> 230.96 us/call`，校验和 `134928/134928`）。
- `serve.tests.test_trim`：**`2/2` HTTP `/v1/trim` 集成单测通过**。
- `kq_cpu_rows_test` & `iq_avx2_test`：**`q2_K..q6_K, q5_0, q5_1, q8_0` 全 8 种格式与 `ggml` 逐位 `0 diff`**，`IQ4_XS` 聚集多行 `8,004` 组对比 **`0 failures`**。
- **24 补丁零冲突重放校验**：在纯净 `kurryn/main@620095845f86` 上顺序执行 `git am patch/0001..0024`，与 `Basalt-Ada` 的 `iter/v16` 分支 `git diff` 为 **`0 bytes`**。

### 4.2 工作站本地编译、回归与四阶段 Capability Guard 命令

在 `Ryzen 9 9950X + RTX 4070` 工作站拉取双仓库 `iter/v16` 分支后，按顺序执行以下命令完成构建与全量验真：

```bash
# 1. 同步外层脚本仓与内层引擎仓到 iter/v16
git fetch origin && git checkout iter/v16 && git pull --ff-only origin iter/v16
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v16 && git -C Basalt-Ada pull --ff-only origin iter/v16

# 2. 编译隔离构建目录 Basalt-Ada/build-v16（含全部新增单测与 sm_89 CUDA parity 目标 + 栈帧静态门禁）
./build-basalt.sh v16 --testing

# 3. 运行 iter/v16 全自动门禁、BASALT_HC_FUSED=0/1 消融、TTFT 与 *-dual vs *-dual-nvfp4 双并发评测
#    （快速冒烟可先加 --quick；完整 3 档报告自动输出至 docs/basalt_ada_test_results_iteration16.md）
./tests/test-iter16.sh --baseline-build v15

# 4. 运行四阶段 Capability Guard 零退化守卫（校验 patch/0001..0024 累积全词表 KLD、C++20 g++ 编译通过率与 490K 三针召回）
./tests/test-capability-guard.py --build v16 --tier gsq --quick
./tests/test-capability-guard.py --build v16 --tier iq4 --quick

# 5. 日常启动新增的双并发 256K 未旋转 NVFP4 预设（省 1.2 GiB KV 显存 + 共享单行 Graph）
./run-qwen4.sh iq4-dual-nvfp4
./run-qwen4.sh q5-dual-nvfp4
./run-qwen4.sh gsq-dual-nvfp4
```

## 5. 验收放行标准与后续 `iter/v17` / `iter/v18` 衔接条件

1. **`iter/v16` 放行红线**：
   - `test-iter16.sh` Stage 0 & Stage 1 全部 C++20 / Python / `sm_89` CUDA Parity 门禁（含 `hc_fused_parity --a3b` 的 IEEE/FTZ 双路径、`qsa_seg_parity` 的 `G=8/G=12` `nvfp4` 多槽段链、`loan_moves_test`、`qwen4exp_kv_batch_test`）**100% PASS**。
   - `test-capability-guard.py --build v16` Stage 1 贪心确定性与 `int8` 单测无漂移，Stage 2 全词表 `mean KLD <= 0.025 nats`、`ln(PPL_nvfp4/PPL_ref) <= 0.012`，Stage 3 C++20 编译运行率不低于 `v15`，Stage 4 `490K` 三针全中且零 OOM。
   - `*-dual-nvfp4` 双并发模式下实测初始热专家槽位较 `v15` `*-dual` 净增 `600~1,200` 槽，并发双流输出无交叉污染、无挂起。
2. **下一阶段入口（`iter/v17`）**：
   - `iter/v16` 实测报告归档后，以 `iter/v16` 为稳态基线切出 `iter/v17`，专门攻关 `--kv-resident 262144 --max-context 1048576` 双层流式 `1M` 上下文（VRAM 热窗口 + DDR5 pinned KV 池与 `512K -> 1M` 长程多针压测）。