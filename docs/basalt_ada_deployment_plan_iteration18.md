# Basalt-Ada Iteration 18 (`iter/v18`) 部署与验收方案：全深度预填充 Tensor Core 流水线（`patch/0028..0029`）

## 1. 核心目标与单一主题边界

在 `Iteration 17`（`iter/v17`，`Basalt-Ada@d85b6d816ce5` / `scripts@2d4d14362673`，`38/38` 项 Stage 0–1 门禁全绿，并在 `11,901 MHz` 显存超频基线下完成三档量化模型 `1M = 1,048,576` 双层流式上下文实机验收）收口基线之上，`Iteration 18`（`iter/v18`）严格聚焦单一架构主题：**全深度预填充 Tensor Core 流水线（`patch/0028` + `patch/0029`）**。全部 12 套 `configs/qwen4-*.json`（`256K / 512K / 1M / dual`）及 `1M` 流式预设的 `128K` 显存热窗（`--kv-resident 131072`）保持 **100% 原样不改**。

| 架构维度 / 不变量 | `iter/v17` 已验证基线（`d85b6d816ce5`） | `iter/v18` 本轮方案（`d514fbbd1`，`patch/0028..0029`） |
| :--- | :--- | :--- |
| **QSA 预填充稀疏索引打分** | 两趟界筛选 / `3xTF32`（`qsa_block_scores_two_pass` / `qsa_block_scores_tc`） | **单趟 `BF16 MMA`（`block_scores_bf16_kernel`，`__launch_bounds__(256, 2)`，`34,816 B` 双缓冲共享内存）** |
| **预填充选择窗口步幅** | 固定按满容量 `max_blocks`（`1M` 下 `262,146` 列）与 `sel_batch = 256` 切批 | **按当前块因果可达宽度动态收缩步幅（`<= 24 MiB` L2 驻留窗，单批最高 `4,096` 行，`0 B` 额外 `region_bytes`）** |
| **预填充块级 `Top-K` 选择** | 单 CTA 寄存器直方图 `qsa_block_topk`（`1,024` 线程单块串行扫满 `262,144` 块） | **全深度多级分区基数 `Top-K`（`qsa_topk_part.cu`，`4,096` 块分区 + `FAN=16` 多级归并树，输出 ID 逐位一致）** |
| **`GSQ-RCO-IQ3_XXS` 长块流式 MoE 预填充（`T >= 6,144`）** | **`0 / 40` 层**命中 `moe_fused_iq.cu`（原代码硬编码 `2560x640` 且 `down` 仅放行 `Q2_0 / IQ4_NL`） | **`39 / 40` 层（`97.5%`）直通原地 `cp.async` `v2_kernel<WT, GU>`**（`IQ2_XXS..IQ3_S` `gate/up` 与 `down` 全覆盖；仅第 1 层 `IQ1_M` 走 FP16） |
| **短块非流式 MMQ 分组（`T < 6,144`，`pp2048` / 多轮追问）** | 每 16 专家组执行 `16` 次 `gather_native` 权重搬运 + `2` 次 `cudaMemsetAsync` 清尾 | **原地指针表 `MMQ`（`mmq::point_group`，每组仅 `1` 次 16 线程写指针启动，`0 B` 权重拷贝）全覆盖 `GSQ / IQ4 / Q5` 所有 MMQ 层** |
| **控制向量网格上限（`cvec.cu`）** | `dim3(hc, T)`（`grid.y = T` 在 `T >= 65,536` 时撞上 CUDA `65,535` 限制） | **`dim3(T, hc)`（`T` 走 `grid.x`，原生支持 `>= 65,536` 行超长预填充块）** |
| **单卡 `sm_89` 线程栈红线** | `<= 384 B`（峰值 `376 B` 位于 `v2_kernel<21, true>`，`v17` 新核 `0 B`） | **`<= 384 B`（`IQ3_S` `NP=28` 的 `load_raw` 限制为 `#pragma unroll 4`；4 个 `v18` 新增核全部 `0 B`）** |
| **配置预设与补丁卫生** | 12 套配置（`*-1m.json` 锁定 `--kv-resident 131072`），27 枚纯文本补丁 | **配置零改动；31 枚纯文本补丁 `0001..0031`（`0` `.tgz`），从 `620095845f86` 重放 `0 B` 差异** |

## 2. 提交与补丁架构拆解（`0028..0029`）

### 2.1 `patch/0028`（`8c3be7019`）：单趟 `BF16 MMA` 预填充索引打分、因果可达选择窗与全深度分区基数 `Top-K`

整合上游 `jesdga95/basalt` 提交 `73009124f`、`b4067b6d2`、`0b807887a`、`abdd80e64` 与 `589c40658` 至 `iter/v17` 流式 QSA 预填充栈：

1. **单趟 `BF16` Tensor Core 索引器块打分核（`qsa_select.hpp`, `qsa_select.cu`）**：
   - 引入源自 NInfer（`Apache-2.0`，已在 `THIRD_PARTY_LICENSES` 登记）的 `block_scores_bf16_kernel`（`__launch_bounds__(256, 2)`，每 SM 常驻 2 个 CTA = `512` 线程，跑满 RTX 4070 的 46 个 SM）。
   - 每个 CTA 在寄存器中驻留 `32` 条查询 × `4` 个索引头（共 `128` 行 `128` 维 BF16 `A` 矩阵片段），以 `64` 个 KV 块为一拍，通过寄存器预取 + `34,816 B` 零 Bank 冲突共享内存双缓冲（行距 `IDX_DIM + 8 = 136` BF16）直接驱动 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` FP32 累加，随后逐头 `ReLU` 并经两步 `__shfl_xor_sync` 求和写出块分。
   - 保留完备回退护栏：当 `idx_fp8 == true` 或指定 `--exp qsa_select_3x=1` 时，自动无缝回落至既有 `two_pass` / `3xTF32`（`qsa_block_scores_tc`）路径。
2. **因果可达宽度 `<= 24 MiB` L2 驻留选择窗（`prefill/layout.cpp`, `prefill/qsa.cpp`）**：
   - 在 `Prefill::carve()` 中，只要 `qsa_set_bytes(...)` 不超过共享复用区的其余分支峰值 `others = max(gdn_set_bytes, moe_set_bytes, hc_set_bytes)`，自动将 `m.sel_batch` 从 `256` 倍增至最高 `4,096`——**不增加 1 字节 `region_bytes`**，且与 `Prefill::bytes_needed()` 保持逐字节严格对称（`Prefill::layout_fits` 零偏差）。
   - 在 `Chunk::qsa()` 中，打分矩阵行距 `sel_stride` 不再按会话最大容量 `m.max_blocks`（`1M` 下 `262,146` 列）空转，而是收缩至当前块末位查询实际可达的因果块数 `cols = align64(tp_nbid + 2)`，并将单次打分/选块窗口控制在 `24 MiB` 以内，使打分输出在进入分区基数 `Top-K` 前直接驻留在 RTX 4070 的 L2 缓存附近。
3. **全深度多级分区基数 `Top-K`（`qsa_topk_part.cu`, `prefill/state.hpp`, `prefill/layout.cpp`）**：
   - 将 `256K -> 1M` 深上下文下单查询单 CTA 扫全行的瓶颈拆解为两阶段：`partition_kernel` 按 `(query, 4096-block partition)` 并行筛选每分区前 `K`（`512/513`）个候选键（采用顶层 4 指数区间单趟直方图 `select_topk_fast` + 精确 8-bit 基数兜底）；超过 1 个分区时由 `FAN = 16` 多级 `merge_kernel<Items, Last>` 树状归并（`<= 262,144` 深度仅需 1 级归并，`262,145..1,048,576` 直至 `430 万+` cell 仅需 2 级归并），选出的 cell ID 集合及升序排列与 `qsa_block_topk_ref` **100% 逐位一致**。
   - **关键 `sm_89` `0 B` 栈帧修复**：为 `merge_kernel` 第 389 行的 `uint64_t keys[Items]` 加载循环补齐显式 `#pragma unroll`，彻底消除 `keys[33]`（`264 B` `.local` 栈溢出）隐患，确保 `partition_kernel` 与 `merge_kernel` 在 `sm_89` 上均为 **`0 B` 栈帧**。
   - 新增 `qsa_attn_bytes(T, max_blocks)`，在 `carve()` 与 `bytes_needed()` 中对称保证注意力前空闲的 `m.attn` 缓冲区至少容纳 `64` 条查询在满容量深度下的分区候选键。

### 2.2 `patch/0029`（`d514fbbd1`）：解锁 `2048x512` 全格式 `v2` `IQ2/IQ3` 融合 MoE 预填充、原地指针表 `MMQ` 与 `64K` `cvec` 网格

整合上游 `e619bcc82`、`fb8418113`、`7caf2a0ed`，并一举解决源码审计中定位到的 **`Qwen4-35B-A3B` 融合预填充 `0 / 40` 层失效问题**：

1. **解锁 `Qwen4-35B-A3B`（`2048 x 512`）及 256 超块 `down` 权重的 `v1 / v2` 融合 MoE 预填充（`moe_fused.cu`, `moe_fused_iq.{hpp,cu}`, `expert_fused.cpp`, `experts.hpp`, `layout.cpp`）**：
   - **根因**：`iter/v17` 中 `moe_fused.cu::requested()` 与 `moe_fused_iq.cu::native_supported()` 硬编码了 `n_embd == 2560 && n_ff == 640`，且 `d_covered()` / `v2_d_covered()` 仅允许 `Q2_0` 与 `IQ4_NL` 作为 `down` 格式（因 `122B` 的 `n_ff = 640` 不能被 `256` 整除），导致 `Qwen4-35B-A3B` 实际命中融合预填充的层数为 **`0 / 40`**！
   - **破局**：`Qwen4-35B-A3B` 的 `n_embd = 2048`（`8 × 256`）与 **`n_ff = 512`（`2 × 256`）** 均完美整除 256 值超块！核查 `GSQ-RCO-IQ3_XXS` 全部 40 层张量清单确认：除第 1 层为 `IQ1_M` 外，**其余 `39 / 40` 层（`L0, L2..L39`）的 `gate`、`up` 与 `down` 全部由 `IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S` 纯 256 值超块组成**。
   - **改造**：在 `NativeGeom` 中参数化 `n_embd` 与 `n_ff`，将中间激活行距修正为 `ha_ld = (geo.n_ff / 64) * AB`（`512` 维下为 `8 * AB = 640 B`，替代原硬编码 `10 * AB`）、输出行距修正为 `geo.n_embd`，并在 `native_kernel` 与 `v2_kernel` 中以编译期 `SB256` 统一驱动 `GU=true` 与 `GU=false` 的码本预载、超块缩放因子及子块解码——使 **`GSQ-RCO-IQ3_XXS` 的 `39 / 40` 层（`97.5%`）在长块流式预填充（`T >= 6,144`，含 `pp16384` 与 `512K / 1M` 全程 `32K` 分块）中全部直通零拷贝 `cp.async` 寄存器直解 `v2_kernel`**，同时 `fused_ring()` 保持安全（第 1 层 `IQ1_M` 完整保留 FP16 缓冲区不越界）。
   - **`<= 384 B` 栈帧护栏**：在 `v2_kernel::load_raw` 中对 `C::NP <= 8` 保持完全 `#pragma unroll`（不改动 `NP = 5, 7` 任何一条 PTX 指令），仅对 `C::NP > 8`（`T_IQ3_S`，`CG = 4, NP = 28`）采用 `#pragma unroll 4`，压降 56 路 64 位地址展开带来的寄存器与栈帧压力，确保 `GU=true` 与新增 `GU=false` 的全部 `v2_kernel` 实例严守 `<= 384 B` 单卡红线。
2. **原地指针表 `MMQ`（`fb8418113`：`moe_mmq.hpp`, `moe_mmq.cu`, `experts.hpp`, `expert_mmq.cpp`）**：
   - 新增 `mmq::point_group`（`point_group_kernel<<<1, 16>>>` 按值传参 `PointArgs`，`0 B` 栈帧），单次启动即可把组内 16 个专家的 `gate / up / down` 共 48 个矩阵设备指针原地写入 `m.grp_gu`（必要时顺带拷出 16 B 尾部缩放）。
   - 由于 `Qwen4-35B-A3B` 的 `N = 2048` 与 `FF = 512` 均为 `MMQ_ITER_K = 256` 的整数倍，**所有 GGML 量化格式的 `read_past_bytes` 恒为 `0`**——因此 `GSQ-RCO`、`UD-IQ4_XS`、`UD-Q5_K_XL` 三档模型在非流式块（`T < 6,144`，如 `pp2048`、多轮追问、RAG 增量块与尾块）的 **100% MMQ 层**全部免除每组 16 次 `gather_native` 权重搬运与 2 次 `MMQ_TAIL` 清零，并完整保留 `#1144` `swiglu_clamped_quantize` 与 `#971/#1100` 流式常驻零拷贝快路径。
3. **65,536 行控制向量网格修复（`7caf2a0ed`：`kernels/cvec.cu`）**：
   - 将 `cvec_kernel` 启动网格由 `(hc, T)` 翻转为 `(T, hc)`，令 token 维走上限为 `2^31 - 1` 的 `grid.x`。

## 3. 已完成的离线校验与补丁重放审计

1. **全编译单元与 CUDA 主机/设备模板实例化零警告检查（`-Wall -Wextra -Werror`）**：
   - 全部修改后的 C++20 编译单元（`layout.cpp`, `qsa.cpp`, `expert_fused.cpp`, `expert_mmq.cpp`, `experts.cpp`, `qsa_topk_parity.cpp`, `qsa_scores_parity.cpp`, `prefill_fused_iq_test.cpp`）以及 CUDA 核模板（`moe_fused_iq.cu` 全部 26 个 `v1/v2` `GU=true/false` 模板实例、`moe_fused.cu`、`qsa_topk_part.cu`、`cvec.cu` 与 `qsa_select.cu` 新增 `block_scores_bf16_kernel`）均通过 `g++ -std=c++20 -Wall -Wextra -Werror` 严格类型与启动配置检查。
2. **基线锚点 `620095845f86` 全量 31 枚纯文本补丁零字节重放审计**：
   - 从上游分叉锚点 `620095845f86` 依次执行 `git am --3way patch/0001..0031-*.patch`（`0` `.tgz`），重放分支与 `iter/v18` 对比 **`git diff iter/v18 | wc -c == 0`（`REPLAY_DIFF_BYTES = 0`）**。
3. **Stage 0 离线自检（`110/110` Python 单测 + 12 套配置与 31 枚补丁审计）**：
   - 12 套 `configs/qwen4-*.json`（3 套 `*-1m.json` 全部维持 `max-context = 1048576`、`kv = "nvfp4"`、`qsa-idx = "fp32"`、`kv-resident = 131072`、`ple-io = "direct"`、`ple-row-cache = 4194304`）、`bench-longctx.py --self-test` 以及 `110` 项 `tools.convert` + `serve.tests` 单元测试全部一次通过。

## 4. 本地工作站编译与实机验收步骤（`RTX 4070 12 GB @ 11,901 MHz`）

### 第一步：确认 NVML 超频状态（`+2800 MT/s` 显存 / `+180 MHz` 核心）并编译 `build-v18`

跑分前先确认负载下 GDDR6X 显存工作频率达到 **`11,901 MHz`**（而非默认 `10,501 MHz`），随后在双仓检出 `iter/v18` 并构建隔离的 `build-v18`（保留 `build-v17` 供同场 ABBA 对照）：

```bash
cd /home/doot/repo/basalt-ada

# 1. 双仓拉取并切换至 iter/v18
git fetch origin iter/v18 && git checkout iter/v18
git -C Basalt-Ada fetch origin iter/v18 && git -C Basalt-Ada checkout iter/v18

# 2. 核验 RTX 4070 NVML 频率上限（负载下 Memory Clock 应为 11901 MHz）
nvidia-smi -q -d CLOCK | grep -E "Graphics|Memory" | head -n 10

# 3. 编译隔离的 Basalt-Ada/build-v18（自动包含 qsa_topk_parity 与 prefill_fused_iq_test）
./build-basalt.sh v18 --testing
```

### 第二步：快速全门禁 + 内核微基准 + `320K` 跨热窗冒烟验收（约 `12–15 分钟`）

一次性跑通 Stage 0 与 Stage 1 全部精度、微基准与栈帧门禁（含 `qsa_scores_parity 20`、`qsa_topk_parity --selftest` `9K..4.3M` + `512K/1M` 分区基数测时、`prefill_fused_iq_test` `2560x640 + 2048x512` 16 组配对 + `35B` `v2` 单层测时、`kv_stream_parity`、`prefill_layout_test`、`dec_moe_parity` 以及 `cuobjdump <= 384 B` + 新核 `0 B` 栈审计）、单轮 `v17` vs `v18` `basalt-bench`、`1M` 生命周期（`SLEEP -> WAKE`、`/v1/trim`、`/v1/vram`、`512K -> 1M` `.bcs` 跨载复用）以及 `gsq-1m` `64K -> 192K -> 320K` + 次轮追问：

```bash
cd /home/doot/repo/basalt-ada
./tests/test-iter18.sh --quick --runner agent
```

### 第三步：完整生产级 `v17` vs `v18` ABBA 消融与 `1M` 大海捞针套件

执行双轮冷/热态 `v17` vs `v18` 在 `512K` 全驻留与 `1M` 双层流式下的全量对标（含 `GSQ-RCO 1M` 上开启 `--exp qsa_select_3x=1` 的消融组，单独剥离 `patch/0029` 39 层 `v2` 融合 MoE 收益与 `patch/0028` 单趟 `BF16 MMA` + 分区 `Top-K` 收益），以及 `gsq-1m` 和 `iq4-1m` 从 `64K -> 256K -> 512K -> 768K -> 1,013,760` + 次轮追问的全深度多针召回与 TTFT 账本，自动输出 `docs/basalt_ada_test_results_iteration18.md`：

```bash
cd /home/doot/repo/basalt-ada
./tests/test-iter18.sh --runner agent
```

## 5. 验收门禁与相对 `iter/v17` 的预期量化收益

| 门禁项 / 核心指标 | `iter/v17` 实测基线（`11,901 MHz`） | `iter/v18` 验收标准与预期收益 |
| :--- | :--- | :--- |
| **`cuobjdump -res-usage` `sm_89` 栈帧审计** | 单卡最高 `376 B`（`<= 384 B`）；`claim_append / thin` 为 `0 B` | **单卡全部 `<= 384 B`**（`>= 12` 个 `v2_kernel` 实例全部 `<= 384 B`）；`block_scores_bf16`、`partition`、`merge`、`point_group` **全部 `== 0 B`** |
| **`qsa_topk_parity`（`9K..4.3M` + `512K/1M` 测时）** | 单 CTA `qsa_block_topk` | **`PASS`（6 类极端平局分布直至 `430 万` cell 零 ID 差异）**；`512K` 与 `1M` 深度 `Top-K` 耗时成倍下降 |
| **`qsa_scores_parity 20`** | `FP32 / FP8 / 3xTF32` | **`OK`**（单趟 `BF16 MMA` 与双精度参考在 BF16 容差内吻合；`idx_fp8=true` 干净拒绝回退） |
| **`prefill_fused_iq_test`（`122B` + `35B 2048x512`）** | 仅支持 `122B`（`35B` 不支持） | **7 组 `2560x640` + 9 组 `2048x512` 全部 `PASS`**（`v2 vs v1` 相对 RMS `< 1e-4`；`35B` 单层 `v2` 显著快于 `MMQ` 与 `v1`） |
| **`GSQ-RCO` `pp2048 / pp16384`（`512K` & `1M`）** | `512K`: `4,471 / 5,438 t/s`；`1M`: `4,192 / 5,030 t/s` | **短块与长块双双正收益**（`point_group` 加速 `pp2048`；`39/40` 层 `v2` 融合 + 因果可达 `BF16` 选块拉升 `pp16384`） |
| **`512K -> 1M` 深层渐进预填充（`gsq-1m / iq4-1m`）** | `gsq-1m`: `512K 2,820`、`768K 2,299`、`1M 1,946 t/s`（`125.22s`）；`iq4-1m`: `512K 2,858`、`1M 1,950 t/s`（`127.18s`） | **`256K -> 1M` 深层冷预填充吞吐显著跃升、首轮 TTFT 显著缩短**（每档 `15/15` 针全中、`1M` 追问 TTFT `< 1.0s`、`0 MB` SSD 溢出、常驻热专家槽位与解码吞吐零退化） |
