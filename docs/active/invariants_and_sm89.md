# `Qwen4-35B-A3B` 全量化 × 解锁版 `sm_89` RTX 4070 八大隐形假设与系统不变量手册

本手册系统梳理了内层引擎（基于 `KurrynDev13/Basalt-Ada@620095845f86` 持续演进）形成的 **8 大跨模块隐形假设与系统不变量（Invariants）**。任何参与 `iter/v20+` 开发的 Coding Agent 或维护者在修改算子、打包新量化权重或调整服务端生命周期前，必须逐条核对以下契约。

## 1. `gpu_unlock` 双倍 FP32 累加 Tensor Core 算力基线与硬件画像推导
- **物理前提**：消费级 Ada Lovelace（`sm_89`，RTX 4070 12 GB, `AD104`, 46 SMs, 36 MiB L2）在原厂驱动下将 `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32` 限制在半速（`~44.9 TFLOPS`, `~0.98 TFLOPS/SM`）；本工作站通过 `gpu_unlock` 解锁满血 **2× 速率（200 W 稳态 `89.82 TFLOPS`, `~1.95 TFLOPS/SM`）**。
- **不变量与防退化门禁**：
  1. Prefill 核心路径（`block_scores_bf16_kernel`、NVFP4 `prompt_attn_warp_kernel`、`thin_kernel`）与 `dense_tc` 均以 2× FP32-acc MMA 为算力基线。每次驱动升级、内核热重载或跑分前，必须通过 `basalt-device --selftest`（或强门禁 `basalt-device --require-2x-tc`，已内置针对 iGPU 桌面 `P8` 210 MHz 待机态的自动升频预热重试）确认实测速率 `>= 1.40 TFLOPS/SM`（RTX 4070 上 `>= 64.4 TFLOPS`），防止硬件退回 1× 锁频态造成静默 50% 性能滑坡。
  2. 解码侧 `BASALT_BF16_MMA=1` 与 `BASALT_QSA_DEC_TC=1` 已解锁 BF16 常驻投影与 QSA Decode/Verify 的 FP32-acc MMA 路径；默认置 `0` 仅用于保持与历史 CUDA-core FP32 归约顺序的逐位对齐，不代表精度有损。
  3. **禁止新增单 SKU 硬编码缓存魔数**：QSA 预填充打分窗口已改为由按设备序号原子缓存的 `cudaDevAttrL2CacheSize` 按 `2/3 L2`（限制在 `[8 MiB, 48 MiB]`，36 MiB L2 上恰为 `24 MiB`）动态推导（`qsa_select_plan.hpp` / `prefill/qsa.cpp`）。

## 2. `Qwen4-35B-A3B` 多量化变体的“五层快路径白名单”对称性契约
项目核心面向 `Qwen4-35B-A3B`（`2048×512`, `NE=256`, `top-8`, `G=8`）的各种量化格式（Unsloth `UD-*`、ISTA `GSQ-RCO` 层内异构混合量化及新 `IQ*/K-quant`）。引擎在 5 个独立层级维护了编译期分派表（实时真值见 [`quant_support_matrix.md`](quant_support_matrix.md)）：
1. **MoE Decode 40 层融合胶水（`dec_moe.cuh`: `DM_PAIRS` / `DM_MIX`）**：同构 `Gate == Up` 必须命中 `DM_PAIRS(TG, TD)`（71 组），异构 `Gate != Up` 必须命中 `DM_MIX(TG, TU, TD)`；一旦漏配，`dm_formats_built()` 返回 `false` 会**静默跌出 `dec_moe_glue`**（每验证窗增加 80 次核启动与跨流事件同步）。
2. **MoE Prefill 三路分流（`moe_fused_iq.cu`）**：Gate/Up（`IQ2_XXS..IQ3_S`）与 Down（满足 `n_ff=512 % 256 == 0` 的同集合或 `Q2_0/IQ4_NL`）按 `OR` 独立准入 `cp.async` `v2_kernel`；`IQ4_XS` 与异构 `FUSED_MIX` `(IQ2_S, IQ2_XXS)` 走 `native_kernel`；`K-quants` 走原位 48 项指针表 `MMQ point_group`。
3. **稠密投影、共享专家与 Indexer（`dense_tc.cu` / `shared_expert.cu` / `decode/layer.cpp`）**：`attn_*`/`ssm_out` 覆盖 9 种 `dense_tc` 格式（`Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, Q3_K, Q2_0, Q8_0, IQ4_NL`，须 4B 对齐）或常驻 `BF16`；在 `sm_89` 默认配置下 `shared_expert_dtc_enabled() == false`（`shared_expert.cu:98-114`，为避让主流 `dec_moe_glue` 动态 `smem` 而全量运行于高优侧流 `sh_hi_` 的 `native_mmvq`，仅显式 `BASALT_SH_DTC=1` 时前 9 种切 `dense_tc`），因此 `ffn_{gate,up,down}_shexp.weight` 对 `native_mmvq_supported` **全部 17 种量化格式**（含真实包 `ffn_down_shexp` 常用的 `Q4_0`/`Q5_0`，见 `layer.cpp:376`）均为一等快路径，**严禁 `BF16` 或 `Q2_K`**；`indexer.{q,k}_proj.weight` **必须保持 `BF16`**。
4. **词表验证头（`native_head.cpp` / `record_head.cpp`）**：`NativeHead` 仅支持 `native_mmvq_supported` 的 17 种量化格式（**`output.weight` 不支持 `BF16`**）；其中 `Q6_K`（`q6k_vhead` / `q6k_head_mmvq`）为**单拍 `1..16` 列**快路径，`Q8_0`（`q80p_vhead` 位平面）与 `Q5_K`（`q5k_head_mmvq`）为**双拍 `2×8` 列**专用核。
5. **外部共享 PLE 表（`ngram.cpp`: `PleTable::open`）**：支持 `Q8_0, Q5_1, Q5_0, IQ4_NL, BF16` 共 5 种格式；生产默认 `--ple-row-cache 4194304` 按共享 `Q8_0`（`136 B/row ≈ 544 MiB`）定容。
- **强制动作**：引入任何新 `.basalt` / `.gguf` 量化包前，必跑 `python3 Basalt-Ada/tools/audit_pack_fastpaths.py <pack> [--ple-model <ngram.gguf>] --strict`。

## 3. `sm_89` 零栈帧（`0 B`）的 `ptxas` 常量内存寻址契约与 `128 KiB` L1 预算
- **严格 `0 B` 栈帧**：单卡全核栈上限 `<= 288 B`（实测 `280 B`），`qwen4exp` 全部热核必须通过 `cuobjdump -res-usage` **`STACK: 0`** 审计：
  - **禁止**在设备代码中对 `__global__` 传值结构体（位于 `c[0x0]` 常量内存，上限 `4,096 B`）的数组字段使用**运行期变量下标**，也**禁止绑定局部结构体引用**（曾引发 `PointArgs` `128 B` 与 `PairMat` `48 B` 栈溢出）；必须使用 `#pragma unroll` 编译期常量下标或标量三元表达式。
  - **禁止**在 `sm_89` 上声明驻留线程超过 `1,536`/SM 的 `__launch_bounds__`（如 `(256, 8)` 仅能用于 `BASALT_CUDA_CC >= 90`）。
- **`128 KiB` L1 + Shared Memory 物理悬崖与 I-cache 边界**：
  - `sm_89` 单 SM 的 L1 与共享内存共享 `128 KiB`。在 `T=9..16` 宽窗下，单投影激活达 `36–128 KiB`；若每 CTA 占用 `45 KiB` smem × 2 CTA = `90 KiB`，剩余 `28–38 KiB` L1 会被反复击穿，引发 `1.5x–2x` L2 流量倒退（`iter/v20` Run 1 实测教训）。热核动态 smem 应控制在 `12–24 KiB` 或用 `NR=2/4` 跨行共享激活。
  - `T=16` 宽核禁止对多流与内层循环同时完全展开（`152 KiB` / 1.9 万行 SASS 会击穿 L0/L1 指令缓存）。

## 4. 双轨 `block_q8_1` 激活量化契约（FTZ vs 0-ULP IEEE-754）
- **Half-0（GDN/QSA 入口）与 `output_hc`**：允许内联 FTZ PTX `block_q8_1`（`hc8_up_q8_kernel<TB, false>`），省去 41 次独立量化核启动。
- **Half-1（FFN/MoE 入口，写 `v_.nat_xq_`）**：**必须开启 `xq_ieee = true`（0-ULP IEEE-754 舍入）**，以确保与 `quantize_q8_1_rows` / `dm_route_kernel` 逐位一致并喂入 40 层 `dec_moe_glue`。
- **流间缓冲区隔离**：高优先级侧流 `sh_stream` 上的 `shared_expert_multi` 必须读写独立 `v_.sh_xq_`，严禁触碰主流 `v_.nat_xq_`。

## 5. 单流 `+0 B` 显存隔离与 `T = 1..16` 列位置逐位不变性
- **单流零增量隔离**：`o.batch <= 1` 时锁死 `kVerifyMaxT = 8`、`QfnDflash2` `n_stores = 1`、`q6k_vhead_scratch_bytes(8) = 33,024 B`（`+0 B` 显存差异），双槽 `kBatchVerifyMaxT = 16` 绝不能侵占单流 `512K / 1M` 的热专家槽位。
- **列位置与窗口宽度逐位不变性（Column/Width Bitwise Invariance）**：任何 `1..16` 列算子（`dense_tc`、`q6k_vhead`、`hc8_gr`、`bf16_mmvf_multi_nr`、`route_warps`）对同一 token 的输出**必须与窗口总宽度 `T` 及该 token 所在列号严格无关**（算子分派只能看 `(TYPE, n_in, n_out)`，绝不能按 `ncols` 切不同归约核）。这是 `tools/batch_identity.py --slots 2` 贪心逐位等价的充要条件。

## 6. 全局几何单例 `basalt::core::active_geometry()` 初始化与链接契约
- `qwen4exp` 内部有 25+ 处算子包装函数在缺省参数下读取 `basalt::core::active_geometry()`（未调 `set_active_geometry(g)` 前默认值为 122B 的 `2560×640`）。
- 新增独立单测或 Parity 二进制时：① `active_geometry()` 未显式设置时零副作用返回 122B 的 `2560×640`（供 `cvec_parity`、`s2_expert_grouped_parity` 等 5 个既有 `2560×640` 合成单测直接依赖，热路径不得植入断言或日志）；② 凡测试 **`Qwen4-35B-A3B`（`2048×512`）或任何非 `2560×640` 几何**的二进制，必须在 `main()` 开头显式调用 `set_active_geometry(qwen4_35b_geo)`（并可用 `has_active_geometry()` 自检，见 `tests/core/layout_check_test.cpp`）；③ `ModelGeometry`、`active_geometry()`、`set_active_geometry()` 与 `has_active_geometry()` 已统一收敛于 `model_qwen4exp_kernels` 的 `kernels/geometry.{hpp,cpp}`（由 `decode/layout.hpp` 重导出），核级单测无需反向链接 `model_qwen4exp_engine`；④ 同一进程内不支持并发驻留两个不同几何尺寸的 `qwen4exp` 模型。

## 7. 五流并发与 CUDA Graph 生命周期禁区
引擎运行时并发调度 `main_stream`、`sh_stream`、`draft_stream_`、`commit_stream_` 与 `adapt_stream`：
1. `loan_return_.state.active()` 异步归还借调槽位期间，**严禁启动 `adapt_fast`**，防止抢占 Copy Engine 拖慢首窗解码。
2. `ov_active`（双槽模式下伙伴槽后台重叠长提示词预填充）期间，**严禁在 `draft_stream_` 触发新的 `cudaStreamBeginCapture`**（依赖启动期预热全部 `1..16` 批图）。
3. `POST /v1/trim` 或快照落盘前，必须按序完成 `ver.wait_commit()` → `finish_loan_return()` → `ConversationStore` 同步刷盘 → `trim_ram()`。

## 8. `.bcs` 会话快照身份指纹与 `basalt::platform::env` 统一锁存契约
- **`.bcs` 快照隔离（`serve/conversation.cpp:conversation_identity`）**：任何改变 KV 缓存字节布局、缩放偏置（`nvfp4_rot`、`nvfp4_vbias`）、稀疏索引存储（`qsa_idx fp8`）、RoPE 参数或主干/`--ple-model` 文件指纹的特性，**必须在同一提交内加入 `conversation_identity()` 哈希**（并在 `tests/core/conversation_validation_test.cpp` 同步校验），防止跨配置误恢复旧快照。
- **统一环境变量解析与锁存（`include/basalt/platform/env.hpp` / `serve/engine/env.py`）**：全仓 42 项 `BASALT_*`（及兼容旧别名）已统一由跨平台 `basalt::platform::env`（`EnvLatch` / `PerDeviceEnvLatch`）在启动期严格解析锁存并输出 `basalt env: active overrides: ...` 审计日志；**严禁在业务 `.cpp/.cu` 或 Python 服务层新增裸 `std::getenv` / `os.environ` 临时解析**。
