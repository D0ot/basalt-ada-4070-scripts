# Basalt-Ada Iteration 12 (`iter/v12`) 架构优化、历史补丁收敛与 `relaxed-drafting` 精度评测方案

## 1. 迭代目标与范围锁定

在 `Iteration 11`（`iter/v11@0ec0d28efe1d`）完成 `GSQ-RCO-IQ3_XXS + Q8_0 Engram` 与 `64K–480K` 超长上下文交叉验证后，我们定位了日常真实 Agent 任务（`~180 tok/s`）与合成基准（`~250–408 tok/s`）速度差异的核心物理根因：**开放式 `<think>` 英文/代码推演阶段草稿接受步长收敛在 `server_dl = 1.85–2.40`（`dl ≈ 2.5`），此时单窗口总耗时 `t_win ≈ 11.70–12.08 ms`（`Verify ≈ 8.95 ms + Draft/Commit ≈ 2.75 ms`），导致 `dl / t_win ≈ 200–213 tok/s`**。

根据已确认的 `Iteration 12` 范围（**Vision 暂不开启，全部 9 套生产配置保持 `"vision": "off"` 与 `relaxed-drafting = 0.0` 严格无损**），本轮完成三大工程交付：

1. **冲击 `dl = 2.5` 严格无损 `~250 tok/s`（`t_win <= 10.00 ms/win`，削减 `>= 1.70 ms/win`）**：在 `100%` 严格无损（`rd = 0.0`，并通过全部 27+ 项 CUDA 逐位等价门禁）前提下，实施 **4 笔内核与调度级优化提交 (`0007..0010`)**，系统性压缩 `T = 2..4` 窄窗口的 40 层 MoE 启动/事件同步开销、512 维 Down 投影访存与常量缓存冲突、路由器 SM 争用以及低接受率阶段的 `DFlash2 Listed` 草稿头计算量。
2. **历史 43 份线性补丁零差异收敛为 6 + 4 = 10 份正交主题栈 (`patch/0001..0010-*.patch`)**：以 `KurrynDev13/Basalt-Ada@main` (`620095845f86`) 为干净锚点，将 `iter/v11` 的 43 份历史演进补丁零字节等价重整为 **6 笔基础主题提交 (`0001..0006`)**（完整保留 `archive/iter-v11-linear43` 标签），叠加 `iter/v12` 的 **4 笔优化提交 (`0007..0010`)**，并配套输出上游同步与 PR 路线图 [docs/upstream_pr_roadmap_v12.md](./upstream_pr_roadmap_v12.md)。
3. **构建编译级 `relaxed-drafting` 实际精度影响评估套件 (`tests/eval-relaxed-drafting.py`)**：不把有损参数混入生产默认配置，而是通过 `g++ -std=c++20 -O2` 实时编译与单元测试断言（`Pass@1` / `Pass@5`）、64K 多跳状态账本追踪以及 `<think>` + `<tool_call>` 工具调用零放行校验，量化 `rd ∈ {0.0, 0.40, 0.35, 0.30, 0.20}` × 5 随机种子的真实任务质量–吞吐帕累托前沿。

## 2. `dl = 2.5 -> 250 tok/s` 物理时延预算拆解

要在 `server_dl = 2.50`（即每个投机验证窗口平均产出 `2.50` 个 token，对应 `T ∈ {3, 4}` 为主）达到 **`250.0 tok/s`**，单窗口端到端墙钟时间必须满足：

$$t_{\text{win}}(\text{target}) = \frac{2.50\text{ tok/win}}{250.0\text{ tok/s}} = 10.00\text{ ms/win}$$

对比 `iter/v11` 在 `GSQ-RCO-IQ3_XXS` 上的实测窗口剖析（Stage 3 `13.8K <think>` `dl = 2.40` 时 `12.08 ms/win`；Stage 2 `T = 3` 纯验证 `8.95 ms` + `DFlash2` 草稿/提交开销 `~2.75 ms` = **`~11.70 ms/win` @ `dl = 2.5` = `213.7 tok/s`**），需净削减 **`~1.70 ms/win`（`-14.5%`）**。

四笔核心优化提交的逐项物理收益测算如下：

| 提交编号 | 核心优化机制 | 作用频次 / 窗口 | 单窗口实测/理论收益 (`T=3..4`) | 可零重编 ABBA 消融开关 |
| :---: | :--- | :---: | :---: | :--- |
| **`0010`** | **Half-1 FFN 内联 IEEE `q8_1` 融合 + 解锁 40 层 `NE=256` `dec_moe_glue`**：在 `hc8_up_q8_kernel<TB, true>` 内联写出逐位匹配的 `v_.nat_xq_`，使 `NE=256` 全部 40 层进入 `dm_glue_gu_kernel` + `dm_glue_ring`，每窗口消除 **80 次** `dm_route_kernel` 启动与 **80 对** `ev_ring_`/`ev_ring_join_` 跨流同步，同时自动激活 `landed_ok()` 逐层自适应专家流式等待 | 40 层 / 窗 | **`-0.72 ~ -0.88 ms/win`**（`iter/v11` Stage 1 `dec_moe_parity --bench` 已实测每层 `glue` 较 `route+grouped` 快 `17.9–22.6 us`！） | `BASALT_HC8_FFN_Q8=1/0` |
| **`0008`** | **解锁 `n_ff=512` 32 行 `sub8` Down 核 + `hb=16` 共享 `s_hq` + `IQ3_S` (`TY=21`) 共享内存 LUT**：将每组专家 Down CTA 数从 `256` 缩减 **4 倍**至 `64`（32 行/CTA），消除 i-quant 32-lane 下 **50% 空闲线程**（`kDownCalls512=16` 编译期全展开），将 `SwiGLU` `q8_1` 激活驻留 `s_hq_buf`，并在 `pdl_wait()` 前将 `iq3s_grid[512]` 预载入共享内存消除 32 路常量缓存冲突 | 40 层 × 路由专家组 | **`-0.45 ~ -0.60 ms/win`**（约 `-11 ~ -15 us/层`） | `BASALT_GROUPED_V1=0/1` 或对比 `build-v11` |
| **`0009`** | **多宽度 `DFlash2` Head CUDA Graph + 自适应 `4/7` 列 `Listed` 草稿头门控**：为 `1..7` 各草稿宽度独立预热并捕获 Head CUDA Graph（`head_warm_mask_` 规避流捕获内 `cudaOccupancy*` 非法调用）；在低接受率思考链区间（`full_ema < 0.15, T <= 3, a <= 1, dprob[2] < 0.35`）动态将 `Listed` 草稿头评分列数从 `7` 切为 `4`，削减 **42.9%** `42,304 × 2048` Head GEMV、`row_logprobs` 与 `selector` 计算，高置信时下一窗无延迟恢复 `7` 列 | 1 次草稿 / 窗 | **`-0.30 ~ -0.42 ms/win`**（对 `<think>` 阶段生效，高接受率代码段零影响） | `BASALT_DF2_DYN_HEAD=1/0` |
| **`0007`** | **单 CTA 多 warp 路由器 Top-K (`route_warps`) + `2048` 维 `mid_max_t_` 对齐**：将 `n_tok` 个 256 线程（`7/8` 空闲 warp、`__launch_bounds__(256, 1)` 独占 `n_tok` 个 SM）合并为 **单个 CTA**（1 warp/token，`__launch_bounds__(256, 8)`），释放 `n_tok - 1` 个 SM 给高优侧流 `sh_hi_` 上的 `shared_expert_multi` 并发重叠 | 40 层 / 窗 | **`-0.12 ~ -0.18 ms/win`**（约 `-3 ~ -4.5 us/层`） | 对比 `build-v11` |
| **合计** | **全栈 100% 严格无损叠加 (`rd = 0.0`)** | — | **`-1.59 ~ -2.08 ms/win`** -> 预期 `t_win ≈ 9.62–10.11 ms/win` (**`247–260 tok/s @ dl=2.5`**) | `test-iter12.sh` ABBA 门禁 |

## 3. 内层 `Basalt-Ada` 10 笔正交主题提交详单 (`iter/v12`)

所有补丁均以纯文本归档于外层 `patch/0001..0010-*.patch`，可直接在 `kurryn/main` (`620095845f868e4cb618fd3e092905a35fe31ecb`) 上通过 `git am patch/*.patch` 零冲突重放：

### 3.1 基础收敛层 (`0001..0006` — 与 `iter/v11@0ec0d28efe1d` 树 0 字节差异)
1. **`0001-fix-sm_89-gguf-guard-sm_90-cluster-tests-on-Ada-and-.patch`** (`a64beaa0d`)：Ada `sm_89` 下的 `sm_90` TMA/Cluster 编译与运行时测试守卫 + `ggml_type_name(IQ1_M)` 修复。
2. **`0002-feat-qwen4exp-convert-support-GSQ-RCO-mixed-i-quant-.patch`** (`3b32ebb4b`)：27 组 GSQ-RCO 异构 i-quant `DEC_MOE` 支持、解耦 `dm_experts_gu/down`、`gu2::Fmt2<29>` (`IQ1_M`) 双行共享 LUT 内核、QSA 常驻 BF16 投影、`convert.py --sections-from` 与独立 `Q8_0` PLE 侧车支持。
3. **`0003-perf-qwen4exp-G-8-QSA-decode-shared-QSA-page-table-2.patch`** (`1a71bdc08`)：`G=8` QSA 解码模板化、全显存 QSA 共享单份恒等页表、256-CTA 权重共享 BF16 路由 GEMV、2048 维融合分段零溢出 GDN 递推（`gdnf=3`）与单卡冗余 CPU-miss 二次 staging 消除。
4. **`0004-perf-qwen4exp-tiled-bank-conflict-free-cold-L2-hc8-d.patch`** (`8f3c4bb62`)：`sm_89` 2048×256 `hc8_gr_read_multi` 向量化 `hc8_norm`、`uint4` 多行 `hc8_down`、8-lane 零 Bank 冲突 `hc8_up` 与 40 层 Half-0 + `output_hc` 内联 FTZ `block_q8_1` 量化融合（`BASALT_HC8_ATTN_Q8`）。
5. **`0005-perf-qwen4exp-2048-dim-DFlash2-Listed-Q6_K-q80p-head.patch`** (`e73c08750`)：2048 维 `Q6_K` / `q80p` 双阶段 `vhead` 与 `DFlash2 Listed` 多行草稿头、BF16 尾融合、`LM Head` 并发异步 KV 早提交、`cm_` 事件序、65K 预填充块上限与会话级滑动窗口隔离。
6. **`0006-feat-serve-value-based-conversation-eviction-split-c.patch`** (`93dd04ab6`)：`value` 会话缓存淘汰策略、`prompt_split` 检查点保持加固，以及 `<think>` 块内 `<tool_call>` 解析与 Codex `additional_tools` 兼容修复。

### 3.2 Iteration 12 新增性能优化层 (`0007..0010`)
7. **`0007-perf-qwen4exp-single-CTA-multi-warp-router-top-k-and.patch`** (`26bda90c3`)：
   - 修改文件：`src/models/qwen4exp/kernels/native_router.cu`, `src/models/qwen4exp/decode/verify/lifecycle.cpp`。
   - 关键设计：`route_warps<ITEMS, TOPK>` 使用 `__launch_bounds__(256, 8)` 与 `dim3(32, min(8, n_tok))` 将最多 8 个 token 打包进单个 CTA（每 warp 独立负责 1 个 token，保持与 `route` 完全一致的逐 lane 浮点运算与蝴蝶归约顺序），支持 `pdl_wait(); pdl_launch_dependents();`，通过 `route_window_parity` 100% 逐位校验。
8. **`0008-perf-kernels-qwen4exp-unlock-32-row-sub8-Down-kernel.patch`** (`5ddf5a54b`)：
   - 修改文件：`src/kernels/cuda/iq_kernels.cu`, `src/models/qwen4exp/kernels/dec_moe.cuh`, `src/models/qwen4exp/kernels/dec_moe_host.cuh`。
   - 关键设计：
     - 将 `TY == 21` (`IQ3_S`) 纳入 `kStageIqGrid`，在 `Split<21>::load`、`stage_iq_grid`、`IqGridWords`、`native_down_sub8_kernel`、`native_down_multi_kernel` 与 `dm_experts_down` 中启用 2 KiB `iq3s_grid` 共享内存预载（且在 `DEP=true` 时置于 `pdl_wait()` 之前与上游 SwiGLU 重叠）。
     - 为 `L.n_ff == 512` 解锁 `down_sub8<TD>(L)` 并实例化编译期 `kDownCalls512<TD>`，同时对 `hb <= 20`（含 `n_ff=512` 的 `hb=16`）分批将 `SwiGLU` 输出缓存至 `s_hq_buf`（采用 CTA 一致的 `valid_r` 守卫杜绝 `__syncthreads()` 线程束分化死锁），严格通过 `__fadd_rn` 保持与 32-lane `row_dot_multi` 的 IEEE-754 逐位等价（含 `-0.0f` 边界）。
     - 修复 `dec_moe_host.cuh` 与 `dm_down_item` 中此前假设 `L.n_ff == 640` 的 `d_rows` 与 `hb=20` 硬编码。
9. **`0009-perf-qwen4exp-multi-width-DFlash2-head-CUDA-graphs-a.patch`** (`859cd5223`)：
   - 修改文件：`include/basalt/models/qwen4exp/decode/dflash2.hpp`, `src/models/qwen4exp/decode/dflash2.cpp`, `src/models/qwen4exp/serve/qfn_request.hpp`, `src/models/qwen4exp/serve/qfn_decode.cpp`。
   - 关键设计：`draft_graphs_` 扩容为 `n_layers_ + D1`（5 个层槽位 + `D1=7` 个按 `n_draft` 区分的 Head 槽位），并通过 `head_warm_mask_` 确保每个新出现的 `n_draft`（如 `7` 和 `4`）在首次 `cudaStreamBeginCapture` 前先执行 1 次非图预热（完成 `q80p`/`q6k` 内部的首次 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 与 `cudaFuncSetAttribute` 初始化）；`QfnRequest` 在 `BASALT_DF2_DYN_HEAD=1` 且满足低接受率条件时请求 `n_req = 4` 并将尾部 `dprob[4..6]` 清零。
10. **`0010-perf-qwen4exp-fuse-Half-1-FFN-inline-IEEE-q8_1-quant.patch`** (`2ea196f45`)：
    - 修改文件：`include/basalt/models/qwen4exp/kernels/fused_gr.hpp`, `src/models/qwen4exp/kernels/hc8_gr.cu`, `src/models/qwen4exp/kernels/fused_gr.cu`, `src/models/qwen4exp/decode/verify/common.hpp`, `src/models/qwen4exp/decode/verify/record_layer.cpp`, `tests/models/qwen4exp/kernels/hc8_parity.cpp`。
    - 关键设计：
      - **精准区分 Half-0 与 Half-1 的 `q8_1` 舍入契约**：Half-0 替代的是 `--use_fast_math` 编译的 `native_quantize_q8_1`（FTZ `div.approx.ftz.f32`），而 Half-1 MoE 替代的是无 fast-math 的 `dm_route_kernel` / `quantize_q8_1_rows`（精确 IEEE `amax / 127.0f` 与 `xi / d`）。为此新增 `FusedGrArgs::xq_ieee` 与 `hc8_up_q8_kernel<TB, true>` (`hc8_q8_1_store_ieee`)，并在 `hc8_parity` 中新增相对 `quantize_q8_1_rows` 的逐位 0-diff 校验！
      - **隔离共享专家工作区**：保持 `sh_read = false`（仅 `dec_hc_ffn && NE == 512` 开启），使 Half-1 内联写出 `v_.nat_xq_` 的同时，侧流 `sh_stream` 上的 `shared_expert_multi` 继续独占使用 `v_.sh_xq_`，彻底避免 `shared_expert_multi_rows` 原地覆写 512 维激活引发的数据竞争。
      - **解锁 40 层 `NE=256` `dec_moe_glue`**：在 `record_layer.cpp` 中允许 `can_gr1_q8 && NE == 256` 开启 `glue_on`，并将 `glue_ring.pub_ctr = nullptr` 交由 `dm_glue_gu_kernel` / `dm_glue_gu1_kernel` 内的 `dm_glue_ring` 单块直接完成映射发布与门铃通知。

## 4. `relaxed-drafting` 实际精度影响评估方案 (`tests/eval-relaxed-drafting.py`)

### 4.1 引擎机制与护栏回顾
在 `qfn_decode.cpp:344-362` 中，当 `--relaxed-drafting P`（`0 < P <= 1`）开启时，若草稿 token `d` 与目标模型采样 `outv[a]` 不一致，只要同时满足以下三项条件即放行采纳草稿 `d`：
1. **不在工具调用块内**（`!call`，由 `<tool_call>` / `</tool_call>` 边界状态机实时跟踪）；
2. **不是特殊/扩展控制 token**（`d < relax_special_from`，即 `d < 248044`，保护 `<|im_end|>`、`</think>`、`<tool_call>` 等结构边界 100% 严格无损）；
3. **目标模型赋予草稿 token 的后验概率不低于阈值 `P`**（`cv->draft_prob(a) >= P`；注意 **`P` 越大越严格、越接近无损，`P` 越小越宽松**）。

### 4.2 三维实证评估矩阵
`tests/eval-relaxed-drafting.py` 对 `P ∈ {0.0 (无损基线), 0.40, 0.35, 0.30, 0.20}` × `5` 个确定性种子（`seeds = 42..46`, `T = 0.6`）自动运行三大类任务并生成 Markdown + JSON 报告：

1. **C++20 编译与单元测试级 `Pass@1` / `Pass@5`（8 道算法与系统编程题）**：
   - 涵盖编译期 `constexpr` 状态机、无锁环形队列、区间树合并、LRU+TTL 缓存、拓扑排序环检测、SIMD 对齐内存池、UTF-8 校验解码器与 Dijkstra 最短路路径重建。
   - 每道题提取模型生成的 C++20 代码块，拼接内置严格 `assert` 单元测试桩（含边界条件与压力随机用例），直接调用宿主机 `g++ -std=c++20 -O2 -Wall -Wextra` 编译并运行二进制，统计真实编译通过率、测试通过率 `Pass@1`、无偏 `Pass@5`、平均解码 `tok/s`、`server_dl` 与 `relaxed_kept` 比例。
2. **长上下文多跳状态账本精确追踪（4 组 32K–64K 干扰上下文状态演化题）**：
   - 在长代码/日志背景中穿插 12 步寄存器/账户/锁版本号增减与条件回滚指令，检验有损放行在 `<think>` 算术中间步是否诱发状态漂移（哪怕 1 个数字偏差即判 `Exact-Match = 0`）。
3. **`<think>` + `<tool_call>` 协议与护栏不变量审计（2 组多参数 JSON 工具调用题）**：
   - 验证开启 `relaxed-drafting` 后，`<tool_call>` JSON 参数 Schema、函数名与关键键值保持 **100% 精确合法**，且工具块边界 token 零损坏。

## 5. 本地标准执行与验收门禁 (`tests/test-iter12.sh`)

推送代码至工作站后，按以下三步完成编译与全自动验收：

```bash
cd /home/doot/repo/basalt-ada

# 1. 同步双仓库到 iter/v12（首次从线性 v11 切换至 10 主题栈需 reset/checkout -B）
git fetch origin && git checkout iter/v12 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout -B iter/v12 origin/iter/v12

# 2. 隔离构建 Basalt-Ada/build-v12/（包含全部 29 个构建与 CUDA Parity 目标）
./build-basalt.sh v12 --testing

# 3. 执行 Iteration 12 五阶段门禁、ABBA 消融与 dl≈2.5 实测
./tests/test-iter12.sh

# 4. （可选）执行 relaxed-drafting 精度–速度帕累托评测（快速模式 --quick 或完整 5-seed 模式）
./Basalt-Ada/.venv/bin/python ./tests/eval-relaxed-drafting.py --mode gsq --build v12
```

### 验收判定标准
1. **无损正确性硬门禁（100% 必须通过）**：
   - Stage 0：全部 9 套 `configs/*.json` 通过 `serve.config` 引擎参数校验且 `"vision" == "off"`、无 `relaxed-drafting`；`tools/convert` 与 `serve/tests` Python 单元测试、`eval-relaxed-drafting.py --self-test`、`bench-longctx.py --self-test` 全部 `PASS`。
   - Stage 1：全部 27+ 项 C++/AVX-512/MMQ/CUDA Parity 二进制（含新增 `hc8_parity` IEEE `q8_1` 逐位测试、`route_window_parity`、`dec_moe_parity --gsq` 27 对及真实 40 层 GSQ GGUF `0..39` 逐位测试、`native_grouped_parity --glue`）**100% 0-diff `PASS`**。
2. **ABBA 消融与性能门禁**：
   - Stage 2 (`basalt-bench`, `seed=42, rd=0.0`)：验证 `BASALT_HC8_FFN_Q8=1` 相对 `BASALT_HC8_FFN_Q8=0` 在 `GSQ-RCO` 与 `UD-IQ4_XS` 的 `conv`/`prose` 上显著提速且 `pp2048/pp16384` 零退化；若 `build-v11` 存在，同场完成 `build-v11` vs `build-v12` A/B 对标。
   - Stage 3 (`~13.8K <think> + C++20` 真实 HTTP 流式任务，`T=0.6` & `T=1.0`)：对比 `BASALT_DF2_DYN_HEAD=1` vs `0` 及 `v11` vs `v12`，检验在 `server_dl ≈ 2.2–2.6` 区间单窗口耗时降至 **`~10.0 ms/win`**、解码吞吐逼近或达到 **`~250 tok/s`**（归一化 `speed @ dl=2.5 = 2.5 * 1000 / ms_per_win >= 240–250 tok/s`）。
