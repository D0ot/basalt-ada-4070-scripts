# Basalt-Ada Iteration 11 (`iter/v11`) 架构优化、上游审计与 64K–480K 超长上下文交叉评测计划

## 1. 背景、核心结论与分支收敛目标

在 `iter/v10`（`UD-IQ4_XS` / `UD-Q5_K_XL`）与 `iter/v10-gsq`（`GSQ-RCO-IQ3_XXS + Q8_0 Engram`）两轮严格无损（`relaxed-drafting = 0.0`）实测中，我们揭示了一个关键的系统规律：

- **短/中上下文（`<= 16K`）下 `GSQ-RCO-IQ3_XXS` 与 `UD-IQ4_XS` 吞吐接近的根本原因**：
  1. **显存热专家缓冲池（`~8.03–8.08 GiB`）封顶**：两套量化包在 `<= 16K` 时均吃到 `~96.1%–98.7%` 的显存热专家命中率，单次验证窗口的 **3%–4% 冷专家 PCIe 4.0 x16 流式读取被 `dm_route` 异步预取隐藏**，主路径受限于 **GDDR6X 504 GB/s + Kernel Launch / 同步固定开销**。
  2. **非专家稠密主干（GDN / QSA / `hc8` / `Q8_0` LM Head + `DFlash2` 5 层草稿器）体积几乎一致**：在 `T=6..8` 投机窗口下专家读取被跨 token 摊薄，而稠密主干与每次窗口近 `360+` 个 CUDA kernel 发射开销占比超过一半。
  3. **`GSQ-RCO` 存在一处专属算子短板**：Layer 1 等含 `IQ1_M` (`type 29`) `gate/up` 的层此前缺少 `gu2::Fmt2<29>` 双行共享内存 LUT 内核，退化到了单行全局内存查表的 `dm_glue_gu1_kernel<29>`（实测 `glue = 172.15 us, 157 GB/s`，甚至慢于 `route+grouped` 的 `166.48 us`）。
- **真正拉开 `3.25-bpw GSQ-RCO`（`7,333` 槽，`1.13 MiB/槽`）与 `4.25-bpw UD-IQ4_XS`（`4,922` 槽，`1.63 MiB/槽`）差距的主战场在 `128K–480K` 超长上下文与 `parallel=2` 多并发**：当弹性 KV 池（`QfnRuntime::kv_fit`）随上下文增长向 `xcache` 借用 `3–8 GiB` 显存时，`UD-IQ4_XS` 的常驻专家槽位会迅速跌破幂律热区膝点并触发大量 PCIe 冷专家穿透，而 `GSQ-RCO` 多出的 **+2,411 个显存槽位（+49% 容量）** 将显著推迟命中率断崖点。

基于此，**Iteration 11 (`iter/v11`)** 完成三大工程目标：
1. **双分支统一收敛**：将 `iter/v10` 与 `iter/v10-gsq` 统一合流到双仓 1:1 对齐的 **`iter/v11`**（`Basalt-Ada/build-v11/`），在单套二进制内同时服务 `UD-IQ4_XS`、`UD-Q5_K_XL` 与 `GSQ-RCO-IQ3_XXS` 全 9 套 v2 JSON 预设。
2. **5 笔语义化自包含优化提交（`patch/0038..0042-*.patch`）**：吸收上游 `jesdga95/basalt` (`v0.7.1`) 经源码级甄别的高价值更新、补齐 `GSQ-RCO` 的 `gu2::Fmt2<29>` 双行共享 LUT 内核，并以全新无回退架构重构曾于 Iter 9 回退的 **Half-0 + `output_hc` 内联 `block_q8_1` 激活量化融合**（每窗口砍掉 **41 次** 串行 `native_quantize_q8_1` launch 与显存往返）。
3. **建立 `64K -> 480K` 增量前缀缓存超长上下文基准（`tests/bench-longctx.py` + `tests/test-iter11.sh`）**：并在测试计划 **Phase 0** 先行对 `iter/v10-gsq` 基线（`UD-IQ4_XS` vs `GSQ-RCO`）跑通一次完整超长上下文摸底，再与 `iter/v11` 对标验证。

## 2. 上游更新审计与历史回退代码复盘

### 2.1 上游 `jesdga95/basalt` (`v0.7.1`) & `KurrynDev13/Basalt-Ada` 源码级甄别

| 上游提交 / 来源 | 核心改动 | `iter/v11` 决策与源码依据 |
| :--- | :--- | :--- |
| `4524b6c0a` (`jesdga95/basalt`) | 全显存 QSA 层（`p.mode == 0`）共享单份惰性增长的 GPU 恒等页表 `identity_page_table(pages)` | **纳入（Commit 1 / `0038`）**：512K 省 `5 MiB/slot`、1M 省 `10 MiB/slot` 显存，并消除每次 slot 初始化的 10 次同步 H2D 页表拷贝 |
| `6137925e7` (`jesdga95/basalt`) | 移除单卡模式下无意义的 CPU 未命中专家二次显存 Staging（`dm_stage_places` / `BatchScratch::stage`） | **纳入（Commit 1 / `0038`）**：单卡 RTX 4070 上 CPU 冷专家本就通过 zero-copy host 指针经 PCIe 4.0 x16 直读一次，删去冗余 staging scratch 与同步逻辑更干净 |
| `c4beef52c` (`jesdga95/basalt`) | QSA pooled indexer keys 共享行交错地址段 | **排除**：源码审计确认其强依赖上游尚未合入本分支的 `struct QsaKvGroup` / `qsa_set_kv_group` (`KvArena` 多提交重构) 及拆分的 `qsa_select_wide.cu`，强行半移植会破坏 QSA 索引器寻址 |
| `d5e702e70` (`jesdga95/basalt`) | 多并发 `batch > 1` KV 扩容时允许驱逐 `xcache` 尾部段 | **无需重复移植**：核查本分支 `src/models/qwen4exp/serve/kv.cpp:312-396` (`QfnRuntime::kv_fit`) 确认已直接进入 `xcache.shrink` 循环直至 `cache_floor_slots()`，本就不含上游早期的 `o.batch > 1 && ver.zero_doorbell()` 拒绝分支 |
| `63efb94a8` + `145d93122` (`jesdga95/basalt`) | `dm_experts` 解耦为 `dm_experts_gu` + `dm_experts_down`，并将 `dec_moe_vram.cu` / `pk_moe.cu` 拆分为独立编译单元 | **纳入（Commit 2 / `0039`）**：完整保留 `iter/v10-gsq` 全部 14 种 `DM_GU_FMTS`、15 种 `DM_D_FMTS` 与 69 组 `DM_PAIRS`，将 `dm_experts_any` 从 69 路笛卡尔积内联降为 `14 + 15` 路线性分发，`dec_moe_peer_*.cu` 编译耗时降低 ~85%，设备端算术逐比特不变 |
| `846c16366` (`jesdga95/basalt`) | `prompt_split.cpp` 保持周期性切分检查点存活直至 `state_back()` 完成 KV 拷贝 | **纳入（Commit 2 / `0039`）**：直接加固 `256K–512K` 分块预填充（split prefill）的周期检查点生命周期安全性 |
| `c5b2e9aee` + `650e475ac` (`jesdga95/basalt`) | `/v1/responses` 跳过 Codex 回放的 `additional_tools`；`OutputParser` 识别 `<think>` 块内行首 `<tool_call>\n<function=` 并保持后续思考不泄漏进正文（`#1391`） | **纳入（Commit 5 / `0042`）**：解决 Coding Agent / Codex 长会话工具调用与思考块交织时的解析痛点，通过 85 项 `serve/tests` 单元测试 |
| `7c8064f28` (`jesdga95/basalt`) | `DFlash2` `candidate_pairs_kernel` 与 `candidate_walk_kernel` 接入 `launch_pdl` + `pdl_wait()` | **纳入（Commit 5 / `0042`）**：让草稿树候选路径打分与前序 PDL 链重叠发射 |
| `KurrynDev13/Basalt-Ada` | `main` 仍停留在 `620095845`（已在 `iter/v10` 全量吸收）；侧分支 `exp/iq-dp4a-lut` / `exp/int8-kv-tc` 实测负收益 | **不引入侧分支负收益实验** |

### 2.2 历史回退代码复盘：为何 Iter 9 回退了 `0014–0016`（`495ff3f9d`），以及 `iter/v11` 如何根治

在 Iteration 9 中，我们曾尝试过 `hc8_gr` 内联 `q8_1` 量化（旧补丁 `0014–0016`，后于 `495ff3f9d` 回退）。回看当时的实测数据与源码，失败根因非常清晰：
1. **旧版强行用单套 `UP_COLS=32` 内核替换了所有调用路径（含 Half-1 FFN）**：当时尚未引入 `iter/v10` 的 `uint4` 多行权重复用 `hc8_down` 与零 Bank 冲突 8-lane 子束 `hc8_up`（`e39cb2166`，`T=8` 仅 `36.74 us`），旧版 `hc8_gr` 自身从 `26.9 us` 退化到了 `54.4 us`（`+27.5 us`），直接吞掉了省下 `native_quantize_q8_1` 的收益。
2. **旧版对 Half-1 FFN 做了冗余工作**：在 Half-1（MoE 侧），主计算流紧接着运行的是 **BF16 权重的 `fused_router_bf16_256_top8_multi`**（读取 FP32 `v_.mixed_`，不需要 `v_.xq_`！），而共享专家的 `v_.sh_xq_` 是在 `ev_fork_` 之后的侧流 `sh_stream` 上与 Router 并发量化的，`dm_route_kernel` 也在路由后顺带融合量化了 `v_.nat_xq_`。在 Half-1 强行扩大 CTA 写 `q8_1` 纯属负优化。

**`iter/v11` Commit 4 (`0041` / `576d6cf3c`) 的全新精准外科手术设计**：
- **Half-1 FFN 100% 零改动**：当 `a[t].xq == nullptr` 时，原封不动走 `e39cb2166` 已验证极速的 `hc8_up_kernel<TB>`（`UP_WARPS = 4`，128 线程，16 列/CTA，128 CTAs）。
- **仅在 Half-0（30 层 GDN + 10 层 QSA）与最终 `output_hc`（LM Head 前）启用 `hc8_up_q8_kernel<TB>`**：
  - 这 **41 处** 读取完 `v_.mixed_` / `v_.head_mixed_` 后，原本在主流 `cs` 上**100% 紧跟着一次串行的 `native_quantize_q8_1(..., v_.xq_, N, T, cs)`**。
  - `hc8_up_q8_kernel<TB>` 采用 `UP_Q8_WARPS = 8`（256 线程 = 8 warps × 4 列 = **32 列/CTA = 恰好 1 个完整 `block_q8_1`**，`N=2048` 共 64 个 CTA；共享内存仅 `~10.3 KiB/CTA`，在 `sm_89` 上支持满载 6 CTAs/SM = 1536 线程 100% 驻留）。
  - 内部保留与 `hc8_up_kernel<TB>` 完全一致的 8-lane 子束累加序（保证 `mixed` **逐比特一致**），经无 Bank 冲突的 `smix[TB][33]` 转置后，由前 `TB` 个整 warp 完成 **128 字节合并写 `mixed`**，并直接通过与 `native_mmvq.cu` (`--use_fast_math`) 完全一致的 FTZ PTX 指令（`abs.ftz.f32` / `max.ftz.f32` / `add.rn.ftz.f32` / `div.approx.ftz.f32`）写出 **逐比特一致** 的 `block_q8_1`！
  - 内置环境变量开关 **`BASALT_HC8_ATTN_Q8`**（默认 `1` 开启；设 `BASALT_HC8_ATTN_Q8=0` 无需重编即可在同一二进制上回退到独立 `native_quantize_q8_1` 做严格 A/B 对照）。

## 3. `iter/v11` 引擎侧 5 笔语义化提交清单（`Basalt-Ada`）

基线：`iter/v10-gsq` (`83a056cd8998`，已包含 `iter/v10` 全部无损优化 + `GSQ-RCO` 支持 `0033..0037`)。

| 补丁序号 | Commit 标题（Conventional Commits） | 核心技术内容与收益 |
| :---: | :--- | :--- |
| **`0038`** | `perf(qwen4exp): share QSA identity page table and drop 1-card staged CPU misses` | 10 层全显存 QSA 共享单份 GPU 恒等页表（512K 省 `5 MiB/slot` + 省 10 次同步 H2D）；移除单卡无意义的 CPU miss 显存二次 staging 缓冲与分支 |
| **`0039`** | `refactor(qwen4exp): decouple dm_experts gu/down dispatch, split dec_moe TUs, and hold split checkpoints` | `dm_experts` 拆分为 `dm_experts_gu` + `dm_experts_down`（保留全部 69 组 GSQ/UD 配对，消除笛卡尔积膨胀，编译提速 ~85%）；拆分 `dec_moe_vram.cu` / `pk_moe.cu`；加固超长上下文 `prompt_split` 检查点生命周期 |
| **`0040`** | `perf(qwen4exp): add gu2 Fmt2<29> 2-row shared-LUT decoder for IQ1_M experts` | 为 56 字节 `block_iq1_m` 实现 `gu2::Fmt2<29>`（2048-word `iq1s_grid_gpu` 共享内存 LUT + 4 次对齐 `__ldg` + 双行激活复用），将 `dec_moe_glue` 的 `case 29` 从单行 `dm_glue_gu1_kernel<29>` 升级至双行 `dm_glue_gu_kernel<29>`，消除 `GSQ-RCO` Layer 1 全局内存 LUT 抖动 |
| **`0041`** | `perf(qwen4exp): fuse Half-0 and output_hc inline q8_1 activation quantization into hc8_up` | 新增 `hc8_up_q8_kernel<TB>` 并在 40 层 Half-0 与 `output_hc` 启用内联 FTZ PTX `block_q8_1` 量化（每验证窗口消除 **41 次** 串行 `native_quantize_q8_1` launch 与显存读写往返，Half-1 FFN 零改动，带 `BASALT_HC8_ATTN_Q8=0/1` 开关与 `hc8_parity --bench` 逐比特/微基准校验） |
| **`0042`** | `fix(serve): handle tool calls inside thinking blocks, skip Codex additional_tools, and enable candidate_path PDL` | 修复 Qwen4 `<think>` 内嵌 `<tool_call>` 解析与防重复续写（`#1391`）、跳过 `/v1/responses` Codex `additional_tools` 历史项，并为 `DFlash2` `candidate_pairs/walk` 启用 `launch_pdl` |
| **`0043`** | `fix(qwen4exp): guard sm_90 TMA dispatch in dec_moe_vram and pass explicit stream in hc8_parity` | 实测验证补齐：`dec_moe_vram.cu:31` 补全 `BASALT_CUDA_CC >= 90 &&` 编译条件修复 `sm_89` 主机构建；`hc8_parity.cpp:268` 为 `native_quantize_q8_1` 传入显式非空 `cudaStream_t` |

## 4. `64K -> 480K` 超长上下文显存预算与交叉点理论模型

在 `Qwen4-35B-A3B` 的 **10 层 QSA**（`n_head_kv = 2`, `head_dim = 256`, `idx_key_dim = 128`）上，每个上下文 cell 的显存开销精确如下：
- **`256K int8` 模式**（K/V INT8 + FP16 scale + BF16 pooled indexer）：每层 `2,176 B/tok`，10 层合计 **`21,760 B/tok`（`20.75 MiB / 1K tok`）**。
- **`512K k8v4` 模式**（K INT8 + V Hadamard Q4_0 + BF16 pooled indexer，Commit 1 共享页表后再省 `5 MiB`）：每层 `1,689.6 B/tok`，10 层合计 **`16,896 B/tok`（`16.11 MiB / 1K tok`）**。

由此推导出单卡 RTX 4070 12 GB（初始专家池约 `8.05 GiB`，总共 `10,240` 个路由专家）随上下文扩张的常驻热专家槽位退化轨迹：

| 上下文深度 & KV 模式 | KV 池显存占用 | 剩余专家缓存池预算 | `UD-IQ4_XS` (`1.63 MiB/槽`) 预计存活槽位 (占比) | `GSQ-RCO-IQ3_XXS` (`1.13 MiB/槽`) 预计存活槽位 (占比) | 预期系统行为 |
| :--- | ---: | ---: | :---: | :---: | :--- |
| **`16K` (`int8`)** | `~0.33 GiB` | `~8.05 GiB` | `~4,922` (`48.1%`) | `~7,333` (`71.6%`) | 两者均覆盖幂律热区（命中率 `96%–98.7%`），速度持平 |
| **`64K` (`int8`)** | `~1.33 GiB` | `~7.05 GiB` | `~4,430` (`43.3%`) | `~6,390` (`62.4%`) | `UD-IQ4_XS` 开始温和收缩，两者差距初显 |
| **`128K` (`int8`)** | `~2.66 GiB` | `~5.72 GiB` | `~3,590` (`35.1%`) | `~5,180` (`50.6%`) | **预期第一交叉区**：`GSQ-RCO` 在 `128K` 仍保有比 `UD-IQ4_XS` 满血 `16K` 更多的热槽位！ |
| **`224K` (`int8`)** | `~4.65 GiB` | `~3.73 GiB` | `~2,340` (`22.9%`) | `~3,380` (`33.0%`) | `UD-IQ4_XS` 跌破 25% 专家驻留，PCIe 冷专家流式比例显著上升 |
| **`256K` (`k8v4`)** | `~4.13 GiB` | `~4.25 GiB` | `~2,670` (`26.1%`) | `~3,850` (`37.6%`) | `k8v4` 比 `int8` 省 `~1.18 GiB` 显存，抬高 256K 驻留底线 |
| **`384K` (`k8v4`)** | `~6.19 GiB` | `~2.19 GiB` | `~1,375` (`13.4%`) | `~1,985` (`19.4%`) | **极限高压区**：检验自适应换入 (`adaptive swaps`) 与 `GSQ-RCO` 单专家体积小 31% 的 PCIe 传输优势 |
| **`480K` (`k8v4`)** | `~7.73 GiB` | `~0.65 GiB` | 触及 `cache_floor_slots` | `~580+` 槽 + 更低 PCIe 字节量 | 检验 `512K` 配置极限可用水位与 `3/3` Needle 保真度 |

> **64 GB 物理内存安全护栏**：在 `224K–480K` 超长上下文测试中，`GSQ-RCO` 统一使用 `--ple-io direct`（`gsq-lowram` 与 `gsq-512k` 预设已内置），释放 `20.27 GiB` `Q8_0` Engram 锁页内存，使 `11.28 GiB` 常驻 RAM 专家 + 分块预填充缓冲 + OS 页缓存在 64 GB DDR5 下保持 `> 28 GiB` 充裕余量，杜绝 ZRAM 抖动干扰跑分。

## 5. 本地 Agent 标准执行手册与门禁判据

### 5.1 步骤一：双仓拉取 `iter/v11`

```bash
cd /home/doot/repo/basalt-ada
git fetch origin && git checkout iter/v11 && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v11 && git -C Basalt-Ada pull --ff-only
```

### 5.2 步骤二：Phase 0 前置摸底（在现有 `build-v10-gsq` 上提前测试 `iter/v10` vs `iter/v10-gsq` 超长上下文基线）

在编译或切入 `v11` 全套评测前，利用已编译好的 `Basalt-Ada/build-v10-gsq/` 先执行 **Phase 0**（支持与后续 Stage 0–4 共用同一 `--workdir` 汇总进同一份报告）：

```bash
nvidia-smi   # 确认空闲显存 >= 11,000 MiB
WORK_P0="/tmp/basalt-iter11-full-$(date +%Y%m%d-%H%M%S)"
./tests/test-iter11.sh --phase0-only --baseline-build v10-gsq --workdir "$WORK_P0" --runner agent
```

### 5.3 步骤三：编译隔离的 `Basalt-Ada/build-v11/`（含全部 29 个构建目标）

```bash
./build-basalt.sh v11 --testing
```

- **编译预期**：得益于 Commit 2 (`0039`) 的 `dm_experts_gu/down` 解耦与 TU 拆分，`dec_moe_peer_*.cu` 编译时间相比 `v10-gsq` 大幅缩短，`Basalt-Ada/build-v11/` 产出全部 5 个可执行文件与 24 个测试/Parity 二进制。

### 5.4 步骤四：执行 `iter/v11` 全量门禁、Commit-4 消融与 `64K–480K` 交叉评测

```bash
./tests/test-iter11.sh \
  --skip-phase0 \
  --workdir "$WORK_P0" \
  --gguf /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --runner agent
```

### 5.5 验收判据与 Commit 4 (`hc8_up_q8_kernel`) 保留/回退决策准则

1. **零精度妥协硬门禁（必须 100% 通过）**：
   - Stage 0 全部 9 套 JSON 配置校验与 4 组 Python 单元测试（`test_convert`、`test_call_in_thinking`、`test_responses`、`bench-longctx.py --self-test`）全绿。
   - Stage 1 全部 **27+ 项** 门禁退出码均为 `0`，其中：
     - `hc8_parity --bench` 必须输出 `read 2048x256 inline q8_1 vs native_quantize_q8_1: bitwise`。
     - `dec_moe_parity <GSQ_GGUF> 0..39` 必须全 40 层 `all bitwise equal`；`--bench` 中 Layer 1 (`IQ1_M / IQ2_XXS`) 的 `glue` 耗时应从 `iter/v10-gsq` 的 `172.15 us` 显著下降并快于 `route+grouped`。
2. **Commit 4 (`BASALT_HC8_ATTN_Q8=1` vs `0`) 实测门禁准则**：
   - 对比 Stage 1 `hc8_parity --bench` 的 `cold+q8 sep vs fused` / `warm+q8 sep vs fused` 以及 Stage 2 `UD-IQ4_XS` 在 `BASALT_HC8_ATTN_Q8=1` 与 `BASALT_HC8_ATTN_Q8=0` 下的热态 `tg conv / struct / prose`：
   - **保留为默认（`default 1`）条件**：`hc8_parity` 逐比特通过，且 `BASALT_HC8_ATTN_Q8=1` 在 `basalt-bench` 热态 `conv / struct / prose` 三项均无退化（整体持平或正向提升 `>= +0.5% ~ +3%`）。
   - **安全降级预案**：万一实测在 `sm_89` 特定窗口宽度下出现净负收益，仅需将 `common.hpp` 中 `hc8_inline_q8_enabled()` 默认值改为 `false`（或回退 Commit `0041`），其余 4 笔提交完全正交独立。
3. **超长上下文（`64K -> 480K`）分析产出要求**：
   - 自动生成的 `docs/basalt_ada_test_results_iteration11.md` 需完整包含 Phase 0（`v10-gsq`）与 Stage 4（`v11`）在 `64K / 128K / 224K (int8)` 与 `128K / 256K / 384K / 480K (k8v4)` 下的 **实际存活显存槽位 (`init -> live`)、专家热命中率、Decode `tok/s`、自适应换入次数与 `3/3` Sentinel 召回率**，明确标定 `GSQ-RCO-IQ3_XXS` 反超 `UD-IQ4_XS` 的实测上下文交叉点。
