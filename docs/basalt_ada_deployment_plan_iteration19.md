# Basalt-Ada RTX 4070 12GB 解锁双倍算力部署与研发规划（Iteration 19：双常量隔离与双槽 16 行 DFlash2 并发解码）

## 1. 迭代背景与核心架构决策

在 `iter/v18`（引擎仓基线 `ee303709d516`，含 Patch `0032` 异步归还期推迟 `adapt_fast` 消除拷贝引擎排队抖动与 `BASALT_ASYNC_LOAN_RETURN` 开关；脚本仓基线 `a7d332d3de8d`）完成 5 层 `DFlash2` 单流投机解码与双倍 Tensor Core 算力适配后，单流 `512K` 解码吞吐已达结构化代码 `515.0 tok/s`（`dl = 6.90`，接受率 `93.5%`）、日常对话 `266.0 tok/s`（`dl = 3.26`，接受率 `57.4%`）、散文思考 `227.8 tok/s`（`dl = 2.61`，接受率 `45.3%`）；但双并发预设（`qwen4-gsq-dual.json` / `qwen4-iq4-dual.json` / `qwen4-q5-dual.json`，`"parallel": 2`）此前仍受限于 `qfn_run.cpp` 中 `o.batch <= 1` 的门控，只能回退至单层 `MTP v2`（历史双流总吞吐 `256.4 tok/s`，在 `8` 行总窗口内由两槽竞争 `5 + 3` 或 `4 + 4` 配额）。

针对解锁双倍 `FP16 / BF16 / TF32` Tensor Core 算力（实测 200W 稳态 `BF16 -> FP32` 持续吞吐 **`89.82 TFLOPS`**、`FP16 -> FP32` **`86.04 TFLOPS`**、`11,901 MHz` GDDR6X 有效带宽天花板 **`548 GB/s`**）的 `RTX 4070 12 GB`（`sm_89`，46 SMs）工作站，`iter/v19` 在 `iter/v18` 最新基线上正式落地“双常量物理隔离 + 双槽 `2 x 8 = 16` 行 `DFlash2` 融合并发解码”方案：

1. **双并发是释放双倍 Tensor Core 算力的最佳甜点**：单流将窗口从 `8` 线性拉宽至 `16` 受制于草稿链第 `8..15` 步的指数接受衰减（常规对话边际接受增量 `< 0.35` token，却使单窗口 CPU 未命中专家并集膨胀 `+55% ~ +75%`）；而双并发下两个独立槽各自维持高命中率的前 `7` 个 `DFlash2` 草稿（各 `1 + 7 = 8` 行，共 `16` 行），在主干 `Verifier` 与 5 层 `DFlash2` 草稿器中**仅读取一次权重即可同时推进两条独立会话**，`89.82 TFLOPS` Tensor Core 使 `16` 行矩阵乘耗时几乎与 `8` 行持平。

2. **双常量物理隔离（单流零回退铁律）**：

   * `kVerifyMaxT = 8`：严格锁定所有单流（`o.batch <= 1`）竞技场尺寸、单流 CUDA Graph 捕获表 `exec_[1..8]` 与全部 CUDA 设备核编译期寄存器及共享内存布局，确保单流 `256K / 512K / 1M` 预设 **零字节显存增量、零栈帧膨胀（`sm_89 <= 384 B`）、零延迟回退**。

   * `kBatchVerifyMaxT = 16`：仅在 `o.dflash2 && o.batch == 2 && n_expert_used <= 8`（`Qwen4-35B-A3B` 为 `16 * 8 = 128 <= kDmCap`）时由 `verify_window_max_t(o, n_expert_used)` 激活，使 `load/cache_size.cpp` 预留规划与 `Verifier::init` 实占竞技场字节级一致（仅 `+15.6 MiB`），全部 12 份生产 JSON 配置文件保持 **零改动**。

## 2. 四大补丁架构拆解与实证提交记录

`iter/v19` 基于 `iter/v18`（`ee303709d516`，含 `0001..0032`）构建，由三个主干功能提交（`0033`、`0034`、`0035`）与一个实测收口修复提交（`0036`）共四枚语义化自包含提交组成（连同 `0001..0032` 共 **36** 枚纯文本补丁，从分叉锚点 `620095845f86` 全量 `git am --3way` 重放实测 **`REPLAY_DIFF_BYTES = 0`**）：

| 补丁编号 | 提交哈希（`Basalt-Ada`） | 模块范围 | 核心实现要点 | 显存与性能影响 |
| :--- | :--- | :--- | :--- | :--- |
| `0033` | `cc77873ddbe7` | 多存储区 `QfnDflash2` 与 16 行批量草稿 | `n_stores = batch + 1`（槽 `0`、槽 `1` + 提示词专用 `main_store = 2`），每存储区独立 `2048` 滑窗 FP16 KV 环与 `1,024` 项动态词表 `Dflash2CtxRows`；实现 `copy_store`、`commit_verify_segs`、`draft_batch(count=2)` 16 行 `wgemm` 批量草稿与双槽贪心 CUDA Graph 捕获；单卡 `o.batch <= 2` 自动启用 `DFlash2` | 单流 `+0 B`；双槽 `--batch 2` 仅增 `+20.16 MiB` KV 环 |
| `0034` | `b4a1c2b10f3f` | `Verifier` 双常量隔离与两拍无损宿主切片 | 引入 `kBatchVerifyMaxT = 16`，单流图固定 `1..8`；修复 `d_qrows_ / h_qseg_` 为 `2 * kQsaSegMaxRows`（32 项）消除 `R > 8` 段表越界；`hc_fused`、`fused_gr`、`dense_tc`、`native_mmvq`、`native_bf16`、`q6k/q5k/q80_vhead` 在宿主启动器按 `[0, 8) + [8, n)` 两拍流序切片（设备核零重模板化，`0 B` 栈帧变化）；`expert_dispatch` 支持 `16` 行并在同专家命中 `> 8` 时自动拆分为多个 `MAXT=8` CPU 作业块而不重复发起 NVMe 读取；启动预热批量图 | 单流 `+0 B`；双槽竞技场 `+15.6 MiB`，`sm_89` 栈帧保持 `280 B <= 384 B` |
| `0035` | `b3f7eaa0bcda` | `Serve` 双槽生命周期、`batch_round` 配额与重叠预填充隔离 | `batch_round.cpp` 将双槽 `slot_cap_by_n` 升级为 `std::max(5, cap / n_act)`（`MTP` 保持 `5`，双槽 `DFlash2` 解锁每槽完整 `8` 行）；`QfnSlotSession` 配备每槽独立在线校准 `DraftPolicy`、`commit_verify_segs` 与 `commit_slots_begin` 双流并发重叠；接驳 `admit_draft`、`copy_to_slot`、`copy_from_slot`、`slot_draft_in/out/keep`、`solo_draft_back`；`ov_active` 后台预填充启用延迟草稿提交并在主线程窗口间隙安全落盘；新增离线 C++20 单元测试 `dual_dflash2_plan_test` | 解锁完整 `8 + 8 = 16` 行双流并发投机解码，重叠预填充支持安全接入 |
| `0036` | `c60f47a2b09c` | 实测缺陷闭环：独立 `draft_stream_`、`ov_active` 图捕获门控、多槽 `DraftPolicy` 与 `1..16` 图预热 | 为 `QfnDflash2` 分配独立高优先级非阻塞 `draft_stream_`（彻底隔离于 `Prefill::run` 的 `main_stream`），根治首测空流 MMVQ 崩溃与 `ov_active` 多线程图捕获竞争崩溃；在 `defer_prefill_commit_` 期间仅跳过新图捕获、保留已捕获图回放；`draft_batch` 统一采用贪心草稿温度 `0.0f` 匹配单流并保住双槽 CUDA Graph；多槽窗口（`n > 1`）改用 `observe_chances()`、单槽窗口仅馈入纯净验证+提交+草稿耗时消除过度投机；默认启动预热全部 `1..16` 批量图（`~25 ms`） | 根治 2 处崩溃，消除 `+40%` 冗余草稿，双槽 `batch_identity` 提速 `+15%~+21%`，`conv+conv` 提速 `+20%` |

## 3. 关键边界条件与工程风险闭环

1. **QSA 分段提交表 `d_qsegs_` 越界消除（Patch 0034）**：`qsa_seg.hpp` 中 `kQsaSegMaxRows = 16` 且 `d_qsegs_ = d_qrows_ + 16`，而 `capture_commit_batch` 令 `qc.n_seg = R`（最大 `16`）。原先 `h_qseg_ / d_qrows_` 仅分配 `16 + 8 = 24` 项，在 `R > 8` 时设备读取 `d_qsegs_[8..15]` 将发生越界。现统一扩容至 `2 * kQsaSegMaxRows = 32` 项（仅 `+256 B`），彻底根除越界风险。

2. **后台重叠预填充 `ov_active` 多线程流安全（Patch 0033 & Patch 0035）**：当一个槽正在解码、另一新请求在后台侧线程执行长提示词 `Prefill::run` 时，`QfnDflash2::set_defer_prefill_commit(true)` 阻止侧线程触碰 `dflash2` 的 CUDA 流与暂存区，仅记录待提交的 `(p0, T, prompt_end)`，再由主服务线程在两次批量验证窗口之间的 `sp.on_chunk` 回调内调用 `flush_deferred_prefill` 完成 `main_store` 提交。

3. **非对称槽接受率隔离（Patch 0035）**：当槽 0 输出高命中结构化代码（`T = 8`）、槽 1 输出低命中散文推理（`T = 2..4`）时，每个 `QfnSlotSession` 持有独立的在线校准 `DraftPolicy` 实例，各自根据本槽实测接受率与窗口耗时独立伸缩请求行数（如合成 `8 + 3 = 11` 行窗口），高命中槽不会被低命中槽拖累，低命中槽亦不浪费 CPU 专家预算。

4. **同专家跨槽高频命中 `> 8` 行防溢出（Patch 0034）**：在 `16` 行窗口（`128` 路由项）下，原生 GPU 分组专家核（`dec_moe_glue`、`gu2::pair`、`native_down_sub8_kernel`）天然支持 `e1 - e0 > 8`；CPU 专家池侧当单专家命中满 `MAXT = 8` 行时自动切分新 `ExpertJobMulti` 块，且 `DirectDecode` SSD 通道通过单链表 `ssd_next_job` 复用同一次 NVMe 读取结果，零越界、零重复 I/O。

5. **无缝继承 `iter/v18` Patch `0032` 异步借用归还防抖动修复**：在 `iter/v19` 的 `1..16` 行分段批量验证路径中，`batch_dm_ == true` 使 `Verifier::loan_cpu_misses(R)` 全程生效，长提示词预填充后的异步槽位归还（`loan_return_`）与 `next_batch_window()` 中 `!loan_return_.state.active()` 对 `adapt_fast` 的推迟门控直接协同生效，避免双槽首轮并发解码出现 H2D 拷贝引擎排队停顿。

6. **双槽 `12 GB` 显存水位核算（`gsq-dual` / `iq4-dual` / `q5-dual`）**：`--batch 2` 下新增显存仅为 `DFlash2` 双槽+主存储 KV 环 `+20.16 MiB` + `Verifier` 16 行竞技场增量 `+15.6 MiB` + 批量图增量约 `+16 MiB`（合计约 **`+52 MiB`**），自动从 `cache_size.cpp` 动态探测的专家缓存池中平滑扣除约 `38` 个专家槽位（占总缓存 `< 1.8%`），无需修改任何预设参数。

## 4. 离线验证结果与双并发预期收益包线

### 4.1 已通过的离线门禁（Stage 0 & C++20 严格编译审计）

* **全量 C++20 `-Wall -Wextra -Werror` 严格语法与类型检查**：在变基到 `iter/v18`（`ee303709d516`）后，Patch 0033（6 个编译单元）、Patch 0034（14 个编译单元）、Patch 0035（9 个编译单元）共 **29 个编译单元全部零警告通过**。

* **双槽规划与隔离单元测试 `dual_dflash2_plan_test`**：实机编译运行通过，覆盖 `verify_window_max_t` 双常量路由、`batch_fair_shares` / `batch_groups` `8 + 8 -> 16` 与 `8 + 3 -> 11` 打包、`Dflash2CtxRows` 三存储区拷贝与词表零串扰、双槽独立 `DraftPolicy` 非对称收敛。

* **36 补丁 `git am --3way` 全量重放与配置不变量审计**：从分叉锚点 `620095845f86` 顺序执行 `git am --3way patch/0001..0036-*.patch` 与 `iter/v19` HEAD（`c60f47a2b09c`）二进制差异为 **`0 bytes`**；12 份 JSON 预设 `0` 字节改动；Stage 0–3 全量验收（含完整结果账本 [basalt_ada_test_results_iteration19.md](./basalt_ada_test_results_iteration19.md) 与缺陷闭环报告 [basalt_ada_implementation_report_iteration19.md](./basalt_ada_implementation_report_iteration19.md)）全部通过。

### 4.2 RTX 4070（解锁 2x Tensor Core + 11,901 MHz GDDR6X）双并发预期吞吐

| 负载组合（`qwen4-gsq-dual`，`parallel = 2`，`2 x 256K` INT8 KV） | 历史 `MTP v2` 双流总吞吐 | `iter/v19` 双槽 `DFlash2` 预期单窗口行数 | `iter/v19` 预期双流总吞吐 | 相对 `MTP v2` 提升幅度 |
| :--- | :--- | :--- | :--- | :--- |
| 双流结构化代码 / JSON 生成 | `~290 - 310 tok/s` | `14.5 - 16.0` 行 | **`680 - 780 tok/s`** | **`+125% ~ +155%`** |
| 双流常规多轮技术对话 | `256.4 tok/s` | `8.5 - 11.5` 行 | **`380 - 450 tok/s`** | **`+48% ~ +75%`** |
| 混合负载（槽 0 代码 + 槽 1 思考推理） | `~245 tok/s` | `10.0 - 12.5` 行 | **`430 - 520 tok/s`** | **`+75% ~ +110%`** |
| 单流回退 / 单活跃槽运行（`count = 1`） | `211.2 tok/s` | `1..8` 行（单存储整图） | **与 `iter/v18` 单流持平（零回退）** | **单流较 MTP `+26% ~ +144%`** |

## 5. 工作站实机构建与四阶段验收 SOP

`tests/test-iter19.sh` 已与 `tests/test-iter18.sh` 完全统一参数风格（无需额外环境变量），自动依次执行 Stage 0（12 配置 + 36 补丁 + Python 离线测试）、Stage 1（`dual_dflash2_plan_test` + CUDA 对齐 + `cuobjdump <= 384 B` 栈帧审计）、Stage 2（`tools/batch_identity.py` 双槽 `BATCH IDENTICAL` 贪心逐位等价与 `MTP v2` vs `16 行 DFlash2` 同槽位并发加速比 + `basalt-bench` 单流 `512K` 零回退对照）及 Stage 3（`run-qwen4.sh gsq-dual / iq4-dual / q5-dual` 双流并发矩阵、`ov_active` `27K` 重叠预填充压测、`/v1/vram` 互斥门控、`/v1/trim` 与独立 `SLEEP -> WAKE` 双槽恢复生命周期），并汇总生成 `docs/basalt_ada_test_results_iteration19.md`：

```bash
# 1. 拉取并切换双仓库至 iter/v19，编译含 dual_dflash2_plan_test 与双槽 16 行引擎的 sm_89 发行二进制
cd /path/to/basalt-ada-4070-scripts
git fetch origin && git checkout iter/v19 && git pull --ff-only origin iter/v19
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v19 && git -C Basalt-Ada pull --ff-only origin iter/v19
./build-basalt.sh v19 --testing

# 2. 一键运行完整四阶段验收套件（自动对比 build-v18 基线并生成 docs/basalt_ada_test_results_iteration19.md）
./tests/test-iter19.sh

# （可选）快速端到端验证模式（-r 1，聚焦 GSQ-RCO 双并发逐位等价、吞吐矩阵与 ov_active 重叠预填充）
./tests/test-iter19.sh --quick
```