# Basalt-Ada Iteration 10 架构演进、原子提交映射与本地 Agent 实施手册

## 1. 背景与收口范围

在 Iteration 9（`iter/v9@495ff3f9daf0`）完成 30 层 GDN `2048` 维解码融合递推（`gdnf=3`）与 6 套正交 v2 JSON 配置矩阵后，Iteration 10（`iter/v10@56faff009`）在不引入任何有损投机（全程 `relaxed-drafting = 0.0` 严格无损）的前提下，完成了**上游双源优化吸收 + 本地 `sm_89` 算子深挖**的 17 个独立原子提交栈：

1. **完整同步 `KurrynDev13/Basalt-Ada` 最新 8 个上游提交（`d23c626de..df306e3b7`）**：
   - `DFlash2` 5 层草稿 CUDA Graph（`#1488`）、`commit_stream_` 按层事件重叠（`#1490`）、双缓冲流水化 FP16 滑窗注意力加载与掩码缓存，并与本机 `Q6_K` / `q80p` `Listed`（`42,304` 行）草稿头及会话隔离逻辑无损融合。
   - `PLE` 读取移出解码互斥锁、批量 `prefetch_batch` + `--ple-io auto` 自适应内存判定（`9950X + 64 GB DDR5` 下智能判定锁页或 NVMe 直读）。
   - `Zen 5 AVX-512 / AVX-VNNI` MoE IQ 专家内核与 `v2` 融合 IQ 预填充、语法守卫草稿剪枝（`refine_drafts`）、系统提示词共享 KV 前缀与 `--loop` 侧挂支持。
2. **定向移植上游 `jesdga95/basalt` 5 组核心优化（`efb805eca..4127a18b8`）**：
   - **单卡长上下文预填充块上限抬升至 `65,536`（`efb805eca`）**：当冷专家从主机 RAM 流式提供时，单次预填充块上限从 `8,192` 提升至 `65,536`（按空闲 VRAM 自适应落于 `16K~32K`），减少 8x 专家权重重复扫描。
   - **会话缓存前缀共享保留与 `--conversation-cache-eviction value` 价值淘汰（`c38f9a861..93b771936`）**：多分支 Coding Agent / Hermes Agent 会话切换时保留共享系统提示词前缀的暂存条目，并按“重算预填充节省代价”而非 LRU 年龄淘汰内存/槽位缓存（已默认写入全部 6 套 `configs/qwen4-*.json`，旧版 `build-v9` 通过 `flag_refused` 自动平滑跳过）。
   - **分段 GDN 递推零寄存器溢出拆分与 `parallel=2` 批验证融合（`eac51101f..c30952dd0`）**：将 `seg_kernel` 拆分为 `seg_conv_kernel` + `sm_80+` 零局部内存溢出的 `rec_split_seg_kernel`，并在 `Verifier` `batch_rec_`（`hermes` / `q5-dual` 双槽位并发）中打通 `dec_gdn_gates` + 侧流 `z` 并发 + `dec_gdn_rec_seg_split`。
   - **`DFlash2` BF16 算子尾融合、直接预填充 Tap GEMM 与 `PdlScope`（`9a6cdb179`）**：融合 `dyn_conv2_bf16`、`swiglu_bf16` 与 `gqa_window_attn` `out16` 尾写，省去每轮草稿 **30 次** 独立 `wgemm::pack` 启动与 3 块临时显存缓冲。
   - **单流验证窗口 `DFlash2` 提交与 `LM Head` 并行重叠（`4127a18b8`）**：在 `Verifier` 图内第 40 层结束后、`head()` 前记录外部事件 `df_taps_ev_`（兼容 `DEC_MOE` 单图架构），图发射后立即在 `commit_stream_` 并发执行全部 `T` 行 `fc_` + 5 层 `K/V` 提交，将 `DFlash2` 提交彻底移出解码关键路径，并通过 `commit_n_ = T` + `cells_apart` 杜绝拒绝尾行写后写竞态。
3. **重构 `hc8_gr.cu` 三阶段共享内存分块超连接读取（`56faff009`）**：
   - 针对 `Qwen4-35B-A3B`（`N=2048, HC=4, D=8192, LR=256`）每窗调用 **81 次** `hc8_gr_read_multi` 的热点，消除原 `hc8_down` 相邻线程跨 128 字节非合并读取 `R_out` 导致的 8 倍 L2 扇区放大：
     - `hc8_norm_kernel`：寄存器驻留一次读取 `R`，合并写出 `R_out` 与预归一化激活 `xn_scratch`。
     - `hc8_down_kernel`：`4 warps / CTA`（`N=2048` 下 `65` 个 CTA，`16 KiB` 共享内存支持每 SM 驻留 3 个 CTA，在 46 SM 上单波次全驻留），每分块预取 128B 合并 INT8 权重并协同搬运 `512` 维 `float4` 零 Bank 冲突共享内存分块。
     - `hc8_up_kernel`：保持 `256` 个 CTA（`8 cols / CTA`，46 SM 波次均衡率 `92.8%`），复用 L2 热态 `xn_scratch` 并通过共享内存合并写出 `mixed[t][d0..d0+7]`。

## 2. 内层仓库 `Basalt-Ada` 17 个原子提交与 `git bisect` 定位表

所有提交均直接锚定在 `iter/v9`（`495ff3f9daf0`）之上，每笔提交独立可编译、职责单一，支持 `git bisect start iter/v10 iter/v9` 精确到单点修改：

| 序号 | Commit SHA | 提交标题 | 关键修改范围 | 若二分定位至此提交的典型排查方向 |
| :---: | :--- | :--- | :--- | :--- |
| 01 | `d23c626de` | `core: connect ExpertTier view to RAM guard, kick copy streams, fix partial reclaim` | `expert_source.cpp`, `expert_tier.hpp` | 主机 RAM 守卫触发时的专家层部分回收与拷贝流唤醒 |
| 02 | `00ed39db6` | `qwen4exp: fix WDDM elastic KV over-shrink and allow DraftCumAdapt upward threshold clamp` | `draft_cum.hpp`, `qfn_kv.cpp` | MTP 累积接受阈值自适应上调范围 |
| 03 | `84c3422ae` | `qwen4exp: DFlash2 mask cache, CUDA graphs, commit overlap, and pipelined FP16 GQA loads` | `dflash2.{hpp,cpp}`, `gqa_decode_attn.cu` | `DFlash2` 逐层 CUDA Graph 捕获（首轮满宽热身后第 2 轮捕获）或 `Listed` 草稿头兼容 |
| 04 | `e864cda17` | `ngram, qwen4exp: move PLE reads off decode mutex, batch prefetch/advise, and add --ple-io auto` | `ngram_table.cpp`, `ple_io.hpp`, `execution.cpp` | `--ple-io auto` 判定阈值或批量 PLE 预取 |
| 05 | `21fd52016` | `core, qwen4exp: NVML WDDM VRAM, startup settle, RAM reclaim, and accurate post-cache accounting` | `resident_plan.cpp`, `native_head.cpp` | 启动阶段显存结算与 `expert cache` 槽位数微调 |
| 06 | `dd0b8cc9f` | `kernels, qwen4exp: AVX-512/AVX-VNNI MoE IQ kernels and v2 fused IQ prefill` | `iq_avx2.cpp`, `iq_avx512.cpp`, `expert_fused.cpp` | CPU 溢出冷专家 AVX-512 内核（运行 `iq1_avx2_test` 验证） |
| 07 | `f7d1489a3` | `program, qwen4exp: grammar draft pruning, expf decode gates, and shared system-prompt KV prefix` | `decode_loop.hpp`, `grammar_guard.cpp`, `qfn_decode.cpp` | 结构化 JSON Schema 语法草稿剪枝（运行 `grammar_guard_test` 验证） |
| 08 | `df306e3b7` | `qwen4exp: add opt-in Looped-Qwen4-35B-A3B sidecar support (--loop)` | `loop_adapter.{hpp,cu}`, `record.cpp` | 未传 `--loop` 时 `la.loaded() == false` 零开销旁路 |
| 09 | `efb805eca` | `qwen4exp: lift single-card prefill auto chunk ceiling to 65536 when experts stream from RAM` | `resident_plan.cpp`, `options.cpp` | 超长提示词（`>= 16K`）预填充自动分块大小与临时显存借用 |
| 10 | `c38f9a861` | `serve: keep a parked conversation that only shares a request's start` | `conversation_cache.hpp` | 前缀分支请求命中会话缓存时的原条目保留 |
| 11 | `bf599e5e3` | `serve: a parked conversation is evicted by what reusing it saves, not by age` | `conversation_cache.hpp`, `flags.cpp` | `--conversation-cache-eviction value` 内存缓存淘汰排序 |
| 12 | `93b771936` | `serve: the value policy sheds the least valuable idle slot park, not the oldest` | `conversation_cache.hpp`, `slot_cache` | `parallel=2` 空闲槽位驻留缓存的价值淘汰 |
| 13 | `eac51101f` | `kernels gdn: split segmented recurrence into seg_conv_kernel and zero-spill rec_split_seg_kernel on sm_80+` | `gdn_window.cu`, `gdn_seg_split_parity.cpp` | 分段 GDN 卷积与递推算子（运行 `gdn_seg_split_parity` 验证） |
| 14 | `c30952dd0` | `qwen4exp: enable fused segmented GDN recurrence and side-stream z overlap in batch verify windows` | `batch_sessions.cpp`, `record_gdn.cpp` | `parallel=2`（`hermes` / `q5-dual`）双并发批验证窗口 GDN 路径 |
| 15 | `9a6cdb179` | `qwen4exp dflash2: fuse dyn_conv2/swiglu/merge BF16 tails, direct prefill tap GEMM, and PdlScope` | `dense_ops.{hpp,cu}`, `dflash2.cpp` | `DFlash2` BF16 融合尾写（运行 `dense_ops_parity` 验证） |
| 16 | `4127a18b8` | `qwen4exp dflash2: overlap solo window KV commit beside LM head projection` | `verify.hpp`, `record.cpp`, `execution.cpp`, `dflash2.cpp`, `qfn_decode.cpp` | 单流解码 `df_taps_ev_` 事件触发与 `commit_verify_early` 流间同步 |
| 17 | `56faff009` | `qwen4exp hc8: 3-stage shared-memory tiled hc8_norm + hc8_down + 256-CTA hc8_up` | `hc8_gr.cu`, `fused_gr.{hpp,cu}`, `gr.cu`, `hc8_parity.cpp` | 81 次/窗超连接读取精度与带宽（运行 `hc8_parity --bench` 验证） |

## 3. 面向本地 Agent 的标准实施与验证规程（Agent Execution Playbook）

本节专为在本地工作站（`/home/doot/repo/basalt-ada`）上自动执行构建、门禁校验、A/B 实测与故障二分的 Coding Agent（如 `agy`、Claude Code、Codex 等）编写。Agent 执行任务时**必须严格按以下阶段顺序执行，不得跳步**。

### 3.1 阶段一：环境与安全红线预检（Pre-Flight Check）

在拉取代码或启动编译/测试前，Agent 必须先运行以下只读检查命令：

```bash
cd /home/doot/repo/basalt-ada

# 1. 检查工作区是否有未提交改动、当前分支状态，以及 build-v9 基线是否存在
git status -sb
git -C Basalt-Ada status -sb
ls -lh Basalt-Ada/build-v9/basalt Basalt-Ada/build-v9/basalt-bench

# 2. 检查 GPU 空闲显存（跑 Stage 1..3 前空闲显存必须 >= 11,000 MiB）与当前是否有推理进程占用
nvidia-smi --query-gpu=name,clocks.max.mem,power.limit,memory.used,memory.free --format=csv
pgrep -af "basalt|strata" || true
```

**Agent 强制红线**：
1. 若 `memory.free < 11000 MiB` 或存在用户正在使用的 `basalt` / `strata` 服务进程，**严禁擅自 `kill` 外部进程**——应先完成不占大显存的**代码同步与 `./build-basalt.sh v10 --testing` 编译**，随后向用户汇报并请求释放显存后再运行 `./tests/test-iter10.sh --runner agent`。
2. 严禁修改 `/mnt/storage/doot/models/` 下的模型文件，严禁调整 GPU 功耗墙或显存频率，严禁修改 `Basalt-Ada/CMakeLists.txt` 的二进制输出路径，严禁添加 `--relaxed-drafting`。

### 3.2 阶段二：双仓库同步检出 `iter/v10` 并校验提交锚点

外层配置仓库与内层 `Basalt-Ada` 仓库必须 1:1 对齐在 `iter/v10` 分支：

```bash
cd /home/doot/repo/basalt-ada

# 1. 同步外层仓库到 iter/v10
git fetch origin
git checkout iter/v10
git pull --ff-only origin iter/v10

# 2. 同步内层引擎仓库到 iter/v10，并确认 iter/v9 祖先关系完好（保证可 bisect）
git -C Basalt-Ada fetch origin
git -C Basalt-Ada checkout iter/v10
git -C Basalt-Ada pull --ff-only origin iter/v10
git -C Basalt-Ada merge-base --is-ancestor 495ff3f9daf0 HEAD && echo "ANCESTOR_OK"
git -C Basalt-Ada log --oneline 495ff3f9daf0..HEAD
```

判定条件：输出 `ANCESTOR_OK` 且 `495ff3f9daf0..HEAD` 恰好列出上述 17 个原子提交（栈顶为 `56faff009`）。

### 3.3 阶段三：隔离编译 `Basalt-Ada/build-v10/`（含全部 20 个门禁测试目标）

```bash
cd /home/doot/repo/basalt-ada
./build-basalt.sh v10 --testing
```

**Agent 编译核验项**：
- 命令退出码必须为 `0`，末尾输出 `[build-basalt] Ready: .../Basalt-Ada/build-v10/{basalt,basalt-bench,basalt-probe,basalt-vision,basalt-device}`，且 `basalt-device --selftest` 自检通过。
- `Basalt-Ada/build-v9/` 原有二进制保持原封不动，可供稍后 A/B 同场对比。

### 3.4 阶段四：运行确定性全栈门禁与 `v9` vs `v10` A/B 实测

编译通过且确认空闲显存 `>= 11,000 MiB` 后，Agent 必须显式携带 `--runner agent` 执行一键测试套件：

```bash
cd /home/doot/repo/basalt-ada

# 完整标准对标（推荐交付使用：Stage 0 配置强校验 + Stage 1 22项算子门禁 + Stage 2 热冷双轮 basalt-bench + Stage 3 ~11K C++20 服务实测）
./tests/test-iter10.sh --runner agent
```

若用户在调试中途仅要求快速冒烟验证，可使用：
- 仅跑 Stage 0 + Stage 1 全部 22 项算子/单测门禁（耗时约 25 秒）：`./tests/test-iter10.sh --runner agent --skip-bench --skip-http`
- 单轮快速全流程冒烟（`-r 1` + 仅 `T=0.6`）：`./tests/test-iter10.sh --runner agent --quick`
- 从已有 `/tmp/basalt-iter10-results-*` 目录重新生成 Markdown 报告（零 GPU 消耗）：`./tests/test-iter10.sh --runner agent --reparse /tmp/basalt-iter10-results-<STAMP>`

### 3.5 阶段五：Agent 量化验收门禁准则（Pass / Fail Gate Criteria）

Agent 读取自动生成的 `docs/basalt_ada_test_results_iteration10.md` 后，必须逐条核对以下硬指标：

1. **Stage 0 配置校验**：6 套 `configs/qwen4-*.json` 全部 `OK`，`--conversation-cache-eviction` 识别正常，`lossy` 参数为零。
2. **Stage 1 22 项算子与单测门禁**：
   - 全部 22 项退出码必须为 **`PASS (0)`**。
   - 重点核查 `hc8_parity --bench` 的 `N=2048, HC=4, LR=256` 表：`read 2048x256 token/column & null-xn independence: bitwise`，且 `T=8` 冷 L2 耗时从 Iter 9 的 `90.17 us` 大幅下降（目标区间 `18 ~ 38 us`）。
   - 重点核查 `gdn_seg_split_parity`（`gdn_seg_split_parity: ok`）、`dense_ops_parity`（`0 failed`）、`conversation_cache_test`（`15337 checks passed`）与 `dec_moe_parity_{iq4,q5}`（`0 mismatches`）。
3. **Stage 2 `basalt-bench`（`build-v9` vs `build-v10`, `seed=42`）**：
   - 所有行 `Lossy 标志` 必须为 `` `none` ``，`DFlash2 草稿头` 必须为 `` `listed` ``。
   - `v10` 的 `ms/win`（尤其 `T=4, 6, 8` 列）与 `tg conv / tg struct / tg prose` 吞吐率相对同场 `v9` 基线取得净正向提升，且草稿接受率 `acc%` 无异常跌落（波动在 `±1.5%` 以内）。
4. **Stage 3 真实 ~11K `<think>` + C++20 服务实测**：
   - `UD-IQ4_XS` 与 `UD-Q5_K_XL` 在 `T=0.6` 与 `T=1.0` 下均正常返回完整推理与代码，无流超时、无 CUDA 错误，`MemAvailable` 安全高于 `6.0 GiB`。

### 3.6 阶段六：异常自动 `git bisect` 二分排障与无损回滚规程

若 Stage 1..3 中**任一环节出现编译报错、算子 Parity 失败或吞吐异常回退**，Agent 无需猜测，直接按以下无损隔离流程执行自动 `git bisect`（使用独立临时构建目录 `build-bisect` 并加 `--no-activate --allow-mismatch`，绝不污染 `build-v9`、`build-v10` 或 `bin/`）：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada

# 1. 启动从 iter/v10 (坏/待查) 到 iter/v9 (已知好: 495ff3f9daf0) 的二分（最多仅需 ~4 步编译！）
git bisect start iter/v10 495ff3f9daf0

# 2. 示例：自动二分定位算子门禁或微基准异常（将 <TARGET> 替换为失败的目标，如 hc8_parity / dense_ops_parity / gdn_seg_split_parity）
git bisect run bash -c '
  cmake -S . -B build-bisect -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCUDAToolkit_ROOT=/opt/cuda \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-15 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 \
    -DWERROR=OFF -DBUILD_TESTING=ON "-DBASALT_MODELS=qwen4exp;inkling2" || exit 125
  cmake --build build-bisect --target hc8_parity gdn_seg_split_parity dense_ops_parity -j "$(nproc)" || exit 125
  LD_LIBRARY_PATH=/opt/cuda/lib64 ./build-bisect/hc8_parity &&
  LD_LIBRARY_PATH=/opt/cuda/lib64 ./build-bisect/gdn_seg_split_parity &&
  LD_LIBRARY_PATH=/opt/cuda/lib64 ./build-bisect/dense_ops_parity
'

# 3. 定位出首个 offending commit 后，清理临时构建并退出 bisect 状态
git bisect reset
rm -rf build-bisect
```

若需在修复期间立即将默认 `Basalt-Ada/bin/` 切回上一版稳定生产二进制，只需执行一行秒级回滚：

```bash
cd /home/doot/repo/basalt-ada && ./build-basalt.sh --use v9
```

### 3.7 阶段七：结果归档与交付规范

当全部门禁与 A/B 实测通过后，Agent 按以下步骤完成归档：
1. 保留 `docs/basalt_ada_test_results_iteration10.md` 原始实测数据，编写或更新 `docs/basalt_ada_implementation_report_iteration10.md` 总结实测提升幅度。
2. 在外层仓库 `iter/v10` 提交测试报告（`git add docs/basalt_ada_test_results_iteration10.md ... && git commit`）。
3. 仅在用户确认收口后，将外层仓库 `main` 快进对齐至 `iter/v10`（`git checkout main && git merge --ff-only iter/v10 && git checkout iter/v10`）。
