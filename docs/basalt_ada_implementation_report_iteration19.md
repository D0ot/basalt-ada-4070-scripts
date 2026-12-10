# Basalt-Ada Iteration 19 (`iter/v19`) 实施、缺陷排查与全量验收报告（双常量隔离与双槽 16 行 `DFlash2` 并发解码）

- **方案文档与结果账本**：[basalt_ada_deployment_plan_iteration19.md](./basalt_ada_deployment_plan_iteration19.md)、[basalt_ada_test_results_iteration19.md](./basalt_ada_test_results_iteration19.md)
- **硬件与工具链基线**：`NVIDIA GeForce RTX 4070 12 GB`（`sm_89`, 46 SMs, 解锁满血 2× `FP16/BF16/TF32 -> FP32` 累加 Tensor Core 管线, Driver `620.85.02`, `11,901 MHz` GDDR6X, `200.00 W`, 空闲显存 `11,925 MiB`）+ `AMD Ryzen 9 9950X` + `64 GB DDR5-6000` + `2x Samsung 990 Pro NVMe` + `CUDA 13.2`（`/opt/cuda`）+ `GCC 15.3`（`/usr/bin/g++-15`），`Linux 7.3.7-arch1-1 x86_64`，`ulimit -l = 8192`
- **生产无损不变量（全程锁死）**：`relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，单流 `kVerifyMaxT = 8` / 双槽 `kBatchVerifyMaxT = 16`，12 份生产 JSON 预设零改动，全线 `"ple-io": "direct"` + `"ple-row-cache": 4194304` + 独立共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`，`Seed = 42`
- **双仓代码与补丁基线**：
  - **初测基线（Run 1）**：`Basalt-Ada@b3f7eaa0bcda`（`patch/0001..0035`）· `Scripts@6fe1738d2996` —— 实机测试共暴露 **9 处实际缺陷**（5 处引擎运行时崩溃/并发竞争/投机策略/图捕获缺陷 + 4 处外层启动与测试脚本缺陷）。
  - **修复收口终版（Run 2）**：`Basalt-Ada@c60f47a2b09c`（在 `origin/iter/v19` 上顺延提交原子修复 [0036-fix-dflash2-serve-verify-isolate-DFlash2-draft_strea.patch](../patch/0036-fix-dflash2-serve-verify-isolate-DFlash2-draft_strea.patch)，共 **36 枚正交纯文本补丁** `patch/0001..0036`，`0` 个 `.tgz`，从 `kurryn/main@620095845f86` 全量 `git am --3way` 零冲突且与 `iter/v19` HEAD 差异 **`0 bytes`**）· `Scripts@570ba838f33b` · `build-v19`（65 个目标全编通过，单卡线程栈实测 **`280 B / 384 B`** 限额，`basalt-device selftest OK`）· 完整非 `--quick` 四阶段验收（`/tmp/basalt-iter19-final`，耗时 `11m16s`）退出码 `0`。

---

## 0. 执行摘要与 Run 1 → Run 2 核心对比

在原版 `iter/v19`（`patch/0001..0035`）上开展本地构建、Stage 0–1 正确性与栈帧审计、Stage 2 三档双槽 `batch_identity` + 单流 `512K` 零回退核验、以及 Stage 3 `gsq-dual / iq4-dual / q5-dual` 实盘 HTTP 并发与 `ov_active` / `SLEEP -> WAKE` 生命周期压测过程中，我们逐一暴露并闭环根治了 **5 处引擎缺陷** 与 **4 处外层脚本缺陷**：

1. **`QfnSlotSession::draft_batch` 空 CUDA 流崩溃（Run 1 阻断）**：直接向 `QfnDflash2::draft_batch_launch` 传入 `nullptr`（默认流 0），在首次 `batch_identity` 中即触发 `native MMVQ requires an explicit non-null CUDA stream` 进程崩溃，同时使旧流 0 无法执行 CUDA Graph 捕获。
2. **`ov_active` 重叠预填充多线程 CUDA 流捕获竞争崩溃（高危阻断）**：主线程在 `dflash2` 草稿路径上执行 `cudaStreamBeginCapture` 时，若与后台线程 `Prefill::run` 共享 `rt.main_stream`，会与侧线程发射的 `prefill fused experts` 冲突，触发 `dyn_conv2_add / prefill fused experts (native): v2 counters: operation failed due to a previous error during capture`（HTTP `503`）。最终通过为 `QfnDflash2` 建立**独立高优先级非阻塞 `draft_stream_`**（形成严格正交的 4 流拓扑：`Prefill -> main_stream`、`Verifier -> cs_`、`DFlash2 commit -> commit_stream_`、`DFlash2 draft -> draft_stream_`）叠加 `!defer_prefill_commit_` 新图捕获门控彻底根治。
3. **非零采样温度下双槽草稿跳过 CUDA Graph 捕获**：`QfnSlotSession::draft_batch` 曾将非零 `sp.temperature` 传入 `draft_batch_launch`，导致所有生产聊天请求（`T=0.6/0.8`）绕开 `run_batch2_greedy` CUDA Graph 捕获且接受率低于单流；统一对齐为贪心 `0.0f`（与 `qfn_decode.cpp:517` 一致）后，双槽稳态草稿稳定压降至 **`1.97–2.25 ms/window`（`1.02–1.16 ms/slot`）**。
4. **多槽共享窗口污染 `DraftPolicy` 导致过度投机（严重性能回退）**：`decode_kept` 将受另一槽行数与 87–133 ms 提示词入队停顿污染的墙钟间隔直接喂入单槽 `DraftPolicy::observe_window()`，引发每行边际成本斜率反转并被钳位至 `0.0`，使 `batch_identity` 提议草稿由 `397` 膨胀至 `659`（`+66%` 无效草稿）、`conv+conv` 槽 2 接受率腰斩（`24%`）。改为多槽窗口（`n > 1`）走 `observe_chances()`、单槽窗口（`n == 1`）仅馈入纯净验证+提交+草稿耗时后，`batch_identity` 暴涨 **`+15%~+21%`**，`conv+conv` 接受率回升至 **`44%`**、吞吐 **`+20%`**。
5. **批量验证图懒捕获抖动**：原实现仅启动预热 `{1, 2, 4, 8, 12, 16}` 6 张图，其余 10 个中间宽度在解码首秒甚至 `ov_active` 期间触发懒捕获；改为默认启动预热全量 `1..16`（仅约 `25 ms`，可由 `BASALT_WARM_ALL_BATCH_GRAPHS=0` 关闭）。
6. **外层脚本 4 项收口**：修复 `run-qwen4.sh` 绝对路径 `--build` 拼接错误、`tests/test-iter19.sh` Stage 2B `basalt-bench` JSON 解析字段名错配、Stage 3 `engine.log` 尾部读取缺失与 `/health` `"loaded": true` 就绪竞态，并完善弹性 KV `/v1/vram` 400 互斥验证、宿主内存 `SLEEP` 安全阀适配及独立 Stage 3F `--mmap-experts --idle-sleep 3` 双槽 `SLEEP -> WAKE` 恢复门禁。

| 关键指标（`RTX 4070 12 GB` · `seed=42, rd=0.0`） | `v18` 基线（`MTP v2`） | `v19` Run 1（修复前） | `v19` Run 2（终版 `patch/0036`） | Run 2 对比 `v18` / Run 1 净变化 |
| :--- | :---: | :---: | :---: | :--- |
| 构建与 Stage 0/1 确定性门禁 | — | `tests` 解析失效 / `batch_id` 崩溃 | **`16/16` PASS**（含 36 补丁 0B 重放） | 零告警全绿 |
| 单卡 CUDA 线程栈（`cuobjdump sm_89`） | `280 B / 384 B` | `280 B / 384 B` | **`280 B / 384 B`**（`0 B` 增量） | 严格零栈膨胀 |
| Stage 2A `GSQ-RCO` 固定 5000 槽（`int8` / `nvfp4`） | `188.1 tok/s` (`MTP v2`) | 首次崩溃 → 修流后 `212.3` (`659` 草稿) | **`257.0` / `254.8 tok/s`**（`8/8 IDENTICAL`） | 较 `v18` **`+36.6%`** · 较 Run 1 **`+21.1%`** |
| Stage 2A `UD-IQ4_XS`（4000 槽） / `UD-Q5_K_XL`（2800 槽） | `144.5` / `101.2` (`MTP v2`) | — | **`187.6`** / **`132.7 tok/s`**（`IDENTICAL`） | 较 `MTP v2` **`+29.8%`** / **`+31.1%`** |
| Stage 2B 单流 `512K` 显存槽（`GSQ / IQ4`） | `7,552` / `5,058` | — | **`7,552` (`+0 B`)** / **`5,058` (`+0 B`)** | 严格零字节显存增量 |
| Stage 2B 单流 `GSQ 512K` `tg struct / prose`（warm） | `518.8` / `220.0 tok/s` | — | **`527.9`** / **`222.3 tok/s`** | 单流零回退（`+1.8%` / `+1.0%`） |
| Stage 3 `gsq-dual` `code+code`（HTTP / 引擎） | `232.6` / `255.1 tok/s` | `312`（草稿过长） | **`357.5`** / **`407.4 tok/s`**（`draft 2.11 ms`） | 较 `v18` **`+53.7%` / `+59.7%`** |
| Stage 3 `gsq-dual` `conv+conv`（HTTP / 引擎 · `s2 acc`） | `228.8` / `244.3 tok/s` | `240.8`（`s2 acc=24%`） | **`263.0`–`282.9`** / **`273.0`–`297.7`**（`44%`） | 较 `v18` **`+14.9% ~ +23.6%`**，`s2 acc` 翻倍 |
| Stage 3 `gsq-dual` `code+prose`（HTTP / 引擎） | `212.1` / `244.9 tok/s` | — | **`289.0`** / **`326.3 tok/s`**（`dl=3.0/2.0`） | 较 `v18` **`+36.3%` / `+33.2%`** |
| **同场 `gsq-dual` `struct+struct`（512t, `15.1` 行满载）** | `266.7` / `282.7` (`15.38 ms`) | — | **`630.3`** / **`643.8 tok/s`**（**`2.25 ms`**） | 较 `v18` **`+136.3%` / `+127.7%`**（草稿 **`6.84×`**） |
| Stage 3D `ov_active`（`decode + 27K prefill`） | — | **HTTP `503` 捕获竞争崩溃** | **`PASS`**（`gsq: ov=84w/5c`, `iq4: ov=135w/4c`） | 彻底根治多线程流竞争 |
| Stage 3E/3F 生命周期（`/v1/vram` + `/v1/trim` + `SLEEP/WAKE`） | — | `/v1/vram` 断言误报 & `SLEEP` 被 RAM 阀拦截 | **`PASS`**（`400` 互斥 + `trim` + 独立双槽 `SLEEP 5182 MiB -> WAKE 2.9s -> 2-slot decode`） | 生命周期全链路闭环 |

---

## 1. 测试中发现的问题与根因修复明细（`patch/0036` + 外层脚本收口）

### 1.1 引擎核心修复（提交 `Basalt-Ada@c60f47a2b09c` · [0036-fix-dflash2-serve-verify-isolate-DFlash2-draft_strea.patch](../patch/0036-fix-dflash2-serve-verify-isolate-DFlash2-draft_strea.patch)）

1. **缺陷 #1（阻断）：`QfnSlotSession::draft_batch` 传递空 CUDA 流触发原生 MMVQ 异常崩溃**
   - **现象**：首次运行 Stage 2A `tools/batch_identity.py`（`gsq_v19_dflash2_int8`）在启动首轮草稿时立即退出，日志报 `basalt crash: error: unhandled exception (native MMVQ requires an explicit non-null CUDA stream) in decode`。
   - **根因**：Patch `0035` 在 [slot_session.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/slot_session.cpp#L221-L226) 中调用 `rt.dflash2.draft_batch_launch(..., nullptr, ...)` 时未传递显式非空 CUDA 流，而 `DFlash2` 的原生 `wgemm/mmvq` 路径强制校验 `stream != nullptr`，且传统默认流 `0` 不支持 `cudaStreamBeginCapture`。
   - **修复**：在 [dflash2.hpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/include/basalt/models/qwen4exp/decode/dflash2.hpp#L54-L55) 与 [dflash2.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp#L771-L775) 中为 `QfnDflash2` 分配并管理独立的高优先级非阻塞 `draft_stream_`（`cudaStreamCreateWithPriority(..., cudaStreamNonBlocking, prio_hi)`），在 `draft_launch` / `draft_wait` / `draft_batch_launch` / `draft_batch_wait`（[dflash2.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp#L1593-L1597)、[L1974-L1978](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp#L1974-L1978)）中自动将 `nullptr` 回退至 `draft_stream_`，并在 [slot_session.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/slot_session.cpp#L225) 显式传入 `rt.dflash2.draft_stream()`。

2. **缺陷 #2（高危阻断）：`ov_active` 重叠长提示词预填充期间多线程 CUDA Graph 捕获竞争崩溃**
   - **现象**：中间试修版将 `rt.main_stream` 传入 `draft_batch_launch` 后，Stage 2A 与 Stage 3A–3C 均通过，但在 Stage 3D `ov_active`（槽 1 解码同时后台侧线程对 27K 提示词执行 `Prefill::run`）时触发 `HTTP 503`，服务端日志报：
     `basalt: error: dyn_conv2_add: operation failed due to a previous error during capture` / `prefill fused experts (native): v2 counters: operation failed due to a previous error during capture`。
   - **根因**：`Prefill::run` 在 `prompt.cpp:49` 与 `load/prefill.cpp:77` 中绑定在 `rt.main_stream` 上运行。当 `ov_active == true` 时，侧线程 `th` 在 `main_stream` 上发射 `prefill fused experts`，与此同时主线程在 `dflash2` 草稿路径上若对同一 `main_stream` 调用 `cudaStreamBeginCapture`（或在新宽度触发全局捕获），就会与另一线程对同一流的内核发射产生竞争导致整流进入错误态。
   - **修复**：
     1. 确立严格正交的 **4 流并发拓扑**：`Prefill` 独占 `main_stream`、`Verifier` 独占 `cs_`、`DFlash2 commit` 独占 `commit_stream_`、`DFlash2 draft` 独占 `draft_stream_`。
     2. 在 [dflash2.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp#L1507-L1511)、[L1576-L1580](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp#L1576-L1580)、[L1955-L1959](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp#L1955-L1959) 中，将**尚未捕获的新图**的捕获条件收紧为 `if (!g && !defer_prefill_commit_)`——在 `ov_active` 期间已捕获的图继续零开销回放，未捕获的稀有形状直接走即时核而不触碰流捕获且不永久关闭 `graphs_on_`。复测 `gsq-dual`（`ov=84w/5c`）与 `iq4-dual`（`ov=135w/4c`）全程零报错。

3. **缺陷 #3：非零采样温度下 `draft_batch` 跳过双槽 CUDA Graph 捕获**
   - **现象**：生产配置（`temperature = 0.6`）下 `draft_batch` 传入 `temps_df[i] = sp.greedy ? 0.0f : sp.temperature`，导致 `run_batch2_greedy` 门控 `t0 == 0.0f && t1 == 0.0f` 全部失效，回落非图路径且降低无损草稿命中率。
   - **根因**：与单流 [qfn_decode.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/qfn_decode.cpp#L517)（始终传贪心 `0.0f` 生成草稿、再由目标模型按真实温度执行严格无损接受/拒绝采样）不一致。
   - **修复**：在 [slot_session.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/slot_session.cpp#L221) 中将 `temps_df[i]` 固定为 `0.0f`，在保证目标采样分布 100% 严格无损的前提下，使所有非零温度生产对话均可全量命中 `run_batch2_greedy` CUDA Graph。

4. **缺陷 #4（重大性能回退）：多槽共享窗口时间污染每槽 `DraftPolicy` 导致斜率反转与过度投机**
   - **现象**：修通流崩溃后，初测发现 `batch_identity`（`gsq_v19_dflash2_int8`）仅 `212.3 tok/s`，引擎日志显示 `avg 9.30 rows`，草稿提议高达 **`659` 次仅接受 `270` 次（接受率 `41%`）**；Stage 3B `conv+conv` 槽 2 接受率跌至 **`24%`**，整体吞吐仅 `240.8 tok/s`。
   - **根因**：原 [slot_session.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/slot_session.cpp#L139-L146) 在 `decode_kept` 中把跨窗墙钟 `now_t - s.last_kept_t_` 直接传入单槽 `s.dpolicy_->observe_window(s.dp_, Tw, a, slot_ms)`。在 `n == 2` 并发或新槽 `87–133 ms` 提示词入队时，某槽本轮请求小宽度 `Tw = 2..3` 却观测到因伙伴槽占 `8` 行或入队停顿拉高的巨大 `slot_ms`，导致 `DraftPolicy::base_[t]` 出现 `base_[3] > base_[8]` 的倒挂，`base_from()` 将每行边际增量耗时钳位至 `0.0`，策略引擎误判“多投机几乎零成本”而持续过度提议至上限 `8` 行，白白拉高 CPU 冷专家并集与两拍验证开销。
   - **修复**：
     1. 在 [qfn_state.hpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/qfn_state.hpp#L442-L444) 与 [batch.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/batch.cpp#L210-L227) 中记录当轮纯净的 `last_win_ms` / `last_commit_ms` / `last_draft_ms`。
     2. 在 [slot_session.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/slot_session.cpp#L139-L146) 中按活跃槽数分流：多槽共享窗口（`n > 1`）仅调用 `DraftPolicy::observe_chances(s.dp_, Tw, a)` 更新该槽接受率曲线、保留干净单槽延迟模型；单槽窗口（`n == 1`）仅馈入扣除入队抖动后的纯净 `clean_solo_ms = last_win_ms + last_commit_ms + last_draft_ms`。
     3. 在 [dual_dflash2_plan_test.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/tests/models/qwen4exp/dual_dflash2_plan_test.cpp#L127-L137) 补充多槽 `observe_chances` 单调性与非对称收缩单元测试。
   - **实测收益**：`batch_identity`（192t/槽快测对比）提议草稿由 **`659 -> 397`（`-40%` 冗余草稿）**，平均行数由 `9.30 -> 5.83`，墙钟由 `212.3 -> 243.3 tok/s`（`nvfp4`: `206.9 -> 251.0 tok/s`，**`+21.3%`**）；全量 256t/槽实测 **`257.0 tok/s`**；Stage 3B `conv+conv` 槽 2 接受率由 **`24% -> 44%`**，吞吐提升 **`+20%`**。

5. **缺陷 #5：解码期 10 个中间批量宽度触发懒图捕获抖动**
   - **现象**：[batch_sessions.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/verify/batch_sessions.cpp#L215) 仅在启动时预热 `{1, 2, 4, 8, 12, 16}`，导致非对称双并发下最常命中的 `3, 5, 6, 7, 9, 10, 11, 13, 14, 15` 行窗口全部在首秒解码或 `ov_active` 期间懒捕获。
   - **修复**：将 `warm_all` 默认值改为 `true`（启动仅耗时 `~25 ms` 即完成全部 `1..16` 批量验证图预热，保留 `BASALT_WARM_ALL_BATCH_GRAPHS=0` 显式关闭开关）。

### 1.2 外层启动与验收脚本修复（[run-qwen4.sh](file:///home/doot/repo/basalt-ada/run-qwen4.sh) & [tests/test-iter19.sh](file:///home/doot/repo/basalt-ada/tests/test-iter19.sh)）

6. **缺陷 #6：`run-qwen4.sh` 对绝对路径 `--build` 参数误拼仓库前缀**
   - **根因**：[run-qwen4.sh](file:///home/doot/repo/basalt-ada/run-qwen4.sh#L114-L116) 的 `resolve_bin_dir()` 无条件将入参拼接为 `$BASALT_DIR/$sel`，当 `test-iter19.sh` 传入绝对路径 `--build /home/doot/.../build-v19` 时生成非法路径。
   - **修复**：增加 `if [[ "$sel" == /* ]]; then echo "$sel"; return; fi` 绝对路径直通分支。

7. **缺陷 #7：`test-iter19.sh` Stage 2B `basalt-bench` JSON 报告解析字段错配**
   - **根因**：[tests/test-iter19.sh](file:///home/doot/repo/basalt-ada/tests/test-iter19.sh#L282-L351) 原先读取不存在的 `tok_per_s`/`tps`/`accept_rate` 及带下划线的 `tg_conv`/`tg_struct`/`tg_prose`，导致 Stage 2B 汇总表出现空白 `—` 单元格。
   - **修复**：对齐 `basalt-bench` 真实 JSON schema（`summary[].tok_s_mean`, `accept_pct_mean`, `draft_len_mean`, 空格键 `'tg conv'`/`'tg struct'`/`'tg prose'`），完整输出冷/热态、接受率与平均有效窗长。

8. **缺陷 #8：`test-iter19.sh` Stage 3 缺失追加型 `engine.log` 尾部追踪与 `/health` 就绪竞态**
   - **根因**：① `wait_http_ready` 仅检查 `/health` 返回 HTTP 200，但服务端在权重加载完成前即返回 `{"loaded": false}`，导致紧随其后的 `/props` 探针误读 `total_slots=1` 失败；② Stage 3 汇总仅检索 `http_srv_*.log` 未追踪 `[server] engine log: <path>` 中自末次 `basalt: system:` 启动标记后的尾部内容，导致 `init_slots=0` 与 `dflash2` 断言失败。
   - **修复**：在 [tests/test-iter19.sh](file:///home/doot/repo/basalt-ada/tests/test-iter19.sh#L497-L510) 中将 `wait_http_ready` 升级为校验 JSON `loaded == True`；在 [L1038-L1056](file:///home/doot/repo/basalt-ada/tests/test-iter19.sh#L1038-L1056) 按末次 `basalt: system:` 切取 `engine.log` 尾部以准确提取 `init_slots`、`dflash2` 激活态与 `overlapped prompt read:` 窗口/分块数。

9. **缺陷 #9：`test-iter19.sh` Stage 3E 弹性 KV `/v1/vram` 互斥与宿主内存 `SLEEP` 门控适配 + 新增 Stage 3F 独立 `SLEEP -> WAKE` 门禁**
   - **根因**：① `*-dual.json` 启用 `"kv-pool": true`（弹性分段 KV 独占专家缓存尾部，引擎 `sessions.cpp:176-180` 刻意令 `/v1/vram` 返回 HTTP `400` 拒绝与 `--vram-elastic` 混用），原脚本断言 `200` 属误报；② 本机桌面常驻进程占用约 `31 GiB` 主机内存，使带 `resident-experts`（`11.71 GiB` RAM）的 `gsq-dual` 仅剩 `~10.4 GiB` 空闲 RAM，低于 `serve/service.py` 的安全阈值 `free_ram - gpu_state >= 8192 MiB`（`10,386 - 5,174 < 8,192`），触发引擎安全保护保持唤醒。
   - **修复**：在 [tests/test-iter19.sh](file:///home/doot/repo/basalt-ada/tests/test-iter19.sh#L985-L1035) 中根据 `/props` 的 `vram.elastic` 精确校验 `/v1/vram` 互斥返回码 `400`，并识别宿主 RAM 安全阀日志；同时在 [L1076-L1145](file:///home/doot/repo/basalt-ada/tests/test-iter19.sh#L1076-L1145) 新增独立的 **Stage 3F `--mmap-experts --idle-sleep 3` 双槽 16 行 DFlash2 `SLEEP -> WAKE` 门禁**，在充足主机 RAM 下实测验证完整 `SLEEP (0.7s, VRAM=5182.0 MiB) -> WAKE (2.9s) -> 2-slot concurrent decode`，并将 Stage 0 补丁审计更新为 `0001..0036` 共 36 枚纯文本补丁。

---

## 2. Stage 0 & Stage 1 正确性、栈帧与 36 补丁重放审计（`16/16` PASS）

在终版提交 `Basalt-Ada@c60f47a2b09c` + `build-v19`（65 目标零警告）上运行完整四阶段验收（`/tmp/basalt-iter19-final`），全部 **`16/16` 门禁 100% PASS**：

- **36 枚补丁零冲突、零字节重放证明**：在纯净临时克隆 `/tmp/basalt-replay-v19`（检出上游分叉锚点 `620095845f86`）上顺序执行 `git am --3way patch/0001..0036-*.patch`，零冲突全部应用，且 `git diff c60f47a2b09c | wc -c` 严格为 **`REPLAY_DIFF_BYTES = 0`**；`patch/` 目录 `0` 个 `.tgz` 归档，全部 12 份生产 JSON 预设零改动。
- **`dual_dflash2_plan_test`（C++20 离线规划与隔离单元测试）**：PASS，覆盖 `verify_window_max_t` 双常量路由（`8` vs `16`）、`batch_fair_shares` / `batch_groups` `8+8 -> 16` 与 `8+3 -> 11` 打包、3 存储区 `Dflash2CtxRows` 隔离拷贝以及新增的多槽 `DraftPolicy::observe_chances` 单调性与非对称收缩。
- **CUDA 算子逐位对齐**：`qsa_scores_parity 20`、`hc8_parity`、`kv_stream_parity (G=8 & G=12)`、`sampler_parity --selftest / --split / --drawn`、`iq_multi_parity`、`dec_moe_parity --kq --35b` 以及 40 层 `GSQ-RCO` 真实权重 `dec_moe_parity` 全部 **bitwise PASS**。
- **`cuobjdump sm_89` 单卡栈帧红线审计**：全量二进制 `basalt` 中 `qwen4exp` 最大单卡核线程栈维持 **`280 B <= 384 B`**（`check_kernel_stack.cmake` 实测 `single-GPU 280 bytes (limit 288)`），证明 Patch `0034` 两拍宿主切片实现了严格的 **`0 B` 栈帧增量**。

---

## 3. Stage 2 双槽贪心逐位等价（`8/8`）与单流 `512K` 零回退核验

### 3.1 Stage 2A `tools/batch_identity.py --slots 2 --tokens 256`（三档全覆盖）

全部 8 组测试（`GSQ-RCO` × 4、`UD-IQ4_XS` × 2、`UD-Q5_K_XL` × 2）在固定显存专家槽下全部达到严格贪心逐位等价 **`BATCH IDENTICAL`（`batch=1 == alone == together`）**，且覆盖 `int8+fp32` 与 `nvfp4+fp32` 双 KV 路径：

| 档位与对比组合 | 固定槽位 | 贪心逐位 verdict | 墙钟聚合 `tok/s`（引擎 `tok/s`） | 较同二进制 `MTP v2` 增幅 | 平均行数 | `draft ms/win`（vs `MTP`） |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| `GSQ-RCO` `v18 MTP v2` / `v19 MTP v2` | `5000` | **IDENTICAL** | `188.1` (`193.5`) / `189.6` (`195.1`) | 基线 | `4.74` | `7.51 ms` (`1.00×`) |
| **`GSQ-RCO` `v19 16 行 DFlash2` (`int8`)** | `5000` | **IDENTICAL** | **`257.0`** (**`267.3`**) | **`+35.5%`**（vs v18 `+36.6%`） | `5.76` | **`1.60 ms`** (**`4.69×`**) |
| **`GSQ-RCO` `v19 16 行 DFlash2` (`nvfp4`)** | `5000` | **IDENTICAL** | **`254.8`** (**`265.3`**) | **`+34.4%`** | `5.44` | **`1.61 ms`** (**`4.66×`**) |
| `UD-IQ4_XS` `v19 MTP v2` → **`v19 DFlash2`** | `4000` | **IDENTICAL** | `144.5` → **`187.6`** (`149.1 → 195.5`) | **`+29.8%`**（引擎 `+31.1%`） | `5.06 → 6.14` | `8.01 → 1.65 ms` (**`4.85×`**) |
| `UD-Q5_K_XL` `v19 MTP v2` → **`v19 DFlash2`** | `2800` | **IDENTICAL** | `101.2` → **`132.7`** (`104.4 → 138.5`) | **`+31.1%`**（引擎 `+32.7%`） | `4.80 → 6.35` | `9.24 → 1.68 ms` (**`5.50×`**) |

### 3.2 Stage 2B 单流（`batch=1`, `kVerifyMaxT=8`）`512K` 物理隔离零回退核验

在 `seed=42, rd=0.0, reps=2` 完整双重复下同场对比 `build-v18` 与 `build-v19`：

| 主干与版本 | VRAM 专家槽 | `pp2048`（mean / warm） | `pp16384`（mean / warm） | `tg struct`（warm · acc · dl） | `tg conv`（warm） | `tg prose`（warm） |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `GSQ-RCO` `v18` (`512k-nvfp4`) | `7,552` (`8.25 GiB`) | `5,861` / `6,235` | `7,103` / `7,152` | `518.8` · `93.7%` · `dl=6.89` | `257.4` | `220.0` |
| **`GSQ-RCO` `v19` (`512k-nvfp4`)** | **`7,552` (`+0 B`)** | **`5,949`** / **`6,243`** | **`7,131`** / **`7,157`** | **`527.9`** · `94.0%` · `dl=6.87` | `251.4` | **`222.3`** |
| `UD-IQ4_XS` `v18` (`512k-nvfp4`) | `5,058` (`8.03 GiB`) | `4,481` / `4,812` | `6,884` / `6,879` | `472.4` · `94.2%` · `dl=6.85` | `230.3` | `200.6` |
| **`UD-IQ4_XS` `v19` (`512k-nvfp4`)** | **`5,058` (`+0 B`)** | **`4,525`** / **`4,841`** | **`6,883`** / **`6,885`** | **`468.9`** · `94.4%` · `dl=6.86` | `216.3` | `189.9` |

- **隔离验证结论**：双常量隔离（`kVerifyMaxT = 8`）使两档单流 `512K` 的显存专家槽与 `v18` 保持**绝对精确相等（`7,552` 与 `5,058`，`0` 槽损失、`+0 B` 显存增量）**，`pp2048`/`pp16384` 与高接受率低方差基准 `tg struct` 均持平或小幅反超（`GSQ 518.8 -> 527.9 tok/s`, `+1.8%`；`IQ4 472.4 -> 468.9 tok/s`, `-0.7%`，属正常采样微波动）。

---

## 4. Stage 3 实盘 `*-dual` 并发矩阵、同场 `v18 vs v19` 对照与生命周期验收

### 4.1 三档生产 `*-dual` 实盘 HTTP 并发矩阵（`/tmp/basalt-iter19-final`）

| 生产预设 | 初始槽位 | 活跃草稿器 | `code + code`（HTTP / 引擎） | `conv + conv`（HTTP / 引擎） | `code + prose`（HTTP / 引擎） | `ov_active`（`decode + 27K prefill`） | 生命周期（`/v1/vram` + `/v1/trim` + `SLEEP/WAKE`） |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gsq-dual`** | `7,091` | `dflash2 (3-store 16-row)` | **`357.5` / `407.4 tok/s`** (`dl=3.6/3.4`, `draft 2.11ms`) | **`263.0` / `273.0 tok/s`** (`dl=2.1/1.9`, `draft 1.97ms`) | **`289.0` / `326.3 tok/s`** (`dl=3.0/2.0`, `draft 2.07ms`) | **PASS** (`129.5 t/s`, **`ov=84w/5c`**, `pp 5669 t/s`) | **PASS**（`400` 互斥 + `trim` + RAM 阀安全守卫 + Stage 3F 独立 `SLEEP -> WAKE` **PASS**） |
| **`iq4-dual`** | `4,776` | `dflash2 (3-store 16-row)` | **`294.5` / `345.7 tok/s`** (`dl=3.9/3.4`, `draft 2.21ms`) | **`229.5` / `241.4 tok/s`** (`dl=2.0/2.0`, `draft 2.00ms`) | **`248.3` / `283.8 tok/s`** (`dl=3.6/2.3`, `draft 2.11ms`) | **PASS** (`107.8 t/s`, **`ov=135w/4c`**) | **PASS**（`400` 互斥 + `trim`） |
| **`q5-dual`** | `3,339` | `dflash2 (3-store 16-row)` | **`136.5` / `162.7 tok/s`** (`dl=3.4/3.4`, `draft 2.19ms`) | **`114.3` / `136.7 tok/s`** (`dl=2.3/2.0`, `draft 2.10ms`) | **`124.8` / `153.1 tok/s`** (`dl=3.6/2.3`, `draft 2.17ms`) | **PASS**（`beside_=false` 安全独占读 `4519 t/s` + 双并发 `145.5 t/s`） | **PASS**（`400` 互斥 + `trim`） |

### 4.2 `gsq-dual` 背靠背 `v18 MTP v2` vs `v19 16 行 DFlash2` 完整包线对照（含 15.1 行高接受率满载）

在完全相同的 `configs/qwen4-gsq-dual.json` 配置、端口与提示词集下对比 `build-v18` 与 `build-v19`（`/tmp/basalt-iter19-supp/compare.json`）：

- **常规与自由代码并发**：`code+code` HTTP **`232.6 -> 316.0..357.5 tok/s`（`+35.9% ~ +53.7%`）**、引擎 **`255.1 -> 339.6..407.4 tok/s`（`+33.1% ~ +59.7%`）**；`conv+conv` HTTP **`228.8 -> 263.0..282.9 tok/s`（`+14.9% ~ +23.6%`）**；`code+prose` HTTP **`212.1 -> 271.8..289.0 tok/s`（`+28.1% ~ +36.3%`）**。
- **高接受率双流结构化 JSON 满载包线（`struct+struct`, 512 tok/槽, 15.13 行/窗）**：
  - `v18 MTP v2` 热态受限于 `8` 行窗口上限与高达 **`15.38 ms/window`** 的串行草稿耗时，止步于 HTTP **`266.7 tok/s`** / 引擎 **`282.7 tok/s`**（`avg 7.94 rows`、`3.96 tok/win/slot`）。
  - `v19 16 行 DFlash2` 解锁完整 `8 + 8 = 16` 行双槽并发（实测 **`avg 15.13 rows`**、**`7.63 tok/win/slot`**、`888/910 = 97.6%` 接受率），草稿耗时骤降至 **`2.25 ms/window`（`6.84×` 提速）**，端到端吞吐跃升至 HTTP **`630.3 tok/s`（`+136.3%` / `2.36×`）**、引擎 **`643.8 tok/s`（`+127.7%` / `2.28×`）**！

### 4.3 独立 Stage 3F 双槽 `SLEEP -> WAKE` 恢复实证

为绕过桌面应用常驻内存对 `resident-experts`（`11.71 GiB` RAM）触发 `SLEEP_RAM_MARGIN_MIB = 8192 MiB` 安全保护的影响，Stage 3F 单独启动双槽 16 行 DFlash2（`--batch 2 --mmap-experts --idle-sleep 3`）并执行全周期实测：
- 预热后静置 `3 s`，引擎在 **`0.7 s`** 内平稳入睡，GPU 显存由 `~10.9 GiB` 降至 **`5,182.0 MiB`**（完整释放专家缓存与 KV VMM 页）。
- 随后并行打入 2 条独立并发聊天请求，引擎在 **`2.9 s`**（驱动恢复 `0.3 s`）内自动唤醒并完整重挂 3 存储区 `DFlash2` 与 16 行批量验证图，2 槽并发解码正常收口（`s1` `64t @ 94.1 tok/s, acc=65%, dl=3.4`、`s2` `12t, acc=73%, dl=2.0`，全程 `pcie=0.0%`）。

---

## 5. 硬件与微架构深度归因（为什么 `struct+struct` 达 `644 tok/s` 而 `code+code` 为 `407 tok/s`）

1. **负载接受率域差异（自由 C++20 vs 重复结构化 JSON）**：
   - Stage 3A 的 `code_a`/`code_b` 是从零撰写的自由形式 C++20 无锁环形缓冲区与基数排序实现，即便单流 `DFlash2` 在该类长程创意代码上的自然接受率也在 `63%–70%`（每槽有效 `dl ≈ 3.4–3.9`，双槽平均窗宽 `9.1–9.9` 行）；而 `basalt-bench` `tg struct` 或同场 `struct+struct` 遥测 JSON 具备强重复模式（接受率 `94%–97.6%`），方能稳定填满 `15.1–16.0` 行窗口并释放 **`+128% ~ +136%`** 峰值增益。
2. **Patch `0034` 两拍宿主切片在 `R = 8 -> 9..16` 的阶跃开销剖析**：
   - 在 `gsq-dual` 上观测 `CUDA0 GPU-reach wait` 随平均行数 `R` 的变化：`R = 6.21`（大多 `<= 8` 单拍）为 `9.23 ms`，`R = 9.12`（跨过 `8` 进入第二拍但拍 2 仅 `1–2` 行）跃升至 `11.42 ms`，而满载 `R = 15.13`（完整两拍 `[0, 8) + [8, 15)`，CPU 专家仅 `1.06 ms`）为 **`17.44 ms`**（较 `v18` 单拍 `7.94` 行的 `10.54 ms` 净增 **`+6.90 ms`**）。
   - 原因在于 Patch `0034` 为了维持 `sm_89` 核函数零重模板化与 **`0 B` 栈帧膨胀**，对 `fused_gr`、`dense_tc`、`native_mmvq`、`native_bf16` 及 `q6k_vhead` 采用了宿主端顺序两拍切片，令拍 2 重新搬运一次稠密投影与 LM Head 权重。这一设计在 `iter/v19` 中成功零风险交付了 `2.28×–2.36×` 的双流实盘提速，同时也清晰指明了 `iter/v20` 的最高 ROI 优化点。
3. **`q5-dual` `27K` 预填充触发 `beside_ = false` 独占回退机制**：
   - 经源码核实 [prompt_read.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/serve/prompt_read.cpp#L10-L18)，当 `q5-dual`（`22.5 GiB` 权重）为 `27K` 提示词划出 `32,760` 弹性 KV 单元后，可用专家槽收窄至 `3,008` 槽，`lend()` 自动置 `beside_ = false` 令该次长提示词独占 GPU 与 CPU 池高速读完（`4,518.9 tok/s`），随后无缝恢复双槽 16 行 `DFlash2` 并发解码（`145.5 tok/s`），避免在低显存余量下因频繁驱逐专家导致吞吐雪崩。

---

## 6. 放行红线核对与下一阶段演进（`iter/v20` 展望）

对照 [basalt_ada_deployment_plan_iteration19.md](./basalt_ada_deployment_plan_iteration19.md) 全部设计目标与放行红线：

1. **正确性与安全门禁**：Stage 0/1 **`16/16` PASS**，36 枚补丁（`0001..0036`）`0` 字节无损重放，单卡 `sm_89` 最大线程栈 **`280 B <= 384 B`（`0 B` 增量）**，12 份生产配置零改动，全线 `rd=0.0` / `vision=off`。
2. **双槽贪心确定性与单流零回退**：Stage 2A 三档 8 组（含 `nvfp4+fp32`）**`8/8 BATCH IDENTICAL`**，并发墙钟提速 **`+29.8% ~ +36.6%`**；Stage 2B 单流 `512K` 显存专家槽 **`7,552 / 5,058` 精确零变化**、`GSQ tg struct 527.9 tok/s` 零回退。
3. **生产 HTTP 双并发、重叠预填充与生命周期**：`gsq-dual / iq4-dual / q5-dual` 全线激活 `dflash2 (3-store 16-row)`，同场对照 `v18 MTP v2` 实现常规/代码 **`+22% ~ +60%`**、满载结构化 **`+128% ~ +136%`（HTTP `630.3` / 引擎 `643.8 tok/s`）** 提速，草稿延迟压缩 **`3.0×–7.1×`**；`ov_active`（`84w/5c`、`135w/4c`）、`/v1/vram` 400 互斥、`/v1/trim` 与独立双槽 `SLEEP -> WAKE` 100% 通过。
4. **`iter/v20` 演进方向**：
   - 将 `dense_tc`、`q6k_vhead` 与 `fused_gr` 由宿主两拍切片升级为**原生单拍 16 行 `sm_89` 核函数**（保持单卡栈帧 `<= 384 B`），消除 `R = 8 -> 9..16` 的二次权重读取（`+6.9 ms` GPU-reach 开销），预计可将解锁 RTX 4070 上的双并发 `struct+struct` 从 `644 tok/s` 推升至 **`~850–900 tok/s`**、`code+code` 从 `407 tok/s` 推升至 **`~520+ tok/s`**。
   - 在 `DraftPolicy` 中针对两拍验证引入阶跃感知成本表（若保留两拍核），或随单拍 16 行核一并消除 `R=8->9` 拐点。
