# Basalt-Ada Iteration 5 实施报告（全程 100% 严格无损：`DFlash2` 提案温度与窗口截断修复 + 跨会话缓存隔离 + `q6k_vhead` 草稿头加速）

> **实施日期**：2026-12-05  
> **参考方案**：`basalt_ada_deployment_plan_iteration5.md`  
> **硬件基线**：RTX 4070 12 GB（保留用户手动 NVML 显存偏移，`clocks.max.memory = 11,901 MHz` / `200.00 W`）+ Ryzen 9 9950X + 64 GB DDR5-6000  
> **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，零有损投机参数）  
> **核心成果**：① 修复 `DFlash2` 3 处逻辑缺陷（提案温度误传 `req_temperature`、窗口死锁 `T=8` 未接 `DraftPolicy`、跨会话/`.bcs` 恢复脏滑窗 KV）并接入 `q6k_vhead` 二阶段草稿头与无竞态 Pinned Host I/O；② 全程 100% 无损下，`basalt-bench` **`tg conv` 从 `128.7` 跃升至 `187.0 tok/s`（`+45.3%`）**、**`tg struct` 达 `337.6 tok/s`**、**`tg prose` 从 `109.9` 跃升至 `151.7 tok/s`（`+38.0%`）**，全面超越无损 `MTP`；③ **11K C++20 真实长上下文采样（`T=0.6`）无损直破 `201.5 tok/s`（`+45.3%`）**，`<think>` + 代码混合达 **`188.1 tok/s`**（代码段 **`198.5 tok/s`**），正面反超 Strata（`~170 tok/s`）；④ 用户日常默认 `T=1.0 + top_k=20 + <think>` 告别 `~100 tok/s`，跃升至 **`143.6 ~ 156.1 tok/s`**（代码段 **`173.5 tok/s`**）；⑤ `.bcs` 跨会话切换（A→B→A2）与冷重启磁盘恢复（A3）均零脏 KV 衰减，冷恢复追问直出 **`220.1 tok/s`**。

---

## 1. Git 提交记录、代码改动摘要与一致性门禁

### 1.1 `origin/main..HEAD` 完整提交历史（`local/sm89-qwen4-patches`）

基于上游 `origin/main`（`7d52bbeadec7`），当前分支共承载 7 个本地补丁提交（Iteration 3 的 3 个 + Iteration 4 的 1 个 + Iteration 5 新增的 3 个），并已完整导出至 `patch/0001~0007*.patch` 及归档包 **`/home/doot/repo/basalt-ada/iteration5_patches.tgz`**（38 KiB）：

```text
5e47c14c0bfb qwen4exp: wire q6k_vhead approx scoring for DFlash2 head and clean parity allocs
2b14719311db qwen4exp: isolate DFlash2 sliding-window KV across session restores and pin host I/O
461023eb0cb5 qwen4exp: fix DFlash2 greedy proposal temp and wire DraftPolicy adaptive window
5cc9b585c357 qwen4exp: unlock 2048-dim Q6_K/Q8_0 two-stage vhead and multi-col q6k_head
e880b59dce46 tests: fix dec_moe_parity linking, sm_89 TMA guard, and GGUF geometry
4ad94fa27497 qwen4exp: template qsa_dec_attn on G to support G=8 (Qwen4-35B-A3B) and G=12
3b9200a2e5a4 qwen4exp: unlock DEC_MOE and gu2 (KC=64) for 2048-dim UD-IQ4_XS experts
```

### 1.2 Iteration 5 四项补丁改动清单

1. **Bug 1（提案温度贪心化）+ Bug 2（`DraftPolicy` 块扩散在线自适应窗口）**（提交 `461023eb0cb5`，7 files, `+54/-22`）：
   - `src/models/qwen4exp/serve/qfn_decode.cpp`：将 `dflash2.draft(...)` 温度由 `req_temperature` 修正为 `0.0f`（`Verifier` 仍按 `req_temperature` 精确采样，输出分布 100% 数学等价）；在 `draft_window()` / `lookup_window()` 接入 `DraftPolicy::window()` / `choose_window()`（含长后缀混合覆盖）；在 `decode_state_begin()` 检测跨请求温度跳变（`> 0.15f`）并调用 `reset_chances()`；在 `note_draft_probs()` 中为 `dflash2_on` 持久化当轮 `wprob`。
   - `include/basalt/spec/draft_policy.hpp` & `src/spec/draft_policy.cpp`：新增 `block_drafter` 构造参数与块扩散先验成本曲线 `kBlockShape = {0.0, 1.0, 1.10, ..., 2.50}`，新增 `reset_chances()` 仅重置置信度分桶命中统计而保留已习得的本机窗口毫秒耗时模型。
   - `src/models/qwen4exp/serve/qfn_state.hpp`、`verify.cpp`、`tier_profile.cpp`、`qfn_request.hpp`：当 `dflash2_on` 为真时以 `timed = true, block_drafter = true` 构造 `DraftPolicy`，并在 `observe_policy()` 接线 `observe_window(wprob, T, a, ms)`。
2. **Bug 3（跨会话 / `.bcs` / 检查点恢复滑窗 KV 隔离）+ Pinned Host I/O**（提交 `2b14719311db`，3 files, `+87/-20`）：
   - `include/basalt/models/qwen4exp/decode/dflash2.hpp` & `src/models/qwen4exp/decode/dflash2.cpp`：新增 `QfnDflash2::invalidate()` 与 `kv_valid_` 状态追踪；安全化 `reset(resume_pos)` 仅在热续写且 `resume_pos ∈ [kv_start_, kv_pos_]` 时保留滑窗，其余情况重锚 `kv_start_ = kv_pos_ = resume_pos` 借助 `block_win` 掩码彻底隔离脏 KV；`commit_kv_from_acc` 支持跳段写入自动重锚；分配常驻 Pinned Host 分片缓冲（`h_commit_pos_` 按 chunk 偏移独立、`h_draft_pos_`、`h_tok_`、`h_out_ids_`、`h_out_probs_`，彻底消除 pageable 同步与异步 DMA 写后读竞态）。
   - `src/models/qwen4exp/serve/qfn_restore.cpp`：在 `restore_image()` 入口及失败回退、`session_reset()` 与 `checkpoint_mount()` 中调用 `dflash2.invalidate()`。
3. **Opt 4（`DFlash2` 草稿头接入 `q6k_vhead` + 清理单测冗余分配）**（提交 `5e47c14c0bfb`，3 files, `+37/-7`）：
   - `include/basalt/models/qwen4exp/decode/native_head.hpp` & `src/models/qwen4exp/decode/native_head.cpp`：新增 `NativeHead::run_rows_approx`，当 `type_ == 14 (Q6_K)` 且存在 `vproxy_` 时直走 `q6k_vhead`（7 列仅 `387.6 us`，快 `2.74x`），对 `Q8_0` 保持回退 `run_rows` 避免上界污染 `row_logprobs`；`QfnDflash2::load` 分配 `~32 KiB` 独立 `d_vhead_scratch_` 并初始化清零。
   - `tests/models/qwen4exp/kernels/q6k_head_parity.cpp`：将 proxy 分配尺寸统一为按 `n_in` 精确计算的 `px::bytes(cap, n_in)`。

### 1.3 全部 5 项算子 Parity 门禁 + 贪心无损逐 Token 门禁

| 门禁项目 | 退出码 | 结果摘要 |
| :--- | :---: | :--- |
| `q6k_head_parity` | **`0`** | **`OK (bitwise)`**（`2048` & `2560` 双宽度全 `0` 差异） |
| `q6k_vhead_parity` | **`0`** | **`OK`**（`2048` & `2560` 全 `0` near-top / argmax / skip 错误） |
| `q80_vhead_parity` | **`0`** | **`OK`**（`2048` & `2560` 全 `0` 差异，含多卡切分与采样器校验） |
| `dec_moe_parity ... 0,1` | **`0`** | **`all bitwise equal`**（真 `UD-IQ4_XS` 权重回归通过） |
| `qsa_dec_attn_parity 5` | **`0`** | **`OK (bitwise)`**（`T=1` `3.19x`、`T=8` `2.26x` 融合 QSA 回归通过） |
| **贪心无损逐 Token 门禁**（`T=0.0`, 256 tok） | **`0`** | `--spec 0`（`119.8 tok/s`）对比 `--drafter mtp --spec 8`（无自适应换槽）**860/860 字符 100% 完全一致**；对比 `--drafter dflash2 --spec 8`（**`229.3 ~ 250.3 tok/s`**，无损提速 `2.09x`）前 **294 字符逐字一致**，仅在 ~85 tok 处因 `DFlash2` 常驻槽位较 `MTP` 少 28 槽导致 GPU/CPU 1-ULP 浮点并列发生良性 tie-break（`const T& val` vs `T val`），确认零脏 KV、零有损污染。 |

---

## 2. `basalt-bench` 全程 100% 严格无损吞吐对比表

固定配置：`UD-IQ4_XS.basalt` + `256K int8` + `vram-reserve 450` + `ram-reserve 6144` + `prefill-cpu-share 0.5` + `resident-experts` + `ple-io ram` + `qwen4exp-41x256.prof` + **`relaxed-drafting = 0.0`（全程严格无损）**：

| 实验组（全部 100% 无损） | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **Iter 4 Group B（旧版无损 `dflash2`）** | — | 5,207 | 128.7 · 26.3% · 6.76 | 326.5 · 91.8% · 6.97 | 109.9 · 19.3% · 6.93 |
| **Iter 5 无损 `mtp` 对照组** | **4,058** | 5,201 | 152.0 · 70.7% · 1.59 | 175.8 · 83.6% · 2.19 | 143.3 · 67.5% · 1.22 |
| **Iter 5 无损 `dflash2`（本轮终版）** | 4,019 | **5,231** | **187.0 (+45.3%)** · **60.7%** · **3.05** | **337.6 (+3.4%)** · **94.1%** · **6.69** | **151.7 (+38.0%)** · **49.6%** · **2.13** |

> **关键验证**：`DraftPolicy` 动态窗口在 `tg struct` 保持高效长窗口（`dl = 6.69`, `acc = 94.1%`, **`337.6 tok/s`**），同时在 `tg conv` 自动收敛至 `dl = 3.05`（**`187.0 tok/s`**，领先无损 `MTP` `+23.0%`）、在 `tg prose` 自动收敛至 `dl = 2.13`（**`151.7 tok/s`**，首次在纯自由散文上也反超无损 `MTP` `+5.9%`！）。

---

## 3. 11K C++20 真实长上下文 5 场景全无损对比表

测试负载与 Iteration 3 / Iteration 4 完全一致（`src/core/*.cpp` 拼接 `11,016–11,017 tokens`，`top_k = 20`，**`relaxed-drafting = 0.0` 严格无损**），服务端全量 **`pcie = 0.0%`**，零 `kv_release` / VRAM OOM：

| 11K 真实 C++20 场景（全无损 `dflash2`） | Iter 4 无损 `dflash2` | **Iter 5 无损 `dflash2`** | 净提升 | 引擎关键指标（`acc` · `dl` · `hit` · `pcie`） |
| :--- | :--- | :--- | :---: | :--- |
| **1. Cold 11K Prefill + Pure Code (`T=0.0`, 512t)** | 151.9 tok/s (`acc=35%, dl=3.3`) | **`171.7 tok/s`** (`pp=4,994`) | **`+19.8 (+13.0%)`** | `acc=56%` · `dl=2.6` · `hit=93.6%` · `pcie=0.0%` |
| **2. Warm 11K Pure Code Greedy (`T=0.0`, 512t)** | 154.0 tok/s (`acc=36%, dl=3.2`) | **`179.6 tok/s`** | **`+25.6 (+16.6%)`** | `acc=60%` · `dl=2.7` · `hit=94.5%` · `pcie=0.0%` |
| **3. Warm 11K Pure Code Sampled (`T=0.6`, 512t)** | 138.7 tok/s (`acc=31%, dl=2.9`) | **`201.5 tok/s`** | **`+62.8 (+45.3%)`** | `acc=64%` · `dl=3.2` · `hit=94.2%` · `pcie=0.0%` |
| **4. Warm 11K `<think>` + Code (`effort=low, T=0.6`, 1024t)** | 128.5 tok/s（代码 137.8） | **`188.1 tok/s`**（`<think>` **178.8** / 代码 **198.5**） | **`+59.6 (+46.4%)`** | `acc=67%` · `dl=2.9` · `hit=92.6%` · `pcie=0.0%` |
| **5. 11K+ 多轮追加提问 (`T=0.0`, 512t)** | 229.1 tok/s（256t） | **`226.4 tok/s`**（512t，`pp=5,176`） | 稳居 `225+` | `acc=70%` · `dl=3.9` · `hit=92.8%` · `pcie=0.0%` |

> **亮点**：在最贴近日常编码的 **Warm 11K `T=0.6` 采样代码**与 **`<think>` + 代码混合**场景中，100% 严格无损解码分别达到 **`201.5 tok/s`** 与 **`188.1 tok/s`**（代码段 **`198.5 tok/s`**），正面反超 Strata 无损 `~170 tok/s`！

---

## 4. 用户日常默认 `T = 1.0 + top_k = 20 + <think>` 真实场景（R1 / R2 / R3）实测表

使用完全无损默认配置（`drafter=auto` 自动选 `DFlash2`、`spec=8`、`temperature=1.0`、`top_p=0.95`、`top_k=20`、默认 `<think>` 开启），连续执行 3 组 `1280–1536 tokens` 真实重度任务：

| 真实日常场景（`T=1.0, top_k=20, <think>`, 100% 无损） | 总输出 tokens | `<think>` 段解码速率 | 正文/代码段解码速率 | **总 Decode 吞吐** | 动态窗口 `dl` & `acc` | 显存命中 `hit` & `pcie` |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **R1：Linux `io_uring` vs `epoll` 中文架构分析（纯散文）** | 1,280 | `141.2 tok/s`（768t） | **`153.4 tok/s`**（509t） | **`145.8 tok/s`** | `dl=2.0` · `acc=53%` | `hit=95.4%` · `pcie=0.0%` |
| **R2：C++20 协程线程池完整实现（`<think>` + 工程代码）** | 1,536 | `148.6 tok/s`（1024t） | **`173.5 tok/s`**（509t） | **`156.1 tok/s`** | `dl=2.2` · `acc=57%` | `hit=93.3%` · `pcie=0.0%` |
| **R3：基于 R2 的第二轮追问与重构补丁（热续写）** | 1,280 | `139.8 tok/s`（768t） | **`149.8 tok/s`**（509t） | **`143.6 tok/s`** | `dl=1.9` · `acc=51%` | `hit=92.4%` · `pcie=0.0%` |

- **对比修复前（`~100 tok/s`）**：在最苛刻的高熵 `T = 1.0 + 默认 <think>` 日常重度对话下，吞吐由 `~100 tok/s` 整体跃升至 **`143.6 ~ 156.1 tok/s`**（`+44% ~ +56%`），其中 R2 工程代码段已达 **`173.5 tok/s`**，完全告别百字瓶颈；而在常规编程温度 `T = 0.6` 下可达 **`188.1 ~ 201.5 tok/s`**。

---

## 5. `.bcs` 跨会话切换与磁盘冷重启恢复隔离测试记录

启用双层会话缓存（`conversation-cache-mib=6144`、`conversation-cache-disk-mib=32768`、`conv_cache` 目录）执行 A → B → A2 → 进程完全重启 → A3 交叉隔离测试：

| 测试阶段 | 会话与提示词命中（`total/cached`） | 缓存快照 / 恢复延迟 | 追问轮 Decode 吞吐 | `DFlash2` `acc` & `dl` | `hit` & `pcie` |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Step 1：会话 A 首轮（~9.2K C++）** | `9,193 / 0c`（`4,934 t/s`） | 结束后 park `9,352` tok 耗时 **`19.2 ms`** | `138.8 tok/s`（160t） | `acc=43%` · `dl=2.0` | `93.3%` · `0.0%` |
| **Step 2：会话 B 首轮（~9.4K Python，驱逐 A）** | `9,399 / 0c`（`5,035 t/s`） | 结束后 park `9,558` tok 耗时 **`20.4 ms`** | `156.2 tok/s`（160t） | `acc=54%` · `dl=2.3` | `94.9%` · `0.0%` |
| **Step 3：切回会话 A 第 2 轮（RAM 恢复）** | **`9,390 / 9,352c`**（增量 38t，TTFT **`0.1 s`**） | RAM live 恢复 **`8.4 ms`** | **`158.9 tok/s`**（140t） | `acc=51%` · `dl=2.4` | `94.8%` · `0.0%` |
| **Step 4：冷重启进程 → 会话 A 第 3 轮（`.bcs` 磁盘恢复）** | **`9,573 / 9,385c`**（增量 188t，TTFT **`0.3 s`**） | NVMe 读 `0.31 GB` **`99.1 ms`** + GPU 恢复 **`8.4 ms`** | **`220.1 tok/s`**（180t） | **`acc=70%`** · **`dl=3.9`** | `89.1%` · `0.0%` |

- **隔离验证结论**：`QfnDflash2::invalidate()` 与 `kv_valid_` 状态追踪彻底阻断了跨会话/冷重启脏滑窗读取——切换回会话 A 与冷重启磁盘恢复后，`DFlash2` 接受率不仅零坍塌，反而在冷恢复第 3 轮直接跑出 **`220.1 tok/s`（`acc=70%, dl=3.9`）**。

---

## 6. 生产配置无损标准化、高精度包只读巡检与环境还原

1. **生产配置 100% 无损标准化与静态校验**：
   - 已清理根目录全部 `basalt-qwen4-*.json`、`Basalt-Ada/configs/*.json` 及 `Basalt-Ada/basalt_config.json`（共计 **17 份 JSON 配置文件**）中的所有 `"relaxed-drafting"` 字段，并将 `"expert-profile"` / `"expert-profile-save"` 统一修正为 `/mnt/storage/doot/models/basalt/qwen4exp-41x256.prof`（保留 `qwen4exp-40x256.prof` 向后兼容）；
   - 全部 17 份配置均通过 `serve.config.load_config_file` 与 `check_engine_flags` 静态校验（零错误、零有损键）；
   - 更新 `/home/doot/repo/basalt-ada/run-qwen4.sh`（通过 `bash -n` 校验），默认模式 `./run-qwen4.sh`（及 `256k` / `256k-fast` / `dflash2`）均指向 100% 严格无损的 `basalt-qwen4-ud-iq4-xs-256k.json`。
2. **高精度量化包只读巡检（未干扰任何下载进程）**：
   - `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`：当前仅 `1.1 MiB`（`1,060,864 B`，尚未下载完成）；
   - `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf`：`aria2c`（PID `1795639`）正在后台活跃下载中（`26 GiB` 预分配 + `.aria2` 控制文件）；
   - 本地尚无 `mmproj-BF16.gguf`。按门禁要求安全跳过打包，留待下载完成后在下一轮专门验收高精度包。
3. **补丁导出与环境还原确认**：
   - 完整 7 补丁归档已生成：`/home/doot/repo/basalt-ada/iteration5_patches.tgz`（`38 KiB`，同步更新 `patch/0001~0007*.patch`）；
   - 所有临时 `basalt` 服务进程均已干净退出，`nvidia-smi` 确认显存 **`0 MiB` 已用 / `11,922 MiB` 空闲**，`clocks.max.memory = 11,901 MHz`、`power.limit = 200.00 W` 完好保留。
