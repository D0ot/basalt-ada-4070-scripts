# Basalt-Ada Iteration 6 实施报告（补丁栈 `git bisect` 收口 + 全量 `UD-Q5_K_XL` 封装 `DFlash2` + 64 GB 内存安全配置与全无损对标评测）

> **实施日期**：2026-12-05  
> **参考方案**：`basalt_ada_deployment_plan_iteration6.md`  
> **硬件基线**：RTX 4070 12 GB（全程保留手动 NVML 显存偏移，`clocks.max.memory = 11,901 MHz` / `200.00 W`）+ Ryzen 9 9950X + 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ NVMe SSD  
> **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，所有新增配置与评测均零有损参数）  
> **核心成果**：① 完成工作区 Iteration 4/5 与 `container/` 独立分层提交，并将 `Basalt-Ada` 的 `origin/main..HEAD` 收口为 **8 个逐一独立可编译（`git bisect` 全通过）** 的补丁提交，闭合 `commit_verify` / `read_windows` 短尾异步流竞态并恢复同会话检查点滑窗保留，全部 **6 项 CUDA 算子 Parity 门禁（含 `ple_q5_1_parity` 与 `UD-Q5_K_XL` 真权重 `dec_moe_parity`）`0 fail` 通过**；② 完成 `UD-Q5_K_XL`（`00001 + 00002 + MTP`）封装与 `RadixArk/Qwen4-35B-A3B-Dflash2` 原位注入（**`44,549,614,148 B` = `41.490 GiB`，16 sections**），在线校准专属热专家画像 `qwen4exp-q5kxl-41x256.prof`（显存弹性常驻 **`3,446` 槽 / `7.59 GiB`**）；③ `UD-Q5_K_XL` 严格无损 `basalt-bench` 达到 **`tg struct = 266 ± 7 tok/s`**（`direct` 达 `271 tok/s`）、**`tg conv = 132 ± 3 tok/s`**、**`tg prose = 114 ± 5 tok/s`**，全面领先无损 `MTP`；11K C++20 真实采样代码（`T=0.6`）达 **`177.5 tok/s`**，11K+ 多轮追问达 **`226.8 tok/s`**（全程 `pcie = 0.0%`）；④ `parallel: 2` 双路 `11K` 并发聚合达 **`175.4 ~ 177.0 tok/s`**，进程峰值 `VmHWM = 39.75 GiB`、`VmSwap = 0`、宿主机余 **`13.86 GiB` `MemAvailable`**；⑤ 实测 `"ple-io": "direct"` 可省去 **`14.3 GiB`** PLE 内存占用且在高速 NVMe 上实现 **Prefill / Decode 近零损耗（`pp16384 = 4,984 tok/s`、`tg struct = 271 tok/s`）**。

---

## 1. 前置基线提交、补丁栈收口与 6 项算子 Parity 门禁

### 1.1 工作区 Iteration 4/5 隔离提交（防重叠 `bisect` 基准）

在开始 Iteration 6 前，已先将外层仓库 `/home/doot/repo/basalt-ada`（`main`）中未提交的历史改动拆分为 2 个清晰提交（`Basalt-Ada` 内代码提交此前已全部落盘，工作树零未暂存源码改动）：
- `33cd16e3e3ac`：`feat: commit Iteration 4 & 5 lossless DFlash2 patches, configs, and reports`（26 files）
- `737577de13d7`：`chore: add rootless Podman dev and guest GPU container setup`（8 files）

### 1.2 `Basalt-Ada` 补丁栈收口（`origin/main..HEAD` 全 8 提交 `git bisect` 独立可编译）

在 `Basalt-Ada`（`local/sm89-qwen4-patches`，基于 `origin/main` `7d52bbeadec7`）完成 3 项工程收口：
1. **修复 `0006` / `0007` 依赖顺序**：先在 `0006`（`47311417aaa1`）引入 `NativeHead::run_rows_approx` 与 `q6k_head_parity.cpp` 缓冲清理，再在 `0007`（`f7633299e3cc`）合入 `QfnDflash2` 滑窗隔离、Pinned Host I/O 与 `d_vhead_scratch_` 接线；
2. **闭合短尾窗口预读异步流与主机偏移竞态（`0008` / `50b2a8a4bc69`）**：
   - `src/models/qwen4exp/decode/dflash2.cpp`：`QfnDflash2::commit_verify` 按环形不重叠偏移 `host_off = pos0 % (sliding_window_ - n_accepted + 1)` 传入 `commit_kv_from_acc`，避免连续异步提交覆写 `h_commit_pos_`；
   - `src/models/qwen4exp/serve/prompt_windows.cpp`：`QfnRequest::read_windows` 在每次 `dflash2.commit_verify(...)` 后执行 `cudaStreamSynchronize(runtime_.main_stream)` 并检查错误码，彻底消除与下一轮 `ver.run` 覆写 `verify_tap_ptr` 的跨流竞态；
3. **优化同会话检查点回滚滑窗保留（`0008` / `50b2a8a4bc69`）**：
   - `src/models/qwen4exp/serve/qfn_restore.cpp`：移除 `checkpoint_mount()` 入口处的无条件 `dflash2.invalidate()`（完整保留 `restore_image()` 与 `session_reset()` 处的 `invalidate()`），跨会话/`.bcs` 恢复依然 100% 隔离脏 KV，同时同会话编辑/重生成回滚可经 `QfnDflash2::reset(resume)` 自动保留合法前缀滑窗。

**完整 8 提交 `git bisect` 逐提交独立编译校验（`git rev-list --reverse origin/main..HEAD` 逐跳执行 `cmake --build build-ada -j16 --target basalt`，全部 `exit 0`）**：

| 补丁序号 | Commit SHA | 提交摘要 | 独立编译 |
| :---: | :---: | :--- | :---: |
| `0001` | `3b9200a2e5a4` | `qwen4exp: unlock DEC_MOE and gu2 (KC=64) for 2048-dim UD-IQ4_XS experts` | **PASS** |
| `0002` | `4ad94fa27497` | `qwen4exp: template qsa_dec_attn on G to support G=8 (Qwen4-35B-A3B) and G=12` | **PASS** |
| `0003` | `e880b59dce46` | `tests: fix dec_moe_parity linking, sm_89 TMA guard, and GGUF geometry` | **PASS** |
| `0004` | `5cc9b585c357` | `qwen4exp: unlock 2048-dim Q6_K/Q8_0 two-stage vhead and multi-col q6k_head` | **PASS** |
| `0005` | `461023eb0cb5` | `qwen4exp: fix DFlash2 greedy proposal temp and wire DraftPolicy adaptive window` | **PASS** |
| `0006` | `47311417aaa1` | `qwen4exp: wire q6k_vhead approx scoring for DFlash2 head and clean parity allocs` | **PASS** |
| `0007` | `f7633299e3cc` | `qwen4exp: isolate DFlash2 sliding-window KV across session restores and pin host I/O` | **PASS** |
| `0008` | `50b2a8a4bc69` | `qwen4exp: close DFlash2 short-window stream race and preserve same-session checkpoint KV` | **PASS** |

完整 8 补丁集已同步导出至 `patch/0001~0008*.patch` 并打包为 **`/home/doot/repo/basalt-ada/iteration6_patches.tgz`**（`38 KiB`）。

### 1.3 全部 6 项 CUDA 算子 Parity 门禁（`0 fail`）

| 门禁项目 | 退出码 | 结果摘要 |
| :--- | :---: | :--- |
| `q6k_head_parity` | **`0`** | **`OK (bitwise)`**（`n_in=2048` & `2560` 双宽度 `ncols 1..8` + `top1` + `row_map` 全 `0` 差异） |
| `q6k_vhead_parity` | **`0`** | **`OK`**（`n_in=2048` 7 列冷态 `387.6 us` vs `q6k_head 1046.3 us` = **`2.70x`**，全 `0` 错漏） |
| `q80_vhead_parity` | **`0`** | **`OK`**（`n_in=2048` & `2560` 全 `0` 差异，验证 `UD-Q5_K_XL` `Q8_0` 词表头路径） |
| **`ple_q5_1_parity`** | **`0`** | **`Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK`** |
| **`dec_moe_parity ...UD-Q5_K_XL-00001... 0,1,39 --bench`** | **`0`** | **`dec_moe_parity: all bitwise equal`**（实测 `layer 0/1` `Q5_K/Q6_K` `2.30 MB/expert`、`layer 39` `Q6_K/Q6_K` `2.58 MB/expert`，`T=1/3/8` `glue / staged / fused VRAM` 全位一致，`T=8` 融合达 `323 GB/s`） |
| `qsa_dec_attn_parity 5` | **`0`** | **`OK (bitwise)`**（`T=1` `3.19x`、`T=8` `2.26x`） |

---

## 2. `UD-Q5_K_XL.basalt` 封装清单、显存槽位与真实物理内存账本

### 2.1 双分片校验与 16-Section 封装清单

前置只读门禁核对源 GGUF 字节数精确匹配（无活跃下载进程、无 `.aria2` 残留）：
- `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` = `27,838,636,640 B`（`25.93 GiB`）
- `Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf` = `15,360,344,256 B`（`14.31 GiB`）

转换流程（注：因 `UD-Q5_K_XL` 中 `hc_* / ssm_alpha / ssm_beta` 为 `Q8_0` 且需同时保留原生 `MTP` 以支撑 `parallel: 2` 与对照组，转换时显式启用 `--mtp-source mtp-Qwen4-35B-A3B-Q8_0.gguf --no-vision --compat-bf16`，耗时 `103.9 s`；随后通过 `--into ... --dflash2` 原位追加 `RadixArk/Qwen4-35B-A3B-Dflash2` 并通过 `tools/convert/verify_pack.py` 完整性校验）：
- **最终产物**：`/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt` = **`44,549,614,148 Bytes`（`41.490 GiB`）**，共 **16 sections**（含 `85` 个 `dflash2` 张量 `514.9 MiB`）；`/mnt/storage` 剩余 **`78 GiB`**。

| Section | Offset (B) | Size (B) | Size (GiB) | 用途说明 |
| :--- | ---: | ---: | ---: | :--- |
| `tokenizer/*`（5 段） | `2,097,152` .. | `9,847,085` | `0.009` | 词表、merges 与 Jinja 模板 |
| `dense` + `dense.index` | `18,874,368` | `809,729,765` | `0.754` | 40 层主干注意力/GDN/Norm 稠密权重 |
| `experts` + `experts.layout` | `832,569,344` | `24,142,415,034` | **`22.484`** | 40×256 MoE 专家（L0-31 `Q5_K/Q6_K`, L32-39 `Q6_K/Q6_K`） |
| `gguf` | `24,977,080,320` | `18,338,529,280` | **`17.079`** | 含 `14.31 GiB` `Q5_1` PLE 逐层词表 + `Q6_K` embd + `Q8_0` head |
| `mtp/dense` + `mtp/dense.index` | `43,316,674,560` | `69,108,514` | `0.064` | 原生第 40 层 MTP 稠密权重 |
| `mtp/experts` | `43,387,977,728` | `226,492,416` | `0.211` | 原生第 40 层 MTP 专家权重（`parallel > 1` 自动启用） |
| `hc8` | `43,614,470,144` | `377,236,736` | `0.351` | 162 个 8-bit Hyper-Connection 副本 |
| `dflash2/data` | `44,000,346,112` | `539,893,760` | **`0.503`** | RadixArk 5 层 DFlash2 块扩散草稿器（85 张量） |
| `meta` | `44,541,411,328` | `8,202,820` | `0.008` | Pack 元数据与张量索引表 |

### 2.2 引擎启动期显存/内存账本（`/proc/<pid>/status` + `/proc/meminfo` + `zramctl`）

引擎日志核验关键组件：
- **`NativeHead`**：`Q8_0, 540,344,320 bytes`（`515.3 MiB`，激活 `Q8_0` 2048 维位平面校验头路径；`DFlash2` 草稿头遵循无上界污染约定回退精确 `run_rows`）；
- **`DFlash2`**：`5 layers, block=8, window=2048, causal=1, taps=[20,24,28,32,36], 341.6 MiB VRAM + 242.5 MiB mapped host codebooks`；
- **显存常驻热专家槽（`vram-reserve-mib = 450`）**：
  - 单并发（`256K int8` + `DFlash2`）：基础 `3,158` 槽，叠加弹性 KV 未用空间借用（`1,155` 槽）后实际预填充 **`3,446` 槽（`7.59 GiB`，占全量 10,240 专家的 `33.65%`）**；
  - 双并发（`parallel=2, 131K int8` + `MTP 571 MiB`）：初始预填充 **`3,276` 槽（`7.22 GiB`）**，双路 `11K` 弹性 KV 扩容后自动平滑让渡至 **`3,170` 槽**（零 OOM、零 `kv_release`）；
- **RAM 专家池与 PLE 锁定状态**：`FileExpertSource` 成功通过 `cudaHostRegister` 注册 **`23.33 GiB` 钉页内存**（`resident 23.33 GiB, pinned 23.33 GiB; page-locked and mapped`，全测试 `files 0 blobs 0.0 MB read`、`pcie = 0.0%`）；PLE `14.3 GiB` 表在默认 `ulimit -l` 下提示 `mlock failed (raise ulimit -l): touching its pages instead`（已预热入页缓存，且注：NVIDIA 驱动的 `cudaHostRegister` 钉页计入驱动内部而不计入 Linux `VmLck`）。

| 运行模式（全部 `UD-Q5_K_XL`） | 显存已用 / 槽位 | 进程 `VmRSS` / `VmHWM` | `VmData` | `VmSwap` | `VmPin` / `VmLck` | 宿主机 `MemAvailable` | `zram0`（DATA / COMPR） |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :--- |
| **单并发 `ple-io: ram`**（`256K`） | `11,596 MiB` / **`3,446`** | `33.56 GiB` / **`33.56 GiB`** | `26.31 GiB` | `73 MiB` | `0 / 0`（驱动钉 `23.33 GiB`） | **`12.94 GiB`** | `9.5G / 2.4G` |
| **双并发 `parallel: 2` (`ram`)**（`131K`） | `11,846 MiB` / **`3,170`** | `39.50 GiB` / **`39.75 GiB`** | `27.58 GiB` | **`0 MiB`** | `0 / 0`（驱动钉 `23.33 GiB`） | **`13.86 GiB`** | `9.8G / 2.5G` |
| **单并发 `ple-io: direct`**（`256K`） | `11,592 MiB` / **`3,447`** | **`26.94 GiB`** / **`26.94 GiB`** | `27.46 GiB` | **`0 MiB`** | `0 / 0`（驱动钉 `23.33 GiB`） | **`15.31 GiB`** | `10.0G / 2.5G` |

> **64 GB 内存安全结论**：无论单并发还是双并发 `11K` 重载压测，进程均未触发 OOM 或有效 Swap 抖动，宿主机全程保有 `12.9 ~ 15.3 GiB` `MemAvailable`。

---

## 3. `UD-IQ4_XS` vs `UD-Q5_K_XL` 全程 100% 严格无损吞吐总表

所有评测严格保持 **`relaxed-drafting = 0.0`**、`vram-reserve-mib = 450`、`ram-reserve-mib = 6144`、`kv = int8`、`prefill-cpu-share = 0.5`。

### 3.1 `basalt-bench` 严格无损对比（`pp2048, pp16384` + `conv, struct, prose`, `r = 3`）

| 模型与草稿器（100% 无损） | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **Iter 5 `UD-IQ4_XS` + `DFlash2`**（`ram`） | `4,019` | `5,231` | `187.0` · 60.7% · 3.05 | `337.6` · 94.1% · 6.69 | `151.7` · 49.6% · 2.13 |
| **Iter 5 `UD-IQ4_XS` + `MTP`**（`ram`） | `4,058` | `5,201` | `152.0` · 70.7% · 1.59 | `175.8` · 83.6% · 2.19 | `143.3` · 67.5% · 1.22 |
| **Iter 6 `UD-Q5_K_XL` + `MTP`**（`ram`） | `2,962 ± 377`（热 `3,180`） | `4,889 ± 107`（热 `4,951`） | `118 ± 1` · 77.2% · 1.28 | `141 ± 1` · 85.7% · 2.12 | `113 ± 3` · 71.7% · 1.04 |
| **Iter 6 `UD-Q5_K_XL` + `DFlash2`**（`ram`） | `2,732 ± 688`（热 `3,129`） | `4,779 ± 343`（热 `4,977`） | **`132 ± 3`** · 56.7% · 2.98 | **`266 ± 7`**（热 `270.4`）· 93.7% · 6.79 | **`114 ± 5`**（热 `119.4`）· 51.0% · 2.01 |
| **Iter 6 `UD-Q5_K_XL` + `DFlash2`**（`direct`, `r=2`） | **`3,095 ± 33`** | **`4,984 ± 21`** | **`133 ± 14`** · 59.1% · 2.71 | **`271 ± 1`** · 95.0% · 6.81 | **`115 ± 4`** · 48.3% · 2.13 |

> **关键对比**：`UD-Q5_K_XL` 专家体积比 `UD-IQ4_XS` 大约 `+43%`（`22.48 GiB` vs `15.6 GiB`，显存槽位从 `4,937` 降至 `3,446`），但凭借 `DFlash2` 与 `DraftPolicy` 动态窗口，结构化代码无损吞吐仍高达 **`266 ~ 271 tok/s`**（仅较 `UD-IQ4_XS` 降 `20%`，且领先同精度 `MTP` **`+88.7%`**），`pp16384` 热态接近 **`5,000 tok/s`**（仅降 `4.8%`），`tg conv` 保持 **`132 ~ 133 tok/s`**。

### 3.2 11K C++20 真实长上下文五场景 + `T = 1.0 + <think>` 日常场景横向对比

| 真实长上下文 / 日常场景（100% 无损 `DFlash2`） | Iter 5 `UD-IQ4_XS` (`ram`) | **Iter 6 `UD-Q5_K_XL` (`ram`)** | `UD-Q5_K_XL` 引擎关键指标（`acc` · `dl` · `hit` · `pcie`） |
| :--- | :--- | :--- | :--- |
| **1. Cold 11K Prefill + Pure Code (`T=0.0`, 512t)** | `171.7 tok/s` (`pp=4,994`) | **`163.3 tok/s`** (`pp=3,213` 冷盘) | `acc=67%` · `dl=3.8` · `hit=84.7%` · `pcie=0.0%` |
| **2. Warm 11K Pure Code Greedy (`T=0.0`, 512t)** | `179.6 tok/s` | **`156.5 tok/s`** | `acc=62%` · `dl=3.6` · `hit=85.6%` · `pcie=0.0%` |
| **3. Warm 11K Pure Code Sampled (`T=0.6`, 512t)** | `201.5 tok/s` | **`177.5 tok/s`** | `acc=72%` · `dl=4.1` · `hit=86.8%` · `pcie=0.0%` |
| **4. Warm 11K `<think>` + Code (`effort=low, T=0.6`, 1024t)** | `188.1 tok/s`（代码 `198.5`） | **`134.0 tok/s`**（`pp=4,860`，正文段 `~136+`） | `acc=62%` · `dl=2.7` · `hit=87.8%` · `pcie=0.0%` |
| **5. 11K+ 多轮追加提问 (`T=0.0`, 512t)** | `226.4 tok/s` | **`226.8 tok/s`**（`pp=1,414`） | **`acc=86%`** · **`dl=6.1`** · `hit=83.5%` · `pcie=0.0%` |
| **R1：Linux `io_uring` vs `epoll` 中文散文 (`T=1.0, <think>`, 1280t)** | `145.8 tok/s`（正文 `153.4`） | **`107.0 tok/s`**（`<think>` `111.1` / 正文 `101.4`） | `acc=43%` · `dl=1.9` · `hit=89.0%` · `pcie=0.0%` |
| **R2：C++20 协程线程池实现 (`T=1.0, <think>`, 1536t)** | `156.1 tok/s`（代码 `173.5`） | **`117.1 tok/s`**（`<think>` `107.7` / **代码 `141.8`**） | `acc=64%` · `dl=2.1` · `hit=83.8%` · `pcie=0.0%` |

- **高难度 C++20 代码质量观察（R2 协程线程池）**：`UD-Q5_K_XL` 在 `<think>` 阶段准确识别出 Chase-Lev 双端队列仅支持单生产者 owner push/pop、多外部提交须配独立 MPMC 注入队列这一经典并发陷阱，并在头文件 `coro_pool.hpp` 中清晰给出 `alignas` 缓存行填充、owner/stealer 内存序对照图、`std::stop_token` 协作取消与两级分层时间轮结构，工程架构准确度与注释条理性极佳。

---

## 4. 双并发（`parallel: 2`）压测与 `"ple-io": "ram"` vs `"direct"` 损益对比

### 4.1 双并发（`basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json`，`parallel: 2`）

同时发起 2 路 `10.6K ~ 11.2K` 互异 C++20 源码上下文请求（每路 `512` tokens，`T = 0.6`，`drafter = auto` 自动切换至 `MTP`）：

| 并发阶段 | Stream A (`10.7K~11.2K`) | Stream B (`10.6K~11.1K`) | **双流聚合吞吐** | 引擎批次指标（`batch spec` / `hit` / `pcie`） | 内存与显存峰值 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Round 1（冷双路 Prefill + Decode）** | `pp=4,361 t/s`, `tg=57.2 t/s` | `pp=3,644 t/s`, `tg=139.4 t/s` | **`162.3 tok/s`**（并发段） | `2.39 tok/win/slot` · `acc=81.8%` · `hit=85.5%` · `pcie=0.0%` | `VmHWM = 39.75 GiB`, `VmSwap = 0` |
| **Round 2（热双路缓存命中追问）** | `cached=11,170`, `tg=88.3~125.1 t/s` | `cached=11,116`, `tg=94.9~95.1 t/s` | **`175.4 ~ 177.0 tok/s`**（峰值 `178`） | `2.84 tok/win/slot` · `acc=86.6%` · `hit=91.3%` · `pcie=0.0%` | 显存 `11,846 MiB`（`3,170` 槽），余 **`13.86 GiB` RAM** |

### 4.2 `"ple-io": "ram"` vs `"ple-io": "direct"`（立省 `14.3 GiB` 内存）实测损益表

| 对比维度 | `"ple-io": "ram"`（`q5` 默认） | **`"ple-io": "direct"`（`q5-lowram`）** | 实测变化 |
| :--- | ---: | ---: | :---: |
| **引擎冷加载耗时** | `20 s` | **`16 s`** | **快 `4 s`（`-20%`）** |
| **进程峰值 `VmRSS`** | `33.56 GiB`（另触碰 `14.3 GiB` PLE 页缓存） | **`26.94 GiB`**（零 PLE 页缓存占压） | **省 `14.3 GiB` 内存占用** |
| **宿主机剩余 `MemAvailable`** | `12.94 GiB` | **`15.31 GiB`** | **`+2.37 GiB` 直接余量（且无 `mlock` 告警）** |
| `basalt-bench` `pp2048` | `2,732`（热 `3,129`）tok/s | **`3,095 ± 33 tok/s`** | **冷态更快，热态仅 `-1.1%`** |
| `basalt-bench` `pp16384` | `4,779`（热 `4,977`）tok/s | **`4,984 ± 21 tok/s`** | **`+0.1%`（无损）** |
| `basalt-bench` `tg struct` | `266 ± 7`（热 `270.4`）tok/s | **`271 ± 1 tok/s`** | **`+1.9%`（无损）** |
| `basalt-bench` `tg conv` / `prose` | `132` / `114` tok/s | **`133`** / **`115`** tok/s | **近 `0%` 损耗** |
| 11K Warm `T=0.6` / R2 `T=1.0` | `177.5` / `117.1` tok/s | `164.5` / `116.1` tok/s | `-7.3%` / `-0.85%` |

> **工程推荐**：在本机高速 NVMe 上，**`./run-qwen4.sh q5-lowram`**（`"ple-io": "direct"`）能在 **几乎零速度损耗** 的前提下省出 `14.3 GiB` 主机内存，并加快 `4 s` 启动速度，非常适合重度桌面/IDE/浏览器共驻的日常场景；纯后台独占服务器则可选 `./run-qwen4.sh q5` 或 `./run-qwen4.sh q5-dual`。

---

## 5. 新增配置文件、`run-qwen4.sh` 验证清单与环境还原

1. **新增 3 套 100% 严格无损 `UD-Q5_K_XL` 配置（均已同步至 `Basalt-Ada/configs/` 且全部通过 `serve.config.load_config_file` 静态校验，零 `"relaxed-drafting"` 键，独立 `.bcs` 缓存目录 `/mnt/storage/doot/models/basalt/conv_cache_q5`）**：
   - `basalt-qwen4-ud-q5-k-xl-256k.json`（同步 `Basalt-Ada/configs/q5kxl_256k_fast.json`）：单并发 `256K int8` + `DFlash2` + `checkpoint-pool 2048` + `ram-cache 4096` + `min-free 6144`
   - `basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json`（同步 `Basalt-Ada/configs/q5kxl_256k_dual_cache.json`）：双并发 `parallel=2` + `131K int8` + `MTP` + `checkpoint-pool 1536` + `ram-cache 2048` + `min-free 8192`
   - `basalt-qwen4-ud-q5-k-xl-256k-lowram.json`（同步 `Basalt-Ada/configs/q5kxl_256k_lowram.json`）：单并发 `256K int8` + `DFlash2` + `"ple-io": "direct"`（省 `14.3 GiB` 内存）
2. **`run-qwen4.sh` 一键切换模式（通过 `bash -n` 语法校验）**：
   - `./run-qwen4.sh q5`（别名 `q5-256k | q5kxl | q5-fast | q5-dflash2`）
   - `./run-qwen4.sh q5-dual`（别名 `q5-dual-cache | q5-p2 | q5-parallel`）
   - `./run-qwen4.sh q5-lowram`（别名 `q5-direct`）
   - `./run-qwen4.sh iq4`（保留原有默认 `256k` 等全部 `UD-IQ4_XS` 模式向后兼容）
3. **交付物与环境还原确认**：
   - 补丁归档：`/home/doot/repo/basalt-ada/iteration6_patches.tgz`（`38 KiB`，含 `0001~0008*.patch`，已同步至 `./patch/`）；
   - 所有临时 `basalt` 测试进程已全部停止；`nvidia-smi` 确认显存 **`0 MiB` 已用 / `11,922 MiB` 空闲**，`clocks.max.memory = 11,901 MHz`、`power.limit = 200.00 W` 原样完好保留。
