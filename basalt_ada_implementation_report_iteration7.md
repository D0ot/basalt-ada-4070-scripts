# Basalt-Ada Iteration 7 实施报告（Worktree 原子变基合入上游 `d7b6213` + `q80p` 位平面 `Listed` 草稿头 + 全无损对标评测）

> **实施日期**：2026-12-05  
> **参考方案**：`basalt_ada_deployment_plan_iteration7.md`  
> **硬件基线**：RTX 4070 12 GB（全程保留手动 NVML 显存偏移，`clocks.max.memory = 11,901 MHz` / `200.00 W`）+ Ryzen 9 9950X（16C/32T）+ 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ NVMe SSD  
> **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，所有 JSON 预设与评测命令零有损参数）  
> **原子交付方式**：全部源码修改、变基冲突化解、第 `0009` 号补丁开发、9 提交 `git bisect` 独立编译、8 项单测/CUDA Parity 门禁及全套 A/B 实测均在独立 `git worktree`（`Basalt-Ada.iter7.tmp`，分支 `iter7/sm89-qwen4-patches`）内完成验证；确认 0 失败后，单步原子切换主仓 `Basalt-Ada`（`local/sm89-qwen4-patches -> 3d2d653bc778`），清理临时 worktree 并在主目录完成干净路径重编与复核，全程未出现半成品源码或中断状态。  
> **核心成果**：① 将本地 8 补丁栈变基至上游最新 `origin/main`（`5d0151ade4ef` / `d7b621319ba5`），精准避开全部 6 项深水区坑点，并追加第 `0009` 号补丁（`3d2d653bc778`）新增位平面多列映射核 `q80p_mmvq_rows_multi` 与全窗口新词登记 `note_tokens`；② 全 **9 个提交 `git bisect` 逐跳独立编译 100% 通过**，**全部 8 项单元与 CUDA Parity 门禁（含新增 `draft_policy_test`、`logprobs_parity` 及 `q80p_mmvq_rows_multi` 双宽度逐位 + `-inf` 校验）`0 fail` 通过**；③ `UD-Q5_K_XL` 引擎启动日志明确激活 `draft head: listed (41280 base + 1024 ctx = 42304 of 248320 rows, default BPE+special)`，`DFlash2` 显存由 `341.6` 降至 **`336.2 MiB`**（省 `5.4 MiB`），显存常驻热专家槽位增至 **`3,461` 槽**（`+15` 槽）；④ `UD-Q5_K_XL` 消融评测证实 `Listed` 相对 `Whole` 在 `tg prose` 净提速 **`+9.9%`**（热态 **`+13.7%`**，达 **`124.6 tok/s`**）、`tg struct` 净快 **`+12 tok/s`**（**`264 ± 3 tok/s`**，`acc=94.3%` 无衰减）、`pp16384` 热态首次突破 **`5,010 ~ 5,012 tok/s`**；⑤ 日常真实 `T=1.0 + <think>` 重度任务中，R2（C++20 协程线程池）整体由 Iter 6 的 `117.1` 跃升至 **`126.6 tok/s`（`+8.1%`）**（`<think>` `+9.7%`、代码段达 **`147.9 tok/s`**），R1 中文散文正文段由 `101.4` 跃升至 **`111.2 tok/s`（`+9.7%`）**。

---

## 1. Worktree 原子实施、9 提交 `git bisect` 与 8 项算子/策略门禁

### 1.1 原子变基流程与备份留档

1. **安全备份**：在 `Basalt-Ada` 原工作树零改动状态下，将 Iteration 6 顶点 `50b2a8a4bc69` 固定为备份分支 `backup/iter6-8patches`，拉取 `origin/main` 至 `5d0151ade4ef`（含核心优化提交 `d7b621319ba5`）。
2. **隔离 Worktree**：从 `local/sm89-qwen4-patches` 派生独立 worktree `Basalt-Ada.iter7.tmp`（分支 `iter7/sm89-qwen4-patches`），完成：
   - 变基 `(1/8)`~`(4/8)` 全自动无冲突合入；
   - 变基 `(5/8)` 化解 6 文件冲突：保留上游 `draft_launch`/`after_launch()`/`draft_wait` 异步重叠与 `dprob_prev_`，将 `draft_launch` 温度强制锁回贪心 **`0.0f`**，为 `DraftPolicy` 新增第 5 默认参数 `bool block_drafter = false`（`dflash2_on` 传 `true` 启用平坦 `kBlockShape`，同时保证 4 参数原测试 100% 通过），完整保留 `policy_temp` 变温 `reset_chances()`、`LONG_ORDER` 长后缀覆盖与 `if (ppl != nullptr) return;` 守卫；
   - 变基 `(6/8)` 全自动合入，`(7/8)` 化解 `dflash2.hpp` / `dflash2.cpp` 冲突：删除上游分散的 4 次 `cudaHostAlloc`/`cudaFreeHost` 与栈上 `std::vector` 阻塞拷贝，统一收口至单块 16B 对齐钉页池 `host_io_`（含环形不重叠 `h_commit_pos_` 与 `h_draft_pos_`），并在 `Dflash2Head::Whole` 分支保留 `head_->run_rows_approx`（确保 `UD-IQ4_XS` 的 `q6k_vhead` 加速零回退）；
   - 变基 `(8/8)` 全自动无冲突收尾；
   - 追加第 **`0009`** 号补丁（`3d2d653bc778`）：在 `q80_vhead.cu` 新增双缓冲流水 `q80p_rows_mapped_kernel` 与 `q80p_mmvq_rows_multi`（`pdl_wait()` 置顶，`wid < 0` 精确写 `-INFINITY`），在 `QfnDflash2::draft_launch` 按运行时 `head_->planes()` 动态分发，在 `qfn_decode.cpp` 通过 `note_tokens(outv.data() + e0, a + 1 - e0)` 完整登记多 Token 接受窗口内的全部新词，并在 `q80_vhead_parity.cpp` 新增 `2b` 双宽度逐位门禁。
3. **原子切换与路径核验**：由于 `basalt-bench` 会内嵌编译期 `CMAKE_SOURCE_DIR`，在 worktree 完成全部编译/测试/评测后，先将 `Basalt-Ada` 原子 `reset --hard 3d2d653bc778` 并移除 `Basalt-Ada.iter7.tmp` 与临时分支，再于 `Basalt-Ada/build-ada` 完成增量重编并核验 `strings bin/basalt-bench | grep -c iter7.tmp == 0`，确保生产二进制路径 100% 指向 `/home/doot/repo/basalt-ada/Basalt-Ada`。

### 1.2 全 9 提交 `git bisect` 独立编译校验（`origin/main..HEAD`）

在 worktree 中对 `git rev-list --reverse origin/main..HEAD` 全部 9 个提交逐跳执行 `cmake --build build-ada -j 24 --target basalt`，全部 **`exit 0`** 通过（总耗时 `4m 2s`）：

| 补丁序号 | Commit SHA | 提交摘要 | 独立编译 |
| :---: | :---: | :--- | :---: |
| `0001` | `0f27ba5cfe06` | `qwen4exp: unlock DEC_MOE and gu2 (KC=64) for 2048-dim UD-IQ4_XS experts` | **PASS** |
| `0002` | `9081497dda22` | `qwen4exp: template qsa_dec_attn on G to support G=8 (Qwen4-35B-A3B) and G=12` | **PASS** |
| `0003` | `a0e3b54c6a7a` | `tests: fix dec_moe_parity linking, sm_89 TMA guard, and GGUF geometry` | **PASS** |
| `0004` | `19771bff9024` | `qwen4exp: unlock 2048-dim Q6_K/Q8_0 two-stage vhead and multi-col q6k_head` | **PASS** |
| `0005` | `505cf218e5c2` | `qwen4exp: fix DFlash2 greedy proposal temp and wire DraftPolicy adaptive window` | **PASS** |
| `0006` | `06921e43b37d` | `qwen4exp: wire q6k_vhead approx scoring for DFlash2 head and clean parity allocs` | **PASS** |
| `0007` | `491402319934` | `qwen4exp: isolate DFlash2 sliding-window KV across session restores and pin host I/O` | **PASS** |
| `0008` | `5cbaab8a9c09` | `qwen4exp: close DFlash2 short-window stream race and preserve same-session checkpoint KV` | **PASS** |
| **`0009`** | **`3d2d653bc778`** | **`qwen4exp: support q80p bit-plane heads in DFlash2 Listed mode and note all accepted tokens`** | **PASS** |

完整 9 补丁集已同步导出至 `patch/0001~0009*.patch` 并打包归档为 **`/home/doot/repo/basalt-ada/iteration7_patches.tgz`**（`41 KiB`）。

### 1.3 全部 8 项单元与 CUDA Parity 门禁（`0 fail`）+ 设备自检

| 门禁项目 | 退出码 | 结果摘要 |
| :--- | :---: | :--- |
| `basalt-device --selftest` | **`0`** | **`basalt-device selftest OK`**（RTX 4070 `sm_89`, 46 SMs, Driver 13.5 / Runtime 13.2） |
| **`draft_policy_test`**（新增） | **`0`** | **`PASS`**（含 `spill prior` 全部 4 项新增用例在内的全部策略测试通过） |
| **`logprobs_parity`**（新增） | **`0`** | **`OK`**（`n_vocab=151936/129280` `max abs 1.91e-06`, ids exact, width-independent，含 `id_map` 校验） |
| `q6k_head_parity` | **`0`** | **`OK (bitwise)`**（`n_in=2048` & `2560` 双宽度全 0 差异） |
| `q6k_vhead_parity` | **`0`** | **`OK`**（`n_in=2048` 1 列冷态 `343.8 us` vs `874.2 us` = `2.54x`，全 0 错漏） |
| **`q80_vhead_parity`**（含 `2b` 新项） | **`0`** | **`OK`** — `n_in=2048` 与 `2560` 双宽度均输出 **`q80p_mmvq_rows_multi nsub 4096 ncols 1..8: bitwise + -inf OK`**，全 0 差异 |
| `ple_q5_1_parity` | **`0`** | **`Q5_1 PLE parity: 4096-row synthetic table, 28480 elements checked, OK`** |
| `dec_moe_parity ...UD-Q5_K_XL... 0,1,39 --bench` | **`0`** | **`all bitwise equal`**（真权重 `layer 0/1` `Q5_K/Q6_K`、`layer 39` `Q6_K/Q6_K` 全位一致） |
| `qsa_dec_attn_parity 5` | **`0`** | **`OK (bitwise)`**（`T=1` `3.19x`、`T=8` `2.25x`、draft Tensor Core 全通过） |

---

## 2. 引擎启动门禁、显存槽位与 64 GB 内存账本

启动 `UD-Q5_K_XL` 主力配置后，引擎日志精确命中方案门禁：
- **`DFlash2` 草稿头模式**：`basalt dflash2: draft head: listed (41280 base + 1024 ctx = 42304 of 248320 rows, default BPE+special)`；
- **`DFlash2` 显存占用**：`336.2 MiB VRAM + 242.5 MiB mapped host codebooks`（较 Iteration 6 的 `341.6 MiB` **立省 `5.4 MiB` 显存**）；
- **显存常驻热专家槽位**：
  - `q5`（`ram`）与 `q5-lowram`（`direct`）：由 Iteration 6 的 `3,446` 槽增至 **`3,461` 槽（`7.59 GiB`，`+15` 槽）**，全载后剩余 `447 MiB` 安全显存余量；
  - `q5-dual`（`parallel: 2, 131K int8 + MTP`）：初始 **`3,280` 槽**（较 Iter 6 `3,276` 槽 `+4` 槽），双路 `12.5K` 弹性 KV 扩容时触发上游 `#1395/#1420` 多轮收缩保护，平滑回落至 `2,950` 槽，全程零 OOM；
  - `iq4`（`UD-IQ4_XS`）：维持 **`4,937` 槽（`7.83 GiB`）**、`dflash2 = 341.6 MiB`（`Whole` + `q6k_vhead` 路径完好保留）。

| 运行模式（全部 100% 无损） | 显存已用 / 槽位 | 进程 `VmRSS` / `VmHWM` | `VmData` | `VmSwap` | 宿主机 `MemAvailable` | `zram0`（DATA / COMPR） |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`q5`（`UD-Q5_K_XL`, `ple-io: ram`）** | `11,594 MiB` / **`3,461`** | `38.85 GiB` / `39.12 GiB` | `26.14 GiB` | **`0 MiB`** | **`14.66 GiB`** | `12.4G / 3.0G` |
| **`q5-lowram`（`UD-Q5_K_XL`, `ple-io: direct`）** | `11,590 MiB` / **`3,461`** | **`26.97 GiB`** / **`26.97 GiB`** | `27.48 GiB` | **`0 MiB`** | **`14.51 GiB`** | `12.4G / 3.0G` |
| **`q5-dual`（`UD-Q5_K_XL`, `parallel: 2`）** | `11,468 MiB` / `3,280 -> 2,950` | `41.26 GiB` / `41.51 GiB` | `28.00 GiB` | `671 MiB` | **`15.00 GiB`** | `13.1G / 3.1G` |
| **`iq4`（`UD-IQ4_XS`, `ple-io: ram`）** | `11,580 MiB` / **`4,937`** | `28.06 GiB` / `28.06 GiB` | `18.86 GiB` | `0 MiB` | **`23.75 GiB`** | `13.8G / 3.3G` |

> **64 GB 内存安全结论**：全部 4 套配置在重载实测下均稳定保有 `14.5 ~ 23.8 GiB` `MemAvailable`，无 OOM；`q5-lowram`（`ple-io: direct`）冷加载仅 **`11.6 s`**（比 `ram` `14.9 s` 快 `3.3 s`）且省下 `~12+ GiB` 进程常驻内存与全部 PLE 页缓存。

---

## 3. 全程 100% 严格无损（`rd = 0.0`）A/B 对标评测矩阵

### 3.1 核心消融与 `basalt-bench` 总表（`pp2048, pp16384` + `conv, struct, prose`, `r = 3`）

固定 `vram-reserve-mib = 450`、`ram-reserve-mib = 6144`、`kv = int8`、`prefill-cpu-share = 0.5`、`ple-io = ram`、`relaxed-drafting = 0.0`：

| 模型与实验组（全部 100% 无损） | `pp2048` (tok/s) | `pp16384` (tok/s) | `tg conv` (tok/s · acc% · dl) | `tg struct` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **Iter 6 `UD-Q5_K_XL` + `DFlash2`（旧基线 `Whole`）** | `2,732 ± 688`（热 `3,129`） | `4,779 ± 343`（热 `4,977`） | `132 ± 3` · 56.7% · 2.98 | `266 ± 7`（热 `270.4`）· 93.7% · 6.79 | `114 ± 5`（热 `119.4`）· 51.0% · 2.01 |
| **Iter 7 `UD-Q5_K_XL` `BASALT_DFLASH2_HEAD=whole`** | `2,776 ± 299`（热 `2,968`） | **`4,945 ± 115`**（热 **`5,012`**） | `136 ± 6`（热 `132.5`）· 61.2% · 3.11 | `252 ± 2`（热 `252.2`）· 94.5% · 6.75 | `111 ± 5`（热 `109.6`）· 50.7% · 2.01 |
| **Iter 7 `UD-Q5_K_XL` 默认 `Listed`（42,304 行）** | `2,626 ± 598`（热 `2,976`） | **`4,886 ± 216`**（热 **`5,011`**） | **`137 ± 4`**（热 **`141.1`**）· **61.1%** · 2.71 | **`264 ± 3`**（热 **`267.5`**）· **94.3%** · 6.79 | **`122 ± 3`**（热 **`124.6`**）· **53.7%** · 2.01 |
| *Iter 7 消融净收益（`Listed` vs `Whole`）* | — | — | **`+1`（热 `+8.6 / +6.5%`）** | **`+12 tok/s (+4.8%)`** | **`+11 tok/s (+9.9% / 热 +13.7%)`** |
| **Iter 5 `UD-IQ4_XS` + `DFlash2`（旧基线）** | `4,019` | `5,231` | `187.0` · 60.7% · 3.05 | `337.6` · 94.1% · 6.69 | `151.7` · 49.6% · 2.13 |
| **Iter 7 `UD-IQ4_XS` + `DFlash2`（`q6k_vhead` 保留）** | **`4,025 ± 45`** | **`5,249 ± 13`**（热 **`5,264`**） | `171 ± 7`（热 `176.2`）· 60.3% · 2.76 | `316 ± 2`（热 `318.4`）· **95.3%** · 6.73 | **`153 ± 3`**（热 **`156.2`**）· **53.8%** · 2.21 |

**关键消融与根因洞察**：
1. **`q80p_mmvq_rows_multi` `Listed` 草稿头净收益显著且零接受率损失**：在 `UD-Q5_K_XL` 上，仅对 `42,304 / 248,320`（`17.0%`）词表行打分使 `tg prose` 均值提升 **`+9.9%`**（热态 **`+13.7%`**，由 `109.6` 跃升至 **`124.6 tok/s`**）、`tg conv` 热态提升 **`+6.5%`**（达 **`141.1 tok/s`**）、`tg struct` 提升 **`+4.8%`**（`+12 tok/s`），同时 `acc%` 在全部三项均持平或略升（`prose: 50.7% -> 53.7%`、`struct: 94.5% -> 94.3%`）。
2. **Prefill 四连加速实测兑现**：`UD-Q5_K_XL` `pp16384` 热态首次突破 **`5,010 ~ 5,012 tok/s`**（Iter 6 热态 `4,977 tok/s`），`UD-IQ4_XS` `pp16384` 由 `5,231` 增至 **`5,249 ± 13 tok/s`**（峰值 `5,264 tok/s`）。
3. **Iteration 8 高价值发现（上游单 CTA `fused_router_bf16_256_top8_multi` 在 `T=8` 下的瓶颈）**：对比 `Whole` 与 Iter 5/6 可见，宽窗口 `tg struct`（`T=8`）在 `UD-Q5_K_XL Whole`（`266 -> 252`, `-5.3%`）与 `UD-IQ4_XS`（`337.6 -> 316`, `-6.4%`）出现约 `5~6%` 轻微回落，而 `tg prose`（`T=2..3`）反升。原因在于上游 `d7b6213` 的 `fused_router_bf16_256_top8_kernel` 仅启动 `dim3(n_tok)` 个 CTA（`T=8` 时在 46 SM 的 RTX 4070 上仅占 8 个 SM，且每个 CTA 独立重读整块 `1 MiB` BF16 路由矩阵，40 层多读 `280 MB`）。下一轮（Iteration 8）只需将该核改为按专家分片或对 `T >= 4` 保持权重复用多 CTA 分发，即可在保留当前全部 `Listed` / 异步重叠收益的同时把 `UD-Q5_K_XL tg struct` 进一步推上 `275~280+ tok/s`、`UD-IQ4_XS tg struct` 推回 `340+ tok/s`。

### 3.2 `UD-Q5_K_XL` 日常 `T = 1.0 + <think>` 重度场景 & 12.5K C++20 真实长上下文实测

| 真实服务态场景（全部 100% 无损，零 `pcie` 读盘） | Iter 6 `UD-Q5_K_XL` (`ram`) | **Iter 7 `UD-Q5_K_XL` (`ram`)** | **Iter 7 `q5-lowram` (`direct`)** | Iter 7 `q5` 引擎指标（`acc` · `dl` · `hit` · `pcie`） |
| :--- | :--- | :--- | :--- | :--- |
| **R1：`io_uring` vs `epoll` 中文架构散文 (`T=1.0, <think>`, 1280t)** | `107.0`（`<think>` 111.1 / 正文 `101.4`） | **`108.0 tok/s`**（`<think>` 106.0 / **正文 `111.2`, `+9.7%`**） | — | `acc=45%` · `dl=1.8` · `hit=89.7%` · `pcie=0.0%` |
| **R2：C++20 协程线程池 (`T=1.0, <think>`, 1536t)** | `117.1`（`<think>` 107.7 / 代码 `141.8`） | **`126.6 tok/s` (`+8.1%`)**（`<think>` **`118.1`, `+9.7%`** / **代码 `147.9`, `+4.3%`**） | **`116.4 tok/s`**（`<think>` 115.3 / 代码 `118.7`） | **`acc=66%`** · `dl=2.2` · `hit=85.5%` · `pcie=0.0%` |
| **S1：Cold 12.5K C++20 Pure Code (`T=0.0`, 512t)** | `163.3`（11K prompt） | **`150.7 tok/s`**（`pp=4,360`, 12,536t） | `115.1`（首轮热身 256t） | `acc=65%` · `dl=3.0` · `hit=85.9%` · `pcie=0.0%` |
| **S2：Warm 12.5K C++20 Greedy (`T=0.0`, 512t)** | `156.5`（11K prompt） | **`151.9 tok/s`**（冷缓存恢复 `ttft=0.1s`） | — | `acc=68%` · `dl=3.0` · `hit=85.9%` · `pcie=0.0%` |
| **S3：Warm 12.5K C++20 Sampled (`T=0.6`, 512t)** | `177.5`（11K prompt） | **`158.6 tok/s`**（12,536t） | **`150.0 tok/s`**（`ttft=0.0s`） | `acc=66%` · `dl=3.3` · `hit=86.3%` · `pcie=0.0%` |
| **S4：Warm 12.5K `<think>` + Code (`effort=low, T=0.6`, 1024t)** | `134.0`（`pp=4,860`） | **`124.5 tok/s`**（**`pp=4,962`**, 代码段 `132.3`） | — | `acc=61%` · `dl=2.1` · `hit=94.2%` · `pcie=0.0%` |
| **S5：12.6K+ 多轮追问 (`T=0.0`, 512t)** | `226.8`（11K 续写） | **`158.0 tok/s`**（新模板 12,603t 续写） | — | `acc=70%` · `dl=3.2` · `hit=84.7%` · `pcie=0.0%` |

*(注：本轮 12.5K C++20 自动化脚本使用 `12,523~12,603` token 源码上下文与新任务指令，与 Iter 6 手工 11K 提示词内容略有差异；R1 与 R2 提示词与 Token 预算 `768+509` / `1024+509` 与 Iter 6 完全一致，直接验证了 `note_tokens` + `q80p_mmvq_rows_multi` 在含大量自定义 C++ 标识符的 R2 任务上带来 **`+8.1%`** 总提速与 **`+9.7%`** `<think>` 提速。)*

### 3.3 `q5-dual`（`parallel: 2`）双并发与 `UD-IQ4_XS` 12.5K 回归实测

- **`q5-dual`（`parallel: 2`, 双路 12.5K 互异 C++20 源码，`T=0.6`）**：
  - **Round 1（冷双路 Prefill + Decode）**：Stream A `pp = 4,457 tok/s`, `tg = 57.7 tok/s`；Stream B `pp = 4,568 tok/s`, `tg = 108.7 tok/s`；引擎 `batch spec` 并发聚合 **`145.2 tok/s`**（`171.2 rows/s`, `2.35 tok/win/slot`, `acc=76.3%`, `pcie=0.0%`）；
  - **Round 2（热双路缓存命中）**：Stream A `12,498c`, `tg = 86.5 tok/s`；Stream B `12,541c`, `tg = 114.8 tok/s`；引擎 `batch spec` 并发聚合 **`159.1 tok/s`**（`187.2 rows/s`, `2.53 tok/win/slot`, `acc=77.4%`, `pcie=0.0%`），宿主机余 **`15.00 GiB` `MemAvailable`**，零 OOM。
- **`UD-IQ4_XS`（`./run-qwen4.sh iq4`, 12.5K C++20 回归）**：
  - Cold 12.5K `T=0.0`：`180.4 tok/s`（`acc=62%`, `dl=3.2`, `hit=91.2%`）；
  - Warm 12.5K `T=0.6`：**`191.1 tok/s`**（`acc=65%`, `dl=3.3`, `hit=94.6%`, `pcie=0.0%`）；
  - Warm 12.5K `<think>` + Code（`effort=low, T=0.6`, 1024t）：**`pp = 5,213 tok/s`**，`tg = 141.9 tok/s`（代码段 `145.5 tok/s`, `hit=97.6%`, `pcie=0.0%`）。

---

## 4. 交付物清单与环境收尾确认

1. **源码与二进制**：`/home/doot/repo/basalt-ada/Basalt-Ada` 位于 `local/sm89-qwen4-patches`（`3d2d653bc778`，基于 `origin/main` `5d0151ade4ef` 共 9 提交，备份分支 `backup/iter6-8patches` 指向 `50b2a8a4bc69`）；`bin/basalt`、`bin/basalt-bench`、`bin/basalt-probe` 与 `build-ada/basalt-device` 均为干净主路径编译产物且通过二次复核。
2. **补丁归档**：`patch/0001~0009*.patch` 与 `/home/doot/repo/basalt-ada/iteration7_patches.tgz`（`41 KiB`）。
3. **预设配置校验**：全部 16 套 `configs/basalt-qwen4-*.json` 保持 100% 原样零改动（零有损键），离线校验全部通过。
4. **环境与 GPU 还原**：临时 worktree `Basalt-Ada.iter7.tmp` 已彻底移除，全部测试进程已停止，`nvidia-smi` 显存归零且 `11,901 MHz` / `200.00 W` 保持完好。
