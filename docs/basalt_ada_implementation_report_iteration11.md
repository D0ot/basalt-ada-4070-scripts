# Basalt-Ada Iteration 11 (`iter/v11`) 实施报告（双分支统一收敛、上游审计、`IQ1_M` 双行 LUT、`hc8_up_q8` 融合消融与 `64K–480K` 超长上下文交叉实测）

* **实施日期**：2026-12-07
* **参考方案与自动化脚本**：`docs/basalt_ada_deployment_plan_iteration11.md`、`tests/bench-longctx.py`、`tests/test-iter11.sh`、`build-basalt.sh`、`run-qwen4.sh`
* **原始测试报告与证据目录**：
  * 自动汇总测试报告：`docs/basalt_ada_test_results_iteration11.md`（原始日志 `/tmp/basalt-iter11-full-20261207-155500`）
  * 纯自回归 `T=1` 可控消融原始 JSON：`/tmp/basalt-iter11-full-20261207-155500/ab_t1_q8_{1,0}.json`
* **双仓版本对齐**：外层脚本仓 `D0ot/basalt-ada-4070-scripts` (`iter/v11`) <-> 内层引擎仓 `D0ot/Basalt-Ada` (`iter/v11` @ `0ec0d28efe1d`，基于 `iter/v10-gsq@83a056cd8998` 新增 6 笔线性语义化原子提交 `patch/0038..0043-*.patch`，全量 `0001..0043` 同步归档至 `iteration11_patches.tgz` 且经 `git am` 0-diff 回放至 `5d0151ade4ef` 验证通过；零 CMake 侵入修改；隔离构建 `Basalt-Ada/build-v11/` 全部 31 个目标，已激活至 `Basalt-Ada/bin/`)
* **硬件基线**：NVIDIA GeForce RTX 4070 12 GB（`sm_89`, 46 SMs, Driver `620.85.02`, CUDA `13.2.51`, `clocks.max.memory = 11,901 MHz` / `200.00 W`, 基准前空闲显存 `11,922 MiB`）+ AMD Ryzen 9 9950X（16C/32T, AVX-512/AVX-VNNI）+ 64 GB DDR5-6000 + ZRAM（`16 GiB zstd`）+ Samsung 990 Pro NVMe SSD（`Linux 7.3.7-arch1-1`, `ulimit -l = 8192`）
* **无损标准**：全程 **100% 严格无损**（`relaxed-drafting = 0.0`，`basalt-bench -o json` 校验 `lossy = []`，固定随机种子 `seed = 42`，触发主体 `agent`）

---

## 1. 核心成果概览

1. **完成 `iter/v10` 与 `iter/v10-gsq` 双分支统一收敛，构建单套全栈 `build-v11`（31 个目标编译仅需 ~2 分钟）**：
   * 在单套 `Basalt-Ada/build-v11/` 二进制中同时无损服务 `UD-IQ4_XS`、`UD-Q5_K_XL` 与 `GSQ-RCO-IQ3_XXS + Q8_0 Engram` 全部 **9 套正交 v2 JSON 预设**。
   * 吸收上游 `jesdga95/basalt` (`v0.7.1`) 经源码级甄别的高价值更新，形成 **6 笔语义化原子提交（`patch/0038..0043`）**：
     * **Commit 1 (`0038`)**：10 层全显存 QSA 共享单份 GPU 恒等页表并移除单卡无意义的 CPU miss 二次 staging；在 `gsq-512k` `256K / 384K / 480K` 实测中直接转化为 **`+10 / +7 / +15` 个额外存活热专家槽位**。
     * **Commit 2 (`0039`)**：解耦 `dm_experts_gu` / `dm_experts_down`（消除 69 路笛卡尔积模板膨胀）并拆分 `dec_moe_vram.cu` / `pk_moe.cu` 编译单元，同时加固超长上下文 `prompt_split` 周期检查点生命周期；`build-v11` 全量编译耗时大幅缩短。
     * **Commit 3 (`0040`)**：为 `GSQ-RCO` Layer 1 (`IQ1_M`, `type 29`) 补齐 2-row 共享内存 LUT 内核 `gu2::Fmt2<29>`，将 `T=8 glue` 耗时从 `v10-gsq` 的 **`172.15 us` (`157 GB/s`)** 压低至 **`150.58 us` (`179 GB/s`)**（提速 **`-21.6 us` / `-12.5%`**，反超 `route+grouped` 的 `173.15 us`），且 40 层真权重 `all bitwise equal`。
     * **Commit 4 (`0041`)**：全新重构 **Half-0（30 层 GDN + 10 层 QSA）与 `output_hc` 内联 `block_q8_1` 激活量化融合**（`hc8_up_q8_kernel<TB>`，Half-1 FFN 零改动，带 `BASALT_HC8_ATTN_Q8=0/1` 零重编开关），每验证窗口砍掉 **41 次** 串行 `native_quantize_q8_1` launch 与全局显存往返；实测 `hc8_parity` 逐比特等价、纯自回归 `T=1` 稳定提速 **`+2.17%`**（`-0.156 ms/tok`）、`T=2..4` 投机窗提速 **`-0.8% ~ -0.9%`**、`T=8` 零退化——**满足全部门禁判据，正式保留 `default = 1`**。
     * **Commit 5 (`0042`)**：修复 `<think>` 内嵌行首 `<tool_call>\n<function=` 解析防泄漏（`#1391`）、跳过 Codex `/v1/responses` 回放的 `additional_tools`，并为 `DFlash2` `candidate_pairs/walk` 启用 `launch_pdl`。
     * **Commit 6 (`0043`)**：现场修复 `sm_89` 构建与单测验证中暴露的 2 处遗漏——在 `dec_moe_vram.cu:31` 补齐 `BASALT_CUDA_CC >= 90 &&` 编译条件，以及在 `hc8_parity.cpp:268` 为 `native_quantize_q8_1` 创建显式非空 CUDA stream `st_q8`。

2. **用 `64K -> 480K` 实测完整验证“槽位容量 × 弹性 KV 收缩”交叉律，`GSQ-RCO` 在多并发与长上下文实现结构性大胜**：
   * 全部 **28 组**（Phase 0 `v10-gsq` 14 组 + Stage 4 `v11` 14 组）`64K → 480K` 超长上下文测试达成 **100%（84/84）3-Needle 大海捞针召回**，且全程空闲 RAM 保持 `>= 22.1 GiB`（`v11` 下 `26.6–35.5 GiB`）。
   * **`parallel=2` 双并发（Stage 3）**：`gsq-dual` 聚合吞吐 **`103.6 tok/s`**（`9.88 s`，热命中 `95.8%`）对比 `iq4-dual` `80.2 tok/s`（`12.77 s`，热命中 `89.1%`），领先 **`+29.2%`** 且空闲 RAM 多 `+4.30 GiB`。
   * **超长上下文交叉点标定（`v11` 实测）**：
     * `<= 16K`：`UD-IQ4_XS` 与 `GSQ-RCO` 热命中均饱和（`98.5%` vs `99.3%`），`UD-IQ4_XS` 在满窗 `tg struct` 凭更轻反量化略快 `+3–4%`（`419.8` vs `403.4–407.8 tok/s`）。
     * **`64K–128K`（`256K int8`）**：**第一交叉区**——`UD-IQ4_XS` 命中率滑落至 `84.5%–87.3%`（`4,065–4,550` 槽），`GSQ-RCO` 维持 `97.1%–97.3%`（`6,123–6,827` 槽），单窗耗时已反超 `-10.8% ~ -18.0%`。
     * **`224K`（`256K int8`）**：`GSQ-RCO` 存活槽位 **`5,139`** 仍高于 `UD-IQ4_XS` 的 0-token 初始满血容量（`4,965`），解码吞吐 **`262.8` vs `189.8 tok/s`（`+38.5%`**；Phase 0 `263.6` vs `210.8`，`+25.0%`）。
     * **`384K–480K`（`512K k8v4 YaRN 2x`）**：`480K` 极限深度下 `UD-IQ4_XS` 收缩至 `2,231` 槽 / `67.2%` 命中 / `179.5 tok/s`（`23.25 ms/w`），`GSQ-RCO` 仍保有 **`3,451` 槽 / `84.3%` 命中 / `244.6 tok/s`**（`20.81 ms/w`），领先 **`+36.3%`**（Phase 0 `222.0` vs `143.2`，**`+55.0%`**）且空闲 RAM 多 `+4.07 GiB`。

3. **实验期间同步校准 2 项测试基准工具细节**：
   * 实测 `tests/bench-longctx.py` 混合 C++/十六进制/LaTeX 语料在 Qwen4 BPE 下实际密度为 **`2.984 chars/token`**（原估算 `3.45` 偏高 `15.6%`，导致 `224K` 膨胀至 `264,857 > 262,144` 报 HTTP 400）；校准 `CHARS_PER_TOKEN = 2.98` 后，`64K–480K` 各档实际 token 数误差收敛在 `0.5%` 以内。
   * 在 `tests/test-iter11.sh` 中修正本机默认 `GSQ_GGUF` 路径（`/mnt/storage/doot/models/ista-lab-qwen4/...`）、为临时评测服务追加 `--conversation-cache-disk-mib 0` 以严格隔离 Phase 0 / Stage 3 / Stage 4 并保护生产磁盘 `conv_cache`，并修正 Layer 1 `IQ1_M` 微基准提取正则。

---

## 2. `Basalt-Ada` 语义化提交与补丁归档清单（`0038..0043`）

基线：`iter/v10-gsq` (`83a056cd8998`，已含 `0001..0037`)；以下 6 笔提交归档于 `patch/0038..0043-*.patch` 并全量打包至 `iteration11_patches.tgz`（43 份补丁在临时克隆中基于 `5d0151ade4ef` 执行 `git am` 回放，与 `iter/v11@0ec0d28efe1d` **0 diff**）：

| 补丁序号 | Commit SHA | Commit 标题（Conventional Commits） | 验证摘要 |
| :---: | :---: | :--- | :--- |
| **`0038`** | `5459d0598306` | `perf(qwen4exp): share QSA identity page table and drop 1-card staged CPU misses` | 512K 实测额外释放 `+7 ~ +15` 个热专家显存槽位，`qsa_parity` / `qsa_dec_attn_parity` 全绿 |
| **`0039`** | `4ee9b86e3031` | `refactor(qwen4exp): decouple dm_experts gu/down dispatch, split dec_moe TUs, and hold split checkpoints` | `dm_experts` 线性分发编译提速，69 对全部保留，`dec_moe_parity` 全 40 层逐比特等价 |
| **`0040`** | `7271f91ffe51` | `perf(qwen4exp): add gu2 Fmt2<29> 2-row shared-LUT decoder for IQ1_M experts` | Layer 1 `IQ1_M/IQ2_XXS` `T=8 glue` `172.15 → 150.58 us`（`-12.5%`），`0 of 122880 differ` |
| **`0041`** | `576d6cf3c23d` | `perf(qwen4exp): fuse Half-0 and output_hc inline q8_1 activation quantization into hc8_up` | `hc8_parity` 逐比特等价，纯 `T=1` 提速 `+2.17%`、`T=2..4` `-0.8% ~ -0.9%`、`T=8` 零退化（保留默认开启） |
| **`0042`** | `2155bdf4604f` | `fix(serve): handle tool calls inside thinking blocks, skip Codex additional_tools, and enable candidate_path PDL` | `serve/tests` + `test_convert` 98 项 Python 单测全绿 |
| **`0043`** | `0ec0d28efe1d` | `fix(qwen4exp): guard sm_90 TMA dispatch in dec_moe_vram and pass explicit stream in hc8_parity` | 修复 `sm_89` 宿主编译期 `dm_vram_tma_blocks` 报错与 `hc8_parity` 显式 stream 校验 |

---

## 3. 配置校验、27 项算子门禁与关键微基准（Stage 0 & Stage 1）

* **Stage 0**：全部 9 套正交 v2 JSON 配置（`qwen4-{iq4,q5,gsq}-{256k,512k,dual}.json`）离线强校验全过，无 `--relaxed-drafting`；Python 单元测试 `tools.convert.test_convert` + `serve.tests.{test_call_in_thinking,test_responses,test_content_fences,test_quoted_think_end}` **98/98 PASS (`7.914s`)**；`tests/bench-longctx.py --self-test` PASS。
* **Stage 1（`Basalt-Ada/build-v11/`）**：全部 **27 项** CUDA/AVX-512/MMQ/QSA/KV 门禁 **27/27 PASS (`rc=0`)**，包括：
  * `dec_moe_parity --gsq`（27 对）、`--kq`、`--nvfp4`、`--gsq 0,13,23 --bench`、**40 层真权重 `<GSQ_GGUF> 0..39`**、**14 种唯一配对 `<GSQ_GGUF> --bench`** 全部 `all bitwise equal`；
  * 新增 QSA/KV 专项门禁 `qsa_parity --selftest`、`qsa_scores_parity 20`、`kv_q8_parity`（worst INT8 vs FP16 = `0.590` step）、`kv_hybrid_parity` 全过；
  * `hc8_parity --bench`、`dec_gdn_parity --bench`（`T=8 gdnf3 = 130.84 us, 191 GB/s`）、`gdn_seg_split_parity`、`dense_ops_parity`、`route_window_parity`、`q6k_head_parity`、`q80_vhead_parity`、`native_grouped_parity --glue`、`qsa_dec_attn_parity`、`ple_q5_1_parity`、`iq_avx512_test`、`iq1_avx2_test`、`prefill_mmq_kq_test`、`prefill_mmq_iq1s_test`、`conversation_cache_test`（15,337 项）、`qwen4exp_ple_io_test`、`qwen4exp_pin_plan_test` 全部 `0 FAIL`。

### 3.1 Commit 3 (`gu2::Fmt2<29>`) 真权重 Layer 1 对比（`dec_moe_parity <GSQ_GGUF> --bench`）

| 代表层 | Gate/Up → Down 量化组合 | `iter/v10-gsq` `T=8 glue` | `iter/v11` `T=8 route+grouped` | `iter/v11` `T=8 glue` (landed) | 净提升 |
| :---: | :--- | ---: | ---: | ---: | :---: |
| **Layer 1** | **`IQ1_M (29) / IQ2_XXS (16)`** | `172.15 us` (`157 GB/s`) | `173.15 us` (`156 GB/s`) | **`150.58 us` (`150.15 us`, `179 GB/s`)** | **`-21.6 us` (`-12.5%`)** |
| Layer 0 | `IQ2_XXS (16) / IQ3_S (21)` | `132.27 us` (`232 GB/s`) | `150.61 us` | `132.63 us` (`132.06 us`, `232 GB/s`) | 持平（回归零退化） |
| Layer 13 | `IQ3_XXS (18) / IQ3_S (21)` | `132.17 us` (`275 GB/s`) | `150.34 us` | `132.45 us` (`131.85 us`, `274 GB/s`) | 持平（回归零退化） |
| Layer 40 (MTP) | `Q4_K (12) / Q4_K (12)` | `149.37 us` (`379 GB/s`) | `151.16 us` | `149.83 us` (`149.36 us`, `378 GB/s`) | 持平（回归零退化） |

### 3.2 Commit 4 (`hc8_up_q8_kernel`) `2048×256` 独立 vs 内联 `q8_1` 微基准（`hc8_parity --bench`）

* 逐比特校验：`read 2048x256 inline q8_1 vs native_quantize_q8_1: bitwise`

| 窗口 `T` | `hc8_gr` 冷 L2 (us) | 冷 L2 `sep (gr+q8)` vs `fused` (us) | 冷态净收益 | 热 L2 `sep (gr+q8)` vs `fused` (us) | 热态净收益 |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `T=1` | `24.28` | `25.77` vs **`24.56`** | **`-1.21 us`** | `15.90` vs **`14.80`** | **`-1.10 us`** |
| `T=2` | `24.65` | `26.34` vs **`24.82`** | **`-1.52 us`** | `17.80` vs **`17.01`** | **`-0.78 us`** |
| `T=4` | `27.54` | `29.16` vs **`28.05`** | **`-1.11 us`** | `22.38` vs **`21.70`** | **`-0.68 us`** |
| `T=8` | `36.79` | `38.13` vs **`38.07`** | **`-0.07 us`** | `32.07` vs `32.72` | `+0.65 us` |

> 实际推理中 40 层 `hc8` 权重总量 ~180 MB 远超 RTX 4070 的 36 MB L2，运行态始终对应**冷 L2**（全 `T=1..8` 均为正收益）。

---

## 4. 严格无损 `basalt-bench` 与 Commit-4 精确消融（Stage 2，`seed=42, rd=0.0`）

### 4.1 端到端吞吐、显存常驻槽位与解码热命中率

| 组别（`build-v11`） | 显存槽位（占比） | 锁页 RAM / 启动 Free RAM | `tg` 热命中率 (`conv / struct / prose`) | `pp2048` 均 / 热 | `pp16384` 均 / 热 | `tg conv` 冷 / 热 · acc · dl | `tg struct` 冷 / 热 · acc · dl | `tg prose` 冷 / 热 · acc · dl |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- | :--- | :--- |
| **UD-IQ4_XS (`HC8_ATTN_Q8=1` 默认)** | `4,921` (`48.1%`) | `16.86` / `26.79 GiB` | `94.0% / 98.4% / 96.4%` | **4,022** / `4,080` | **5,251** / `5,241` | 207.8 / **208.5** · 53.0% · 2.96 | 422.7 / **419.8** · 94.3% · 6.84 | 189.0 / **189.3** · 49.4% · 2.28 |
| **UD-IQ4_XS (`HC8_ATTN_Q8=0` 消融)** | `4,921` (`48.1%`) | `16.86` / `26.72 GiB` | `93.8% / 98.5% / 95.8%` | **4,006** / `4,084` | **5,248** / `5,243` | 208.2 / **240.1** · 57.7% · 3.13 | 423.1 / **419.7** · 94.2% · 6.82 | 185.9 / **177.1** · 45.1% · 2.32 |
| **GSQ-RCO (`v11` · PLE RAM)** | **`7,360` (`71.9%`)** | **`11.71` / `35.76 GiB`** | **`97.9% / 99.3% / 98.6%`** | **4,157** / `4,182` | **5,155** / `5,169` | 200.4 / **234.4** · 59.3% · 2.79 | 402.6 / **403.4** · 93.5% · 6.81 | 180.7 / **183.0** · 47.7% · 2.14 |
| **GSQ-RCO (`v11` · PLE Direct)** | **`7,360` (`71.9%`)** | **`11.71` / `36.15 GiB`** | **`98.2% / 99.3% / 98.3%`** | **4,015** / `4,188` | **5,140** / `5,163` | 187.8 / **231.3** · 56.3% · 2.71 | 405.2 / **407.8** · 93.9% · 6.85 | 191.7 / **182.7** · 49.8% · 2.18 |

* 与 `iter/v10-gsq` 相比，`GSQ-RCO` 在 `v11` 下得益于 Commit 3 (`gu2::Fmt2<29>`) + Commit 4 (`hc8_up_q8_kernel`)，`tg conv` 热态由 `219.0 / 221.9` 升至 **`234.4 / 231.3 tok/s`**，`GSQ Direct` `tg struct` 由 `403.5` 升至 **`407.8 tok/s`**，且 `GSQ Direct` `tg conv` 逐窗中位数全面收窄（`T=2: 8.76 → 8.61 ms`、`T=3: 9.92 → 9.82 ms`、`T=4: 11.10 → 10.95 ms`、`T=6: 13.84 → 13.74 ms`）。

### 4.2 Commit 4 (`BASALT_HC8_ATTN_Q8=1` vs `0`) 严格无噪声消融判定

1. **投机解码逐窗耗时（`UD-IQ4_XS`, Stage 2 `verify_ms_by_t` 双次均值）**：
   * `tg conv` 全宽度正收益：`T=2: -0.077 ms (-0.89%)`、`T=3: -0.088 ms (-0.90%)`、`T=4: -0.087 ms (-0.79%)`、`T=8: -0.072 ms (-0.45%)`（单次 `tok/s` 差异源于 `T=0.6` 采样下 `dl=2.96` vs `3.13` 波动，对应 `tg prose` 反向表现为 `189.3` vs `177.1 tok/s`）。
   * 确定性 `tg struct`（`temperature=0`, 精确 `7,230` tokens）：`422.7 / 419.8`（`T=8: 16.398 ms`）vs `423.1 / 419.7`（`T=8: 16.410 ms`），零退化且略快 `-0.013 ms`。
2. **补充纯自回归 `T=1` 严控消融（`--spec 0 --suffix-draft 0 --seed 42`，预加载 `qwen4exp-41x256.prof`）**：

| 场景（Rep） | 生成 Token 数（`Q8=1` vs `Q8=0`） | `BASALT_HC8_ATTN_Q8=0` (`tok/s` · `vbt[1]`) | `BASALT_HC8_ATTN_Q8=1` (`tok/s` · `vbt[1]`) | 端到端净收益 |
| :--- | :---: | ---: | ---: | ---: |
| `tg conv` (Rep 1) | `1200` vs `1200`（逐 token 一致） | `134.11` · `7.328 ms` | **`136.83`** · **`7.179 ms`** | **`+2.03%`** (`-0.149 ms`) |
| `tg conv` (Rep 2) | `1088` vs `1088`（逐 token 一致） | `133.86` · `7.332 ms` | **`136.91`** · **`7.170 ms`** | **`+2.28%`** (`-0.162 ms`) |
| `tg prose` (Rep 1) | `1200` vs `1200`（逐 token 一致） | `135.01` · `7.308 ms` | **`138.24`** · **`7.144 ms`** | **`+2.39%`** (`-0.164 ms`) |
| `tg prose` (Rep 2) | `1186` vs `1186`（逐 token 一致） | `134.97` · `7.312 ms` | **`137.66`** · **`7.163 ms`** | **`+1.99%`** (`-0.149 ms`) |

* **门禁结论**：**保留 `BASALT_HC8_ATTN_Q8=1` 作为默认开启**——4 轮输出逐 token 100% 一致，纯 `T=1` 稳定提速 **`+2.17%`**（41 处融合平均每处端到端净省 `3.8 us`），`T=2..4` 提速 `~0.8%–0.9%`，`T=8` 零退化。

---

## 5. ~13.8K 上下文 `<think>` + C++20 真实 HTTP 流式与 `parallel=2` 双并发（Stage 3）

### 5.1 单路 ~13.8K HTTP SSE 流式实测（`seed=42`, `enable_thinking=True`）

| 场景（`build-v11`） | 温度 | 显存槽位 | TTFT (s) | Prefill | 引擎 Decode (tok/s) | 客户端 SSE (tok/s) | 接受率 / 窗口 | 热命中率 | 空闲 RAM | 稀有标识符 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `iq4` (UD-IQ4_XS · RAM PLE) | `0.6` | `4,965` (`7.88 GiB`) | `2.5` | `5,147.3` | **173.3** | `173.8` | `45.0% / 2.02` | `94.9%` | `31.09 GiB` | **PASS** |
| `iq4` (UD-IQ4_XS · RAM PLE) | `1.0` | `4,965` (`7.88 GiB`) | `0.0` | `cached (26 ms)` | **188.0** | `188.6` | `51.9% / 2.22` | `92.2%` | `30.95 GiB` | **PASS** |
| `gsq` (GSQ-RCO · RAM PLE) | `0.6` | `7,333` (`8.03 GiB`) | `2.5` | `5,110.2` | **198.6** | `199.3` | `56.2% / 2.40` | `97.9%` | `36.01 GiB` | **PASS** |
| `gsq` (GSQ-RCO · RAM PLE) | `1.0` | `7,333` (`8.03 GiB`) | `0.0` | `cached (27 ms)` | **165.0** | `165.5` | `45.3% / 1.85` | `99.1%` | `35.87 GiB` | **PASS** |
| `gsq-lowram` (GSQ-RCO · Direct) | `0.6` | `7,333` (`8.03 GiB`) | `2.5` | `5,111.7` | **177.6** | `178.2` | `49.9% / 2.05` | `98.8%` | `35.39 GiB` | **PASS** |
| `gsq-lowram` (GSQ-RCO · Direct) | `1.0` | `7,333` (`8.03 GiB`) | `0.0` | `cached (26 ms)` | **180.7** | `181.2` | `52.8% / 2.01` | `99.3%` | `35.21 GiB` | **PASS** |

### 5.2 `parallel=2` 共享 256K KV 池双并发实测（`iq4-dual` vs `gsq-dual`）

| 模式 | 初始显存槽位 | 墙钟耗时 | 聚合吞吐 (`tok/s`) | Slot A / B 生成数 | 热命中率 | 空闲 RAM | 状态 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `iq4-dual` (`UD-IQ4_XS`) | `4,965` (`7.88 GiB`) | `12.77 s` | `80.2` | `512 / 512` | `89.1%` | `29.63 GiB` | **PASS** |
| **`gsq-dual` (`GSQ-RCO` Direct PLE)** | **`7,333` (`8.03 GiB`)** | **`9.88 s`** | **`103.6` (`+29.2%`)** | `512 / 512` | **`95.8%`** | **`33.93 GiB`** | **PASS** |

---

## 6. `64K -> 480K` 超长上下文弹性收缩与交叉点实测（Phase 0 `v10-gsq` vs Stage 4 `v11`）

### 6.1 `v11`（`build-v11`）全深度横向对比（`UD-IQ4_XS` vs `GSQ-RCO-IQ3_XXS`）

> 全部 28 组测试（Phase 0 14 组 + Stage 4 14 组）均获得 **3/3（84/84 = 100%）** Sentinel 精确召回；实测弹性 KV 扩容每 1K token 显存增量较方案理论值更精简（`256K int8` 约 `~11.8 MiB/1K tok`，`512K k8v4` 约 `~9.1 MiB/1K tok`），因此在 `480K` 极限深度下仍能保持充裕的常驻热专家与 0 驱逐崩溃。

| KV 模式 & 深度（实测 Prompt Tokens） | `UD-IQ4_XS` 存活槽位 · 命中率 | `GSQ-RCO` 存活槽位 · 命中率 | `UD-IQ4_XS` (`tok/s` · `dl` · `ms/w`) | `GSQ-RCO` (`tok/s` · `dl` · `ms/w`) | `GSQ-RCO` 对比优势（`v11` / `Phase 0`） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`256K int8` · `64K`** (`65,149`) | `4,550` · `87.3%` | **`6,827` · `97.3%`** | `256.4` · `4.07` · `15.88 ms` | `219.1` · `3.10` · **`14.16 ms`** | 命中 `+10.0 pp`，单窗快 **`-10.8%`**（Phase 0 `tok/s +23.9%`） |
| **`256K int8` · `128K`** (`130,638`) | `4,065` · `84.5%` | **`6,123` · `97.1%`** | `238.6` · `3.95` · `16.53 ms` | `195.6` · `2.65` · **`13.55 ms`** | 命中 `+12.6 pp`，单窗快 **`-18.0%`**（Phase 0 `tok/s +13.3%`） |
| **`256K int8` · `224K`** (`228,860`) | `3,385` · `85.8%` | **`5,139` · `92.7%`** | `189.8` · `3.12` · `16.45 ms` | **`262.8`** · `4.28` · **`16.28 ms`** | 槽位仍超 IQ4 满血，**`tok/s +38.5%`**（Phase 0 `+25.0%`） |
| **`512K k8v4` · `128K`** (`130,638`) | `4,274` · `86.4%` | **`6,430` · `96.6%`** | `227.1` · `3.72` · `16.36 ms` | **`276.8`** · `4.94` · `17.85 ms` | 命中 `+10.2 pp`，**`tok/s +21.9%`** |
| **`512K k8v4` · `256K`** (`261,777`) | `3,521` · `83.3%` | **`5,343` · `93.7%`** | `184.9` · `3.05` · `16.48 ms` | **`251.4`** · `4.76` · `18.93 ms` | 命中 `+10.4 pp`，**`tok/s +36.0%`** |
| **`512K k8v4` · `384K`** (`392,754`) | `2,775` · `74.8%` | **`4,246` · `87.1%`** | `214.6` · `4.76` · `22.17 ms` | **`229.7`** · `4.21` · **`18.31 ms`** | 命中 `+12.3 pp`，低 `dl` 下仍 **`tok/s +7.0%` / 单窗快 `-17.4%`**（Phase 0 `+40.7%`） |
| **`512K k8v4` · `480K`** (`490,954`) | `2,231` · `67.2%` | **`3,451` · `84.3%`** | `179.5` · `4.17` · `23.25 ms` | **`244.6`** · `5.09` · **`20.81 ms`** | 命中 **`+17.1 pp`**，**`tok/s +36.3%` / 单窗快 `-10.5%`**（Phase 0 `+55.0%`） |

### 6.2 `v11` 相比 `v10-gsq`（Phase 0）超长上下文收益要点

* **Commit 1 显存红利可量化验证**：在完全一致的 KV 扩容字节与相同模型包下，`v11` 在 `gsq-512k` `256K / 384K / 480K` 分别多保留 **`+10 / +7 / +15` 个热专家槽位**（`3,436 → 3,451`），`iq4` 与 `gsq-lowram` 亦稳增 `+1 ~ +5` 槽。
* **极限深度速度跃升**：`gsq-512k` 在 `480K` 下 `v11` 达 **`244.6 tok/s`**（`20.81 ms/w`, `dl=5.09`, `hit=84.3%`），较 Phase 0 `v10-gsq` 的 `222.0 tok/s`（`21.04 ms/w`, `dl=4.67`, `hit=80.4%`）在更大验证窗口下依然缩短了单窗耗时并提升 **`+10.2%`** 吞吐；`gsq-lowram` 在 `224K`（近似 `dl` `4.28` vs `4.50`）单窗耗时由 `17.09 ms` 降至 **`16.28 ms`（`-4.7%`）**。
* **64 GB 内存安全护栏完美达标**：在 `480K` 满载下，`gsq-512k`（`--ple-io direct`）保持 **`30.84 GiB`** 空闲 RAM（`iq4-512k` 为 `26.77 GiB`），全程无 ZRAM 抖动。

---

## 7. 统一 `iter/v11` 生产部署选型建议

| 场景 | 推荐启动命令（默认自动匹配 `build-v11`） | 实测亮点 |
| :--- | :--- | :--- |
| **短/中上下文 Coding Agent 主力（`<= 64K`）** | `./run-qwen4.sh`（即 `iq4`） | `UD-IQ4_XS` 256K `int8`，`tg struct = 419.8 tok/s`，纯 AR `T=1` 提速 `+2.17%` |
| **超长上下文仓库审计（`128K–480K`）** | `./run-qwen4.sh gsq-512k`（或 `gsq-lowram`） | `GSQ-RCO` 480K 仍达 **`244.6 tok/s`**（领先 IQ4 `+36%~+55%`），`3/3` 满召回，空闲 RAM `> 30 GiB` |
| **日常多任务双并发（`parallel=2`, Hermes Agent）** | `./run-qwen4.sh gsq-dual` | 聚合 **`103.6 tok/s`**（领先 `iq4-dual` **`+29.2%`**），热命中 `95.8%`，Direct PLE 省 `20.3 GiB` 内存 |
| **高精度深度技术调研（5-bit 无损）** | `./run-qwen4.sh q5` / `q5-lowram` / `q5-512k` | 同一 `build-v11` 二进制无缝兼容，继承 Commit 1/2/4/5 全部收益 |
