# Basalt-Ada Iteration 10-GSQ (`iter/v10-gsq`) — `GSQ-RCO-IQ3_XXS` + `INT8` Engram 模型处理、架构适配与试验方案

## 1. 目标、分支拓扑与提交规范

本专项基于已完成实测收口的 **`iter/v10`**（`Basalt-Ada@e39cb2166704` / `scripts@188f7fe4737a`），在内外双仓库同步构建 **`iter/v10-gsq`** 分支，完整打通 **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO` (`IQ3_XXS`, `3.25 bpw`) + 本地 `INT8` (`Q8_0`) 量化 Engram (`per_layer_token_embd.weight`)** 在 **RTX 4070 12 GB (`sm_89`) + Ryzen 9 9950X + 64 GB DDR5 + Samsung 990 Pro NVMe** 上的单文件 `.basalt` 打包、密码学审计与 **100% 严格无损（`relaxed-drafting = 0.0`）** 推理试验。

### 1.1 双仓对齐与隔离构建映射

| 仓库 / 目录 | 分支 / 路径 | 基线起点 | 本轮语义化原子提交 |
| :--- | :--- | :--- | :--- |
| 内层引擎仓 `D0ot/Basalt-Ada` | `iter/v10-gsq` | `iter/v10` (`e39cb2166704`) | 3 笔自包含 Conventional Commits（对应 `patch/0033..0035`） |
| 外层脚本仓 `D0ot/basalt-ada-4070-scripts` | `iter/v10-gsq` | `iter/v10` (`188f7fe4737a`) | 2 笔自包含 Conventional Commits（流水线/配置/测试器 + 试验方案/Agent 手册） |
| 本地隔离构建目录 | `Basalt-Ada/build-v10-gsq/` | 由 `./build-basalt.sh v10-gsq --testing` 自动构建 | 与 `build-v10/`、`build-v9/` 并存，零 CMake 侵入 |

### 1.2 语义化 Conventional Commits 准则（自本轮起强制执行）

不再为潜在 bisect 拆出细碎人工微提交；所有新增提交严格按**功能语义自包含（atomic & self-contained）**组织，遵循社区 Conventional Commits 规范（`feat(scope): ...`、`perf(scope): ...`、`fix(scope): ...`、`docs(scope): ...`、`test(scope): ...`）：

1. **`7383e63d0` — `feat(qwen4exp): support GSQ-RCO mixed i-quant expert triplets in DEC_MOE`**（`patch/0033`）：
   解锁 `sm_89` `DEC_MOE` 与 `dec_moe_glue` 对 GSQ-RCO 全 40 层 **27 组异构 `(TG, TD)` i-quant 专家配对**（`IQ1_S/19, IQ1_M/29, IQ2_XXS/16, IQ2_XS/17, IQ2_S/22, IQ3_XXS/18, IQ3_S/21`）及 `gu2::table_grid<19>()` 的逐比特无损支持，并扩展 `dec_moe_parity --gsq` 与真实 GGUF 校验。
2. **`6bf7a394d` — `feat(qwen4exp): support resident BF16 dense projections in prefill and decode`**（`patch/0034`）：
   修复 GSQ-RCO 在 10 个 QSA 注意力层将 `attn_k.weight` 与 `attn_v.weight` 保留为原生 `BF16`（`WeightKind::Bf16InF32, native_data == nullptr`）引发的启动/运行阻断，在 Prefill（`gm.bf16_w`）、Verifier 单/批窗口（`bf16_gemv_fp32_mmvf_cols`）及单 token 解码（`project_bf16`）三条路径统一支持常驻 `BF16` 稠密投影，且不额外发射无用的 `Q8_0`/`Q8_K` 激活量化。
3. **`d47fd61fd` — `feat(convert): copy dflash2 sections in --sections-from and accept standalone PLE sidecars`**（`patch/0035`）：
   - `convert.py --sections-from` 新增 `dflash2/*` 与 `meta.dflash2` 字节级复制与 SHA-256 校验，单遍流式完成 `GSQ-RCO` 主干 + `Q8_0` Engram + `DFlash2` 草稿器 + `mtp/*` 合成；配合 `convert.py --mmproj ... --into ...` 追加 `vision/mmproj` 视觉投影器（引擎当前不支持启动时外挂未打包的 `--mmproj`，必须内嵌至 `.basalt` 的 `vision/mmproj` 节）；
   - `model_sections.py:check_split` 原生接纳“2 分片主干 shard 1 + 独立单张量 `per_layer_token_embd.weight` (`Q8_0`) 侧车 GGUF”（无需手工伪造 `split.*` 键值，同时保留对主干 `split.tensors.count` 的完整性强校验）；
   - `verify_pack.py` 支持 `Apache-2.0` 许可证元数据与 `--sections-from` 复制的 `mtp/*` 节校验，`tools/convert/test_convert.py` 全 **48/48** 单元测试通过。

## 2. `GSQ-RCO-IQ3_XXS` + `INT8` Engram 底层张量审计与资源预算

### 2.1 张量分布对账（`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`）

- **主干 GGUF（Shard 1，`~15.54 GB` / `14.47 GiB`，全主干 35.04B 参数 `3.434 bpw` / 路由专家 `3.007 bpw`，标称 `IQ3_XXS` `~3.25 bpw` 档位）**：
  - 原始含 `911` 个张量（含末尾 `blk.40` 30 张量 `Q4_K` MTP 层；`model_sections.py:_normalize_qwen4exp` 自动剥离 `blk.40` 并将融合的 `attn_qkv_gate`、`ssm_beta_alpha`、`hc_*_down_inject` 零拷贝切分为引擎标准张量名）。
  - **全部 `78` 个 `BF16` 张量精确对账**：`token_embd.weight` (`1`) + `output_hc_{down,up}.weight` (`2`) + 30 层 GDN `ssm_beta_alpha.weight` (`30`) + 10 层 QSA `indexer.{k,q}_proj.weight` (`20`) + **10 层 QSA `attn_{k,v}.weight` (`20`，由 `6bf7a394d` 接管)** + `blk.1.ple_{conv1d,key,value}.weight` (`3`) + `blk.40.indexer.{k,q}_proj.weight` (`2`，`blk.40.attn_{k,v}` 为 `Q4_K`) = **`78`**。
  - **`output.weight` 为 `Q6_K` (`type_id = 14`)**：100% 原生命中 Iteration 8/10 的 `DFlash2 Listed` `q6k_head_mmvq_rows_multi` 草稿头（引擎内置 `40,960` BPE base + `320` 特殊 token + `1,024` 动态上下文槽 = `42,304` 活跃词表，无需外部 `mtp/draft_vocab` 节，提速 `4.9x`）与 `q6k_vhead` 二阶段验证代理。
  - **`hc_*` 超连接矩阵为 `Q8_0`**：`--compat-bf16` 将其转换为 `dense` 池 `BF16` 并同步生成 `hc8` 8-bit 表（含 240 主干 + 2 `output_hc` + 8 `mtp` = `250` 矩阵），直接复用 Iteration 10 的 `uint4` 多行复用 + 8-lane 无 Bank 冲突 `hc8_gr.cu` 算子。
  - **冷专家与 Prefill 路径**：溢出的主机内存冷专家直接命中 Iteration 10 的 **Zen 5 AVX-512 + BMI2 多 token IQ 内核**（`iq_avx512.cpp` 完整覆盖 `16, 17, 18, 19, 21, 22, 29`）；GPU 预填充命中 `moe_mmq.cu` 融合 IQ 路径。
- **`INT8` (`Q8_0`) Engram / PLE 词表（`per_layer_token_embd.weight`）**：
  - 精确形状 `[128, 160,003,584]`（`head_dim = 128 = 4 × 32`，每行 `4 × 34 = 136` Bytes），精确字节数 **`21,760,487,424` B（`21.76 GB` / `20.266 GiB`）**。
  - `src/models/qwen4exp/kernels/ngram.cpp` 中 `PleTable::open` 原生支持 `IQ4_NL / Q5_0 / Q5_1 / Q8_0 / BF16`（覆盖 `--ple-io ram`、`--ple-io direct` 异步无锁 `PleReader` 与 `--ple-io auto`），且 `qwen4exp.py` 将 `per_layer_token_embd.weight` 标记为 `not_in_dense`，确保 `--sections-from` 绝不覆盖本地 `Q8_0` Engram 表。
- **视觉投影器（`mmproj-Qwen4-35B-A3B-BF16.gguf`，`861 MiB` / `902,822,048` B）**：
  - 通过 `convert.py --mmproj ... --into ...` 以 2 MiB 对齐追加为 `vision/mmproj` 节；默认配置仍保持 `"vision": "off"`（零额外显存/内存常驻开销），需要多模态时可直接通过 `--vision dynamic` / `--vision cpu` 启用。

### 2.2 12 GB 显存与 64 GB DDR5 内存预算对比

| 指标 | `GSQ-RCO-IQ3_XXS + Q8_0` | `UD-IQ4_XS (IQ4_NL PLE)` | `UD-Q5_K_XL (Q5_1 PLE)` |
| :--- | :--- | :--- | :--- |
| 单文件 `.basalt` 实测/预计体积 | **`~38.02 GiB`**（含 861 MiB `mmproj`；无视觉 `37.18 GiB`） | `31.20 GiB` | `41.49 GiB` |
| 全量 10,240 专家总大小 (`resident-experts`) | **`11.28 GiB`**（均 **`1.13 MiB`/槽**） | `16.25 GiB`（`1.63 MiB`/槽） | `22.48 GiB`（`2.25 MiB`/槽） |
| Engram / PLE 词表大小 | **`20.27 GiB`**（`Q8_0`, 136 B/行） | `10.73 GiB`（`IQ4_NL`, 72 B/行） | `14.31 GiB`（`Q5_1`, 96 B/行） |
| 固定显存开销（稠密 + 256K `int8` KV + `DFlash2` + 450 MiB 预留） | **`~5.15 GiB`**（`token_embd` BF16 跳过进显存，常驻映射 RAM） | `~5.10 GiB` | `~5.18 GiB` |
| **RTX 4070 显存常驻热专家槽位数（/ 10,240）** | **`~6,400–6,700` 槽（`~63–65%`）** | `4,921` 槽（`48.1%`） | `3,456` 槽（`33.7%`） |
| 主机内存占用（`--ple-io ram`） | **`~34–38 GiB`**（64 GB 安全余量 `~26 GiB`） | `~39.0 GiB` | `~45.2 GiB` |
| 主机内存占用（`--ple-io direct` NVMe 直读） | **`~14–18 GiB`**（释放 `20.27 GiB` RAM） | `~24.7 GiB` | `~30.9 GiB` |

## 3. 本地 Agent (`agy`) 模型处理标准流程与审计规范

本地 Agent 处理模型时**必须使用 `./scripts/pack-gsq-rco.sh`**（禁止手工拼接未校验的裸命令，禁止修改原始输入 GGUF 文件），并生成结构化审计清单供人工与上层复核。

### 3.1 本地 Agent 执行步骤（SOP）

```bash
cd /home/doot/repo/basalt-ada

# Step 0: 同步双仓 iter/v10-gsq 分支
git fetch origin && git checkout iter/v10-gsq && git pull --ff-only
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v10-gsq && git pull --ff-only

# Step 1: 确认本地已就绪的 3-bit IQ3_XXS 主干 GGUF 与 INT8 (Q8_0) Engram GGUF 路径（全程只读）
# 记为 $GSQ_TRUNK_GGUF 与 $GSQ_ENGRAM_Q8_GGUF，先检查 /mnt/storage/doot/models/basalt 可用空间 >= 45 GiB
df -h /mnt/storage/doot/models/basalt

# Step 2: 先跑 5 秒钟 --dry-run 预检，确认 40 层 DEC_MOE 配对、词表匹配与规划布局全部无误
./scripts/pack-gsq-rco.sh \
  --gguf "$GSQ_TRUNK_GGUF" \
  --engram "$GSQ_ENGRAM_Q8_GGUF" \
  --mmproj "$GSQ_MMPROJ_GGUF" \
  --sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --runner agent \
  --dry-run

# Step 3: 正式流式打包 + 追加 vision/mmproj + 全量 SHA-256 回读密码学校验（自动产出报告与 JSON Manifest）
./scripts/pack-gsq-rco.sh \
  --gguf "$GSQ_TRUNK_GGUF" \
  --engram "$GSQ_ENGRAM_Q8_GGUF" \
  --mmproj "$GSQ_MMPROJ_GGUF" \
  --sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --runner agent
```

### 3.2 模型处理是否符合预期的 8 项硬性验收标准（Audit Checklist）

`scripts/pack-gsq-rco.sh` 执行完毕会自动写出以下两份可入库审计产物：
- `docs/basalt_ada_gsq_model_prep_manifest.json`（机器可读全量元数据与指纹清单）
- `docs/basalt_ada_gsq_model_prep_report.md`（人类可读 Section 偏移、SHA-256 与不变量报告）

本地 Agent 必须逐项确认以下 **8 项不变量（`INV-1` 至 `INV-8`）全部为 `PASS`**，并将上述两份文件提交到 `iter/v10-gsq` 供后续复核：

| 不变量 ID | 审计维度 | 预期精确判据 |
| :---: | :--- | :--- |
| **`INV-1`** | 主干几何与 `DEC_MOE` 专家配对 | `arch == "qwen4exp"`，`trunk_layers == 40`（`blk.40` 已剥离），40 层 `(gate, up, down)` 专家类型 100% 落入 `sm_89` `DM_PAIRS` |
| **`INV-2`** | `BF16` QSA K/V 与 `Q6_K` 输出头 | `output.weight == "Q6_K"`，`token_embd.weight == "BF16"`，10 个 QSA 层（`3,7,...,39`）`attn_k/v` 识别为 `BF16` |
| **`INV-3`** | `INT8` (`Q8_0`) Engram 几何与完整性 | `per_layer_token_embd.weight` 类型为 `Q8_0` (`type_id = 8`)，形状 `[128, 160003584]`，精确字节数 `21,760,487,424` B |
| **`INV-4`** | Base `.basalt` 源节与词表对齐 | `UD-IQ4_XS.basalt` 248,320 词表与主干完全一致，且含 `dflash2/data`（`Listed` 42,304 词表由引擎内置 BPE base `40,960` + 特殊词尾 `320` + 上下文槽 `1,024` 兜底） |
| **`INV-5`** | Section 2 MiB 对齐与容器完整性 | 输出 `.basalt` 全部 Section 偏移量 `offset % 2097152 == 0`，总大小约 `38.02 GiB`（含 `vision/mmproj`；不含视觉时为 `37.18 GiB`） |
| **`INV-6`** | `Q8_0` Engram 落盘未被覆盖 | `meta.tensors["per_layer_token_embd.weight"]` 保持 `type="Q8_0", bytes=21760487424`，非 `UD-IQ4_XS` 的 `IQ4_NL` |
| **`INV-7`** | `DFlash2`、`vision/mmproj` 与 `hc8` 超连接表 | 输出包同时包含 `dflash2/data`、`vision/mmproj`（若传入 `--mmproj`）与 `hc8`（`250` 个 8-bit 超连接矩阵：242 主干 + 8 `mtp`），`--compat-bf16` 最大转换误差有界且非 NaN |
| **`INV-8`** | `convert.py --verify` 密码学全量回读 | 退出码为 `0`，日志末尾输出 `verify: OK`，`0 differ` |

## 4. `iter/v10-gsq` 试验矩阵与 Agent 执行方案

模型打包审计通过后，按以下顺序执行隔离构建与四组正交对照试验（全部固定 `--seed 42`，全程 **`relaxed-drafting = 0.0` 严格无损**，启动前强制检查 `nvidia-smi` 空闲显存 `>= 11,000 MiB`）：

### 4.1 一键构建与自动化试验入口

```bash
# 1. 编译 iter/v10-gsq 到独立目录 Basalt-Ada/build-v10-gsq/（含全部单元测试与 CUDA Parity 目标）
./build-basalt.sh v10-gsq --testing

# 2. 执行完整门禁 + 真实 GGUF 40 层 DEC_MOE 校验 + RAM/Direct Q8_0 PLE 跑分 + 3-way 对标 + 13.8K HTTP + 双并发检验
./tests/test-iter10-gsq.sh \
  --gguf "$GSQ_TRUNK_GGUF" \
  --pack /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --with-baselines \
  --runner agent
```

### 4.2 四阶段试验设计与量化观测点

1. **试验一：算子逐比特等价门禁（Stage 1）**
   - **测试内容**：运行 `dec_moe_parity --gsq`（27 组合成配对）、`dec_moe_parity "$GSQ_TRUNK_GGUF" 0,1,...,39`（真实 `IQ3_XXS` 全部 40 层主干专家权重逐比特对齐）与 `dec_moe_parity "$GSQ_TRUNK_GGUF" --bench`（14 组去重代表层冷 L2 延迟测量），以及 `iter/v10` 全套回归门禁（`hc8_parity --bench`、`gdn_seg_split_parity`、`dense_ops_parity`、`dec_gdn_parity --bench`、`route_window_parity`、`q6k_head_parity`、`q80_vhead_parity`、`native_grouped_parity --glue`、`qsa_dec_attn_parity`、`ple_q5_1_parity`、`iq_avx512_test`、`iq1_avx2_test`、`prefill_mmq_kq_test`、`prefill_mmq_iq1s_test`、`conversation_cache_test`、`qwen4exp_ple_io_test`、`qwen4exp_pin_plan_test`）。
   - **通过判据**：所有测试目标退出码为 `0`，真实 40 层权重 `dec_moe_parity` 全部输出 `all bitwise equal`（`0 / N differ`）。

2. **试验二：显存热专家扩容效应与三档量化无损吞吐对标（Stage 2 A/B/C）**
   - **对比组**：在同一 `build-v10-gsq` 二进制、固定 `seed=42, rd=0.0, int8 KV 256K, DFlash2 Listed spec=8` 下对比：
     - **Group A**：`GSQ-RCO-IQ3_XXS + Q8_0 Engram`（`11.28 GiB` 专家 + `20.27 GiB` `Q8_0` PLE）
     - **Group B**：`UD-IQ4_XS + IQ4_NL Engram`（`16.25 GiB` 专家 + `10.73 GiB` `IQ4_NL` PLE）
     - **Group C**：`UD-Q5_K_XL + Q5_1 Engram`（`22.48 GiB` 专家 + `14.31 GiB` `Q5_1` PLE）
   - **核心观测指标**：
     - 引擎日志实测分配的 **`expert cache <N> slots`**（验证是否达到预期的 `~6,400–6,700` 槽，较 `UD-IQ4_XS` 的 `4,921` 槽提升 `+30%+`）；
     - 冷启动第 1 轮 vs 热缓存第 2 轮的 **`decode expert cache hit rate (%)`**；
     - `pp2048`、`pp16384` 预填充吞吐，以及 `tg conv`、`tg struct`、`tg prose` 解码吞吐；
     - **`DFlash2` 无损投机接受率（`drafts accepted`）**：检验基于主干校准的 `DFlash2` 草稿器对 `3.25 bpw` 档位 RCO + `Q8_0` Engram 分布的匹配度（接受率每波动 `5%` 将显著影响端到端 `tok/s`，这是决定 `GSQ-RCO-IQ3_XXS` 能否反超 `UD-IQ4_XS` 的核心物理变量）。

3. **试验三：`20.27 GiB` `INT8` (`Q8_0`) Engram 的 `RAM` vs `NVMe Direct` I/O 权衡（Stage 2 & Stage 3）**
   - **背景**：`Q8_0` Engram 体积为 `20.27 GiB`（每行 `136 B`），比 `UD-IQ4_XS` 的 `IQ4_NL` Engram（`10.73 GiB`）大 **`9.54 GiB`**，比 `UD-Q5_K_XL` 的 `Q5_1` Engram（`14.31 GiB`）大 **`5.96 GiB`**。在 64 GB DDR5 机器上，`--ple-io ram` 常驻约消耗 `~34–38 GiB` RAM；而 `--ple-io direct`（`gsq-lowram`）依托 Iteration 10 的锁外异步 `PleReader` 直接从 Samsung 990 Pro NVMe 读取 Layer 1 所需的 `16` 条 N-gram 行/token（单 token 仅 **`~2.13 KiB`**，9-token 验证窗口至多 `144` 条 ≈ `19.1 KiB`），立即省出 **`20.27 GiB` 主机内存**。
   - **观测指标**：对比 `gsq`（`--ple-io ram`）与 `gsq-lowram`（`--ple-io direct`）在 `basalt-bench` 与 13.8K HTTP 长上下文下的 `TTFT`、解码 `tok/s` 差异与 `/proc/meminfo` 中 `MemAvailable` 余量，给出独占跑分 vs 日常与 IDE/容器共存的默认策略结论。

4. **试验四：13.8K 上下文 `<think>` + C++20 真实推理质量与 `parallel=2` 双并发检验（Stage 3）**
   - **测试内容**：
     - 在 `gsq` 与 `gsq-lowram` 模式下发送 ~13.8K tokens 的 C++20 无锁协程工作窃取调度器设计任务（`T=0.6` 与 `T=1.0`，开启 `enable_thinking=true`），检验 `DFlash2` `Listed (42304 of 248320, Q6_K)` 激活日志、思维链收敛性、C++20 代码完整性与稀有符号 `BasaltSm89VerifyRouterWindowState` 保真度；
     - 启动 `gsq-dual`（`parallel=2, kv-pool=true, ple-io=direct`），并发提交双流请求，验证共享 256K `int8` KV 池与分段 GDN 批验证（`gdn_rec_seg_split`）在双并发混合 i-quant 专家下的稳定性与内存水位。

### 4.3 试验完成后的归档与提交要求（给本地 Agent）

1. 将 `./scripts/pack-gsq-rco.sh` 生成的 `docs/basalt_ada_gsq_model_prep_manifest.json`、`docs/basalt_ada_gsq_model_prep_report.md`，以及基于 `docs/basalt_ada_test_results_iteration10_gsq.md` 整理的正式总结报告 `docs/basalt_ada_implementation_report_iteration10_gsq.md` 一并纳入检查。
2. 若在本地实测中发现任何需要微调的配置或代码修复，按社区 **Conventional Commits**（如 `fix(qwen4exp): ...` 或 `docs(gsq): archive verified iter/v10-gsq prep and benchmark reports`）保持语义自包含提交，切勿堆叠零碎临时 commit。
3. 严守安全红线：全程保持原始 GGUF 只读、`relaxed-drafting = 0.0`、不改动显卡频率/功耗墙、不强杀非本脚本启动的进程。
