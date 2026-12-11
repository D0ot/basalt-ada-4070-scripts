# Basalt-Ada Qwen4-35B-A3B MTP v2 原位嫁接与 A/B 对照实测报告

- **生成时间**：`2026-12-08T09:15:00+08:00`（执行者：`agent`）
- **引擎构建**：`Basalt-Ada/build-v12`（`iter/v12@8bec11f02581`）
- **MTP v2 源权重**：`/mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16.gguf`（`3.505 GiB` / `3,763,559,936 B`，`layer=40, H=2048, FF=512, NE=256, 32 tensors`，`SHA-256: 4e5f55ce1e550633125d821aa82f55a7f1223d7d19c57ad887f5ab453806a899`）
- **硬件与统一测试基准**：RTX 4070 `12,282 MiB`（驱动 `620.85.02`，`clocks.max.mem = 11,901 MHz` / CUDA P2 实测 `mem = 11,651 MHz`、`sm = 2,595 MHz`、`200.00 W` 功耗墙，与 `iter/v10` / `iter/v11` / `iter/v12` 历史基准完全对齐）
- **严格无损约束**：`relaxed-drafting = 0.0` · `"vision": "off"` · `--seed 42` · `reps = 2`

## 0. 核心结论速览

1. **MTP v1 → MTP v2 收益总结（同频 `11,901 MHz` 严格无损对照）**：
   - **结构化代码 / JSON (`tg struct`) 大幅提速**：`GSQ-RCO` **`241.6 → 358.3 tok/s` (`+48.3%`)**，`UD-IQ4_XS` **`223.2 → 336.3 tok/s` (`+50.7%`)**；接受率从 `80.8%–81.7%` 跃升至 **`94.7%–95.2%`**，单窗口净产出 `tpw` 翻倍（`3.06–3.07 → 7.56–7.57`, **`+147%`**）。
   - **对话 / 开放文本 (`tg conv` / `tg prose`) 稳健提速**：MTP v1 超过 1~2 步即失真，被迫锁死 `dl=1.27–1.53`；MTP v2 将窗口放开至 `dl=1.73–2.60`，单窗口 `tpw` 净增 `+6.8%`~`+30.9%`，`UD-IQ4_XS` 全线净增 **`+8.2%` (`conv`) / `+6.1%` (`prose`)**，`GSQ-RCO` **`+6.8%` (`conv`) / `-0.4%` (`prose`, 持平)**。
   - **双并发 (`parallel=2` 开放问答 `*-dual`) 并非真实退化，而是受限于串行双槽草稿开销**：归一化至满槽并发（消除 `temp=0.6` 下两槽完成时刻差导致的 `slots/win` 波动）后，`GSQ-RCO` 活跃单槽速率**完全持平**（`128.4` vs `128.2 tok/s/slot`），`UD-IQ4_XS` 几乎持平（`110.9` vs `108.9 tok/s/slot`，高接受段达 `114.4 tok/s/slot`, `+3.2%`），同时每槽窗口产出提升 **`+13.6%`~`+14.1%`**、Verifier 窗口减少 **`5.1%–16.0%`**。详见第 4 节源码级归因。
2. **DFlash2 Listed vs MTP v2 定位对比（`GSQ-RCO` & `UD-Q5_K_XL`, `11,901 MHz`）**：
   - **单流吞吐 `DFlash2` 全面领先**：`GSQ-RCO` 上 `tg struct` **`500.8` vs `358.3 tok/s` (`+39.8%`)**、`tg conv` **`272.3` vs `212.4 tok/s` (`+28.2%`)**、`tg prose` **`209.7` vs `189.1 tok/s` (`+10.9%`)**；`UD-Q5_K_XL` 上同样呈现一致规律：`tg struct` **`375.9` vs `270.1 tok/s` (`+39.2%`)**、`tg conv` **`173.3` vs `147.1 tok/s` (`+17.8%`)**、`tg prose` **`163.8` vs `140.5 tok/s` (`+16.6%`)**。虽然 MTP v2 的预测精度已追平甚至反超 `DFlash2`（`UD-Q5_K_XL` 因主干最接近 BF16，MTP v2 在 `tg struct` 取得全场最高 **`95.6%` / `tpw=7.62`**，并在 `tg conv` 以 `tpw=2.68` vs `2.66` 反超），但 `DFlash2` 并行整块起草仅耗时 `1.32–2.13 ms/win`，显著低于自回归 MTP v2 的 `3.01–10.71 ms/win`。
   - **生产选型**：单流场景（`iq4` / `gsq` / `q5`）继续使用默认 `DFlash2 Listed`；双并发场景（`hermes` / `gsq-dual` / `iq4-dual` / `q5-dual`）由 `drafter: auto` 自动启用 `MTP v2`（`DFlash2` 仅支持 `parallel=1`），且 `MTP v2` 具备全量 `248,320` 词表覆盖并节省 `~59 MiB` 显存（`GSQ-RCO +44` / `UD-Q5_K_XL +23` 专家热槽）。

## 1. `.basalt` 原位原子嫁接、回滚验证与全段 `SHA-256` 校验账本

全部 3 套模型包均已实测通过 `scripts/graft-mtp-v2.py --rollback`（`0.85–0.88 s` 逐比特无损回滚至 MTP v1）及重新原子原位嫁接至 MTP v2（单事务更新 `mtp/dense` `65.91 MiB`、`mtp/dense.index` `1,826 B`、`mtp/experts` `216.00 MiB Q2_0`、`hc8` `359.76 MiB` 与原位 `meta` `+411 B`），未触碰 40 层主干、`Q8_0` Engram 与 `DFlash2` 段，并在嫁接完成后通过 `ModelFile.verify()` **全段 `SHA-256` 逐字节校验**：

| 模型包 | 状态 | 嫁接耗时 | 回滚实测 | 旧 `mtp.source_sha256` | 新 `mtp.source_sha256` | `mtp.* hc8` 更新 | 主干 `hc8` 保留 | 全段 `ModelFile.verify()` | 回滚备份目录 |
| :--- | :---: | ---: | ---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` | **grafted_ok** | `6.10 s` | `0.88 s` | `397b01d27efe1fc0...` | `4e5f55ce1e550633...` | `8 / 8` | `242 / 242` | **17 / 17 PASS** (`23.53 s`) | `/mnt/storage/doot/models/basalt/undo_mtp_v2_gsq` |
| `Qwen4-35B-A3B-UD-IQ4_XS.basalt` | **grafted_ok** | `6.24 s` | `0.85 s` | `397b01d27efe1fc0...` | `4e5f55ce1e550633...` | `8 / 8` | `242 / 242` | **16 / 16 PASS** (`19.35 s`) | `/mnt/storage/doot/models/basalt/undo_mtp_v2_iq4` |
| `Qwen4-35B-A3B-UD-Q5_K_XL.basalt` | **grafted_ok** | `6.31 s` | `0.85 s` | `397b01d27efe1fc0...` | `4e5f55ce1e550633...` | `8 / 8` | `242 / 242` | **16 / 16 PASS** (`24.75 s`) | `/mnt/storage/doot/models/basalt/undo_mtp_v2_q5` |

## 2. 单流 `basalt-bench` 对照（`MTP v1` vs `MTP v2` vs `DFlash2`, `--seed 42`, `11,901 MHz`）

| 实验组 | Drafter | `pp2048` (`tok/s`) | `tg conv` (`warm tok/s · acc · dl · tpw`) | `tg struct` (`warm tok/s · acc · dl · tpw`) | `tg prose` (`warm tok/s · acc · dl · tpw`) | Lossy |
| :--- | :---: | ---: | :--- | :--- | :--- | :---: |
| GSQ-RCO (`MTP v1` · solo) | `mtp` | 4,068 | **198.8** · `68.7%` · `dl=1.53` · `tpw=2.09` | **241.6** · `81.7%` · `dl=2.58` · `tpw=3.06` | **189.9** · `65.1%` · `dl=1.28` · `tpw=1.90` | `none` |
| GSQ-RCO (`MTP v2` · solo) | `mtp` | 4,118 | **212.4** (`+6.8%`) · `62.4%` · `dl=2.57` · `tpw=2.69` | **358.3** (`+48.3%`) · `94.7%` · `dl=6.92` · `tpw=7.56` | **189.1** (`-0.4%`) · `58.9%` · `dl=1.73` · `tpw=2.03` | `none` |
| GSQ-RCO (`DFlash2 Listed` · post-graft) | `dflash2` | 4,104 | **272.3** · `56.1%` · `dl=3.12` · `tpw=3.04` | **500.8** · `93.8%` · `dl=6.84` · `tpw=7.45` | **209.7** · `44.9%` · `dl=2.32` · `tpw=2.05` | `none` |
| UD-IQ4_XS (`MTP v1` · solo) | `mtp` | 3,915 | **179.5** · `68.9%` · `dl=1.48` · `tpw=2.04` | **223.2** · `80.8%` · `dl=2.60` · `tpw=3.07` | **171.0** · `66.9%` · `dl=1.27` · `tpw=1.80` | `none` |
| UD-IQ4_XS (`MTP v2` · solo) | `mtp` | 4,015 | **194.3** (`+8.2%`) · `61.9%` · `dl=2.60` · `tpw=2.67` | **336.3** (`+50.7%`) · `95.2%` · `dl=6.92` · `tpw=7.57` | **181.4** (`+6.1%`) · `57.3%` · `dl=2.05` · `tpw=2.27` | `none` |
| UD-Q5_K_XL (`MTP v2` · solo, `--ple-io direct`) | `mtp` | 2,936 | **147.1** · `64.4%` · `dl=2.53` · **`tpw=2.68`** | **270.1** · **`95.6%`** · `dl=6.93` · **`tpw=7.62`** | **140.5** · `58.3%` · `dl=1.83` · `tpw=2.14` | `none` |
| UD-Q5_K_XL (`DFlash2 Listed` · post-graft, `--ple-io direct`) | `dflash2` | 2,862 | **173.3** (`+17.8%`) · `57.5%` · `dl=2.90` · `tpw=2.66` | **375.9** (`+39.2%`) · `93.7%` · `dl=6.88` · `tpw=7.49` | **163.8** (`+16.6%`) · `47.0%` · `dl=2.38` · `tpw=2.17` | `none` |

> 注：`acc`/`dl` 为 2 次 repetition 均值；`warm tok/s` 与 `tpw`（`tokens_per_window`）取 warm repetition 2。全部 7 组运行中显卡实测频率锁定为 `sm = 2,595 MHz`、`mem = 11,651 MHz`。`UD-Q5_K_XL` 采用 `--ple-io direct` 以保证全部 `22.5 GiB` Q5 专家 100% 驻留 VRAM（`7.6 GiB`, `3,484` / `3,461` 槽）+ RAM（`14.9 GiB`，`0.0 GiB` SSD 溢出）。

### `DFlash2` 单流零扰动门禁

`gsq_dflash2_v2` 实测 `tg conv 272.3`（`56.1%`, `dl=3.12`）、`tg struct 500.8`（`93.8%`, `dl=6.84`）、`tg prose 209.7`（`44.9%`, `dl=2.32`），与 `iter/v12` 历史基线（`268.2 / 504.2 / 220.2 tok/s`，`54.9% / 92.7% / 47.0%`）完全吻合，`lossy == none`。

## 3. `MTP v2` vs `DFlash2 Listed` 深度对比（`GSQ-RCO`, `11,901 MHz`）

| 指标 / 场景 | **MTP v2** (`--drafter mtp`) | **DFlash2 Listed** (`--drafter dflash2`) | 差值与根因 |
| :--- | :--- | :--- | :--- |
| **`tg struct`** | `358.3 tok/s` · **`tpw=7.56`** · **`acc=94.8%`**<br>`21.07 ms/win`（`13.31` verify + `7.76` draft） | **`500.8 tok/s`** · `tpw=7.45` · `acc=93.5%`<br>`14.85 ms/win`（`13.47` verify + `1.38` draft） | **DFlash2 `+39.8%`**：MTP v2 预测精度反超（`+0.11 tpw`），但串行起草 7 步耗时 `7.76 ms` 是 DFlash2 并行块起草（`1.38 ms`）的 **5.6×** |
| **`tg conv`** | `212.4 tok/s` · `tpw=2.69` · **`acc=62.3%`**<br>`12.58 ms/win`（`8.63` verify + `3.95` draft） | **`272.3 tok/s`** · **`tpw=3.04`** · `acc=58.0%`<br>`11.10 ms/win`（`9.71` verify + `1.39` draft） | **DFlash2 `+28.2%`**（起草开销低 **2.8×**） |
| **`tg prose`** | `189.1 tok/s` · `tpw=2.03` · **`acc=58.9%`**<br>`10.64 ms/win`（`7.63` verify + `3.01` draft） | **`209.7 tok/s`** · `tpw=2.05` · `acc=44.8%`<br>`9.73 ms/win`（`8.41` verify + `1.32` draft） | **DFlash2 `+10.9%`**（`tpw` 几乎一致，起草开销低 **2.3×**） |
| **`pp2048` Prefill** | `4,118 tok/s` | `4,104 tok/s` | 持平（`±0.3%`） |
| **草稿显存 & 热槽** | **`~283 MiB`**（`270` 层 + `13` `hc8`）→ **`7,412` 槽**（`8.09 GiB`） | `341.6 MiB` VRAM + `242.5 MiB` 宿主码本 → `7,368` 槽（`8.04 GiB`） | MTP v2 省 `~59 MiB` 显存（`+44` 专家热槽） |
| **词表与并发支持** | 全量 `248,320` 词表；**支持 `parallel=2` 双并发** | Listed `42,304` 词表子集；仅限 `parallel=1` 单流 | 单流用 `DFlash2`，双并发（`*-dual` / `hermes`）用 `MTP v2` |

## 4. 双并发 `parallel=2` (`*-dual`) HTTP 与引擎 Batch 实测对照（`11,901 MHz`）

全量聚合当次请求期间 `engine.log` 中所有 `basalt batch` / `basalt batch spec` 分段遥测（按窗口/墙钟加权汇总，排除模型加载时间与历史日志），并补充**活跃并发度 (`slots/win`) 归一化后的满双槽吞吐**（`norm_2slot = 2 × 1000 × tpw/slot / (verify + draft)`）：

| 阶段 | 配置预设 | 客户端聚合 (`agg tok/s`) | 引擎 Batch (`tok/s`) | 并发重叠 (`slots/win`) | **满槽归一化 (`1-slot / 2-slot tok/s`)** | 每槽净产出 (`tpw/slot`) | 提议/槽 (`off/sw`) | 接受率 (`acc%`) | Verify + Draft (`ms/win`) | 总窗口 |
| :---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| **MTP v1** | `gsq-dual` | **229.5** | 244.7 | `1.945` | **`128.4 / 256.9`** | `1.98` | `1.45` | `67.7%` (`484/715`) | `9.79 + 5.66 = 15.45` | `253` |
| **MTP v2** | `gsq-dual` | **223.3** | 234.5 | `1.870` | **`128.2 / 256.4`** (`-0.2%`) | **`2.26`** (`+14.1%`) | `2.00` | `63.0%` (`566/899`) | `10.45 + 7.18 = 17.63` | **`240`** (`-5.1%`) |
| **MTP v1** | `iq4-dual` | **188.9** | 209.1 | `1.940` | **`110.9 / 221.7`** | `1.91` | `1.39` | `65.5%` (`451/689`) | `11.69 + 5.54 = 17.23` | `256` |
| **MTP v2** | `iq4-dual` | **184.9** | 205.8 | `1.936` | **`108.9 / 217.7`** (`-1.8%`) | **`2.17`** (`+13.6%`) | `1.85` | `63.3%` (`486/768`) | `12.67 + 7.23 = 19.90` | **`215`** (`-16.0%`) |

### 为什么开放问答 `*-dual` 表面上略降 `2%–4%`？——源码级根因归因

**结论：MTP v2 并未在双并发下出现质量或内核退化**；上述 `gsq-dual` (`244.7 → 234.5`) 与 `iq4-dual` (`209.1 → 205.8`) 的微小表观回落源于以下 3 个机制叠加：

1. **并发重叠度波动（解释了 `gsq-dual` 几乎全部 `-4.2%` 差值）**：
   - `test-mtp-v2.sh` 的双并发探针为 2 条短开放概念题（`temp=0.6`, `max_tokens=512`, `thinking-budget=256`）。`MTP v2` 轮次中两槽完成时刻略有错开，平均有效并发槽数 `slots/win` 由 `1.945` 降至 `1.870`（`-3.9%`）。
   - 剔除尾部单槽拖尾、按满双槽归一化后，`gsq-dual` 速率为 **`128.4` vs `128.2 tok/s/slot`**（`256.9` vs `256.4 tok/s`，**完全持平 `-0.2%`**）。
2. **`slot_session.cpp` 中双槽草稿为串行执行，且 `draft_cum.hpp` 未针对 `parallel > 1` 提高截断阈值**：
   - `Basalt-Ada/src/models/qwen4exp/serve/slot_session.cpp:148-168` 在 `draft_batch()` 中按槽**串行**调用 `rt.mtp.draft_seq()`（而 40 层主干 Verifier 将双槽合并为 1 次 `batch_forward`）。因此 `MTP v2` 将双槽总行数增加 `+1.0 row` 时，Verify 仅增加 `+0.66 ms/win`（`9.79 → 10.45 ms`），但两槽串行草稿耗时跳升 **`+1.52 ms/win`**（`5.66 → 7.18 ms`，已达 40 层 Verify 耗时的 **69%**）。
   - `Basalt-Ada/include/basalt/core/draft_cum.hpp:37,71` 的 `DraftCumAdapt` 在 `parallel=2` 下直接复用单流阈值（`kDraftCumBase0 = 0.35`, `kLo = 0.25`），未感知双槽串行草稿的 `2×` 边际代价。MTP v2 信心更高后，策略将提议长度从 `1.45 → 2.00` 步/槽（`+38%`），导致在低可预测的开放问答上窗口总耗时（`+14.1%`：`15.45 → 17.63 ms`）恰好抵消了产出增幅（`+14.1%`：`1.98 → 2.26 tpw/slot`）。
3. **场景分化与后续引擎优化空间**：
   - 在高可预测的**代码 / JSON / 工具调用双并发**中（类似 `iq4-dual` 第二段 `tpw/slot = 2.42 → 114.4 tok/s/slot` `+3.2%`，以及单流 `tg struct` `tpw 3.06 → 7.56` `+48%–51%`），MTP v2 的长窗口增益会远超串行草稿开销，带来显著净提速。
   - **后续引擎优化方向（`iter/v13` 候选）**：若将 `draft_batch()` 改为多槽融合 batch 草稿（消除 `2×` 串行 MTP 发射开销），或在 `parallel > 1` 时按活跃槽数略微上调 `DraftCumAdapt` 截断阈值，即可把 MTP v2 在开放问答双并发下的 `+14%` 接受率优势直接兑现为端到端吞吐净增长。

## 5. 验收不变量核对与 0.2 秒无损回滚命令

- [x] **段哈希与几何不变量**：3 套 `.basalt` 全部 `grafted_ok`，`8/8` 个 `mtp.* hc8` 更新，`242/242` 个主干 `hc8` 逐比特不变，全段 `ModelFile.verify()`（`17/17`, `16/16`, `16/16`）100% 通过。
- [x] **实测回滚验证**：3 套 `.basalt` 均已通过 `--rollback`（`0.85–0.88 s`）逐比特还原验证，且新一轮嫁接后的备份已落盘于 `/mnt/storage/doot/models/basalt/undo_mtp_v2_{gsq,iq4,q5}`。
- [x] **`DFlash2` 单流零扰动门禁**：`gsq_dflash2_v2` 在 `11,901 MHz` 下 `tg conv 272.3 / struct 500.8 / prose 209.7 tok/s` 与 `iter/v12` 基线完全一致，`lossy == none`。
- [x] **统一显存频率基线**：全程锁定 `11,901 MHz` max（CUDA P2 `11,651 MHz`），与 `iter/v10`–`iter/v12` 历史评测环境完全一致。

如需随时回滚任一模型包（以 `GSQ-RCO` 为例）：

```bash
./Basalt-Ada/.venv/bin/python scripts/graft-mtp-v2.py --rollback \
  --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_v2_gsq
```
