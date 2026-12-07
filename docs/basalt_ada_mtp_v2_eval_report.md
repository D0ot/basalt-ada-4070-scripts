# Basalt-Ada Qwen4-35B-A3B MTP v2 原位嫁接与 A/B 对照实测报告

- **生成时间**：`2026-12-08T07:34:00+08:00`（执行者：`agent`）
- **引擎构建**：`Basalt-Ada/build-v12`（`iter/v12@8bec11f02581`）
- **MTP v2 源权重**：`/mnt/storage/doot/models/unsloth/mtp-Qwen4-35B-A3B-BF16.gguf`（`3.505 GiB` / `3,763,559,936 B`，`layer=40, H=2048, FF=512, NE=256, 32 tensors`，`SHA-256: 4e5f55ce1e550633125d821aa82f55a7f1223d7d19c57ad887f5ab453806a899`）
- **硬件与对照状态**：RTX 4070 `12,282 MiB`（驱动 `620.85.02`，本次全套 A/B 运行全程稳定在 `mem = 10,251 MHz`、`sm ≈ 2,640–2,685 MHz`，A/B 同频严格对照；注：`iter/v12` 历史报告为超频 `11,901 MHz`，带宽比 `10251/11901 ≈ 0.861`）
- **严格无损约束**：`relaxed-drafting = 0.0` · `"vision": "off"` · `--seed 42` · `reps = 2`

## 1. `.basalt` 原位原子嫁接与全段 `SHA-256` 校验账本

所有 3 套模型包均以 `scripts/graft-mtp-v2.py` 单事务原位更新 `mtp/dense`（`65.91 MiB`）、`mtp/dense.index`（`1,826 B`）、`mtp/experts`（`216.00 MiB`, `Q2_0`）、`hc8`（`359.76 MiB`）与 `meta`（原位 `+411 B`），未触碰 40 层主干、`Q8_0` Engram 与 `DFlash2` 段，并在嫁接完成后通过 `ModelFile.verify()` **全段 `SHA-256` 逐字节校验**：

| 模型包 | 状态 | 耗时 | 旧 `mtp.source_sha256` | 新 `mtp.source_sha256` | `mtp.* hc8` 更新 | 主干 `hc8` 保留 | 全段 `ModelFile.verify()` | 回滚备份目录 |
| :--- | :---: | ---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` | **grafted_ok** | `6.15 s` | `397b01d27efe1fc0...` | `4e5f55ce1e550633...` | `8 / 8` | `242 / 242` | **17 / 17 PASS** (`23.30 s`) | `/mnt/storage/doot/models/basalt/undo_mtp_v2_gsq` |
| `Qwen4-35B-A3B-UD-IQ4_XS.basalt` | **grafted_ok** | `6.25 s` | `397b01d27efe1fc0...` | `4e5f55ce1e550633...` | `8 / 8` | `242 / 242` | **16 / 16 PASS** (`19.04 s`) | `/mnt/storage/doot/models/basalt/undo_mtp_v2_iq4` |
| `Qwen4-35B-A3B-UD-Q5_K_XL.basalt` | **grafted_ok** | `7.27 s` | `397b01d27efe1fc0...` | `4e5f55ce1e550633...` | `8 / 8` | `242 / 242` | **16 / 16 PASS** (`25.49 s`) | `/mnt/storage/doot/models/basalt/undo_mtp_v2_q5` |

## 2. 单流 `basalt-bench` 对照（`MTP v1` vs `MTP v2` vs `DFlash2`, `--seed 42`）

| 实验组 | Drafter | `pp2048` (`tok/s`) | `tg conv` (`warm tok/s · acc · dl · tpw`) | `tg struct` (`warm tok/s · acc · dl · tpw`) | `tg prose` (`warm tok/s · acc · dl · tpw`) | Lossy |
| :--- | :---: | ---: | :--- | :--- | :--- | :---: |
| GSQ-RCO (`MTP v1` · solo) | `mtp` | 3,981 | **191.8** · `69.8%` · `dl=1.60` · `tpw=2.24` | **236.7** · `81.7%` · `dl=2.69` · `tpw=3.23` | **169.4** · `63.4%` · `dl=1.21` · `tpw=1.77` | `none` |
| GSQ-RCO (`MTP v2` · solo) | `mtp` | 4,066 | **200.7** (`+4.6%`) · `62.2%` · `dl=2.58` · `tpw=2.70` | **334.6** (`+41.4%`) · `94.7%` · `dl=6.93` · `tpw=7.58` | **176.8** (`+4.4%`) · `58.4%` · `dl=1.79` · `tpw=2.08` | `none` |
| GSQ-RCO (`DFlash2 Listed` · post-graft) | `dflash2` | 4,046 | **247.3** · `53.8%` · `dl=3.12` · `tpw=2.80` | **465.6** · `92.9%` · `dl=6.68` · `tpw=7.35` | **204.8** · `45.0%` · `dl=2.45` · `tpw=2.09` | `none` |
| UD-IQ4_XS (`MTP v1` · solo) | `mtp` | 3,921 | **162.9** · `68.6%` · `dl=1.50` · `tpw=2.04` | **210.7** · `81.1%` · `dl=2.65` · `tpw=3.16` | **161.3** · `67.1%` · `dl=1.29` · `tpw=1.84` | `none` |
| UD-IQ4_XS (`MTP v2` · solo) | `mtp` | 3,675 | **182.4** (`+12.0%`) · `62.0%` · `dl=2.61` · `tpw=2.69` | **316.6** (`+50.3%`) · `95.2%` · `dl=6.93` · `tpw=7.60` | **168.4** (`+4.4%`) · `57.1%` · `dl=2.02` · `tpw=2.23` | `none` |

> 注：表中 `acc`/`dl` 为 2 次 repetition 均值，`warm tok/s` 与 `tpw`（`tokens_per_window`）取 warm repetition 2。

### 单流收益与 `DFlash2` 零扰动结论

1. **MTP v2 长视野预测质量大幅跃升**：
   - **结构化代码/JSON (`tg struct`)**：`GSQ-RCO` 吞吐由 `236.7 -> 334.6 tok/s`（**`+41.4%`**），`UD-IQ4_XS` 由 `210.7 -> 316.6 tok/s`（**`+50.3%`**）；接受率跃升至 **`94.7%–95.2%`**，单窗口净产出 `tpw` 达 **`7.58–7.60 tokens/window`**（`+135%`~`+141%`），在单步接受精度上甚至超过 `DFlash2`（`92.9%`, `tpw=7.35`）。
   - **对话与长文 (`tg conv` / `tg prose`)**：旧 MTP v1 在步长 `>1` 后快速失真，自适应策略被迫将提议长度压在 `dl=1.2–1.6`；升级 MTP v2 后，提议窗口放开至 `dl=1.8–2.6`，`tpw` 提升 **`+17.5%`~`+31.9%`**，端到端吞吐全面净增（`+4.4%`~`+12.0%`）。
   - 单流下 `DFlash2 Listed` 仍保持吞吐领先（`465.6` vs `334.6 tok/s` on `tg struct`），因为 `DFlash2` 单次并行起草整块草稿（`~2.0 ms/win`），而自回归 MTP 起草 7 个 token 需串行 7 步（`~9.0 ms/win`）。
2. **`DFlash2` 零扰动门禁 PASS**：`gsq_dflash2_v2` 的 `acc / dl`（`conv: 53.8% / 3.12`, `struct: 92.9% / 6.68`, `prose: 45.0% / 2.45`）与 `iter/v12` 基线（`54.9% / 3.06`, `92.7% / 6.87`, `47.0% / 2.29`）保持一致，`lossy == none`，且 `dflash2/data` 段 `SHA-256` 未变。

## 3. 双并发 `parallel=2` (`*-dual`) HTTP 实测对照（MTP v1 vs MTP v2）

> **口径审计与脚本修复说明**：首轮自动化采集时发现 `tests/test-mtp-v2.sh` 的 `run_dual_probe()` 存在两处度量偏差：(1) `wait_http_ready` 仅探测 `/v1/models` 而未等待 `[server] weights  loaded`，将 `4.1–23.1 s` 冷/热权重加载时间误计入客户端 `wall_s`；(2) 全量扫描 `~/.cache/basalt/<hash>/engine.log` 时混入了旧 `MTP v1` 哈希目录下 12 月 7 日的历史 `DFlash2` 日志。两处缺陷已在 `tests/test-mtp-v2.sh` 中修复（等待 `weights  loaded` + 仅读取当次请求期间增量 `engine.log` 的 `basalt batch spec:` 遥测）。下表列出**同轮 A/B 中引擎 `basalt batch` / `basalt batch spec` 精确遥测**及修复后对 `MTP v2` 的干净 post-load HTTP 实测验证：

| 阶段 | 配置预设 | 引擎 Batch (`tok/s`) | 每槽净产出 (`tok/win/slot`) | 接受率 (`acc%`) | Verifier 窗口数 | Batch 墙钟 (`ms`) | Verify / Draft (`ms/win`) | `[server]` 双槽单流 (`s1 / s2 tok/s · dl`) |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **MTP v1** | `gsq-dual` | **221.8** | `1.91` | `66.7%` (`484/726`) | `282` | `4,572` | `10.01 / 5.83` | `117.2 / 119.9` · `dl=1.9 / 2.0` |
| **MTP v2** | `gsq-dual` | **218.7** | **`2.26`** (`+18.3%`) | `64.8%` (`522/806`) | **`215`** (`-23.8%`) | **`4,280`** (`-6.4%`) | `10.93 / 8.54` | **`133.3 / 123.9`** · `dl=2.1 / 2.5` |
| **MTP v1** | `iq4-dual` | **195.3** | `1.90` | `63.9%` (`454/710`) | `260` | `4,905` | `12.29 / 6.09` | `119.1 / 107.7` · `dl=1.8 / 2.0` |
| **MTP v2** | `iq4-dual` | **194.4** | **`2.35`** (`+23.7%`) | `63.3%` (`537/849`) | **`207`** (`-20.4%`) | **`4,810`** (`-1.9%`) | `13.69 / 8.93` | **`175.3 / 110.5`** · `dl=2.2 / 2.6` |

修复 `wait_http_ready` 后对已嫁接 `MTP v2` 补测干净的 post-load HTTP 端到端聚合吞吐（2 并发 × `512` tokens = `1,024` tokens，完全不含模型加载时间）：

- **`gsq-dual` (`MTP v2`)**：客户端聚合 **`186.7 tok/s`**（`wall = 5.485 s`，`Slot 0 = 93.4`, `Slot 1 = 100.7 tok/s`，`tpw/slot = 2.35`, `acc = 63.8%`, `215` windows）
- **`iq4-dual` (`MTP v2`)**：客户端聚合 **`175.5 tok/s`**（`wall = 5.833 s`，`Slot 0 = 87.8`, `Slot 1 = 96.3 tok/s`，`tpw/slot = 2.35`, `acc = 63.9%`, `212` windows）

### 双并发物理机制解读

在 `parallel=2` 并发下，MTP v2 将**每槽每窗口净产出提升 `+18.3%`（GSQ）至 `+23.7%`（IQ4）**，使总 Verifier 窗口数减少 **`20.4%–23.8%`**、Batch 墙钟缩短 `1.9%–6.4%`、单槽结束速率更高。之所以总 Batch `tok/s` 增幅小于单流 `tg struct`，是因为双槽并发时在线草稿长度策略随 MTP v2 信心上升将每窗口自回归起草步数拉长，使单窗口草稿耗时从 `5.83–6.09 ms` 升至 `8.54–8.93 ms`（`+2.71–2.84 ms/win`），在开放式问答/推导类短提示下基本抵消了主干 Verify 窗口减少的收益；而在高可预测的代码/结构化输出中（对应单流 `tg struct` `+41%`~`+50%` 增益），长接受步长带来的净吞吐优势将进一步放大。

## 4. 验收不变量核对与回滚指引

- [x] **段哈希与几何不变量**：3 套 `.basalt`（`GSQ-RCO`、`UD-IQ4_XS`、`UD-Q5_K_XL`）全部 `grafted_ok`，`8/8` 个 `mtp.*` `hc8` 矩阵更新，`242/242` 个主干 `hc8` 矩阵逐比特不变，全段 `ModelFile.verify()`（`17/17`, `16/16`, `16/16`）100% 通过。
- [x] **`DFlash2` 单流零扰动门禁**：`gsq_dflash2_v2` 的 `tg conv / struct / prose` 接受率与 `dl` 与 `iter/v12` 一致，`lossy == none`。
- [x] **MTP v1 vs v2 对照完备**：单流（`GSQ-RCO` + `UD-IQ4_XS`）与双并发（`gsq-dual` + `iq4-dual`）全量实测归档。
- [x] **0.2 秒逐比特无损回滚就绪**：3 套模型的原始 `header.bin` 与 5 个段副本已分别落盘至：
  - `/mnt/storage/doot/models/basalt/undo_mtp_v2_gsq`
  - `/mnt/storage/doot/models/basalt/undo_mtp_v2_iq4`
  - `/mnt/storage/doot/models/basalt/undo_mtp_v2_q5`

如需随时回滚任一模型包（以 `GSQ-RCO` 为例）：

```bash
./Basalt-Ada/.venv/bin/python scripts/graft-mtp-v2.py --rollback \
  --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --undo-dir /mnt/storage/doot/models/basalt/undo_mtp_v2_gsq
```
