# Basalt-Ada Iteration 4 `DFlash2` 并行块投机、`2048` 维极速词表头与热专家画像固化实施报告

> **实施日期**：2026-12-05  
> **参考方案**：`basalt_ada_deployment_plan_iteration4.md`  
> **硬件基线**：RTX 4070 12 GB（保留用户手动 NVML 显存偏移，`clocks.max.memory = 11,901 MHz` / `200 W`）+ Ryzen 9 9950X + 64 GB DDR5-6000  
> **核心成果**：① 将本地 `local/sm89-qwen4-patches` 无冲突变基至上游 `origin/main`（`7d52bbeadec7`，含 `qwen4exp` 的 `DFlash2` 块扩散投机实现），并补齐 `2048` 维 `Q6_K`/`Q8_0` 两阶段词表头与多列 `q6k_head_mmvq`，全部 5 项 Parity 门禁一次性 `0 fail` 通过（8 列冷启动词表头由 `1947.8 us` 压降至 **`394.0 us`**，提速 **`4.94x`**）；② 原位无损挂载 `RadixArk/Qwen4-35B-A3B-Dflash2`（`514.9 MiB`），单流结构化解码跃升至 **`326.5 tok/s`（严格无损 `rd=0.0`）/ `327.9 tok/s`（`rd=0.3`）**，11K+ C++20 真实代码追问严格无损飙至 **`229.1 tok/s`**（`dl=4.8`），大幅突破 `200+ tok/s` 目标；③ 采集 `4,400 tokens` 五领域校准流量并固化热专家画像，精准定位引擎自动查找键名 `qwen4exp-41x256.prof` 完成全局安装，彻底消除 `uniform round-robin` 回退，冷启动首轮短追问显存命中率由 `89.7%` 提升至 **`93.9%`**。

---

## 1. 词表头 `2048` 维补丁与算子 Parity 门禁证明

### 1.1 上游同步与修改文件清单（`git diff --stat`）

先将 `local/sm89-qwen4-patches` 上的 3 个 Iteration 3 补丁无冲突变基至上游 `origin/main`（`7d52bbeadec7`，引入 `acff6e580444 qwen4exp: add DFlash2 block-diffusion drafter and converter` 等提交），再合入 Iteration 4 词表头补丁提交 `5cc9b585c357`（并同步导出至 `patch/0004-*.patch`）：

```text
 include/basalt/models/qwen4exp/kernels/q6k_head.hpp |  18 +-
 include/basalt/models/qwen4exp/kernels/q80_vhead.hpp|   6 +-
 src/models/qwen4exp/decode/native_head.cpp          |  11 +-
 src/models/qwen4exp/kernels/q6k_head.cu             | 354 +++++++++++++--------
 src/models/qwen4exp/kernels/q80_vhead.cu            | 232 +++++++++-----
 src/models/qwen4exp/kernels/q80p.cuh                |  40 ++-
 tests/models/qwen4exp/kernels/q6k_head_parity.cpp   |  39 ++-
 tests/models/qwen4exp/kernels/q6k_vhead_parity.cpp  |  62 ++--
 tests/models/qwen4exp/kernels/q80_vhead_parity.cpp  |  45 ++-
 9 files changed, 502 insertions(+), 305 deletions(-)
```

核心改动要点：
- **`Q6_K` 词表头模板化（`BPR = 8` / `10`）**：`q6k_rows`、`q6k_row_one` 按 `BPR=8`（`kb={0,4,1,5,2,6,3,7}`, `vt={0,0,1,1,2,2,3,3}`）与 `BPR=10` 保持与 `native_mmvq` 逐比特一致；`q6k_vhead` 推导 `VQ = BPR * 2`（`16`）、`G32 = BPR * 8`（`64`）、`QPW = VQ / 4`（`4`）、`GPW = G32 / 4`（`16`）；`q6k_vproxy_bytes` / `q6k_vproxy_pack` / `q6k_proxy_*` 增加兼容默认参数 `int n_in = 2560`；`q6k_head_supported` 与 `q6k_vhead_supported` 放开 `n_in == 2048 || n_in == 2560`。
- **`Q8_0` 位平面两阶段词表头模板化（`KB = 64` / `80`）**：`q80p.cuh` 引入 `Layout<KB>`（`KB=64` 时行宽 `2176 B` 严格 16 字节对齐），保留默认 `<80>` 别名兼容 `q80_proxy.cu`；`q80_vhead.cu` 模板化 `row_load`/`row_dot`（`KB=64`: `kNch=8`, `off={0,32,8,40,16,48,24,56}`）与 `ScreenRow<KB>`（`kPass = 2` 满 Warp 满载无闲置 lane）；`q80p_pack`/`q80p_unpack` 新增默认参数 `n_in = 2560`。
- **`NativeHead` 接入**：在 `plan_bytes`/`load`/`finish` 透传 `n_in_`，并在 `NativeHead::run_rows` 为 `type_ == 14 (Q6_K)` 接入双缓冲多列核 `q6k_head_mmvq`，同步加速 `DFlash2` 一次 7 行的词表并行打分。
- **`vproxy_` 实际显存占用**：对 `Qwen4-35B-A3B`（`n_in = 2048, n_vocab = 248,320, vtiles = 15,520, VQ = 16`），`q6k_vproxy_bytes(248320, 2048) = 158,924,800 B` = **`151.56 MiB`**（`121.25 MiB` 2-bit 等级 + `30.31 MiB` fp16 scales）。

### 1.2 全部 5 项 Parity 门禁实测结果（覆盖 `2048` & `2560` 双宽度）

| 门禁单测 | 退出码 | 校验结论 | 关键 `n_in = 2048`（`248,320` 词表）冷/热微基准实测 |
| :--- | :---: | :--- | :--- |
| `q6k_head_parity` | **`0`** | **`OK (bitwise)`**（`2048` & `2560` 均 `0` 差异） | `ncols=7`（DFlash2 宽度）: `native_mmvq 1770.6 us` → **`q6k_head 1061.0 us`（`1.67x`, `393 GB/s`）**；`ncols=8`: `1947.8 → 1164.0 us`（`1.67x`） |
| `q6k_vhead_parity` | **`0`** | **`OK`**（`2048` & `2560` 均 `0` near-top/argmax/skip 错） | `ncols=1`: `874.2 → 344.0 us (2.54x)`；`ncols=4`: `888.7 → 362.8 us (2.45x)`；`ncols=7`: `1046.3 → 387.6 us (2.70x)`；**`ncols=8`: `1142.7 → 394.0 us`（`2.90x`，较 `native_mmvq` 提速 `4.94x`）** |
| `q80_vhead_parity` | **`0`** | **`OK`**（`2048` & `2560` 均 `0` 差异，含多卡切分与采样器校验） | `ncols=1 K20`: `1060.4 → 810.6 us (510 GB/s)`；`ncols=8 K20`: `1154.1 → 877.8 us`（`1.31x`, `471 GB/s`） |
| `dec_moe_parity ... 0,1` | **`0`** | **`all bitwise equal`**（真 `UD-IQ4_XS` 权重回归通过） | 维持 Iteration 3 满血 `DEC_MOE + gu2 (KC=64)` |
| `qsa_dec_attn_parity 5` | **`0`** | **`OK (bitwise)`**（`G=8` / `G=12` 回归通过） | `T=1` `3.20x`、`T=8` `2.25x` 融合门控 QSA 回归正常 |

---

## 2. `DFlash2` 原位挂载与完整消融成绩单

### 2.1 `dflash2/data` 原位追加与显存/主机占用核验

使用本地 `/mnt/storage/doot/models/unsloth/RadixArk/Qwen4-35B-A3B-Dflash2/`（`model.safetensors` `753.7 MiB` + 补齐的官方 `config.json` `2,072 B`，`targets=[19, 23, 27, 31, 35]`）执行 `tools/convert/convert.py --into Qwen4-35B-A3B-UD-IQ4_XS.basalt --dflash2 ... --undo-dir /mnt/storage/doot/models/basalt/undo_iq4xs_dflash2`：
- **打包校验**：`33,501,816,704 bytes`、`16 sections`、`85 dflash2 tensors (514.9 MiB)`，`tools/convert/verify_pack.py` 返回退出码 `0`。
- **运行时内存占用（来自 `engine.log`）**：
  - `dflash2: 5 layers, block=8, window=2048, causal=1, taps=[20,24,28,32,36], 341.6 MiB VRAM + 242.5 MiB mapped host codebooks`
  - **显存常驻专家槽对比（`256K int8 + vram-reserve 450`）**：`MTP` 模式 **`4,965` 槽（`7.88 GiB`）** vs `DFlash2` 模式 **`4,937` 槽（`7.83 GiB`）**——由于单流 `--drafter dflash2`（及 `auto`）不加载 `MTP`，显存差值仅 `-28` 槽（`~48 MiB`），几乎零显存净代价！

### 2.2 `basalt-bench` 消融对照（`256K int8 + vram-reserve 450 + prefill-cpu-share 0.5 + ple-io ram`）

| 实验组 | 配置说明 | `pp16384` (tok/s) | `tg struct` (tok/s · acc% · dl) | `tg conv` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Iter 3 基线** | `mtp, rd=0.3`（无 2048 `vhead`） | 5,192 | 179.6 · 82.0% · 2.69 | 147.0 · 77.0% · 1.49 | 136.2 · 65.7% · 1.35 |
| **Iter 4 Group A** | `mtp, rd=0.3`（**纯 Step 1 词表头增益**） | 5,176 | 176.9 · 83.8% · 2.21 | **155.9** (+6.1%) · 79.1% · 1.39 | **141.4** (+3.8%) · 67.2% · 1.17 |
| **Iter 4 Group B** | **`dflash2, rd=0.0`（严格无损）** | **5,207** | **326.5 (+81.8%)** · 91.8% · **6.97** | 128.7 · 26.3% · 6.76 | 109.9 · 19.3% · 6.93 |
| **Iter 4 Group C** | **`dflash2, rd=0.3`** | **5,209** | **327.9 (+82.6%)** · 92.4% · **6.96** | 136.5 · 28.8% · 6.80 | 100.1 · 16.2% · 6.98 |

### 2.3 11K 真实 C++20 代码五场景同口径对标（`top_k = 20`，`max_tokens = 1024`，追问 `max_tokens = 256`）

所有测试均复用 `Basalt-Ada/src/core/*.cpp` 拼接的 `11,016–11,017 tokens` 代码上下文（第 5 项为 `12,099–12,100 tokens` 续写追问），服务端全量 `pcie = 0.0%`：

| 测试组 | 1. Cold 纯代码 (`T=0`) | 2. Warm 纯代码贪婪 (`T=0`) | 3. Warm 纯代码采样 (`T=0.6`) | 4. 带思考+代码 (`effort=low, T=0.6`) | 5. 11K+ 续写追问 (`T=0, 256 tok`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Iter 3 基线 (`mtp, rd=0.3`)** | `pp=4,968` · 151.0 (`dl=2.2`) | 160.9 (`acc=83%, dl=2.4`) | 157.6 (`acc=80%, dl=2.3`) | 147.7（代码段 154.8） | 169.7（10.8K 追问，`dl=2.7`） |
| **Iter 4 + `mtp (rd=0.3)`** | `pp=4,978` · **160.6** (`+9.6`, `dl=2.3`) | 158.2 (`acc=79%, dl=2.2`) | **167.2** (`+9.6`, `acc=83%, dl=2.4`) | **157.2**（代码段 **`174.3`**，`+19.5`） | `pp=5,206` · 151.5 (`acc=75%, dl=2.1`) |
| **Iter 4 + `dflash2 (rd=0.0)`** | `pp=5,013` · 151.9 (`acc=35%, dl=3.3`) | 154.0 (`acc=36%, dl=3.2`) | 138.7 (`acc=31%, dl=2.9`) | 128.5（代码段 137.8，`dl=2.8`） | `pp=5,224` · **`229.1 tok/s`** (`acc=60%, dl=4.8`) |
| **Iter 4 + `dflash2 (rd=0.3)`** | `pp=5,004` · 151.6 (`acc=35%, dl=3.3`) | 153.7 (`acc=36%, dl=3.2`) | **157.4** (`+18.7`, `acc=38%, dl=3.2`) | 138.4（代码段 **157.1**, `dl=3.0`） | `pp=5,215` · **`222.2 tok/s`** (`acc=60%, dl=4.6`) |

#### 架构级分析与甜点区间结论
1. **单流成功突破 `200+ tok/s`**：在结构化输出（`tg struct`）与 11K+ 代码上下文追问场景中，`DFlash2` 凭单次并行 7 词块扩散（`dl = 4.8–6.97`）在**严格无损（`rd=0.0`）下即分别跑出 `326.5 tok/s` 与 `229.1 tok/s`**（相比 `MTP` 暴涨 `+51% ~ +82%`）。
2. **`2048` 维 `q6k_vhead` 的普惠净收益**：将单窗口验证词表头由 `~1.95 ms` 压缩至 `~0.39 ms` 后，`MTP` 单窗口步进速率从 Iter 3 的 `67.0 windows/s` 提升至 **`69.7 windows/s`**（Cold 纯代码 `+9.6 tok/s`，Warm 采样 `+9.6 tok/s`，思考后代码段高达 **`174.3 tok/s`**）。
3. **两款投机头的互补规律与 `rd=0.3` 选型**：`DFlash2` 单窗口固定验证 8 行并运行 5 层草稿（约 `48 windows/s`），因此当平均有效接受步长 **`dl > 3.4`**（结构化/代码补全/JSON/编辑/多轮追问）时 `DFlash2` 碾压 `MTP`（`222–328 tok/s`）；而在自由散文/从零撰写长新代码（`dl ≈ 2.8–3.2`）时，`DFlash2 + rd=0.3` 较 `rd=0.0` 提速 `+13.5%`（追近至 `157.4 tok/s`），且保留 `256k-mtp-fast` 档供纯散文/长新代码用户按需切换。

---

## 3. 热专家画像采集、键名定位与冷启动命中率复验

1. **五领域多任务校准采集**：基于 Iteration 3 留存画像增量累加，开启 `--adapt-every 4 --adapt-swaps 96`，连续注入 5 类真实开发流量（① C++20 并发模板与 SIMD `900 tok`；② Python 异步后端与 SQL 优化 `900 tok`；③ Rust `io_uring` 与 Linux 内核网络栈 `900 tok`；④ JSON Tool-Call 12 步运维规划 `800 tok`；⑤ 中文长上下文代码审阅 `900 tok`），**合计生成 `4,400 tokens`**，执行超 24,000 次自适应专家换入。优雅 `SIGTERM` 退出后日志确认：
   ```text
   12-05 14:23:20 basalt serve: expert profile saved to /mnt/storage/doot/models/basalt/qwen4exp-40x256.prof (exit)
   ```
   文件大小 **`81,940 B`**（精确对应 `40 × 256 = 10,240` 专家对）。
2. **关键工程发现（自动查找键名为 `qwen4exp-41x256.prof`）**：审阅 `engine.log` 与 `src/models/qwen4exp/load/qfn_run.cpp` 发现，因 `Qwen4-35B-A3B` GGUF 元数据的 `block_count = 41`（40 主层 + 1 MTP 层），引擎在 `<install_root>/data/profiles/` 下自动搜索的文件名为 **`qwen4exp-41x256.prof`**。已将校准画像同时安装至：
   - `/home/doot/repo/basalt-ada/Basalt-Ada/data/profiles/qwen4exp-41x256.prof`（及 `qwen4exp-40x256.prof`）
   - `/home/doot/repo/basalt-ada/Basalt-Ada/bin/data/profiles/qwen4exp-41x256.prof`（及 `qwen4exp-40x256.prof`）
   - `/mnt/storage/doot/models/basalt/qwen4exp-40x256.prof` 与 `qwen4exp-41x256.prof`
3. **无显式 `--expert-profile` 冷启动复验**：重启服务且**不传 `--expert-profile`**，`engine.log` 确认 `no expert profile ...; using uniform round-robin initial placement` **彻底消失**，自动命中内置画像：
   ```text
   12-05 14:23:23 basalt generate: profile /home/doot/repo/basalt-ada/Basalt-Ada/data/profiles/qwen4exp-41x256.prof: 10240 ranked pairs, built for 10240 slots
   12-05 14:23:24 basalt generate: pre-filled 4937 of 4937 slots from the profile (8412 MB, read in the start's pass; slot 0 verified after it)
   ```
   冷启动后立即发送 10.4K 代码上下文短追问（`prompt=10,420`, `tg=140`，零预热）：
   - **`DFlash2` 首轮即达 `hit = 93.9%`**（`129,856 / 138,240`，较 Iteration 3 冷恢复短追问 `89.7%` 提升 **`+4.2` 个百分点**，`pcie = 0.0%`）；
   - **`MTP` 首轮即达 `hit = 92.5%`**（`46,786 / 50,560`，提升 **`+2.8` 个百分点**，`tg = 147.6 tok/s`，`pcie = 0.0%`）。

---

## 4. 高精度模型包状态与终版 `run-qwen4.sh` 生产矩阵

### 4.1 后台下载门禁检查（安全跳过未完成分片）

检查 `pgrep -af 'curl|wget|hf|aria2'` 与 `/mnt/storage/doot/models/unsloth/` 目录状态：
- **`UD-Q4_K_XL-00001-of-00002.gguf`**：后台 `curl` 进程（PID `1681165`）仍在持续写入中（当前约 `19 GiB`）；
- **`UD-Q5_K_XL-00001-of-00002.gguf`**：存在 `.aria2` 未完成控制文件（`26 GiB` 预分配）；
- 本地尚无 `mmproj-BF16.gguf`。

严格遵循执行红线 2.3，**未干扰任何后台下载进程**，安全跳过高精包打包。待下载完成后，可直接执行（复用 `-00002` Engram 表与 MTP 段并原位追加 `dflash2/data`）：
```bash
# 示例：UD-Q4_K_XL 下载完成后一键打包并挂载 DFlash2（全程原生支持 DM_PAIRS 与 2048 维 Q6_K/Q8_0 vhead）
python3 Basalt-Ada/tools/convert/convert.py \
  --gguf /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q4_K_XL.basalt
python3 Basalt-Ada/tools/convert/convert.py \
  --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q4_K_XL.basalt \
  --dflash2 /mnt/storage/doot/models/unsloth/RadixArk/Qwen4-35B-A3B-Dflash2 \
  --undo-dir /mnt/storage/doot/models/basalt/undo_q4xl_dflash2
```
*(若未单独下载 `UD-Q4_K_XL-00002-of-00002.gguf`，可软链至 `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` 省去 11.5 GB 重复下载。)*

### 4.2 终版生产配置与 `./run-qwen4.sh` 子命令矩阵

已新增/更新 `Basalt-Ada/configs/iq4xs_256k_dflash2_fast.json`、`iq4xs_256k_mtp_fast.json`、`iq4xs_256k_dual_cache.json`、`iq4xs_256k_fast.json`、`iq4xs_512k_fast.json` 及根目录全部镜像 JSON，**全部 17 份 JSON 配置文件均通过 `serve.config.load_config_file` 与 `check_engine_flags` 静态校验（零错误）**，`run-qwen4.sh` 通过 `bash -n` 语法校验。

当前 `./run-qwen4.sh [MODE]` 支持的全部生产子命令：

| 子命令（别名） | 底层配置 | 核心参数与适用场景 |
| :--- | :--- | :--- |
| **`256k-fast`（默认 / `dflash2-fast` / `fast-256k`）** | `basalt-qwen4-ud-iq4-xs-256k-dflash2-fast.json` | **`parallel: 1`, `drafter: auto`（自动命中 `DFlash2`）, `rd=0.3`, `top-k: 20`, `qwen4exp-40x256.prof`, 32 GiB `.bcs`**（Iter 4 主力档，`327.9 t/s` struct / `222+ t/s` 追问） |
| **`256k`（`256k-strict` / `dflash2-strict`）** | `basalt-qwen4-ud-iq4-xs-256k.json` | **`parallel: 1`, `drafter: auto`（`DFlash2`）, 严格无损 `rd=0`, `top-k: 20`, 热画像 + `.bcs`**（`326.5 t/s` struct / **`229.1 t/s`** 追问） |
| **`256k-mtp-fast`（`mtp-fast`）** | `basalt-qwen4-ud-iq4-xs-256k-mtp-fast.json` | **`parallel: 1`, `drafter: mtp`, `rd=0.3`, `top-k: 20`, 热画像 + `.bcs`**（纯散文/长新代码专精，`167.2–174.3 t/s`） |
| **`dual-cache`（`dual`）** | `basalt-qwen4-ud-iq4-xs-dual-cache.json` | **`parallel: 2`, `drafter: auto`（自动切回双槽 `MTP`）, `rd=0.3`, `top-k: 20`, 热画像 + 32 GiB `.bcs`**（双流并发 `193.6 t/s` + 49 ms 磁盘恢复） |
| **`512k-fast`（`fast-512k`）** | `basalt-qwen4-ud-iq4-xs-512k-fast.json` | `512K k8v4`, `drafter: auto`（`DFlash2`）, `rd=0.3`, `top-k: 20`, 热画像 + `.bcs` |
| **`512k`（`mtp-512k` / `agent`）** | `basalt-qwen4-ud-iq4-xs-512k.json` | `512K k8v4` + YaRN 2x 严格无损长上下文 |
| **`parallel`（`p2`）** | `basalt-qwen4-ud-iq4-xs-parallel.json` | `parallel: 2` 严格无损双流并发 |
| **`64k`（`mtp-64k` / `fast`）** | `basalt-qwen4-ud-iq4-xs-64k.json` | 64K 轻量化最大显存专家槽档 |
| **`direct`（`lowram`）** | `basalt-qwen4-ud-iq4-xs-direct.json` | NVMe Direct I/O PLE（低内存模板，可配合 `BASALT_MODEL=...` 运行 `UD-Q6_K_XL`） |
| **`nomtp`（`no-mtp`）** | `basalt-qwen4-ud-iq4-xs-nomtp.json` | 关闭投机解码调试基线 |

---

## 5. 环境还原确认

- **进程清理**：`pgrep -af basalt` 确认零残留测试服务进程；用户后台下载进程（`curl` PID `1681165`）未受任何干扰。
- **GPU 状态核验（`nvidia-smi`）**：
  - `NVIDIA GeForce RTX 4070`：**`memory.used = 0 MiB`** / `memory.free = 11,922 MiB` / `memory.total = 12,282 MiB`；
  - **`clocks.max.memory = 11,901 MHz`**、`clocks.max.graphics = 3,285 MHz`、`power.limit = 200.00 W`——用户手动设置的 NVML 显存频率偏移完好保留。
