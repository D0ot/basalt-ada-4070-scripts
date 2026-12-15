# Basalt-Ada 本地 Agent 测试与验证指南 — Iteration 8（修复单窗验证斜率回退 + 异步 Commit 事件流序 + 解锁 `UD-IQ4_XS` `Q6_K` `Listed` 草稿头）

## 1. 背景复盘与本轮三大无损优化目标（`iter/v8` vs `iter/v7`）

通过对 `fast-egnine.log`（引入 5-bit 前高速会话）与 `current-slow-engine.log`（Iteration 7 `3d2d653bc778`）逐行取证，定位到 `UD-IQ4_XS` 在英文长 `<think>` 与 `tg conv` 场景性能回退（`187.0 -> 171.0 tok/s`，真实长思考稳态均值 `169.5 -> 156.9 tok/s`，叠加默认 `temperature=1.0` 时落入 `135–145 tok/s`）的三大根因，并在 **`iter/v8`（补丁 `0010`–`0012`，`Basalt-Ada` 零构建系统侵入修改，全程 `relaxed-drafting = 0.0` 100% 严格无损）** 中一次性闭环解决：

| 补丁编号 | 提交与涉及文件 | 解决的物理瓶颈 | 严格无损数学等价保证 |
| :---: | :--- | :--- | :--- |
| **`0010` (P1)** | `a9cb994`：`native_router.hpp`、`native_router.cu`、`route_window_parity.cpp` | Iteration 7 上游引入的 `fused_router_bf16_256_top8_kernel` 采用 `grid = T`（每 Token 1 个 CTA），在 `T=4..8` 时 40 层重复从显存冷读 `40 MiB × T`（最高 `320 MiB`）路由矩阵且仅用 46 SM 中的 `4..8` 个，导致单窗耗时斜率恶化 **`+0.243 ms × T`**（`T=8` 慢 `+1.83 ms`），进而触发 `DraftPolicy` 提前截断草稿步长 `dl`。重构为 **256-CTA（`128` 线程/CTA）单波驻留权重共享核 `router_bf16_256_gemv_multi_kernel<1|2|4|8>` + PDL `route<8,8>`**：`T=1..8` 永远只读 **1 次** `1 MiB` 路由权重，`40` 层省去最高 `280 MiB` 显存流量。 | 固定每 Token 4-warp 归约加权顺序，**`T=1` 与 `T=2..8` 每个 Token 的路由 Logit、Top-8 ID 与归一化权重 100% 逐比特一致**（由 `route_window_parity` 门禁强校验）。 |
| **`0011` (P2)** | `c3b1bff`：`verify.hpp`、`commit.cpp`、`qfn_request.hpp`、`qfn_decode.cpp` | Iteration 7 中 `draft_next` 先在 `main_stream` 上发射 `DFlash2`，随后 `after_launch()` 在独立流 `cm_` 上并发发射 Verifier 的 `commit_graph`（含 `kCommitBlocks` GDN 状态更新 + PLE/Indexer 提交），两流争抢 46 个 SM 与 L2 带宽，拖慢 `DFlash2` 的 `wgemm` split-K 屏障。改为在 `draft_next` 入口先将轻量 `commit(..., 1)` 入队 `cm_`（仅 `~5 us`），再通过 `cv->order_stream_after_commit(main_stream)` 用 GPU 事件串联 `main_stream`，并在 `qfn_request.hpp` 用 `commit1_launched_` 幂等守卫避免二次提交。 | GPU 事件仅约束 `cm_ -> main_stream` 设备执行序，**100% 保留 `note_tokens`、`commit_verify`、`draft_launch` 与 `after_launch()` 的主机端 CPU/GPU 重叠**，且不提前冲刷延迟 GDN 层（`lz_pending_`）。 |
| **`0012` (P3)** | `f530d79`：`q6k_head.hpp`、`q6k_head.cu`、`dflash2.cpp`、`q6k_head_parity.cpp` | Iteration 7 仅为 `UD-Q5_K_XL`（`Q8_0` 词表头）解锁了 `Listed` 裁剪草稿头，而 `UD-IQ4_XS`（`Q6_K` 词表头）仍走全量 `248,320` 行 `Whole` 近似路径。由于日常 Coding Agent `<think>` 为英文推理，命中 `40,960` BPE + `320` 特殊词 + `1,024` 动态上下文环（共 `42,304` 行）覆盖率极高。新增双缓冲寄存器预取核 `q6k_rows_mapped_kernel`（`q6k_head_mmvq_rows_multi`，支持 `BPR=8/10`、`NC=1..8`、`<0` 哨兵写 `-inf`），为 `UD-IQ4_XS` 同步启用 `Listed` 模式（省去 `~5.4 MiB` `d_vhead_scratch_` 显存，单窗再省 `~0.5–0.8 ms`；同时保留 `BASALT_DFLASH2_HEAD=whole` 一键回退开关）。 | `DFlash2` 仅负责生成投机候选草稿，主模型 `Verifier` 全词表拒绝采样逻辑一字未改，最终输出分布 **100% 严格无损**；映射核结果与 `q6k_head_mmvq` 对应行逐比特一致。 |

---

## 2. 双仓库版本对齐与环境前置门禁（Step 0）

在执行编译与跑分前，确认本机无残留推理进程占用 RTX 4070 显存，并将内外两个仓库同步对齐到 `iter/v7` / `iter/v8`：

```bash
# 1. 检查运行中进程、显卡状态与 ulimit -l 锁页额度
ps -ef | grep -E "basalt|basalt-bench|strata" | grep -v grep || true
nvidia-smi --query-gpu=name,clocks.mem,clocks.max.mem,power.limit,memory.used,memory.free --format=csv
ulimit -l

# 2. 更新外层脚本仓库（D0ot/basalt-ada-4070-scripts）
cd /home/doot/repo/basalt-ada
git status -s
git fetch origin
git checkout iter/v8
git pull --ff-only origin iter/v8

# 3. 若当前 Basalt-Ada/bin/ 存有已编译好的 Iteration 7 二进制，先一键快照归档到 build-v7/ 留作备份：
./build-basalt.sh --snapshot-bin v7 || true

# 4. 更新内层引擎仓库（D0ot/Basalt-Ada，确认远端包含 iter/v7 与 iter/v8）
cd /home/doot/repo/basalt-ada/Basalt-Ada
git status -s
# 注意：确认 git remote 指向 D0ot/Basalt-Ada（若 origin 指向 KurrynDev13，请 fetch 对应 fork remote，如 fork 或 origin）
git remote -v
```

> **远端名称说明**：若本机 `Basalt-Ada` 的 `origin` 指向 `D0ot/Basalt-Ada`，直接 `git fetch origin`；若 `origin` 指向 `KurrynDev13/Basalt-Ada` 而你的 fork 名为 `d0ot`（或尚未添加），执行：
> ```bash
> git remote get-url d0ot >/dev/null 2>&1 || git remote add d0ot git@github.com:D0ot/Basalt-Ada.git
> git fetch d0ot iter/v7 iter/v8
> git branch -f iter/v7 d0ot/iter/v7
> git branch -f iter/v8 d0ot/iter/v8
> ```
> 核验两个分支的 Commit SHA 必须严格等于：
> - `iter/v7`：`3d2d653bc778`（与原 `local/sm89-qwen4-patches` 100% 相同）
> - `iter/v8`：`f530d79`（在 `3d2d653bc778` 之上叠加 `a9cb994`、`c3b1bff`、`f530d79` 共 3 个提交，且 `git diff iter/v7..iter/v8 -- cmake/ CMakeLists.txt` 为空）

---

## 3. 构建双版本隔离二进制（`build-v7` 与 `build-v8`）及逐提交门禁（Step 1）

### 3.1 确保 `Basalt-Ada/build-v7/`（基线）与 `Basalt-Ada/build-v8/`（新版）均完整就绪

如果 Step 0 的 `--snapshot-bin v7` 已成功归档 `v7`，可直接跳到构建 `v8`；如果想从源码干净重编一份带完整 `BUILD_INFO.txt` 的 `build-v7` 基线，按如下顺序执行（只需约 1–2 分钟）：

```bash
cd /home/doot/repo/basalt-ada

# （可选，若需从 iter/v7 源码干净构建 build-v7 对照组）
git checkout iter/v7
git -C Basalt-Ada checkout iter/v7
./build-basalt.sh v7 --no-testing --no-activate

# 切回 iter/v8 并开启 --testing 构建 build-v8（含全部算子 Parity 测试目标）
git checkout iter/v8
git -C Basalt-Ada checkout iter/v8
./build-basalt.sh v8 --testing

# 核验双版本构建目录均已独立就绪
./build-basalt.sh --list
```

### 3.2 新增补丁 `0010`–`0012` 逐跳独立编译校验（`git bisect` 安全门禁）

确认 `iter/v7..iter/v8` 的每一个中间提交均可独立编译通过：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
for c in $(git rev-list --reverse iter/v7..iter/v8); do
  echo "=== Gate check commit $c ==="
  git checkout --detach "$c"
  cmake --build build-v8 --target basalt route_window_parity q6k_head_parity -j 32
done
git checkout iter/v8
cd /home/doot/repo/basalt-ada
./build-basalt.sh v8 --testing
```

---

## 4. 主机单测与 9 项 CUDA 算子 Parity 门禁（Step 2）

在运行大模型端到端跑分前，**以下测试必须全部 `0 FAIL` 通过**：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. CTest 主机单元测试（含 draft_policy_test、system_test 等）
ctest --test-dir build-v8 --output-on-failure -R "^(draft_policy_test|system_test|tokenizer_test)$"
./build-v8/prefill_mmq_kq_test

# 2. 【本轮重点门禁 A】256-CTA 权重共享 Verify Router 宽度不变性与 40 层冷 L2 微基准
./build-v8/route_window_parity
# 必查输出：
# - T=1..8 全部显示 "width bit-identical"、"ids=exact"、"max|dl|" < 5e-5
# - 256-way tie 显示 "exact (0..7)"
# - cold-40L bench 打印 T=1,2,4,8 的 ms/40L 耗时（记录进报告：验证 T=4,8 耗时较旧版显著平坦化！）

# 3. 【本轮重点门禁 B】Q6_K 裁剪草稿头映射核逐比特一致性与 -1 哨兵 -inf 校验
./build-v8/q6k_head_parity
# 必查输出：
# - 2048 维与 2560 维均输出 "q6k_head_mmvq_rows_multi nsub ... ncols 1..8: bitwise + -inf OK"

# 4. 其余核心算子回归门禁
./build-v8/q80_vhead_parity
./build-v8/native_grouped_parity --glue
./build-v8/qsa_dec_attn_parity 5
./build-v8/ple_q5_1_parity
./build-v8/dec_moe_parity /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 0,1 --bench
./build-v8/dec_moe_parity /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf 0,1 --bench
```

---

## 5. 同机同频 `build-v7` vs `build-v8` 严格无损 A/B 评测矩阵（Step 3）

> **控制变量要求**：
> 1. 全程不加 `--relaxed-drafting`（严格保持 `rd = 0.0`）。
> 2. 同一模型包紧邻运行 `build-v7` 与 `build-v8`（页缓存热态一致），记录 `pp16384`、`tg conv`、`tg struct`、`tg prose` 的 `tok/s`、`acc%`、`dl`（平均草稿长度）与显存占用。
> 3. 对于 HTTP `/v1/chat/completions` 真实任务，**显式固定 `"temperature": 0.6`**（并单独补测一组 `"temperature": 1.0` 对照，验证默认 GGUF 温度对接受率的影响）。

### 5.1 `UD-IQ4_XS`（4-bit）标准基准：`build-v7` vs `build-v8 (Whole)` vs `build-v8 (Listed 默认)`

```bash
cd /home/doot/repo/basalt-ada
IQ4=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt
COMMON_FLAGS=(--kv int8 --max-context 262144 --drafter dflash2 --spec 8 --resident-experts --ple-io ram --prefill-cpu-share 0.5)

# 对照组 1：Iteration 7 (build-v7)
./Basalt-Ada/build-v7/basalt-bench --model "$IQ4" -- "${COMMON_FLAGS[@]}"

# 实验组 2A：Iteration 8 仅 P1+P2（强制 BASALT_DFLASH2_HEAD=whole 隔离验证路由+流序纯收益）
BASALT_DFLASH2_HEAD=whole ./Basalt-Ada/build-v8/basalt-bench --model "$IQ4" -- "${COMMON_FLAGS[@]}"

# 实验组 2B：Iteration 8 全开默认（P1+P2+P3 Listed 42,304 行 Q6_K 草稿头）
./Basalt-Ada/build-v8/basalt-bench --model "$IQ4" -- "${COMMON_FLAGS[@]}"
```

### 5.2 `UD-Q5_K_XL`（5-bit）标准基准：`build-v7` vs `build-v8`

```bash
cd /home/doot/repo/basalt-ada
Q5=/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt
COMMON_FLAGS=(--kv int8 --max-context 262144 --drafter dflash2 --spec 8 --resident-experts --ple-io ram --prefill-cpu-share 0.5)

# 对照组 1：Iteration 7 (build-v7)
./Basalt-Ada/build-v7/basalt-bench --model "$Q5" -- "${COMMON_FLAGS[@]}"

# 实验组 2：Iteration 8 (build-v8)
./Basalt-Ada/build-v8/basalt-bench --model "$Q5" -- "${COMMON_FLAGS[@]}"
```

### 5.3 真实 11K+ 英文 `<think>` + C++20 长思考任务 A/B 实测（`build-v7` vs `build-v8`）

分别用 `./run-qwen4.sh --build v7 iq4 --request-lines` 与 `./run-qwen4.sh --build v8 iq4 --request-lines`（以及 `q5` 档位的 R2 协程池多轮压测）复现单轮生成 `>= 1,500 tokens` 的英文 `<think>` + C++20 代码推理任务：

1. **`temperature = 0.6`（推荐 Agent 生产温度）**：对比 `v7` vs `v8` 的稳态 `tok/s`（观察是否从 `~160–171 tok/s` 回升并突破 `185–200 tok/s`）。
2. **`temperature = 1.0`（未传参时 GGUF 默认温度）**：对比 `v7` vs `v8` 的稳态 `tok/s`（观察是否从 `~141 tok/s` 谷底显著回升至 `158–168 tok/s`）。
3. **罕见词 / 标识符压力回归**：在 Prompt 中包含自定义长 C++ 标识符（如 `BasaltSm89VerifyRouterWindowState`），确认 `v8` 默认 `Listed` 模式与 `BASALT_DFLASH2_HEAD=whole` 输出质量无退化且动态词表环正常命中。

---

## 6. 验收判据、分支晋升与报告归档（Step 4）

1. **通过门禁标准**：
   - 全部 9 项算子 Parity 测试与 CTest 单元测试 `0 fail`。
   - `UD-IQ4_XS` 在 `build-v8` 下 `tg conv` / `tg struct` 全面追平并反超 Iteration 5 基线（`tg conv >= 185 tok/s`、`tg struct >= 338 tok/s`），长思考稳态较 `build-v7` 提升 `+8% ~ +15%`。
   - `UD-Q5_K_XL` 在 `build-v8` 下 `tg conv`、`tg struct`、`tg prose` 及 R2 协程池较 `build-v7` 全面正收益（`+5% ~ +10%`），64 GB 内存 `VmSwap = 0`。
   - 若某特定罕见词任务在 `UD-IQ4_XS` 下出现 `Listed` 接受率低于 `Whole` 的极端情况，保留 `BASALT_DFLASH2_HEAD=whole` 实测对比数据，并在报告中给出结论。
2. **产出实验报告与生产切换**：
   - 将完整硬件环境、Parity 微基准表格（特别是 `route_window_parity` 40 层冷 L2 `T=1,2,4,8` 耗时对比）、`build-v7` vs `build-v8` 全量 A/B 对比表写入 `docs/basalt_ada_implementation_report_iteration8.md`，同步更新 `README.md` 最新实测表。
   - 验证无误后运行 `./build-basalt.sh --use v8` 将 `v8` 设为默认激活二进制（同时保留 `Basalt-Ada/build-v7/` 备查），并将报告提交推送至 `D0ot/basalt-ada-4070-scripts` 的 `iter/v8` 与 `main` 分支。
