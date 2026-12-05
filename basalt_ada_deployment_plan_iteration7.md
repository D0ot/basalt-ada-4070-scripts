# Basalt-Ada 本地 Agent 实操方案 — Iteration 7（合入上游 `d7b6213` 全套加速 + 打通 `q80p` 位平面 `Listed` 草稿头 + 全无损对标评测）

## 1. Iteration 6 结果复核与本轮核心目标

### 1.1 Iteration 6 实施质量复核结论

Iteration 6 的全部改动与实测数据已逐项交叉核验通过（**0 缺陷**）：

1. **补丁栈与算子门禁**：`0001`~`0008` 共 8 个提交逐跳通过独立编译（`git bisect` 全绿），`commit_verify` 环形主机偏移与 `prompt_windows.cpp` 短尾流同步竞态均已闭合，全部 6 项 CUDA 算子 Parity 测试（含 `ple_q5_1_parity` 与 `UD-Q5_K_XL` 真权重 `dec_moe_parity`）`0 fail` 通过。
2. **模型封装与 64 GB 内存水位**：`Qwen4-35B-A3B-UD-Q5_K_XL.basalt`（`41.490 GiB`，16 sections，同时内嵌原生 `MTP` 与 5 层 `DFlash2`）完整无误，**本轮无需重新转换任何 `.basalt` 模型包**；单并发 `ram`（`VmRSS = 33.56 GiB`）、双并发 `parallel: 2`（`VmHWM = 39.75 GiB`, `VmSwap = 0`）与 `ple-io: direct`（`VmRSS = 26.94 GiB`，立省 `14.3 GiB` 页缓存且吞吐几乎零损耗）均在 64 GB 物理内存下留有 `12.9 ~ 15.3 GiB` 安全余量。
3. **当前性能瓶颈定位**：在 Iteration 6 中，由于 `UD-Q5_K_XL` 的 `output.weight` 为 `Q8_0`（无 `Q6_K` 的 `vproxy_`），`DFlash2` 每次草稿必须对全量 `248,320` 行词表做 7 列投影（约 `880 us/步`），占去单步草稿总耗时的近一半，是 `UD-Q5_K_XL` 在 `tg conv`（`132 tok/s`）与 `<think>` 推理场景仍有巨大提速潜力的首要瓶颈。

### 1.2 Iteration 7 四大核心目标

上游 `KurrynDev13/Basalt-Ada` 最新推送的 `d7b621319ba5`（及文档提交 `5d0151ade4ef`）合入了多项重磅优化。本轮在保持 **全程 100% 严格无损（`relaxed-drafting = 0.0`）** 的前提下，将本地 8 补丁栈变基至最新 `origin/main` 并追加第 `0009` 号补丁，一次性解锁以下全部收益：

1. **为 `UD-Q5_K_XL` 解锁 `DFlash2` `Listed` 裁剪词表草稿头 + `q80p` 位平面多列映射核（`0009`）**：仅对 `40,960` 高频 BPE + `320` 特殊词尾 + `1,024` 对话动态词（共 `42,304` 行，仅全词表的 `17.0%`）打分，将 `UD-Q5_K_XL` 草稿头访存从 `540 MB` 砍至 `92 MB`（耗时从 `~880 us` 压至 `~190 us`，每步省约 `680 us` 并省下 `5.5 MiB` 显存），同时完整保留主模型 Verifier 的 6-bit 二阶段 `q80p_vhead` 加速与 100% 无损全词表校验。
2. **激活 `DFlash2` 真正零阻塞的异步 CPU/GPU 流水重叠（`draft_launch` / `draft_wait` + 单块钉页 `host_io_`）**：GPU 执行 `commit_verify` 与 5 层 `DFlash2` 块扩散草稿的同时，CPU 并行完成主模型 KV 提交、Token 流式输出与热门专家统计。
3. **接入单 CTA 融合版 BF16 Verify Router（`fused_router_bf16_256_top8_multi`）与 Ada `sm_89` Prefill 四连加速**：解码期每轮省去 40 次路由内核启动与显存往返；预填充期启用零拷贝 VRAM MMQ 权重指针、IEEE 精确融合 `swiglu_clamped_quantize` 与 `NV=2` 寄存器缓存 Prompt Router。
4. **修复动态上下文词表环漏记窗口中间 Token 的缺陷（`note_tokens`）**：确保单步接受多个草稿（`a >= 1`）时，中间位置首次出现的罕见 C++ 标识符或中文词立即进入 `1,024` 动态草稿词表环。

## 2. 沙盒预合入实测发现的 6 大深水区坑点（`agy` 必读排雷清单）

本方案已在隔离沙盒内基于真实 `KurrynDev13/Basalt-Ada`（`5d0151ade4ef`）与你的 `iteration6_patches.tgz`（`0001`~`0008`）完整跑通 `git rebase origin/main` 并通过 `g++ -std=c++20 -Wall -Wextra -Werror` 单元测试。**以下 6 个坑点在常规合并时极易踩中，实施时必须严格按第 4 节代码处理**：

| 编号 | 坑点位置 | 触发机理与踩坑后果 | 标准排雷解法 |
| :---: | :--- | :--- | :--- |
| **坑 1** | `sessions.cpp:424-456` + `dflash2.cpp:407` + `native_head.cpp:113` | **致命静默算错（无报错但草稿全废）**：启动时 `native_head.load()` 将 `native_head.finish()` 挂入 `context.after` 延后执行，因此第 `449` 行 `dflash2.load()` 执行时 `head_->planes()` **恒为 `false`**，上游 `!head_->planes()` 守卫彻底失效并锁定 `Listed` 模式；随后 `context.after` 执行 `q80p_pack` 将 `UD-Q5_K_XL` 的 `Q8_0` 权重原地重排成位平面（`planes_ = true`）。解码期 `native_q8_0_mmvq_rows` 把位平面字节当成原始 `Q80Block` 结构体读取，导致草稿 Logits 全乱、接受率归零！且不能粗暴禁用 `planes_`，否则 Verifier 在 `T=1..3` 窄窗口下失去 Tensor Core（`native_mmvq.cu:1871` 要求 `ncols >= 4`）会大幅掉速。 | 在 `0009` 补丁中为 `q80_vhead.cu` 新增 `q80p_mmvq_rows_multi`（读取位平面并输出逐位精确的多列内积，`wid < 0` 写 `-INFINITY`），在 `draft_launch` 中按 `head_->planes()` 动态分发，鱼与熊掌兼得。 |
| **坑 2** | `0005` 冲突：`qfn_decode.cpp:444` & `qfn_request.hpp:84` | **双重采样退化与 PPL 污染**：上游 `d7b6213` 改用 `draft_launch` 后第 6 参数仍传 `req_temperature`（而非贪婪 `0.0f`），在 `T=0.6` / `1.0` 下会重现双重采样碰撞掉速；且上游漏掉了 `if (ppl != nullptr) return;` 守卫、变温 `reset_chances()` 与长后缀 `LONG_ORDER` 覆盖逻辑。 | 保留上游 `draft_launch` + `after_launch()` + `draft_wait` 异步重叠与 `dprob_prev_`，将 `draft_launch` 温度参数强制改为 `0.0f`，并完整保留 `policy_temp`、`LONG_ORDER` 与 `ppl` 守卫。 |
| **坑 3** | `0005` 冲突：`draft_policy.cpp:44` | **12 GB 显卡先验权重饱和失真**：上游新增 `w = clamp(off_card_share * 2.5, 0.0, 1.0)`。在 12 GB 卡上无论 `UD-Q5_K_XL`（`off_card = 0.663`）还是 `UD-IQ4_XS`（`0.518`），`w` 均饱和为 `1.0`，完全退化回串行 `MTP` 的陡峭 `kShape`（`T=8` 惩罚 `3.6x`），冷启动或低频窗口插值时会过度压窄 `DFlash2` 窗口。 | 保留上游 4 参数默认行为（确保 `draft_policy_test` 100% 原生通过），新增第 5 默认参数 `bool block_drafter = false`；`dflash2_on` 时传 `true` 以采用平坦的 `kBlockShape`。 |
| **坑 4** | `0007` 冲突：`dflash2.cpp` `Whole` 分支 | **`UD-IQ4_XS` 静默退步 `+660 us/步`**：上游 `dflash2.cpp` 的 `else` 分支（`Dflash2Head::Whole`，`UD-IQ4_XS` 的 `Q6_K` 词表头必走此路径）调用的是慢速 `head_->run_rows(...)`。若解冲突时误用上游写法，`UD-IQ4_XS` 将丢失 `q6k_vhead` 二阶段加速。 | `else` 分支必须保留 `head_->run_rows_approx(d_xn_, n_draft, d_head_xq_, d_vhead_scratch_, d_logits_, stream, err)`；且 `d_vhead_scratch_` 仅在 `head_mode_ == Dflash2Head::Whole && head_->vproxy() != nullptr` 时分配。 |
| **坑 5** | `0007` 冲突：`dflash2.hpp` / `dflash2.cpp` 钉页缓冲 | **伪异步阻塞与双重释放风险**：上游仅给 `draft_launch` 分配了 4 个独立 `cudaHostAlloc`（含 `h_pos_`），却把紧邻其前的 `commit_kv_from_acc` 留在栈上可分页 `std::vector<int32_t> p3`——栈对象析构前会迫使 CUDA 驱动同步拷贝，直接破坏异步重叠！同时与本地 `host_io_` 存在同名指针（`h_tok_` 等），混留会导致内存泄漏或双重 `cudaFreeHost`。 | 删除上游分散的 4 次 `cudaHostAlloc`/`cudaFreeHost`、`h_pos_` 及 `build_pos3`，统一收口至本地单块 `host_io_` 钉页池（含环形不重叠 `h_commit_pos_` 与 `h_draft_pos_`），实现真正的全链路非阻塞发射。 |
| **坑 6** | `qfn_decode.cpp` 动态词表登记 & 主仓边界 | **多 Token 接受窗口漏记中间新词 + 跨仓强摘风险**：① 上游仅在 `draft_launch` 内调用 `ctx_rows_.note(anchor)`（即 `outv[a]`），当 `a >= 1` 时落在 `outv[0..a-1]` 的新造函数名/中文词会被漏记，后续无法被 `Listed` 草稿头命中；② 主仓 `jesdga95/basalt` 的 `68d371f`（`Dflash2Drafter` 重构）和 `8861a01..bc70320`（语法剪枝）依赖主仓分叉的 `guard.cpp`，强行摘取会产生严重架构冲突。 | ① 在 `0009` 新增 `dflash2.note_tokens(outv.data() + e0, a + 1 - e0)` 完整登记本轮全部新 Token；② **严禁从 `jesdga95/basalt` 强行 cherry-pick**，仅变基至 `KurrynDev13/Basalt-Ada` 的 `origin/main`。 |

## 3. 前置备份与环境只读门禁

在执行任何 Git 变基操作前，先停止后台残留测试进程、确认 GPU 状态并创建安全备份分支 `backup/iter6-8patches`：

```bash
ps -ef | grep -E "basalt|basalt-bench" | grep -v grep || true
nvidia-smi --query-gpu=name,clocks.mem,clocks.max.mem,power.limit,memory.used,memory.free --format=csv
ls -lh --block-size=1 /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt \
                      /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt

cd /home/doot/repo/basalt-ada/Basalt-Ada
git status -s
git branch -f backup/iter6-8patches HEAD
git fetch origin
git log --oneline -n 5 origin/main
```

- **门禁要求**：
  1. `Basalt-Ada` 工作树干净（`git status -s` 为空），`backup/iter6-8patches` 指向 Iteration 6 的 `50b2a8a4bc69`（随时可无损回退）。
  2. `origin/main` 包含 `d7b6213`（`qwen4exp: optimize Ada sm_89 prefill, DFlash2 drafting, router, and WDDM KV`）与 `5d0151a`。
  3. 显卡保持 `clocks.max.memory = 11,901 MHz`、`power.limit = 200.00 W`，全程配置与测试命令保持 **100% 严格无损（零 `--relaxed-drafting` 参数）**。

## 4. Step 1：将本地 8 补丁栈变基至 `origin/main` 并精确化解两处冲突

在 `/home/doot/repo/basalt-ada/Basalt-Ada`（`local/sm89-qwen4-patches` 分支）启动变基：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
git checkout local/sm89-qwen4-patches
git rebase origin/main
```

沙盒实测确认：**`0001`、`0002`、`0003`、`0004` 会全自动无冲突合入**，变基将在 **`Rebasing (5/8)`（即原 `0005`）首次暂停**。

### 4.1 化解第 1 处变基暂停：`Rebasing (5/8)`（共 6 个冲突文件）

此时冲突文件为 `include/basalt/spec/draft_policy.hpp`、`src/spec/draft_policy.cpp`、`src/models/qwen4exp/serve/verify.cpp`、`src/models/qwen4exp/serve/tier_profile.cpp`、`src/models/qwen4exp/serve/qfn_request.hpp` 与 `src/models/qwen4exp/serve/qfn_decode.cpp`（`qfn_state.hpp` 已自动合入 `float policy_temp = -1.0f;`）。建议先对这 6 个文件执行 `git checkout --ours <file>` 取上游最新基底，再精准打入以下合入改动：

1. **`include/basalt/spec/draft_policy.hpp`**：
   - 将构造函数声明扩展为带默认值的 5 参数签名，并保留 `reset_chances()` 声明：
   ```cpp
   explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true, double off_card_share = 1.0,
                        bool block_drafter = false);
   ```
   并在 `observe_chances` 声明下方补回：
   ```cpp
   /// Reset empirical chance-to-acceptance bins when sampling temperature shifts across requests, keeping learned round costs.
   void reset_chances();
   ```
   （注意类私有成员保留上游的 `std::array<double, kMaxT + 1> shape_{};`，不再需要单独存 `bool block_drafter_`。）

2. **`src/spec/draft_policy.cpp`**：
   - 在顶部常量区 `constexpr double kResidentRow = 0.14;` 下方加入块草稿器平坦先验：
   ```cpp
   constexpr double kResidentRow = 0.14;
   constexpr double kBlockResidentRow = 0.08;
   constexpr double kBlockShape[DraftPolicy::kMaxT + 1] = {0.0, 1.0, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 1.70,
                                                           1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50};
   ```
   - 将构造函数与 `reset_chances()` 实现修改为（其余 `base()` / `base_from()` / `observe()` 全部保持上游基于 `shape_[t]` 的简洁写法）：
   ```cpp
   DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, double off_card_share, bool block_drafter)
       : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), timed_(timed) {
       const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
       const double res_row = block_drafter ? kBlockResidentRow : kResidentRow;
       const double* spilled = block_drafter ? kBlockShape : kShape;
       shape_[0] = 0.0;
       shape_[1] = 1.0;
       for (int t = 2; t <= kMaxT; ++t) {
           const double res = 1.0 + res_row * (double) (t - 1);
           shape_[t] = (1.0 - w) * res + w * spilled[t];
       }
   }

   void DraftPolicy::reset_chances() {
       c_ok_.fill(0.0);
       c_n_.fill(0.0);
   }
   ```

3. **`src/models/qwen4exp/serve/verify.cpp`（约第 `246~252` 行）**：
   - 在 `if (dflash2_on)` 分支给 `policy.emplace` 传入第 5 参数 `true`：
   ```cpp
   if (dflash2_on) {
       const double total_e = std::max(1.0, (double) g.n_layers * (double) g.n_expert);
       const double off_card = std::clamp(1.0 - (double) xcache.slots() / total_e, 0.0, 1.0);
       policy.emplace(S, 0.03, true, off_card, true);   // timed online-calibrated DFlash2 block-drafter policy
   } else {
       policy.emplace(S, 0.03, false);   // MTP or lookup window, learned over the whole process
   }
   ```

4. **`src/models/qwen4exp/serve/tier_profile.cpp`（约第 `263~272` 行）**：
   - 同样传入第 5 参数 `true` 并重置 `policy_temp = -1.0f;`：
   ```cpp
   if (dflash2_on) {
       const double total_e = std::max(1.0, (double) g.n_layers * (double) g.n_expert);
       const double off_card = std::clamp(1.0 - (double) xcache.slots() / total_e, 0.0, 1.0);
       (*policy) = basalt::spec::DraftPolicy(S, 0.03, true, off_card, true);
   } else {
       (*policy) = basalt::spec::DraftPolicy(S, 0.03, false);
   }
   policy_temp = -1.0f;
   ```

5. **`src/models/qwen4exp/serve/qfn_request.hpp`（约第 `84~91` 行）**：
   - 保留上游 `dprob_prev_` 成员与调用，在 `observe_policy` 第一行补上 `if (ppl != nullptr) return;`：
   ```cpp
   void observe_policy(bool from_sfx, int T, int a, int sfx_match, Clock::time_point round0) {
       if (ppl != nullptr) return;
       const double ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
       if (runtime_.dflash2_on && !from_sfx) {
           runtime_.policy->observe_window(dprob_prev_, T, a, ms);
       } else {
           runtime_.policy->observe(from_sfx, T, a, sfx_match, ms);
       }
   }
   ```

6. **`src/models/qwen4exp/serve/qfn_decode.cpp`**：
   - `decode_state_begin()` 顶部补回跨请求变温校准重置：
   ```cpp
   void QfnRequest::decode_state_begin() {
       if (runtime_.dflash2_on && runtime_.policy.has_value()) {
           if (runtime_.policy_temp >= 0.0f && std::fabs(req_temperature - runtime_.policy_temp) > 0.15f) {
               runtime_.policy->reset_chances();
           }
           runtime_.policy_temp = req_temperature;
       }
   ```
   - `draft_window()` 中对 `window(...)` 返回值加 `std::clamp(..., 1, 1 + n_dr)`；
   - `lookup_window()` 中保留 `allow_override` 长后缀覆盖分支：
   ```cpp
   if (runtime_.dflash2_on) {
       const int n_df = std::min(runtime_.S_mtp - 1, runtime_.dflash2.max_drafts());
       const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && dprob[0] < 0.85f;
       if (k > 0 && (sbuf[0] == drafts[0] || allow_override)) {
           const basalt::spec::DraftPolicy::Pick pk = runtime_.policy->choose_window(dprob.data(), n_df, k, sfx_match);
           if (pk.lookup) { T = pk.t; from_sfx = true; }
       }
   } else if (k > 0 && sbuf[0] == drafts[0]) {
       const basalt::spec::DraftPolicy::Pick pk = runtime_.policy->choose(T, k, sfx_match);
       if (pk.lookup) { T = pk.t; from_sfx = true; }
   }
   ```
   - `note_draft_probs()` 保持上游原样（拷贝 `dprob` 至 `dprob_prev_`）；
   - **`draft_next()` 关键修正（坑点 2）**：保留上游 `draft_launch` + `after_launch()` + `draft_wait` 异步重叠结构，**将 `draft_launch` 的 `req_temperature` 改为 `0.0f`**：
   ```cpp
   } else if (will_draft && runtime_.dflash2_on) {
       // Launch DFlash2 KV commit + 5-layer block draft onto GPU first, then overlap CPU commit/emit/adapt.
       drafted = runtime_.dflash2.commit_verify(a + 1, p, runtime_.main_stream, runtime_.err) &&
                 runtime_.dflash2.draft_launch(outv[(size_t) a], p + a + 1, runtime_.S_mtp - 1,
                                               runtime_.main_stream, runtime_.err,
                                               0.0f, req_sp.seed);
       after_launch();
       if (drafted) {
           drafted = runtime_.dflash2.draft_wait(runtime_.S_mtp - 1, drafts.data(), dprob.data(),
                                                 runtime_.main_stream, runtime_.err);
       }
   ```

完成后标记已解决并继续变基：

```bash
git add include/basalt/spec/draft_policy.hpp src/spec/draft_policy.cpp \
        src/models/qwen4exp/serve/qfn_decode.cpp src/models/qwen4exp/serve/qfn_request.hpp \
        src/models/qwen4exp/serve/qfn_state.hpp src/models/qwen4exp/serve/tier_profile.cpp \
        src/models/qwen4exp/serve/verify.cpp
GIT_EDITOR=true git rebase --continue
```

### 4.2 化解第 2 处变基暂停：`Rebasing (7/8)`（仅 `dflash2.hpp` 与 `dflash2.cpp` 两个冲突文件）

沙盒实测确认：**`Rebasing (6/8)`（原 `0006`）会全自动无冲突合入**，随后在 **`Rebasing (7/8)`（原 `0007`）暂停**（`qfn_restore.cpp` 已自动合入 `invalidate()` 与上游 `note_prompt()`，仅 `dflash2.hpp` 和 `dflash2.cpp` 冲突）。同样先对这两个文件执行 `git checkout --ours` 取上游基底，再做如下统一收口（同时化解坑点 4 与坑点 5）：

1. **`include/basalt/models/qwen4exp/decode/dflash2.hpp`**：
   - 在 `void reset(int64_t resume_pos = 0);` 上方加入 `void invalidate();`；
   - 将私有方法 `commit_kv_from_acc` 签名改为带 `int64_t host_pos_off = 0` 默认参数：
     `bool commit_kv_from_acc(int n, int64_t pos0, cudaStream_t stream, std::string& err, int64_t host_pos_off = 0);`
   - 在 `void* d_head_xq_ = nullptr;` 下方加入 `void* d_vhead_scratch_ = nullptr;`；
   - 将上游的 4 个分散主机指针（`h_tok_`, `h_pos_`, `h_out_ids_`, `h_out_probs_`）统一替换为单块 `host_io_` 切分声明（**删除 `h_pos_`**），同时完整保留其下方的 `head_mode_` / `ctx_rows_` 等 `Listed` 成员，并在末尾补回 `bool kv_valid_ = false;`：
   ```cpp
   // Unified resident pinned host I/O slices for both commit_kv_from_acc and async draft_launch/draft_wait.
   void* host_io_ = nullptr;
   int32_t* h_commit_pos_ = nullptr;
   int32_t* h_draft_pos_ = nullptr;
   int32_t* h_tok_ = nullptr;
   int32_t* h_out_ids_ = nullptr;
   float* h_out_probs_ = nullptr;
   ```

2. **`src/models/qwen4exp/decode/dflash2.cpp`**：
   - 顶部 `#include "basalt/kernels/native_mmvq.hpp"` 下方补入 `#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"`；
   - 将 `void build_pos3(std::vector<int32_t>& out, int n, int64_t pos0)`（含 `out.resize`）替换为原地指针写入 `void fill_pos3(int32_t* out, int n, int64_t pos0)`；
   - **`release()` 清理（防双重释放）**：保留上游 `ctx_ev_` 与 `ctx_stage_` 释放，**删除上游对 `h_tok_ / h_pos_ / h_out_ids_ / h_out_probs_` 的 4 句独立 `cudaFreeHost`**，改为统一释放 `if (host_io_) { cudaFreeHost(host_io_); host_io_ = nullptr; }` 并将 `d_vhead_scratch_`、5 个 `h_*` 切片指针及 `kv_valid_ / kv_pos_ / kv_start_` 清零；
   - 补入 `QfnDflash2::invalidate()` 并将 `QfnDflash2::reset(int64_t resume_pos)` 替换为带 `kv_valid_` 前缀判定的版本；
   - 在 `QfnDflash2::load` 中：
     - `d_head_xq_` 分配之后，仅对 `Whole` 模式的 `Q6_K` 词表头分配 `d_vhead_scratch_`：
     ```cpp
     d_vhead_scratch_ = nullptr;
     if (head_mode_ == Dflash2Head::Whole && head_->vproxy() != nullptr) {
         const size_t vsc = basalt::kernels::q6k_vhead_scratch_bytes();
         d_vhead_scratch_ = dev_alloc(vsc, err);
         if (!d_vhead_scratch_) return false;
         cudaMemset(d_vhead_scratch_, 0, vsc);
     }
     ```
     - 将上游分散的 4 次 `cudaHostAlloc(&h_tok_, ...)` 替换为我们 `host_io_` 单块 `16` 字节对齐钉页池切分（生成 `h_commit_pos_`, `h_draft_pos_`, `h_tok_`, `h_out_ids_`, `h_out_probs_`）；
     - `load` 函数末尾将 `reset(0);` 改为 `invalidate();`；
   - 在 `commit_kv_from_acc` 中：使用钉页切片 `int32_t* hp = h_commit_pos_ + (size_t) host_pos_off * 3; fill_pos3(hp, n, pos0);` 发起真正无阻塞的 `cudaMemcpyAsync`，并更新 `kv_valid_ = true;`；`commit_prefill` 调用处传入 `base_dst + off`；
   - 在 `draft_launch` 中：
     - 用 `fill_pos3(h_draft_pos_, B, pos);` 与 `cudaMemcpyAsync(d_pos_, h_draft_pos_, ...)` 替代 `h_pos_` 循环；
     - **关键保留（坑点 4）**：`if (head_mode_ == Dflash2Head::Listed)` 的 **`else` 分支必须调用 `head_->run_rows_approx(d_xn_, n_draft, d_head_xq_, d_vhead_scratch_, d_logits_, stream, err)`**！

完成后继续变基，沙盒实测 **`Rebasing (8/8)`（原 `0008`）会自动无冲突合并收尾**：

```bash
git add include/basalt/models/qwen4exp/decode/dflash2.hpp \
        src/models/qwen4exp/decode/dflash2.cpp \
        src/models/qwen4exp/serve/qfn_restore.cpp
GIT_EDITOR=true git rebase --continue
git diff --check origin/main..HEAD
```

## 5. Step 2：新增第 `0009` 号补丁（打通 `q80p` 位平面 `Listed` 草稿头 + 完整登记多 Token 窗口新词）

为彻底根治**坑点 1**（`UD-Q5_K_XL` 位平面布局与 `Listed` 模式静默冲突）与**坑点 6**（多 Token 窗口漏记中间新词），在变基完成的 8 个提交之上创建第 `0009` 号独立提交：

### 5.1 在 `q80_vhead` 中新增多列映射行精确核 `q80p_mmvq_rows_multi`

1. **`include/basalt/models/qwen4exp/kernels/q80_vhead.hpp`**：在 `q80p_mmvq_rows` 声明下方追加：
```cpp
/// Multi-column mapped rows (1..8 columns): y[j * n_rows + r] = row rows[r] . column j (exact bits of native_mmvq);
/// a negative entry in `rows` writes -INFINITY.
bool q80p_mmvq_rows_multi(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in,
                          int n_rows, int ncols, void* stream);
```

2. **`src/models/qwen4exp/kernels/q80_vhead.cu`**：
   - 在 `// ---- the screen` 注释上方加入双缓冲寄存器流水的多列映射行内核（`pdl_wait()` 置于 `__ldg(rows)` 与 `load_xe` 之前以杜绝任何 PDL 先读冒险；`wid < 0` 精确输出负无穷 `__int_as_float(0xff800000)`，与 `native_q8_0_mmvq_rows` 语义完全对齐）：
   ```cpp
   // Mapped subset of rows across 1..8 columns (for DFlash2 listed draft-vocab head on bit-plane Q8_0 weights).
   template <int KB, int NC>
   __global__ void __launch_bounds__(WPB * WARP) q80p_rows_mapped_kernel(const uint8_t* __restrict__ w,
                                                                         const int32_t* __restrict__ rows,
                                                                         const Q81Block* __restrict__ x,
                                                                         float* __restrict__ y, int n_rows) {
       using L = q80p::Layout<KB>;
       constexpr int kNch = Q80Geom<KB>::kNch;
       extern __shared__ __align__(16) int4 xe[];
       const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
       const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
       pdl_wait();
       load_xe<KB>(x, NC, xe);
       __syncthreads();
       q80p::Quarter cur[kNch] = {};
       int wid_cur = -1;
       if (row0 < n_rows) {
           wid_cur = __ldg(rows + row0);
           if (wid_cur >= 0) row_load<KB>(w + (size_t) wid_cur * L::kRowBytes, lane, cur);
       }
       for (int row = row0; row < n_rows; row += stride) {
           const int nrow = row + stride;
           q80p::Quarter nxt[kNch] = {};
           int wid_nxt = -1;
           if (nrow < n_rows) {
               wid_nxt = __ldg(rows + nrow);
               if (wid_nxt >= 0) row_load<KB>(w + (size_t) wid_nxt * L::kRowBytes, lane, nxt);
           }
           float v[NC];
           if (wid_cur >= 0) {
               row_dot<KB, NC>(cur, xe, lane, v);
           } else {
   #pragma unroll
               for (int j = 0; j < NC; ++j) v[j] = __int_as_float(0xff800000);
           }
   #pragma unroll
           for (int j = 0; j < NC; ++j)
               if (lane == j) y[(size_t) j * n_rows + row] = v[j];
           wid_cur = wid_nxt;
   #pragma unroll
           for (int c = 0; c < kNch; ++c) cur[c] = nxt[c];
       }
   }
   ```
   - 在 `void q80p_mmvq(...)` 定义下方加入按自身共享内存（不含 `kListCap` 静态数组，SM 驻留率更高）计算单驻留波大小的宿主分发器：
   ```cpp
   namespace {
   template <int KB, int NC>
   void launch_rows_mapped(const void* w, const int32_t* rows, const void* x, float* y, int n_rows, cudaStream_t s) {
       static std::atomic<bool> set[64];
       static int gmax[64];
       const int dev = opt_in_device("q80p_rows_mapped");
       const size_t smem = (size_t) NC * KB * 4 * sizeof(int4);
       if (!set[dev].load(std::memory_order_acquire)) {
           std::lock_guard<std::mutex> lk(opt_in_mutex());
           if (!set[dev].load(std::memory_order_relaxed)) {
               int sms = 0, per_sm = 0;
               cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
               cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q80p_rows_mapped_kernel<KB, NC>, WPB * WARP, smem);
               gmax[dev] = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
               set[dev].store(true, std::memory_order_release);
           }
       }
       const int want = (n_rows + WPB - 1) / WPB;
       const unsigned grid = (unsigned) std::max(1, std::min(want, gmax[dev]));
       launch_pdl(q80p_rows_mapped_kernel<KB, NC>, dim3(grid), dim3(WPB * WARP), smem, s,
                  (const uint8_t*) w, rows, (const Q81Block*) x, y, n_rows);
   }

   template <int KB>
   void dispatch_rows_mapped_kb(const void* w, const int32_t* rows, const void* x, float* y, int n_rows, int ncols,
                                cudaStream_t s) {
       switch (ncols) {
           case 1: launch_rows_mapped<KB, 1>(w, rows, x, y, n_rows, s); break;
           case 2: launch_rows_mapped<KB, 2>(w, rows, x, y, n_rows, s); break;
           case 3: launch_rows_mapped<KB, 3>(w, rows, x, y, n_rows, s); break;
           case 4: launch_rows_mapped<KB, 4>(w, rows, x, y, n_rows, s); break;
           case 5: launch_rows_mapped<KB, 5>(w, rows, x, y, n_rows, s); break;
           case 6: launch_rows_mapped<KB, 6>(w, rows, x, y, n_rows, s); break;
           case 7: launch_rows_mapped<KB, 7>(w, rows, x, y, n_rows, s); break;
           default: launch_rows_mapped<KB, 8>(w, rows, x, y, n_rows, s); break;
       }
   }
   }  // namespace

   bool q80p_mmvq_rows_multi(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in,
                             int n_rows, int ncols, void* stream) {
       if (!q80p_supported(n_in, ncols) || n_rows <= 0 || !weights || !rows || !x_q8_1 || !y || !stream) return false;
       const auto s = (cudaStream_t) stream;
       if (n_in == 2048) dispatch_rows_mapped_kb<64>(weights, rows, x_q8_1, y, n_rows, ncols, s);
       else dispatch_rows_mapped_kb<80>(weights, rows, x_q8_1, y, n_rows, ncols, s);
       check("q80p_mmvq_rows_multi");
       return true;
   }
   ```

3. **`tests/models/qwen4exp/kernels/q80_vhead_parity.cpp`**：在 `// ---- 3. the two-stage head` 上方新增 `2b` 子项，对 `2048` 与 `2560` 双宽度、`ncols = 1..8` 及 `-1` 负哨兵槽位做逐位（`same_bits`）与 `-inf` 严格一致性门禁：
```cpp
    // ---- 2b. multi-column mapped rows (DFlash2 Listed mode on q80p bit planes, with -1 sentinels)
    {
        const int nsub = std::min(rows, 4096);
        std::vector<int32_t> hmap((size_t) nsub);
        for (int i = 0; i < nsub; ++i) hmap[(size_t) i] = (i % 13 == 5) ? -1 : ((i * 37 + 11) % rows);
        int32_t* dmap = nullptr;
        float* ysub = nullptr;
        ck(cudaMalloc(&dmap, (size_t) nsub * sizeof(int32_t)), "dmap");
        ck(cudaMalloc(&ysub, (size_t) kMaxT * nsub * sizeof(float)), "ysub");
        ck(cudaMemcpyAsync(dmap, hmap.data(), (size_t) nsub * sizeof(int32_t), cudaMemcpyHostToDevice, s), "dmap up");
        std::vector<float> hsub((size_t) kMaxT * nsub);
        bool all_ok = true;
        for (int nc = 1; nc <= kMaxT; ++nc) {
            if (!k::q80p_mmvq_rows_multi(wp, dmap, xq, ysub, kNin, nsub, nc, s)) { all_ok = false; break; }
            ck(cudaMemcpyAsync(hsub.data(), ysub, (size_t) nc * nsub * sizeof(float), cudaMemcpyDeviceToHost, s), "ysub down");
            ck(cudaStreamSynchronize(s), "ysub sync");
            for (int c = 0; c < nc; ++c) {
                for (int i = 0; i < nsub; ++i) {
                    const float got = hsub[(size_t) c * nsub + i];
                    const int wid = hmap[(size_t) i];
                    const bool ok = (wid < 0) ? (std::isinf(got) && got < 0.0f)
                                              : same_bits(got, one[(size_t) c * rows + wid]);
                    if (!ok) { all_ok = false; break; }
                }
            }
        }
        std::printf("q80p_mmvq_rows_multi nsub %d ncols 1..%d: %s\n", nsub, kMaxT, all_ok ? "bitwise + -inf OK" : "DIFFERS");
        if (!all_ok) fail = 1;
        cudaFree(dmap);
        cudaFree(ysub);
    }
```

### 5.2 在 `QfnDflash2` 与 `qfn_decode.cpp` 中接通位平面分发与全窗口新词记录

1. **`include/basalt/models/qwen4exp/decode/dflash2.hpp`**：在 `note_prompt` 声明下方新增 `void note_tokens(const int32_t* ids, int64_t n);`。
2. **`src/models/qwen4exp/decode/dflash2.cpp`**：
   - 顶部加入 `#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"`；
   - 实现 `note_tokens`：
   ```cpp
   void QfnDflash2::note_tokens(const int32_t* ids, int64_t n) {
       if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
       for (int64_t i = 0; i < n; ++i) ctx_rows_.note(ids[i]);
   }
   ```
   - 在 `QfnDflash2::load` 中更新 `q80_rows_ok` 判定：
   ```cpp
   const bool q80_rows_ok = !env_head_whole() && cc_major >= 8 && head_->type() == 8 &&
                            (!head_->planes() || basalt::kernels::q80p_supported(hidden_size_, 1)) &&
                            hidden_size_ >= 1024 && (hidden_size_ % 32) == 0;
   ```
   - 在 `QfnDflash2::draft_launch` 中按运行时真实的 `head_->planes()` 动态选择位平面或原始块内核：
   ```cpp
   used_listed = head_->planes()
       ? basalt::kernels::q80p_mmvq_rows_multi(head_->weights(), d_row_ids_, d_head_xq_,
                                               d_logits_, H, n_scored_, n_draft, stream)
       : basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), d_row_ids_, d_head_xq_,
                                                d_logits_, H, n_scored_, n_draft, stream);
   if (!used_listed) {
       err = "dflash2: listed Q8_0 head kernel unavailable";
       return false;
   }
   ```
3. **`src/models/qwen4exp/serve/qfn_decode.cpp`**：在 `draft_next` 的 `else if (will_draft && runtime_.dflash2_on)` 分支最前面加入：
```cpp
runtime_.dflash2.note_tokens(outv.data() + e0, a + 1 - e0);
```

提交为第 `0009` 号补丁（注：若后续曾在 `0004`~`0008` 中间提交点单独对 `UD-Q5_K_XL` 做运行时 `git bisect`，可传环境变量 `BASALT_DFLASH2_HEAD=whole`；在 `0009` 顶点则默认全自动走 `Listed` 极速路径）：

```bash
git add include/basalt/models/qwen4exp/kernels/q80_vhead.hpp \
        src/models/qwen4exp/kernels/q80_vhead.cu \
        tests/models/qwen4exp/kernels/q80_vhead_parity.cpp \
        include/basalt/models/qwen4exp/decode/dflash2.hpp \
        src/models/qwen4exp/decode/dflash2.cpp \
        src/models/qwen4exp/serve/qfn_decode.cpp
git commit -m "qwen4exp: support q80p bit-plane heads in DFlash2 Listed mode and note all accepted tokens"
```

## 6. Step 3：全 9 提交 `git bisect` 编译校验与 8 项算子/策略门禁

1. **逐提交独立编译校验（`origin/main..HEAD` 共 9 个提交全部 `exit 0`）**：
```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
for sha in $(git rev-list --reverse origin/main..HEAD); do
    git checkout "$sha"
    cmake --build build-ada -j16 --target basalt
done
git checkout local/sm89-qwen4-patches
```

2. **构建并运行全部 8 项单元与 CUDA Parity 门禁（新增上游 `draft_policy_test` 与 `logprobs_parity`，并核验 `q80_vhead_parity` 中的 `q80p_mmvq_rows_multi` 新项）**：
```bash
cmake --build build-ada -j16 \
  --target basalt basalt-bench \
           draft_policy_test logprobs_parity \
           q6k_head_parity q6k_vhead_parity q80_vhead_parity \
           ple_q5_1_parity dec_moe_parity qsa_dec_attn_parity

./build-ada/draft_policy_test
./build-ada/logprobs_parity
./build-ada/q6k_head_parity
./build-ada/q6k_vhead_parity
./build-ada/q80_vhead_parity
./build-ada/ple_q5_1_parity
./build-ada/dec_moe_parity /mnt/storage/doot/models/unsloth/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf 0,1,39 --bench
./build-ada/qsa_dec_attn_parity 5

cp -f build-ada/basalt bin/basalt
cp -f build-ada/basalt-bench bin/basalt-bench
```

- **门禁要求**：全部 8 项测试返回码必须为 **`0`**；且启动 `UD-Q5_K_XL` 时引擎日志必须明确打印：
  `draft head: listed (41280 base + 1024 ctx = 42304 of 248320 rows, ...)`。

## 7. Step 4：全程 100% 严格无损（`rd = 0.0`）A/B 对标评测矩阵

保持所有 JSON 配置原样不动（零有损参数），在同一 `11,901 MHz` 显存偏移基线下完成 **Iteration 7 vs Iteration 6（`UD-Q5_K_XL`）** 及 **Iteration 7 vs Iteration 5（`UD-IQ4_XS`）** 全维度实测对比：

1. **核心消融验证（量化 `Listed` 草稿头在 `UD-Q5_K_XL` 上的净收益）**：
   - 分别在默认（`Listed` 42,304 行）与 `BASALT_DFLASH2_HEAD=whole`（全词表 248,320 行）下各跑一轮 `UD-Q5_K_XL` 的 `basalt-bench`（`pp2048, pp16384` + `conv, struct, prose`, `r = 3`），直接拆解出：① 上游 `sm_89` Prefill/Router/异步草稿重叠的提速幅度，以及 ② `q80p_mmvq_rows_multi` `Listed` 裁剪词表头的额外净提速与接受率（`acc%` / `dl`）对比。
2. **`UD-Q5_K_XL` 主力配置全场景复测（`q5` `ram` 模式 + `q5-lowram` `direct` 模式 + `q5-dual` 双并发模式）**：
   - 复跑 11K C++20 五大编码场景（Cold `T=0`、Warm `T=0`、Warm `T=0.6`、Warm `<think>` + Code `T=0.6`、11K+ 多轮追问 `T=0`）与日常 `T=1.0, top_k=20, <think>` 双场景（R1 中文 `io_uring` 散文、R2 C++20 协程线程池），重点验证 R2 含大量自定义 C++ 标识符时 `note_tokens` 动态词表环的命中与代码段解码速度提升；
   - 抽检 `q5-lowram`（`"ple-io": "direct"`）与 `q5-dual`（`parallel: 2`），记录最新显存常驻槽位数（核验新 `QfnDflash2::plan_bytes` 与 `kv_tail_bytes` 下的槽位变化）与 `VmRSS / MemAvailable`。
3. **`UD-IQ4_XS` 回归与提速验证（`./run-qwen4.sh iq4`）**：
   - 跑一轮 `UD-IQ4_XS + DFlash2` 的 `basalt-bench` 与 11K Warm `T=0.6` / `<think>` 实测，确认 `q6k_vhead` 零回退，并量化融合版 BF16 Router、异步 `draft_launch` 与 Ada Prefill 优化在 4-bit 包上的进一步增益。
4. **补丁归档与环境还原**：
   - 将完整 9 个提交导出至 `/home/doot/repo/basalt-ada/patch/0001~0009*.patch` 并打包为 `/home/doot/repo/basalt-ada/iteration7_patches.tgz`；
   - 停止全部测试进程，通过 `nvidia-smi` 确认显存归零且 `11,901 MHz` / `200.00 W` 完好保留，输出 `basalt_ada_implementation_report_iteration7.md`。
