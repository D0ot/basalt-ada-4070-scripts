# Basalt-Ada 本地 Agent 实操方案 — Iteration 5（全程 100% 无损推理标准：修复 DFlash2 采样温度与窗口截断 Bug + 跨会话缓存隔离 + 接入 q6k_vhead 加速）

## 1. 迭代背景与问题根因矩阵

在 Iteration 4 中，我们解锁了 `2048` 维 `q6k_vhead` 二阶段校验头与 `RadixArk/Qwen4-35B-A3B-Dflash2` 块扩散草稿器，使 `Qwen4-35B-A3B-UD-IQ4_XS`（`256K int8`）在完全无损模式（`relaxed-drafting = 0.0`）下的结构化代码/JSON 峰值飙升至 **`326.5 tok/s`**，11K 多轮纯代码追问达到 **`229.1 tok/s`**。但在真实日常无损对话（启用默认 `<think>` 思考链 + GGUF 默认 `temperature = 1.0, top_k = 20`）与 `.bcs` 多会话切换场景下，实测解码速度回落至 **`~100 tok/s`**（`basalt-bench` 自由散文 `tg prose` 亦仅为 `109.9 tok/s`），显著低于 **Strata** 全程无损 `~170 tok/s` 的日常体验。

经对 `Basalt-Ada` 源码（基于当前本地分支 `local/sm89-qwen4-patches` `6eac3a3`）与 `Niko1221/Strata` 源码的逐行交叉审查，确认 **Strata 完全不使用任何有损投机采样参数**，而 `Basalt-Ada` 日常无损吞吐掉速至 `~100 tok/s` 是由 `qwen4exp` 的 `DFlash2` 移植层存在 **3 处逻辑缺陷 + 1 处未接线算子** 叠加导致的：

| 编号 | 模块与源码定位 | 根因机制 | 对无损实测性能的影响 | Iteration 5 修复方案 |
| :--- | :--- | :--- | :--- | :--- |
| **Bug 1** | `src/models/qwen4exp/serve/qfn_decode.cpp:439` | `dflash2.draft(...)` 误传入请求采样温度 `req_temperature`（默认 `1.0` 或 `0.6`），导致草稿器内部用独立 Philox 流做随机采样，再与 `Verifier` 的独立目标采样做 `window[a+1] == outv[a]` 比对（双重独立随机碰撞 $\sum p_i^2 \ll \max p_i$）；而原生 `MtpDrafter` 始终固定 `temperature = 0.0f` 贪心提案。 | 在 `T = 0.6 ~ 1.0` 下无故损失 **25% ~ 45%** 的草稿命中率，且首位置碰撞截断整条 7-token 扩散链；修复为 `0.0f` 后 `Verifier` 仍按 `req_temperature` 精确采样，输出分布 **100% 数学无损**。 | 将 `dflash2.draft(...)` 第 8 参数由 `req_temperature` 改为 `0.0f`。 |
| **Bug 2** | `src/models/qwen4exp/serve/qfn_decode.cpp:114` & `src/spec/draft_policy.cpp` | `draft_window()` 对 `dflash2_on` 硬编码死锁 `T = 8`（每轮强制送入 7 个草稿），未接入仓库内专为块扩散草稿器设计的 `DraftPolicy::window()` 在线收益/耗时比决策器。在 12 GB RTX 4070（52% 专家驻留 DDR5）上，低置信度 `<think>` 散文每多验 1 个废草稿白白触发约 `1.15 ms` CPU 冷专家读取。 | `tg prose` 在 `acc = 19.3%` 时仍强跑 `dl = 6.93`（单窗口膨胀至 `21.3 ms`），吞吐跌至 `100 ~ 109.9 tok/s`。 | 为 `DraftPolicy` 补充块扩散先验曲线与跨温度分桶重置，在 `qfn_decode.cpp` 完整接线 `window()`、`choose_window()`（含混合 Suffix 检索）与 `observe_window()`：代码段保持 `T = 8`，高熵思考段自动收敛至 `T = 2 ~ 4`。 |
| **Bug 3** | `include/.../dflash2.hpp`、`dflash2.cpp:87,435`、`qfn_restore.cpp:149,212` | `.bcs` 磁盘缓存与 RAM 会话快照只保存主模型 KV + GDN 状态，**不保存 `DFlash2` 的 `dk_/dv_` 滑窗 KV**；但 `QfnDflash2::reset(resume)` 盲目设 `kv_start_ = resume - 2048`，使恢复后的 `DFlash2` 注意力直接读取上一会话遗留或全零脏 KV。同时 `commit_kv_from_acc` 在跳段写入时未重锚 `kv_start_`。 | 跨会话切换或冷启动命中 `.bcs` 磁盘缓存后，前数百 token 的 `DFlash2` 草稿命中率骤降。 | 新增 `QfnDflash2::invalidate()` 与 `kv_valid_` 状态追踪：仅在同会话显存热续写时保留有效滑窗；从 `.bcs`/RAM 恢复或重置时令 `kv_start_ = kv_pos_ = resume`，借助现有 `block_win` 掩码严格隔离脏 KV。 |
| **Opt 4** | `native_head.hpp/cpp` & `dflash2.cpp:321,416,545,644` | `Verifier` 已分配并打包 `151.56 MiB` `Q6_K` 2-bit 代理表 `vproxy_`，但 `QfnDflash2::draft()` 仍调用慢速精确 `q6k_head_mmvq`（7 列 `1061.0 us`），且每轮在堆上分配 pageable `std::vector` 触发隐式驱动同步。 | 每个解码窗口多花 `~0.8 ms`（占整窗 4% ~ 6%）。 | 新增 `NativeHead::run_rows_approx` 为 `Q6_K` 草稿头接入 `q6k_vhead`（7 列仅 **`387.6 us`**，快 **`2.74x`**，仅需 `32 KiB` 临时缓冲，不改变 `Verifier` 无损校验），并将 `QfnDflash2` H2D/D2H 缓冲改为常驻 Pinned Host 内存。 |

**Iteration 5 核心目标（全程 100% 严格无损 `relaxed-drafting = 0.0`）**：
1. **日常对话与 `<think>` 混合推理（`T = 0.6 ~ 1.0`）**：从 `~100 tok/s` 提升至 **`148 ~ 185+ tok/s`**，以同等 100% 无损标准正面追平乃至反超 Strata（`~170 tok/s`）。
2. **结构化输出与多轮代码生成（`T = 0.0 ~ 0.6`）**：保持并冲刺 **`235 ~ 345+ tok/s`**（`tg struct >= 330 tok/s`）。
3. **`.bcs` 磁盘/内存多会话切换**：`DFlash2` 草稿命中率平稳无坍塌，零脏 KV 串扰。
4. **生产配置统一**：清理所有默认 JSON 配置与启动脚本中的有损参数，统一修正专家画像路径为 `qwen4exp-41x256.prof`。

## 2. 执行红线与前置状态检查

`agy` 在执行本方案期间必须严格遵守以下约束：

1. **全程 100% 无损铁律**：本轮所有主基准测试（`basalt-bench`、11K C++20 套件、真实 `T = 1.0 + <think>` 测试、`.bcs` 跨会话恢复测试）以及所有默认生产 JSON 配置 **严禁开启 `--relaxed-drafting`**（保持默认 `0.0` / 省略该字段），确保输出分布与标准自回归解码完全等价。
2. **严禁触碰显卡频率与功耗设置**：保持机器当前手动配置的 NVML 显存超频状态（负载态 `Memory Clock = 11,651 MHz` / 最大 `11,901 MHz`，`Power Limit = 200.00 W`）原样不变，禁止执行任何 `nvidia-smi -rgc`、`-rmc` 或 `-pl` 命令。
3. **后台下载进程保护**：检查 `/mnt/storage/doot/models/` 时先通过 `ps -ef | grep -E "hf|huggingface|curl|wget|aria2c|python"` 确认是否有未完成的 `UD-Q4_K_XL` / `UD-Q5_K_XL` / `mmproj` 下载进程；若有活跃下载，严禁中断或抢占磁盘写入带宽；若高精度包仍未就绪，按本方案聚焦当前 `UD-IQ4_XS.basalt` 完成全部实测。
4. **源码基线确认**：开始修改前执行以下命令确认工作树干净且位于 Iteration 4 提交之上：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
git status -sb
git log -n 5 --oneline
nvidia-smi --query-gpu=name,clocks.mem,clocks.max.mem,power.limit,memory.free --format=csv
```

## 3. Step 1：四大源码级无损优化补丁与编译门禁

请在 `/home/doot/repo/basalt-ada/Basalt-Ada` 的 `local/sm89-qwen4-patches` 分支上实施以下 4 组精确修改，并在验证通过后提交为清晰的独立 Git Commit（建议拆分为 2~3 个逻辑清晰的 commit 或统一导出 `0005` 补丁集）。

### 3.1 修复 Bug 1：`DFlash2` 提案温度强制贪心化（`qfn_decode.cpp`）

在 Basalt 的投机校验机制（`qfn_decode.cpp:328`）中，`Verifier` 在每个窗口位置 `a` 已经按用户的 `req_temperature / top_k / top_p` 抽出了精确目标分布样本 `outv[a]`，并通过 `window[a + 1] == outv[a]` 判定接受。使单点命中概率 $\mathbb{P}(\text{outv}[a] = d) = p_{\text{target}}(d)$ 最大化的草稿提案 $d$ 在数学上恒为贪心极值 $\arg\max_d q(d)$（即 `temp = 0.0f`）。

修改 `src/models/qwen4exp/serve/qfn_decode.cpp` 第 `434~440` 行，将传入 `runtime_.dflash2.draft(...)` 的 `req_temperature` 改为 `0.0f`：

```cpp
        } else if (will_draft && runtime_.dflash2_on) {
            after_launch();
            drafted = runtime_.dflash2.commit_verify(a + 1, p, runtime_.main_stream, runtime_.err) &&
                      runtime_.dflash2.draft(outv[(size_t) a], p + a + 1, runtime_.S_mtp - 1,
                                             drafts.data(), dprob.data(), runtime_.main_stream, runtime_.err,
                                             0.0f, req_sp.seed);
```

### 3.2 修复 Bug 2：为 `DFlash2` 接入在线耗时感知的 `DraftPolicy` 自适应窗口截断

`include/basalt/spec/draft_policy.hpp` 中原生实现了专为带置信度输出的块扩散草稿器设计的 `window(chance, n)`、`choose_window(...)` 与 `observe_window(...)`，但此前 `qwen4exp` 存在三处断路：
1. `qfn_decode.cpp:114` 硬编码 `T = std::min(runtime_.S_mtp, 1 + runtime_.dflash2.max_drafts())` 绕过了策略器；
2. `DraftPolicy` 默认未测量成本曲线 `kShape = {1.0, 1.35, 1.70, ..., 3.60}` 是按串行 `MTP`（每增 1 步同时增加校验 + 串行草稿耗时）标定的，而块并行 `DFlash2` 一次性并行算出 7 个草稿，在 12 GB RTX 4070 上每多校验 1 个 token 仅增加约 `+9% ~ +10%` 窗口耗时（`T=1` 约 `12.4 ms` -> `T=8` 约 `20.5 ms`），且 `verify.cpp:246` 构造 `DraftPolicy` 时传了 `timed = false` 未启用真实窗口耗时学习；
3. `note_draft_probs` 在未开启 `--draft-log` 时未保存当轮草稿置信度 `wprob`，而 `decode_loop.hpp` 在调用 `observe_policy` 前已执行 `draft_next` 覆盖了 `dprob`。

按以下 5 处精确修改打通全链路：

**（1）修改 `include/basalt/spec/draft_policy.hpp`**：
- 为构造函数增加可选第四参数 `bool block_drafter = false`；
- 新增 `void reset_chances();`（当相邻请求的 `req_temperature` 发生明显跳变时，保留已习得的本机硬件窗口耗时曲线 `scale_ / base_`，仅重置与采样温度强相关的置信度分桶命中统计 `c_ok_ / c_n_`）；
- 在私有成员中增加 `bool block_drafter_ = false;`。

```cpp
    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true, bool block_drafter = false);
```

```cpp
    /// Reset empirical chance-to-acceptance bins when sampling temperature shifts across requests, keeping learned round costs.
    void reset_chances();
```

```cpp
    int max_t_;
    double margin_;
    bool timed_;
    bool block_drafter_ = false;
```

**（2）修改 `src/spec/draft_policy.cpp`**：
- 在匿名命名空间的 `kShape` 旁增加块扩散草稿器的未测量相对耗时先验曲线 `kBlockShape`（反映块草稿固定开销 + 单步冷专家线性增量），并在 `shape_at(t)` 中按 `block_drafter_` 选择：

```cpp
constexpr double kBlockShape[DraftPolicy::kMaxT + 1] = {0.0, 1.0, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 1.70,
                                                          1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50};
```

- 更新构造函数、`reset_chances()` 及 `base()` / `base_from()` / `observe()` 中对 `kShape` 的引用：

```cpp
DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, bool block_drafter)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), timed_(timed), block_drafter_(block_drafter) {}

void DraftPolicy::reset_chances() {
    c_ok_.fill(0.0);
    c_n_.fill(0.0);
}
```

（将 `draft_policy.cpp` 内部原先读取 `kShape[idx]` 的 4 处统一替换为 `(block_drafter_ ? kBlockShape[idx] : kShape[idx])`。）

**（3）修改 `src/models/qwen4exp/serve/qfn_state.hpp`、`verify.cpp` 与 `tier_profile.cpp`**：
- 在 `src/models/qwen4exp/serve/qfn_state.hpp` 第 `385` 行 `std::optional<basalt::spec::DraftPolicy> policy;` 旁增加：
  ```cpp
  float policy_temp = -1.0f;
  ```
- 在 `src/models/qwen4exp/serve/verify.cpp` 第 `246` 行，当 `dflash2_on` 为真时启用在线真实窗口计时（`timed = true`）与块扩散先验（`block_drafter = true`）：
  ```cpp
  policy.emplace(S, 0.03, dflash2_on, dflash2_on);
  ```
- 在 `src/models/qwen4exp/serve/tier_profile.cpp` 第 `263` 行同步更新重置逻辑：
  ```cpp
  (*policy) = basalt::spec::DraftPolicy(S, 0.03, dflash2_on, dflash2_on);
  policy_temp = -1.0f;
  ```

**（4）修改 `src/models/qwen4exp/serve/qfn_request.hpp`（第 `84~87` 行）**：
在 `observe_policy` 中，当 `runtime_.dflash2_on && !from_sfx` 时调用 `observe_window(wprob, T, a, ms)`，使策略器同时学习每个 `T` 的真实毫秒耗时与各置信度分桶的真实接受率：

```cpp
    void observe_policy(bool from_sfx, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr) return;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
        if (runtime_.dflash2_on && !from_sfx) runtime_.policy->observe_window(wprob, T, a, ms);
        else runtime_.policy->observe(from_sfx, T, a, sfx_match, ms);
    }
```

**（5）修改 `src/models/qwen4exp/serve/qfn_decode.cpp`**：
- 在 `QfnRequest::decode_state_begin()`（约第 `51` 行）中检测跨请求温度变化，若变化超过 `0.15f` 则重置置信度分桶命中统计（保留硬件耗时模型）：
  ```cpp
    if (runtime_.dflash2_on && runtime_.policy.has_value()) {
        if (runtime_.policy_temp >= 0.0f && std::fabs(req_temperature - runtime_.policy_temp) > 0.15f) {
            runtime_.policy->reset_chances();
        }
        runtime_.policy_temp = req_temperature;
    }
  ```
- 在 `QfnRequest::draft_window()` 与 `QfnRequest::lookup_window()`（第 `111~129` 行）接入 `DraftPolicy::window()` 与 `choose_window()`（对齐上游 `SessionEngine` 的混合长后缀覆盖逻辑）：
  ```cpp
  inline int QfnRequest::draft_window() {
      int T = 1;
      if (held.on) T = held.T;
      else if (runtime_.dflash2_on) {
          const int n_df = std::min(runtime_.S_mtp - 1, runtime_.dflash2.max_drafts());
          T = std::clamp(runtime_.policy->window(dprob.data(), n_df), 1, 1 + n_df);
      } else {
          while (T < runtime_.S_mtp && basalt::core::draft_keep(dprob.data(), T - 1, cum_adapt.th())) ++T;
      }
      return T;
  }

  inline void QfnRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {
      if (runtime_.o.suffix_draft > 0 && !first_window && ppl == nullptr && !held.on) {
          const int k = runtime_.sfx->propose(runtime_.S - 1, sbuf.data());
          sfx_match = runtime_.sfx->last_match();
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
      }
  }
  ```
- 在 `QfnRequest::note_draft_probs(bool from_sfx)`（第 `392~396` 行）中，确保 `runtime_.dflash2_on` 时始终将当轮校验所用的 `dprob` 备份至 `wprob`，防止被随后的 `draft_next` 覆盖：
  ```cpp
  inline void QfnRequest::note_draft_probs(bool from_sfx) {
      wprob_n = std::min(runtime_.S_mtp, 16);
      if (draft_log != nullptr || runtime_.dflash2_on)
          for (int i = 0; i < wprob_n; ++i) wprob[i] = first_window || from_sfx ? 0.0f : dprob[(size_t) i];
  }
  ```
  （注：如需保留 `--draft-log` 对首窗口打印 `-1.0f` 的诊断习惯，可在 `draft_log != nullptr && (first_window || from_sfx)` 时仅对日志格式化区分，或在 `observe_policy` 中依赖 `timed_round == !first_window` 保证首窗口不会调用 `observe_window`，因此保留 `-1.0f` 亦安全：`for (int i = 0; i < wprob_n; ++i) wprob[i] = first_window || from_sfx ? -1.0f : dprob[(size_t) i];`。）

### 3.3 修复 Bug 3：跨会话与 `.bcs` 磁盘缓存恢复时的 `DFlash2` 滑窗 KV 隔离

对齐上游 `src/models/inkling2/dflash2.cpp` 中 `Dflash2Hook::note` 与 `running_restored` 的边界不变量，确保任何未保存 `DFlash2` 环形缓冲区的会话恢复都不会误读旧会话脏数据：

**（1）修改 `include/basalt/models/qwen4exp/decode/dflash2.hpp`**：
- 新增 `void invalidate();` 公共方法；
- 新增私有成员 `bool kv_valid_ = false;`。

**（2）修改 `src/models/qwen4exp/decode/dflash2.cpp`**：
- 实现 `invalidate()` 与安全版 `reset(int64_t resume_pos)`：
  ```cpp
  void QfnDflash2::invalidate() {
      kv_valid_ = false;
      kv_pos_ = 0;
      kv_start_ = 0;
  }

  void QfnDflash2::reset(int64_t resume_pos) {
      const int64_t pos = std::max<int64_t>(0, resume_pos);
      if (kv_valid_ && pos >= kv_start_ && pos <= kv_pos_) {
          kv_pos_ = pos;
          kv_start_ = std::max(kv_start_, kv_pos_ - sliding_window_);
      } else {
          kv_start_ = pos;
          kv_pos_ = pos;
          kv_valid_ = true;
      }
  }
  ```
- 在 `QfnDflash2::commit_kv_from_acc(int n, int64_t pos0, ...)`（约第 `435` 行）更新环形有效区间时，处理跳段写入（如长上下文增量 prefill 仅截取末尾 `2048` 窗口导致 `pos0 > kv_pos_`）：
  ```cpp
      if (!kv_valid_ || pos0 > kv_pos_ || pos0 + n < kv_start_) {
          kv_start_ = pos0;
      }
      kv_pos_ = pos0 + n;
      kv_start_ = std::max(kv_start_, kv_pos_ - sliding_window_);
      kv_valid_ = true;
  ```

**（3）修改 `src/models/qwen4exp/serve/qfn_restore.cpp`**：
- 在 `QfnRequest::restore_image()`（第 `150` 行入口处，因为 `incoming` 来自 RAM parked 快照或 `.bcs` 磁盘快照，均不含 `DFlash2` KV）及失败回退分支中调用：
  ```cpp
  if (runtime_.dflash2_on) runtime_.dflash2.invalidate();
  ```
- 在 `QfnRequest::session_reset()`（第 `213` 行）中同步调用：
  ```cpp
  if (runtime_.dflash2_on) runtime_.dflash2.invalidate();
  ```

### 3.4 优化 4：为 `DFlash2` 接入 `q6k_vhead` 二阶段草稿头 + Pinned Host I/O + 测试清理

利用 `NativeHead` 已经常驻显存的 `151.56 MiB` `vproxy_`，将 `DFlash2` 每窗口 7 行词表投影从 `1061.0 us` 压降至 **`387.6 us`**，同时消除 `dflash2.cpp` 每步的 pageable 堆内存分配与同步：

**（1）修改 `include/basalt/models/qwen4exp/decode/native_head.hpp` 与 `src/models/qwen4exp/decode/native_head.cpp`**：
- 在 `NativeHead` 中新增近似多行评分接口（专供 `DFlash2` 草稿分布评分使用，`Verifier` 主校验路径不作任何改动）：
  ```cpp
  bool run_rows_approx(const float* mixed, int n_rows, void* xq_scratch, void* vhead_scratch,
                       float* logits, void* stream, std::string& err) const;
  ```
- 在 `native_head.cpp` 中实现 `run_rows_approx`：
  - 当 `type_ == 14 && vproxy_ != nullptr && vhead_scratch != nullptr && basalt::kernels::q6k_vhead_supported(n_in_, n_out_, n_rows)` 时，执行 `native_quantize_q8_1` + `q6k_vhead(vproxy_, weights_, xq_scratch, logits, n_in_, n_out_, n_rows, vhead_scratch, stream)`（注意：`q6k_vhead` 对精确重算的前 64+ 候选写入精确 `Q6_K` logit，其余词表项写入无偏 2-bit `UNSHRINK` 近似 logit，因此后续 `row_logprobs` 的 Top-16 选取与 LSE 归一化保持良好标定）。
  - **注意避坑**：对于 `Q8_0` 头（`planes_ == true`），**不要**在此处调用 `q80p_vhead`，因为 `q80p_screen_kernel` 对未重算词表项写入的是上界值 `cs + m`，会抬高 `row_logprobs` 的分母；`Q8_0` 保持回退至 `run_rows`（`q80p_mmvq`）即可。

**（2）修改 `include/basalt/models/qwen4exp/decode/dflash2.hpp` 与 `src/models/qwen4exp/decode/dflash2.cpp`**：
- 在 `QfnDflash2` 中增加独立显存临时区 `void* d_vhead_scratch_ = nullptr;`：在 `load()` 中当 `head_->vproxy() != nullptr` 时分配 `basalt::kernels::q6k_vhead_scratch_bytes()`（约 `32 KiB`）并执行一次 `cudaMemset(d_vhead_scratch_, 0, ...)`（`q6k_vhead` 契约要求首次使用前清零，每次调用后内核自动归零）。
- 在 `QfnDflash2::draft()` 第 `644` 行将 `head_->run_rows(...)` 替换为：
  ```cpp
  if (!head_->run_rows_approx(d_xn_, n_draft, d_head_xq_, d_vhead_scratch_, d_logits_, stream, err)) return false;
  ```
- 在 `QfnDflash2` 中分配一块小于 `4 KiB` 的常驻 Pinned Host 缓冲区（`cudaHostAlloc(..., cudaHostAllocPortable)`，在 `release()` 中 `cudaFreeHost`），提供 `h_tok_`（`[block_size_]`）、`h_pos_`（`[max_c * 3]`）、`h_out_ids_`（`[block_size_ - 1]`）与 `h_out_probs_`（`[block_size_ - 1]`）：
  - `commit_kv_from_acc()` 直接在 `h_pos_` 上原地填充并 `cudaMemcpyAsync` 至 `d_pos_`，移除 `std::vector<int32_t> p3`；
  - `draft()` 直接填充 `h_tok_` / `h_pos_` 异步上传，并将 `d_out_ids_` / `d_out_probs_` 异步拷回 `h_out_ids_` / `h_out_probs_`，在 `cudaStreamSynchronize(stream)` 后 `std::memcpy` 至调用方的 `out_ids` / `out_probs`，彻底消除 pageable 内存导致的 CUDA 驱动同步抖动。

**（3）顺手清理测试分配大小（`tests/models/qwen4exp/kernels/q6k_head_parity.cpp`）**：
- 检查第 `417~431` 行，将 `pa` / `pb` / `ha` 使用的 `k::q5k_proxy_bytes(cap)` 替换为 `k::px::bytes(cap, n_in)`，消除 2560 与 2048 维度混用的测试缓冲冗余。

### 3.5 增量编译、算子一致性门禁与贪心逐 Token 完全一致门禁

执行增量构建并运行全套算子测试 + **端到端贪心无损逐 Token 比对测试**：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
cmake --build build-ada -j16 \
  --target basalt basalt-bench \
           q6k_head_parity q6k_vhead_parity q80_vhead_parity \
           dec_moe_parity qsa_dec_attn_parity

./build-ada/q6k_head_parity
./build-ada/q6k_vhead_parity
./build-ada/q80_vhead_parity
./build-ada/dec_moe_parity
./build-ada/qsa_dec_attn_parity

cp -f build-ada/basalt bin/basalt
cp -f build-ada/basalt-bench bin/basalt-bench
```

**端到端无损逐 Token 一致性门禁（必做）**：
分别用 `--spec 0`（纯自回归无草稿基准）与 `--drafter dflash2 --spec 8`（无损 DFlash2 投机解码）在 `temperature = 0.0` 下对同一道 256-token 代码与逻辑推理提示词请求 `/v1/chat/completions`，比对两者生成的文本字符串。要求输出内容一致（或仅在极端浮点并列位出现良性 tie-break 时记录具体 token 位置），确认零 `relaxed-drafting` 污染与零 KV 错位。

## 4. Step 2：全程 100% 无损基准测试矩阵（对标 Iteration 4 与 Strata）

所有测试统一固定硬件与基础引擎参数：
- 模型：`/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt`
- 专家画像：`/mnt/storage/doot/models/basalt/qwen4exp-41x256.prof`
- 核心参数：`--max-context 262144 --kv int8 --vram-reserve-mib 450 --ram-reserve-mib 6144 --resident-experts --ple-io ram --prefill-cpu-share 0.5`
- **无损标准**：全程**不传** `--relaxed-drafting`（严格保持 `0.0`）。

### 4.1 标准 `basalt-bench` 全无损对照（Group A vs Group B vs Iteration 4）

运行以下两组严格无损 `basalt-bench`（`--fixtures conv,struct,prose --tg-tokens 256 --runs 3`），并与 Iteration 4 Group B（无损 `dflash2` 旧版）同表对比：

1. **Iter 5 无损 `dflash2` 组**：`--drafter dflash2 --spec 8`（无 `--relaxed-drafting`）
2. **Iter 5 无损 `mtp` 对照组**：`--drafter mtp --spec 8`（无 `--relaxed-drafting`）

记录每组的 `pp2048`、`pp16384`、`tg conv`、`tg struct`、`tg prose`、平均接受率 `acc`、平均实际投机深度 `dl`（重点验证：`tg struct` 的 `dl` 保持在 **`6.8 ~ 7.0`** 且吞吐 **`>= 325 tok/s`**，而 `tg prose` 的 `dl` 自动收敛至 **`2.0 ~ 3.8`** 且吞吐相比 Iteration 4 的 `109.9 tok/s` 大幅跃升！）。

### 4.2 11K 真实 C++20 长上下文全无损 5 场景测试

使用与 Iteration 3 / Iteration 4 完全相同的 11K C++20 真实仓库上下文脚本，在 **严格无损 `--drafter dflash2 --spec 8`** 下测试全部 5 个标准场景，并与 Iteration 4 无损 `dflash2` 结果逐项对比：
1. **Cold 11K Prefill + `T = 0.0` Decode**（512 tokens）
2. **Warm 11K Cache Hit + `T = 0.0` Decode**（512 tokens）
3. **Warm 11K Cache Hit + `T = 0.6` Decode**（512 tokens，重点观察 Bug 1 + Bug 2 修复后的跃升幅度）
4. **Warm 11K + `<think>` 思考链 + 代码混合生成（`T = 0.6`，1024 tokens）**（分别统计总吞吐，以及 `<think>` 段与代码段的动态窗口收敛表现）
5. **11K+ 多轮追加提问（`T = 0.0`，512 tokens）**（验证热滑窗保留生效，吞吐保持 `225+ tok/s`）

同时确认引擎日志中 `pcie = 0.0%`、无 `kv_release` 或 VRAM OOM。

### 4.3 复现并验证用户真实日常配置场景（默认 `T = 1.0 + top_k = 20 + <think>`）

专门针对用户反馈“实际无损配置运行只有 `~100 tok/s`”的真实使用场景，使用用户给出的完整无损 JSON 配置（不传请求级 `temperature`，或显式传入模型默认采样参数 `temperature = 1.0, top_p = 0.95, top_k = 20`，保留默认 `<think>` 开启）执行 3 组各 `1024 ~ 1536` 输出 token 的真实任务实测：
1. **场景 R1（架构分析与技术问答，纯 `<think>` + 中文分析散文）**：例如分析 Linux `io_uring` 与 `epoll` 在高并发网关下的尾延迟权衡。
2. **场景 R2（`<think>` 推理 + 完整算法/工程代码实现）**：例如设计并实现一个支持超时取消与无锁窃取的 C++20 协程线程池。
3. **场景 R3（基于 R2 的第二轮追问与重构补丁）**：验证同会话多轮热续写下的真实端到端 `tok/s`。

记录每组生成的总 token 数（含 `reasoning_content` / `<think>` 与正文）、端到端耗时、纯 Decode `tok/s`、引擎统计的平均草稿命中率 `acc` 与动态窗口长度 `dl`，直接检验是否彻底告别 `~100 tok/s` 区间并进入 `148 ~ 185+ tok/s` 水平。

### 4.4 `.bcs` 跨会话切换与冷重启缓存恢复隔离验证

在启用双层缓存（`conversation-cache-mib: 6144`、`conversation-cache-disk-mib: 32768`、`conversation-cache-dir: "/mnt/storage/doot/models/basalt/conv_cache"`）的无损服务实例上执行交叉测试：
1. 发送 **会话 A**（`~9,000` tokens C++ 上下文）完成首轮生成；
2. 发送完全无关主题的 **会话 B**（`~9,000` tokens Python/系统运维上下文）完成首轮生成（迫使单并发槽位切出并覆盖显存活跃态）；
3. 切回 **会话 A** 发送短追问（`~60` tokens），记录会话恢复耗时、增量 prefill token 数，以及追问轮 `DFlash2` 的 `acc`、`dl` 与 `tok/s`；
4. 重启 `basalt` 进程（清空全部 RAM 与显存），直接发送 **会话 A** 的第三轮追问触发 `.bcs` 磁盘冷恢复，验证冷恢复耗时与恢复后 `DFlash2` 解码吞吐无异常衰减。

## 5. Step 3：生产配置文件无损标准化、高精度包巡检与收尾

### 5.1 统一更新本地生产 JSON 配置与 `run-qwen4.sh`

更新 `/home/doot/repo/basalt-ada/` 根目录及 `Basalt-Ada/configs/` 下的生产配置文件，确保开箱即用即为 **100% 无损最优形态**：

1. **移除所有默认生产配置中的 `"relaxed-drafting"` 字段**：
   - 检查 `basalt-qwen4-ud-iq4-xs-256k.json`、`basalt-qwen4-ud-iq4-xs-256k-dual-cache.json`、`basalt-qwen4-ud-iq4-xs-131k.json` 等主配置，确保完全不包含 `"relaxed-drafting"`（默认 `0.0` 无损）且 `"drafter": "auto"`（自动启用修复后的 `DFlash2`）与 `"spec": 8`。
   - 如需保留一份仅供离线极限跑分参考的实验配置，必须显式命名为 `*-lossy-exp.json` 并在 `run-qwen4.sh --help` 中注明其为有损实验档，默认启动档 `run-qwen4.sh` 必须 `100%` 指向无损配置。
2. **统一修正专家画像文件名**：
   - 将包括用户自用配置在内的所有 JSON 中的 `"expert-profile"` 与 `"expert-profile-save"` 路径统一修正为 `/mnt/storage/doot/models/basalt/qwen4exp-41x256.prof`（与 `Qwen4-35B-A3B` 的 `41` 层 GGUF 元数据严格对齐，同时保留 `qwen4exp-40x256.prof` 软链接或副本做向后兼容）。
3. **推荐标准无损生产配置模板（`basalt-qwen4-ud-iq4-xs-256k.json`）**：

```json
{
  "version": 2,
  "models": [
    {
      "model": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt",
      "alias": "qwen4-35b-a3b",
      "gpu": "0",
      "parallel": 1,
      "max-context": 262144,
      "kv": "int8",
      "vision": "off",
      "drafter": "auto",
      "spec": 8,
      "top-k": 20,
      "ple-io": "ram",
      "prefill-cpu-share": 0.5,
      "fit-max-tokens": true,
      "idle-sleep": 1800,
      "expert-profile": "/mnt/storage/doot/models/basalt/qwen4exp-41x256.prof",
      "expert-profile-save": "/mnt/storage/doot/models/basalt/qwen4exp-41x256.prof",
      "expert-profile-save-every": 10
    }
  ],
  "engine": {
    "resident-experts": true,
    "ram-reserve-mib": 6144,
    "vram-reserve-mib": 450,
    "prefill": "auto",
    "prompt-cache": 6,
    "checkpoint-pool-mib": 4096,
    "conversation-cache-mib": 6144,
    "conversation-cache-slots": 6,
    "conversation-cache-min-free-mib": 4096,
    "conversation-cache-disk-mib": 32768,
    "conversation-cache-dir": "/mnt/storage/doot/models/basalt/conv_cache"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

### 5.2 高精度量化包只读巡检（条件跳过）

不干扰任何活跃后台下载进程，执行只读检查：
- 查看 `/mnt/storage/doot/models/` 下 `Qwen4-35B-A3B-UD-Q4_K_XL`、`Qwen4-35B-A3B-UD-Q5_K_XL` 或 `mmproj-BF16.gguf` 是否已完整落盘且无下载进程占用；
- 若尚未下载完成或不存在，直接在报告中记录当前文件进度并跳过打包，留待下一轮专门验证高精度包。

### 5.3 导出完整补丁包与环境清理

1. 将自 `origin/main`（`7d52bbeadec7`）以来的全部本地提交导出为标准 `git format-patch` 序列并打包为 `iteration5_patches.tgz`（方便后续代码审查与跨版本迁移）：
   ```bash
   cd /home/doot/repo/basalt-ada/Basalt-Ada
   mkdir -p /tmp/iter5_patch_export/patch
   rm -f /tmp/iter5_patch_export/patch/*.patch
   git format-patch origin/main -o /tmp/iter5_patch_export/patch
   tar -czf /home/doot/repo/basalt-ada/iteration5_patches.tgz -C /tmp/iter5_patch_export patch
   ```
2. 停止测试期间拉起的临时 `basalt` 进程，验证显存回落至桌面空闲基线（`~11,900 MiB free`）且显存频率设置未被改动。

## 6. 交付物清单（`basalt_ada_implementation_report_iteration5.md`）

请 `agy` 在完成后输出结构化实操报告 `basalt_ada_implementation_report_iteration5.md`（连同 `iteration5_patches.tgz`），报告须包含：

1. **Git 提交记录与代码改动摘要**：列出 `origin/main..HEAD` 的完整 `git log --oneline`、修改文件清单，以及全部 5 个算子一致性测试（`0 fail`）与贪心无损逐 Token 一致性门禁结果。
2. **`basalt-bench` 全无损吞吐对比表**：汇总 Iteration 4 Group B（旧版无损 `dflash2`）、Iteration 5 无损 `mtp`、Iteration 5 无损 `dflash2` 的 `pp2048 / pp16384 / tg conv / tg struct / tg prose` 以及各自的 `acc` 与动态窗口均值 `dl`。
3. **11K C++20 真实上下文 5 场景无损对比表**：对比 Iteration 4 与 Iteration 5 无损 `dflash2` 在 `T = 0.0`、`T = 0.6`、`<think> + 代码` 及 `11K+ 追问` 下的 `tok/s`、`acc`、`dl` 与 `pcie = 0.0%` 验证。
4. **用户日常 `T = 1.0 + <think>` 真实场景（R1 / R2 / R3）实测表**：给出修复后在默认采样参数下的端到端吞吐、`<think>` 与代码阶段动态窗口表现，并与修复前 `~100 tok/s` 及 Strata `~170 tok/s` 基准直接对比。
5. **`.bcs` 跨会话切换与磁盘冷恢复测试记录**：给出会话 A/B 交替切换及重启冷恢复后的命中 token 数、恢复延迟及追问轮 `DFlash2` 命中率/吞吐。
6. **生产配置与后台高精度模型巡检状态**：确认无损 JSON 配置与 `qwen4exp-41x256.prof` 已同步落盘，并汇报高精度量化包当前就绪情况。
