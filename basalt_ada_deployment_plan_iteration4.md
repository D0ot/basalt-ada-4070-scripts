# Basalt-Ada 并行块投机 `DFlash2`、2048 维极速词表头与热专家画像固化实操方案（Iteration 4 · 面向 `agy` Agent）

本文档承接 `basalt_ada_implementation_report_iteration3.md`，指导本地 `agy` Agent 在保持当前硬件基线（RTX 4070 12 GB 活跃显存频率 `11,651 MHz` / 峰值 `11,901 MHz` 不变）的前提下，向单流 **`200–240+ tok/s`** 与零爬坡冷启动发起冲击，完成四项闭环任务：

1. **解锁 `2048` 维两阶段极速词表头与多列词表核**：补齐 `q6k_head.cu`（`BPR = 8`）与 `q80p.cuh` / `q80_vhead.cu`（`kBlocks = 64`）对 `Qwen4-35B-A3B`（`n_embd = 2048`）的支持，消除每验证窗口强读 `417.2 MB`（`Q6_K`）或 `527.7 MB`（`Q8_0`）全词表的带宽浪费，并同步加速 `DFlash2` 的 7 行词表并行打分；
2. **原位无损挂载 `RadixArk/Qwen4-35B-A3B-Dflash2` 并行块扩散投机头**：无需重转 30.7 GiB 主包，直接将 5 层并行块扩散草稿模型追加为 `dflash2/data` 段，单次前向并行猜出 7 个草稿词，突破当前 `211 MiB Q2_0` MTP 的草稿步长瓶颈（`dl = 2.2–2.4`）；
3. **采集并固化 `qwen4exp-40x256.prof` 专属热专家画像**：消除启动时均匀轮询放置导致的短追问显存命中率偏低问题（`hit = 89.7%`），使冷启动首词即进入 `94%–96%+` 热命中态；
4. **验收后台高精度模型包并完善生产档位矩阵**：在确认后台下载完成后打包 `UD-Q4_K_XL`（及若就绪的 `UD-Q5_K_XL` / `mmproj-BF16`），利用 `--drafter auto` 实现单流自动走 `DFlash2`、双流（`parallel: 2`）自动切回 `MTP` 的终版生产配置。

## 1. 攻坚背景与源码级根因定位（Agent 上下文对齐）

Iteration 3 已将 `DEC_MOE`、`gu2 (KC=64)` 与 `qsa_dec_attn (G=8)` 全部跑通（`pcie = 0.0%`，单窗口步进达 `63–67 windows/s`，追平 Strata `170 tok/s`）。进一步审计 `Basalt-Ada` 源码后，定位到最后四处高价值性能与工程突破口：

| 突破口编号 | Iteration 3 实测现象与日志线索 | 源码级根因定位 | 本轮修复与升级动作 |
| :--- | :--- | :--- | :--- |
| **突破口 1：两阶段词表头在 `2048` 维静默失效** | 配置 `"top-k": 20` 后，每窗口仍执行兜底 `native_mmvq` 全量扫描 `248,320` 词表（每秒多烧约 `28 GB/s` 显存带宽） | `q6k_head.cu` 硬编码 `BPR = 10`（`2560` 维），`q80p.cuh` / `q80_vhead.cu` 硬编码 `kBlocks = 80`（`2560` 维）；导致 `n_in = 2048` 时 `q6k_vhead_supported` 与 `q80p_supported` 均返回 `false`，且 `NativeHead::run_rows` 未对 `Q6_K` 走双缓冲多列核 `q6k_head_mmvq` | 模板化扩展 `BPR = 8` 与 `kBlocks = 64`，在 `NativeHead` 传参透传 `n_in_` 并接入 `q6k_head_mmvq` |
| **突破口 2：串行 `Q2_0` MTP 草稿步长受限** | 11K 长代码单轮生成平均 `dl = 2.2–2.4`（每窗口产出 `3.2–3.4` 词），限制了 `67 windows/s` 底座的最终乘数 | `MtpDrafter` 采用 `211 MiB Q2_0` 专家串行多步投机（`s2_expert_grouped.cu` 专用于 2-bit 位平面）；而官方新发布的 `RadixArk/Qwen4-35B-A3B-Dflash2` 单次并行生成 7 词，HumanEval 贪婪步长高达 `4.933` tokens/window，且 `tools/convert/dflash2_qwen4.py` 与 `dflash2.cpp` 已完备 | 拉取 `RadixArk/Qwen4-35B-A3B-Dflash2`，用 `convert.py --into ... --dflash2` 原位追加 `dflash2/data` 段（约 `411 MiB`） |
| **突破口 3：缺少 `40x256` 预置热专家画像** | 启动打印 `no expert profile for qwen4exp-40x256; using uniform round-robin initial placement`，冷恢复短追问（122 tok）显存命中率仅 `89.7%` | `data/profiles/` 仅内置了 Qwen3.8 的 `qwen4exp-48x512.prof`，缺少 `Qwen4-35B-A3B` 的 `qwen4exp-40x256.prof` | 通过多领域编码对话校准生成 `qwen4exp-40x256.prof` 并安装至 `data/profiles/` 实现全局自动加载 |
| **突破口 4：`UD-Q4_K_XL` 高精包待封装** | Iteration 3 时后台 `curl` 正在下载 `UD-Q4_K_XL`（已下 18 GiB）暂跳过了打包 | 经核验 `UD-Q4_K_XL` 的 40 层专家为 `(12, 13)`、`(12, 14)` 与 `(13, 14)`，`output.weight` 为 `Q6_K (14)`，Iteration 3 补丁后的 `DM_PAIRS` 已 100% 原生支持 | 确认下载进程结束后封装 `.basalt`，同时挂载 `MTP` 与 `DFlash2` 双投机段 |

## 2. 执行红线与安全门禁

1. **算子一致性门禁红线**：修改 `q6k_head.cu`、`q80p.cuh`、`q80_vhead.cu` 与 `native_head.cpp` 后，**必须先增量编译并跑通 `q6k_head_parity`、`q6k_vhead_parity`、`q80_vhead_parity` 以及回归 `dec_moe_parity`、`qsa_dec_attn_parity`**（全部 `0 fail` 且退出码为 `0`），严禁跳过单测直接启动服务。
2. **模型包原位追加回滚红线**：对现有 `.basalt` 文件执行 `--into ... --dflash2 ...` 时，必须指定全新的 `--undo-dir` 目录；若 `ModelFile.verify` 报错，立即执行 `--into ... --undo-dir ... --roll-back` 无损还原。
3. **严禁触碰硬件频率与活跃下载进程**：保持当前生效的 NVML 显存频率偏移（活跃 `11,651 MHz` / 峰值 `11,901 MHz`）原样不动；操作任何 `.gguf` 分片前必须先检查 `pgrep -af 'curl|wget|hf|aria2'`，严禁中断用户后台下载任务。
4. **刻意不改项（避坑边界）**：`src/models/qwen4exp/kernels/hc_fused.cu` 与 `mid_chain.cu` 中的 `N = 2560` 强依赖 Hopper/Blackwell 的 `cuTensorMapEncodeTiled`（`sm_90+`），在 `sm_89` 上当前自动走的 `hc8_gr.cu` 耗时极低，**本轮严禁触碰 `hc_fused.cu` 与 `mid_chain.cu`**。

## 3. Step 1：解锁 `2048` 维两阶段极速词表头与多列词表核

进入 `/home/doot/repo/basalt-ada/Basalt-Ada`，在保留 Iteration 3 全部已通过补丁的基础上（先运行 `git status` 与 `git diff --stat` 确认基线干净），按以下规范扩展 `n_in = 2048` 词表头路径：

### 3.1 `Q6_K` 词表头扩展（服务 `UD-IQ4_XS` 与 `UD-Q4_K_XL`）

涉及文件：`include/basalt/models/qwen4exp/kernels/q6k_head.hpp` 与 `src/models/qwen4exp/kernels/q6k_head.cu`。

1. **几何参数模板化（`<int BPR>`，`BPR = 8` 对应 `2048` 维，`BPR = 10` 对应 `2560` 维）**：
   - 为保证与 `native_mmvq` 的跨 Warp 浮点累加顺序逐比特一致（`VT = 4` 个虚拟线程对应 `v = 0, 1, 2, 3`，块号 `kbx = v, v + 4, v + 8`），在 `q6k_rows` 与 `q6k_row_one` 中按编译期 `BPR` 选取映射表：
     - 当 `BPR == 10`：`kb = {0, 4, 8, 1, 5, 9, 2, 6, 3, 7}`，`vt = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3}`；
     - 当 `BPR == 8`：`kb = {0, 4, 1, 5, 2, 6, 3, 7}`，`vt = {0, 0, 1, 1, 2, 2, 3, 3}`。
   - 每列 `q8_1` 块数 `XBLK = BPR * (QK / Q8K) = BPR * 8`（`BPR = 8` 时为 `64`），每行 32 权重组数 `G32 = BPR * 8`（`64`），`kProxyIn = BPR * 256`（`2048` 或 `2560`）。
2. **`q6k_vhead` Tensor Core 两阶段筛选核适配（`BPR = 8` 时 `VQ = 16`）**：
   - 将原文件硬编码的 `VQ = 20`、`80` 组、每 Warp `5` 个 quad（`20` 组）推导为基于 `BPR` 的编译期常量：
     - `VQ = BPR * 2`（`BPR = 8` 时为 `16`，`BPR = 10` 时为 `20`）；
     - `G32 = BPR * 8`（替换 `q6k_vproxy_pack_kernel` 与 `q6k_vscore_kernel` 中写死的 `80`，包括 `__shared__ float4 xf[G32][4]` 与 `col * G32 + grp`）；
     - 4 个 Warp 平分 `VQ` 个 quad：每 Warp 持有 `QPW = VQ / 4` 个 quad（`BPR = 8` 时 `QPW = 4`，`BPR = 10` 时 `QPW = 5`）以及 `GPW = G32 / 4` 个组（`BPR = 8` 时 `GPW = 16`，`BPR = 10` 时 `GPW = 20`），据此替换 `cw[QPW]`、`cs[QPW]`、`nw[QPW]`、`ns[QPW]`、`bf[GPW][2]`、`warp * QPW + j` 与 `warp * GPW + jj`。
3. **对外接口兼容扩展**：
   - 在 `q6k_head.hpp` 与 `q6k_head.cu` 中，为 `q6k_vproxy_bytes(int64_t n, int n_in = 2560)`、`q6k_vproxy_pack(const void* q6k_rows, int64_t n, void* proxy, void* stream, int n_in = 2560)`（以及若 `MtpDrafter` 调用的 `q6k_proxy_*` 辅助函数）增加带默认值 `2560` 的 `n_in` 参数，使现有单测调用点零修改兼容。
   - 将 `q6k_head_supported` 与 `q6k_vhead_supported` 的宽度条件更新为 `(n_in == 2048 || n_in == 2560)`，在分发入口按 `n_in == 2048` 派发 `<8>` 模板实例、按 `n_in == 2560` 派发 `<10>` 模板实例。

### 3.2 `Q8_0` 位平面两阶段无损词表头扩展（服务 `UD-Q5_K_XL` / `UD-Q6_K_XL`）

涉及文件：`src/models/qwen4exp/kernels/q80p.cuh`、`include/basalt/models/qwen4exp/kernels/q80_vhead.hpp` 与 `src/models/qwen4exp/kernels/q80_vhead.cu`。

1. **位平面行布局模板化（`<int KB>`，`KB = 64` 对应 `2048` 维，`KB = 80` 对应 `2560` 维）**：
   - 在 `q80p.cuh` 中定义依赖于 `KB` 的行内偏移：`kRowBytes = 34 * KB`（`2176` 或 `2720`，与原始 `Q8_0` 行字节数严格相等，支持原位重排）、`kScales = 0`、`kNib = 2 * KB`、`kTop = 18 * KB`、`kLow = 26 * KB`。
2. **精确重打分与上界筛选核适配**：
   - 在 `q80_vhead.cu` 的 `row_load` / `row_dot` 中按 `KB` 保持与 `native_mmvq` 相同的跨 Warp 归约序：
     - `KB == 80`：`kNch = 10`，`off = {0, 32, 64, 8, 40, 72, 16, 48, 24, 56}`，`vt = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3}`；
     - `KB == 64`：`kNch = 8`，`off = {0, 32, 8, 40, 16, 48, 24, 56}`，`vt = {0, 0, 1, 1, 2, 2, 3, 3}`。
   - 在 `screen_load` 与 `q80p_screen_kernel` 中，轮次数设为 `kPass = (KB + 31) / 32`（`KB == 64` 时恰为 `2` 轮满 Warp 满载加载，无闲置 lane）。
   - 为 `q80p_pack` 与 `q80p_unpack` 增加默认参数 `int n_in = 2560`，将 `q80p_supported(int n_in, int ncols)` 放宽至 `(n_in == 2048 || n_in == 2560)` 并按 `n_in` 分发 `<64>` 或 `<80>`。

### 3.3 接入 `NativeHead`（同时加速主验证器与 `DFlash2` 多行打分）

修改 `src/models/qwen4exp/decode/native_head.cpp`：

1. 在 `NativeHead::plan_bytes` 与 `NativeHead::load` 中调用 `q6k_vproxy_bytes(n_out, (int) n_in)`；
2. 在 `NativeHead::finish` 中分别将 `n_in_` 传入 `q80p_pack(weights_, n_out_, nullptr, n_in_)` 与 `q6k_vproxy_pack(weights_, n_out_, vproxy_, nullptr, n_in_)`；
3. 在 `NativeHead::run_rows` 中，为 `type_ == 14`（`Q6_K`）补充双缓冲多列核分支，使 `DFlash2` 一次打分 7 个草稿位置时不再退回慢速 `native_mmvq`：

```cpp
} else if (type_ == 14 && basalt::kernels::q6k_head_supported(n_in_, n_rows)) {
    basalt::kernels::native_quantize_q8_1(mixed, xq_scratch, n_in_, n_rows, stream);
    basalt::kernels::q6k_head_mmvq(weights_, xq_scratch, logits, n_in_, n_out_, n_rows, stream);
}
```

### 3.4 单元测试扩充与 Parity 门禁执行

在 `tests/models/qwen4exp/kernels/q6k_head_parity.cpp`、`q6k_vhead_parity.cpp` 与 `q80_vhead_parity.cpp` 中补充 `n_in = 2048` 测试用例，增量编译并运行全部 5 项算子门禁：

```bash
set -euo pipefail
cd /home/doot/repo/basalt-ada/Basalt-Ada

cmake --build build-ada --target \
  basalt basalt-bench basalt-probe \
  q6k_head_parity q6k_vhead_parity q80_vhead_parity \
  dec_moe_parity qsa_dec_attn_parity -j 32

./build-ada/q6k_head_parity
./build-ada/q6k_vhead_parity
./build-ada/q80_vhead_parity
./build-ada/dec_moe_parity /mnt/storage/doot/models/unsloth/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 0,1
./build-ada/qsa_dec_attn_parity 5
```

*(若 `build-ada` 生成的二进制需同步至 `./bin/`，像 Iteration 3 一样同步更新 `./bin/basalt*`，确保 `./run-qwen4.sh` 调用的是最新二进制。)*

## 4. Step 2：原位挂载 `DFlash2` 并行块扩散投机头与性能消融对标

### 4.1 下载 `RadixArk/Qwen4-35B-A3B-Dflash2`（约 `754 MiB`）

拉取官方 `config.json`（`2,072 B`）与 `model.safetensors`（`790,326,352 B`，Apache-2.0），支持断点续传与字节数强校验：

```bash
set -euo pipefail
DF_DIR="/mnt/storage/doot/models/RadixArk/Qwen4-35B-A3B-Dflash2"
mkdir -p "$DF_DIR"

curl -L -C - --fail --retry 5 \
  "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json" \
  -o "$DF_DIR/config.json"

curl -L -C - --fail --retry 5 \
  "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors" \
  -o "$DF_DIR/model.safetensors"

python3 - << 'EOF'
import json, pathlib, struct
d = pathlib.Path("/mnt/storage/doot/models/RadixArk/Qwen4-35B-A3B-Dflash2")
cfg = json.loads((d / "config.json").read_text())
st = d / "model.safetensors"
assert cfg["hidden_size"] == 2048 and cfg["vocab_size"] == 248320
assert "DFlash2DraftModel" in cfg["architectures"]
with st.open("rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen))
max_end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
expect = 8 + hlen + max_end
actual = st.stat().st_size
assert actual == expect, f"safetensors truncated: {actual} != {expect}"
print(f"OK: DFlash2 verified ({actual / (1<<20):.1f} MiB, targets={cfg['dflash_config']['target_layer_ids']})")
EOF
```

### 4.2 原位无损追加 `dflash2/data` 段至 `UD-IQ4_XS.basalt`

使用仓库自带的 `tools/convert/convert.py --into --dflash2` 在数秒内原位写入 `dflash2/data` 段（自动将 5 层投影量化为 `Q8_0`，保留 `BF16` 码本），并校验包完整性：

```bash
set -euo pipefail
cd /home/doot/repo/basalt-ada/Basalt-Ada
PACK="/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt"
UNDO="/mnt/storage/doot/models/basalt/undo_iq4xs_dflash2"
rm -rf "$UNDO"

python3 tools/convert/convert.py \
  --into "$PACK" \
  --dflash2 /mnt/storage/doot/models/RadixArk/Qwen4-35B-A3B-Dflash2 \
  --undo-dir "$UNDO"

python3 tools/convert/verify_pack.py "$PACK"
```

*(若 `PACK` 中已存在 `dflash2/data`，脚本会安全提示跳过；校验全部通过后保留或按需清理 `UNDO`。)*

### 4.3 分项消融跑分：量化“2048 维词表头”与“`DFlash2` 并行投机”各自真实增益

固定 `256K int8 + vram-reserve 450 + prefill-cpu-share 0.5 + ple-io ram` 基线，依次执行三组 `basalt-bench` 对照（直接对比 Iteration 3 的 `179.6 / 147.0 / 136.2 tok/s`）：

```bash
cd /home/doot/repo/basalt-ada/Basalt-Ada
PACK="/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt"

# 对照组 A：--drafter mtp + rd=0.3（纯测 Step 1 两阶段 2048 维词表头带来的净提速）
./bin/basalt-bench --model "$PACK" \
  -- --drafter mtp --kv int8 --max-context 262144 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --resident-experts --ple-io ram

# 实验组 B：--drafter dflash2 严格无损验证（rd=0.0，测试 7 词并行块投机原生步长与吞吐）
./bin/basalt-bench --model "$PACK" \
  -- --drafter dflash2 --kv int8 --max-context 262144 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --resident-experts --ple-io ram

# 实验组 C：--drafter dflash2 + rd=0.3（测试采样场景下宽松验证与 DFlash2 的叠加表现）
./bin/basalt-bench --model "$PACK" \
  -- --drafter dflash2 --kv int8 --max-context 262144 --vram-reserve-mib 450 \
  --prefill-cpu-share 0.5 --spec 8 --relaxed-drafting 0.3 --resident-experts --ple-io ram
```

接着复用与 Iteration 3 完全同口径的 **11K 真实 C++20 代码测试负载**（`prompt ≈ 11,017 tokens`，`max_tokens = 1024`，`top_k = 20`，涵盖 Cold 纯代码 `T=0`、Warm 纯代码 `T=0`、Warm 纯代码 `T=0.6`、带思考 `effort=low, T=0.6` 以及 10.8K 第二轮追问），分别在 `--drafter mtp` 与 `--drafter dflash2` 下实测服务端日志中的 `pp`、`tg`、`acc%`、`dl`、`hit%` 与 `dflash2` 显存占用。

*(注：若在极端显存边界下 `q6k_vproxy_` 的约 `152 MiB` 占用在某特定档位得不偿失，可在报告中对比记录 `vproxy` 带来的每步耗时缩减与槽位数变化。)*

## 5. Step 3：校准并固化 `qwen4exp-40x256.prof` 专属热专家画像

`Basalt-Ada` 启动时按 `cli::profile_key` 自动查找 `<install_root>/data/profiles/qwen4exp-40x256.prof`。本步通过多样化真实开发任务训练自适应层，生成并全局部署该画像：

1. **启动带画像落盘的临时校准服务**：
   - 使用 `UD-IQ4_XS.basalt`（若 Iteration 3 已生成 `/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt.prof`，可将其作为初始 `--expert-profile` 传入继续累加；否则直接冷起），显式开启 `--adapt-every 4 --adapt-swaps 96 --expert-profile-save /mnt/storage/doot/models/basalt/qwen4exp-40x256.prof`。
2. **注入多领域真实编程与架构校准流量（合计生成不少于 3,500 tokens）**：
   - 编写轻量脚本连续发送 5 类典型请求：① C++20 并发模板与 SIMD 优化；② Python 异步后端与 SQL 查询优化；③ Rust 内存安全与 Linux 内核网络栈排障；④ JSON Tool-Call 结构化多工具规划；⑤ 中文长上下文代码审阅追问。
3. **优雅退出落盘并全局安装画像**：
   - 向服务进程发送 `SIGTERM`，确认日志打印 `expert profile saved to /mnt/storage/doot/models/basalt/qwen4exp-40x256.prof (shutdown)` 且文件非空（`40x256 = 10,240` 专家对，标准二进制大小约 `81,940 B`）。
   - 将该画像软链或复制至引擎默认搜索路径（同时覆盖仓库源码目录与 `bin/` 同级目录以兼容 `install_root()`）：

```bash
mkdir -p /home/doot/repo/basalt-ada/Basalt-Ada/data/profiles \
         /home/doot/repo/basalt-ada/Basalt-Ada/bin/data/profiles
cp -f /mnt/storage/doot/models/basalt/qwen4exp-40x256.prof \
      /home/doot/repo/basalt-ada/Basalt-Ada/data/profiles/qwen4exp-40x256.prof
cp -f /mnt/storage/doot/models/basalt/qwen4exp-40x256.prof \
      /home/doot/repo/basalt-ada/Basalt-Ada/bin/data/profiles/qwen4exp-40x256.prof
```

4. **冷启动命中率复验**：
   - 重启服务，验证启动日志中 `no expert profile for qwen4exp-40x256; using uniform round-robin initial placement` **已彻底消失**；
   - 立即重跑 Iteration 3 中曾出现 `hit=89.7%` 的 10.8K 冷恢复短追问（~122 tokens），记录首轮即时 `hit%` 与 `tg` 提升幅度。

## 6. Step 4：高精度模型包收尾与终版生产配置矩阵落地

### 6.1 检查后台下载并封装高精度 `.basalt`（条件门禁）

先执行 `pgrep -af 'curl|wget|hf|aria2'` 确认无任何正在写入模型的下载进程，再检查 `/mnt/storage/doot/models/unsloth/` 下已就绪的高精度 GGUF 分片（如 `UD-Q4_K_XL`、或 `UD-Q5_K_XL`、`mmproj-BF16.gguf`）：

- **关于 `UD-Q4_K_XL` 第 2 分片（Engram 表）的省流技巧**：Unsloth 的 `UD-Q4_K_XL` 与 `UD-IQ4_XS` 的第 2 分片同为完全一致的 `10.73 GiB IQ4_NL` Engram 表。若本地已完整下载 `UD-Q4_K_XL-00001-of-00002.gguf`（确认文件大小完整且 GGUF 尾部可读）但未单独下载 `-00002`，切勿重复拉取 11.5 GB，若已下载 `-00002` 则直接使用；转换时通过 `--sections-from /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt` 直接秒级复用已打包的 MTP（及视觉）段，随后再执行一次 `convert.py --into Qwen4-35B-A3B-UD-Q4_K_XL.basalt --dflash2 ... --undo-dir ...` 补齐 `dflash2/data` 段（注意：`--sections-from` 默认仅复制 `mtp/`、`vision/`、`dspark/`，必须额外跑一次 `--into --dflash2` 才会写入 `dflash2/data`！）。
- **打包后基准实测**：对新生成的 `Qwen4-35B-A3B-UD-Q4_K_XL.basalt`（及任何其他已完成下载的高精包）执行 `verify_pack.py`，并在 `--drafter dflash2` 下跑一次 `basalt-bench` 记录显存槽位数与预填充/解码速率。若某高精分片仍在下载或不完整，安全跳过并如实记录当前进度即可。

### 6.2 更新终版生产配置与 `run-qwen4.sh` 统一入口

利用 `qfn_run.cpp` 中 `"drafter": "auto"` 的原生自适应机制（单流自动跑 `DFlash2` 且不占 MTP 显存；`parallel: 2` 双流自动切回支持多槽存储的 `MTP`），更新并校验以下生产配置文件：

1. **单流极速主力档**（`Basalt-Ada/configs/iq4xs_256k_dflash2_fast.json` 及更新默认 `fast` 档）：
   - `"parallel": 1`、`"max-context": 262144`、`"kv": "int8"`、`"drafter": "auto"`（自动命中 `DFlash2`）、`"spec": 8`、`"relaxed-drafting"` 设为 Step 2 实测最优值、`"top-k": 20`、`"ple-io": "ram"`、`"prefill-cpu-share": 0.5`；
   - `"expert-profile": "/mnt/storage/doot/models/basalt/qwen4exp-40x256.prof"`，同时保留 `"expert-profile-save"` 与 32 GiB NVMe `.bcs` 三级会话缓存配置。
2. **双流并发持久化档**（`Basalt-Ada/configs/iq4xs_256k_dual_cache.json`）：
   - `"parallel": 2`、`"drafter": "auto"`（自动回退至 `MTP` 双槽存储），补齐 `"expert-profile": "/mnt/storage/doot/models/basalt/qwen4exp-40x256.prof"`。
3. **高精度主力档**（若 Step 4.1 完成了 `UD-Q4_K_XL` 或 `UD-Q5_K_XL` 打包，新增对应 `q4xl-fast` / `q5xl-fast` 子命令接入 `/home/doot/repo/basalt-ada/run-qwen4.sh`）。
4. 对所有新增与修改的 JSON 配置执行 `serve.config` 与 `check_engine_flags` 静态校验，确保零配置键名错误。

## 7. `agy` Iteration 4 实施报告交付清单

全部步骤执行完毕并清理临时进程后，请输出 `basalt_ada_implementation_report_iteration4.md`，重点包含以下可核验数据：

- [ ] **词表头 `2048` 维补丁与 Parity 证明**：附上修改文件 `git diff --stat`，给出 `q6k_head_parity`、`q6k_vhead_parity`、`q80_vhead_parity`、`dec_moe_parity` 与 `qsa_dec_attn_parity` 的退出码与通过摘要，以及 `vproxy_` 实际占用的显存 MiB 数。
- [ ] **`DFlash2` vs `MTP` 完整消融成绩单**：用清晰表格对比 **Iter 3 基线**、**Iter 4 + `MTP`（纯词表头增益）**、**Iter 4 + `DFlash2 (rd=0)`** 与 **Iter 4 + `DFlash2 (rd=0.3)`** 在 `basalt-bench`（`pp16384`、`tg struct`、`tg conv`、`tg prose`）及 **11K 真实 C++20 四场景 + 10.8K 追问** 下的 `tok/s`、平均接受步长 `dl`、`acc%` 与 `DFlash2` 显存/主机码本占用，验证单流是否成功突破 **`200+ tok/s`**。
- [ ] **`qwen4exp-40x256.prof` 热专家画像实效验证**：确认启动日志已自动加载 `40x256` 画像（无 `uniform round-robin` 提示），汇报 10.8K 冷恢复短追问的显存专家命中率 `hit%` 相比 Iteration 3（`89.7%`）的提升结果。
- [ ] **高精度模型包与终版 `run-qwen4.sh` 档位状态**：汇报 `UD-Q4_K_XL`（及其他已就绪高精包）的打包校验与 `basalt-bench` 实测成绩，列出 `./run-qwen4.sh` 现支持的全部生产子命令。
- [ ] **环境还原确认**：确认所有测试服务进程已干净退出，显存归零释放（`0 MiB` 已用），且用户手动设置的 NVML 显存频率偏移（峰值 `11,901 MHz`）完好保留。
