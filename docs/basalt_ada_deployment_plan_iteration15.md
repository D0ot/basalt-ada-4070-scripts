# Basalt-Ada Iteration 15 (`iter/v15`) 原生未旋转 `NVFP4` KV Cache 与 `FP8 E4M3` QSA 稀疏索引器部署及测试方案

## 1. 迭代背景、定位与基线承接

在 `Iteration 14`（`Basalt-Ada iter/v14@2afc12bc0702`、`basalt-ada-4070-scripts iter/v14@0ab5f7e5a264`）中，三档纯净无内嵌 PLE 主干包（`GSQ-RCO` `16.92 GiB`、`UD-IQ4_XS` `20.47 GiB`、`UD-Q5_K_XL` `27.19 GiB`，净省 `46.15 GiB` 磁盘）与单份独立高精度共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`（`20.27 GiB`）+ 全线 `"ple-io": "direct"` + `"ple-row-cache": 4194304`（`~544 MiB` RAM，净省 `15.85–16.77 GiB` RSS，`UD-IQ4_XS` PPL 改善 `-0.9883%`）已完成 `40/40` 门禁实机验收。

`Iteration 15`（`iter/v15` · `patch/0018`）专门聚焦 **QSA 注意力层 KV Cache 与不可驱逐稀疏索引键的联合量化架构升级**（独立成轮进行严格的精度、吞吐与 `512K` 长上下文实机验收，暂不包含后续 `1M` 流式上下文改动）：

- **内层引擎分支 `iter/v15`**：在 `iter/v14@2afc12bc0702`（`patch/0001..0017`）之上合入 **`patch/0018`**（`feat(qwen4exp): add native unrotated NVFP4 KV cache and FP8 E4M3 QSA indexer keys`，覆盖 52 个内核与运行时文件）。
- **外层配置与脚本分支 `iter/v15`**：保持全部 9 套生产配置共享独立 `Qwen4-35B-A3B-ngram-Q8_0.gguf` 与 `direct + 4M` 行缓存不变，将 3 套 `512K` 长上下文生产配置（`qwen4-{gsq,iq4,q5}-512k.json`）由 `"kv": "k8v4"` 升级为 **`"kv": "nvfp4"` + `"qsa-idx": "fp8"`**（在 `512K` 下较 `k8v4` 直接释放 **`1,660 MiB` 常驻显存**，较 `int8` 释放 **`2,860 MiB` 常驻显存**），并提供 `256K` 零文件诊断叠加预设（`{gsq,iq4,q5}-nvfp4`）及全自动验收套件 `tests/test-iter15.sh`。

## 2. 核心设计思路：为什么 Ada (`sm_89`) 无硬件 FP4 Tensor Core 却能高效驱动原生 `NVFP4`？

### 2.1 硬件指令边界拆解：`KV4A16` 原位解包 + Ada 专有硬件 `FP8 E4M3` + GQA Tensor Core 卸载

Ada Lovelace（`sm_89`，RTX 4070）相对 Blackwell（`sm_100` / `sm_120`）缺少的是 **W4A4 权重矩阵乘所需的 `FP4 x FP4` Tensor Core 指令（`mma.sync.aligned.kind::f8f6f4`）**。但在注意力算子中，Query `Q` 与 Softmax 权重 `P` 本身就是 **FP16/FP32**，即便在 Blackwell 上也不能把 `FP16 Q` 与 `NVFP4 K` 直接送入 `FP4 x FP4` Tensor Core，同样必须先在寄存器内将 `NVFP4` 还原为 `FP16`。`Iteration 15` 针对 Ada `sm_89` 微架构与 `Qwen4` 训练先验做了四层协同设计：

1. **利用 Ada (`sm_89`) 首发的硬件 `FP8 E4M3` 转换单元承接微块缩放与稀疏索引键**：
   - `NVFP4` 每 16 个通道配备 1 个 `FP8 E4M3` 微块缩放因子；同时 `--qsa-idx fp8`（`QsaIdxFp8Row`）也采用 `FP8 E4M3` 存储稀疏索引键。
   - RTX 4070 硬件原生支持 `<cuda_fp8.h>` 单指令转换（`__nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)` 与 `__nv_cvt_fp8_to_halfraw(..., __NV_E4M3)`），彻底避免了 Ampere 架构上的软件位拼接开销。
2. **无分支、零查表、纯 `half2` 向量化 0-ULP 精确寄存器解码（消除 `FP16 -> FP32 -> FP16` 绕路）**：
   - 4-bit `E2M1`（1 位符号、2 位指数［偏置 `1`］、1 位尾数）与 16-bit IEEE `FP16`（偏置 `15`）位域完全同构、指数偏置相差 `14`。将 `E2M1` 的符号位左移至 bit 15、低 3 位左移 `9` 位放入 `FP16` 的 bit `11..9`（`((b & 8) << 12) | ((b & 7) << 9)`），规格化数、亚正规数 `±0.5` 与符号零 `±0.0` 在硬件里无需任何分支就精确等于 `E2M1 * 2^-14`。
   - 由于 `E2M1`（最多 2 位有效尾数）× 有限 `E4M3`（最多 4 位有效尾数）乘积最多只需 **5 位有效尾数**（远小于 `FP16` 的 11 位），且指数范围 `[-10, 11]` 完全落入 `FP16` 规格化区间 `[-14, 15]`，直接在 `half2` 寄存器内执行两次向量乘法 `__hmul2(__hmul2(h14, 0x7400), fp16_e4m3_scale)`（`0x7400 = 2^14`）即可对全部 **`4,064 / 4,064` 种有限 `(E2M1, E4M3)` 组合实现 0-ULP 逐位精确 FP16 还原**。数周期的 ALU 位移运算完全隐藏在数百周期的 GDDR6X 访存延迟之下，同时把 KV 访存带宽压降至 `FP16` 的 **`28.1%`**（`INT8` 的 **`54.5%`**）。
3. **借助 GQA `G=8` 头维度折叠，按算术强度将核心计算卸载到 Ada 第 4 代 Tensor Core**：
   - `Qwen4-35B-A3B` 采用 **8:1 GQA**（每 `1` 个 `NVFP4` KV 头被 `G = 8` 个 Query 头共享），将 `8` 个 Query 头折叠为矩阵列，即可把原本的向量点积转化为矩阵块喂入 Ada Tensor Core：
     - **预填充注意力（`qsa_prompt_attn.cu` → `prompt_attn_warp_kernel`，`WMODE = 2`）**：多 Query × `8` 共享头，解包至 `swz16` 共享内存后全速运行 **`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` FP16 Tensor Core**（旧版 `k8v4` / `q4_0` 在此只能退化跑标量核）。
     - **宽窗草稿注意力（`qsa_dec_attn.cu` → `draft_attn_chunk`，`cap` 大于等于 `8192`）**：`cp.async16` 双缓冲加载 `144 B` `row_nvfp4_256`，寄存器内 `nvfp4_decode2_h2` 原位解出 `half2` 后不回写共享内存，直接送入 **`mma.sync.aligned.m16n8k16` FP16 Tensor Core**。
     - **稀疏索引全上下文打分（`qsa_select.cu` → `qsa_block_scores_two_pass`）**：`64` 个索引头扫描全上下文 `QsaIdxFp8Row`，寄存器还原后直接卸载至 **`mma.sync.aligned.m16n8k8` TF32 Tensor Core**。
     - **剪枝后主干窄窗验证（`qsa_dec_attn.cu` → `attn_chunk_v2`，`cap = 2048`）**：已被稀疏索引剪枝至仅 `2048` 个 token（纯受限于显存延迟、算术强度极低），采用零共享内存屏障的寄存器 `nvfp4_decode8_h2` + `8` 头 FMA 直算以获得最低尾延迟。
4. **依托 `Qwen4` 原生 NVFP4 KV QAT 先验，默认关闭 Hadamard 旋转（`st.kv_rot = false`）**：
   - 依据 [vLLM Qwen4 Day-0 技术博客](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)，`Qwen4` 10 层 QSA 原生针对 NVFP4 KV 进行过 QAT 训练。若沿用传统 4-bit `q4_0` / `k8v4` 的 `fwht256` Walsh-Hadamard 旋转，反而会打散 QAT 对齐的非均匀 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` 格点（沙盒实测 QAT 分布下未旋转 `NVFP4` 信噪比达 **`34.23 dB`**，较旋转 `Q4_0` 高出 **`+10.21 dB`**；一般连续离群分布下也高出 **`+4.81 dB`**）。
   - 免除 `fwht256` 后，每个投机验证窗口省去 24 至 48 次旋转核启动，并完整激活 `record_qsa.cpp` 的 3 流并发（`qsaf_wide` + `qhalf` + `h.next_early`）与 **`gated_merge = true`**（单核融合注意力、Sigmoid 输出门控与内联 `q8_1` 量化），同时保留 `BASALT_NVFP4_ROT=1` / `--exp nvfp4_rot=1` 开关用于实机旋转消融对照。

### 2.2 数据结构与显存收益账本（`row_nvfp4_256` + `QsaIdxFp8Row`）

- **`row_nvfp4_256`（`144 B/head`，`alignas(16)`，`include/basalt/models/qwen4exp/kernels/kv_q4.hpp`）**：
  `128 B` 紧凑双半字节 `E2M1` + `16 B` 每 16 维 `FP8 E4M3` 缩放因子 = `144 B/head`；`NKV = 2`、`K + V` 合计 **`576 B/cell`**（支持 `uint4` 128-bit 满带宽向量化访问，摒弃旧 `block_q4_0` 的 18 字节非对齐布局）。
- **`QsaIdxFp8Row`（`144 B/row`，`alignas(16)`，`include/basalt/models/qwen4exp/kernels/qsa_idx_fp8.hpp`）**：
  将不可驱逐的 `128` 维 block-4 稀疏索引键（`st.idx_pooled`）分为 4 个 32 维子组：`128 B` `FP8 E4M3`（`8 x uint4`）+ `4 x FP32` 缩放因子（`1 x float4`）= `144 B/row = 36 B/cell`（仅为原 `FP32` `512 B/row = 128 B/cell` 的 **`28.125%`**）。在 `128K` 上下文（`32,768` 块）64 头 ReLU 打分测试中，精确 Top-512 块召回率达 **`97.97%`**，真实 Top-512 分数质量保留率达 **`99.9848%`**。

| 10 层 QSA KV + Indexer 方案 | KV (`B/cell`) | Indexer (`B/cell`) | 合计 (`B/cell`) | `256K` 常驻显存 | `512K` 常驻显存 | `512K` 较 `k8v4` (`v14`) 收益 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `--kv int8` (`FP32` idx, `256k` 默认) | `1,056` | `128` | `1,184` | `2,960 MiB` | `5,920 MiB` | `+1,200 MiB` |
| `--kv k8v4` (`FP32` idx, `v14` `512k`) | `816` | `128` | `944` | `2,360 MiB` | `4,720 MiB` | 基线（`V` 需 `fwht256` + 标量预填充） |
| `--kv q4_0` (`FP32` idx, 旋转) | `576` | `128` | `704` | `1,760 MiB` | `3,520 MiB` | `-1,200 MiB`（全路径 `fwht256`） |
| **`--kv nvfp4 --qsa-idx fp8` (`v15` `512k`)** | **`576`** | **`36`** | **`612`** | **`1,530 MiB`** | **`3,060 MiB`** | **`-1,660 MiB` (`+1,470` 个 `GSQ` 热专家槽，零 `fwht256`)** |

### 2.3 全栈改动模块与快照隔离护栏（`patch/0018`，52 个文件）

| 子系统 | 核心文件 | 关键实现与安全护栏 |
| :--- | :--- | :--- |
| **NVFP4 KV 编解码与流式环** | `kv_q4.{hpp,cu}`, `kv_stream.{hpp,cu}` | `nvfp4_quantize16`、`nvfp4_decode2_h2`、`nvfp4_decode8_h2`、`kv_append_nvfp4`、`kv_gather_nvfp4_step`；引入 `kKvNvfp4 = 4`，兼容弹性 `KvArena` 物理页映射与 `--kv-resident` 环表。 |
| **QSA 解码与投机验证融合** | `qsa_dec_fused.{hpp,cu}`, `qsa_dec_attn.cu`, `qsa_decode_attn.{hpp,cu}`, `verify/{record_qsa,record_layer,commit,pipeline}.cpp` | 未旋转 `nvfp4` 下免除全部 `fwht256`，激活 3 流 `qsaf_wide` + `qhalf` + `h.next_early` + `gated_merge = true`。 |
| **预填充与 MTP 草稿器** | `qsa_prompt_attn.cu`, `prefill/{layout,qsa,draft_kv}.cpp`, `decode/mtp/{forward,stores}.cpp` | `qsa_prompt_attn.cu` 新增 `WMODE = 2` FP16 Tensor-Core Warp 流水线；MTP 启用 `kv_fused` + PDL + Tensor-Core `draft_attn_chunk`。 |
| **FP8 E4M3 稀疏索引器** | `qsa_idx_fp8.hpp`, `native_qsa_indexer.{hpp,cu}`, `qsa_seg.hpp`, `qsa_select.{hpp,cu}` | 单步、批量、提交层、分段提交全路径直写 `QsaIdxFp8Row`；`qsa_select.cu` 5 条打分核模板化向量反量化。 |
| **CLI、会话快照与身份隔离** | `options.hpp`, `flags.cpp`, `cli/options.{hpp,cpp}`, `help.cpp`, `qfn_run.cpp`, `serve/conversation.cpp`, `conversation_{snapshot,state}.cpp` | 新增 `--kv nvfp4`、`--qsa-idx auto|fp8|fp32`（`--kv nvfp4` 下 `auto` 自动启用 `fp8`）、`--exp nvfp4_rot=0|1`；快照层编码 `format = fmt + rot(+16) + idx_fp8(+32)`（未旋转 `NVFP4 + FP8 = 36`），`conversation_identity()` 自动纳入 `nvfp4_rot` 与 `qsa_idx`，严格隔离磁盘 `.bcs` 快照。 |

## 3. 生产配置升级矩阵（9 套 `configs/qwen4-*.json`）

全部 9 套配置完整保留 `iter/v14` 的独立共享 **`/mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf`**、`"ple-io": "direct"`、`"ple-row-cache": 4194304`、`"vision": "off"` 与 `relaxed-drafting = 0.0`：
- **6 套 `256k` / `dual` 配置**（`qwen4-{gsq,iq4,q5}-{256k,dual}.json`）：保持默认 `"kv": "int8"`（确保日常短中上下文基线与 `parallel=2` 双槽批处理 100% 稳定，同时支持通过 `./run-qwen4.sh {gsq,iq4,q5}-nvfp4` 一键切入 `256K nvfp4+fp8` 实测对照）。
- **3 套 `512k` 长上下文配置**（`qwen4-{gsq,iq4,q5}-512k.json`）：升级为 **`"kv": "nvfp4"` + `"qsa-idx": "fp8"`**（支持通过 `./run-qwen4.sh {gsq,iq4,q5}-512k-k8v4` 一键切回 `iter/v14` 的 `k8v4 + fp32` 基线做同机 A/B 对比）。

## 4. Iteration 15 完整实机测试与消融验证方案 (`tests/test-iter15.sh`)

本轮改动涉及 KV Cache 与稀疏索引器底层格式，建议在本地 RTX 4070 工作站按以下 **5 个递进阶段** 独立充分验证：

### 4.1 一键构建与自动化测试命令

```bash
# 1. 检出双仓库 iter/v15 分支并编译 build-v15（默认开启 BUILD_TESTING=ON，构建全部 47 个引擎与单元/CUDA Parity 目标）
git fetch origin && git checkout iter/v15
git -C Basalt-Ada fetch origin && git -C Basalt-Ada checkout iter/v15
./build-basalt.sh v15 --testing

# 2. 运行 Stage 0-5 全自动校验、NVFP4/FP8 四臂消融、3 档 HTTP 流式与 64K->192K 512K(nvfp4+fp8 vs k8v4) 三针回归
./tests/test-iter15.sh --with-longctx
```

### 4.2 五阶段验证矩阵与通过判据

1. **Stage 0 — 离线配置、18 补丁栈与转换/服务单测门禁**：
   - 校验全部 9 套 JSON 配置（`vision == "off"`、`rd == 0.0`、`<= 512K` 零 YaRN、`ple-io == "direct"` + `4M` 行缓存、共享 `ngram-Q8_0.gguf`、`*-512k.json` 启用 `kv=nvfp4` + `qsa-idx=fp8`），确认 `patch/0001..0018` 共 18 枚纯文本补丁且无 `.tgz`，并运行 99 项 `tools.convert`（含 `--no-ple`）与 `serve.tests` 单测。
2. **Stage 1 — 42+ 项宿主机代数精度、故障注入快照与 `sm_89` CUDA 算子等价门禁**：
   - **`nvfp4_idx_fp8_host_test`**：穷举验证 `4,064/4,064` 组 `E2M1 * E4M3` 0-ULP FP16 解码、QAT 未旋转 vs 旋转 SNR、`128K` 64 头 Top-512 召回率（大于等于 `97.5%`）与分数质量保留率（大于等于 `99.95%`）。
   - **`qsa_dec_fused_parity`（5 模式全覆盖）**：逐项验证 `int8+fp32`、`rotated q4_0`、**`unrotated nvfp4 + fp8`**、**`unrotated nvfp4 split + fp8`** 与 **`rotated nvfp4 + fp32`** 的 GPU vs 双精度 CPU 参考误差。
   - **`qsa_prompt_attn_parity`**：验证 `WMODE = 2`（`NVFP4` Warp `m16n8k16` FP16 Tensor Core）与 CPU 参考一致性。
   - **`kv_q4_parity` / `kv_stream_parity` / `qsa_scores_parity` / `qsa_dec_attn_parity`**：覆盖 `NVFP4` 页表聚合、锁页流式换页、`FP8` 两阶段打分与 `draft_attn_chunk` Tensor Core 路径。
   - **`conversation_validation_test` / `conversation_transfer_test` / `conversation_snapshot_test`**：覆盖 `format = 36`（未旋转 `NVFP4 + FP8`）序列化、截断/越界拒绝与 `cudaMemcpy` 故障注入恢复；外加全套 40 层真实权重 `dec_moe_parity`、`dense_tc_parity`、`shared_expert_parity`、`ple_reader_test`。
3. **Stage 2 — 确定性 `basalt-bench`（`--seed 42, rd=0.0`，自动挂载独立 `Qwen4-35B-A3B-ngram-Q8_0.gguf`）多臂消融**：
   - 在 `GSQ-RCO`、`UD-IQ4_XS` 与 5-bit `UD-Q5_K_XL` 三档主干上对比：
     - **Arm A（`v14` 基线）**：`build-v14` + `--kv int8`
     - **Arm B（`v15` 非回归检查）**：`build-v15` + `--kv int8`（确认 `int8` 默认路径吞吐与 `verify_ms_by_t` 零回退）
     - **Arm C（`v15` 目标方案）**：`build-v15` + `--kv nvfp4 --qsa-idx fp8`（检查预填充 `pp2048`/`pp16384`、热专家槽位数增加量、DFlash2 草稿接受率 `acc%` 与 `tg conv/struct/prose` 吞吐）
     - **Arm D/E（组件解耦消融，`GSQ-RCO`）**：`--kv nvfp4 --qsa-idx fp32`（隔离 `FP8` 索引器影响）与 `--kv nvfp4 --qsa-idx fp8 --exp nvfp4_rot=1`（实机对比未旋转 vs Hadamard 旋转的接受率与单窗耗时差异）。
4. **Stage 3 — 真实 `~13.8K <think> + C++20` HTTP 流式推理与双槽并发**：
   - 覆盖 `gsq / gsq-nvfp4 / gsq-512k`、`iq4 / iq4-nvfp4 / iq4-512k`、`q5 / q5-nvfp4` 及 `gsq-dual / iq4-dual / q5-dual`，验证罕见标识符 `BasaltSm89VerifyRouterWindowState` 100% 准确回显、热专家槽位增幅与端到端 TTFT / 解码吞吐。
5. **Stage 4 — 长上下文 `64K -> 192K` 3-Needle 检索与精确 PPL / KLD 专项对比**：
   - **`--with-longctx`**：在同一 `GSQ-RCO` 主干上背靠背运行 **`gsq-512k`（`nvfp4 + fp8`，`3,060 MiB`）** 与 **`gsq-512k-k8v4`（`v14` 基线 `k8v4 + fp32`，`4,720 MiB`）**，对比 `64K` 与 `192K` 深度下的 **存活显存热专家槽位数（预期 `+1,400+` 槽）**、专家缓存命中率、预填充速度、解码吞吐与 `3/3` 针命中率。
   - **可选精确 PPL / KLD 对照（验证未旋转 `NVFP4 + FP8` 相对 `INT8` 与旋转 `NVFP4` 的对数似然偏差）**：
     ```bash
     # 在相同 4,096+ 上下文语料上对比 int8 vs 未旋转 nvfp4+fp8 vs nvfp4+fp32 vs 旋转 nvfp4_rot=1
     ./Basalt-Ada/venv/bin/python Basalt-Ada/tools/ppl_gate.py --engine ./Basalt-Ada/build-v15/basalt \
       --model /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
       --extra "--ple-model /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf --ple-io direct --kv int8" \
       --candidate-extra "--ple-model /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf --ple-io direct --kv nvfp4 --qsa-idx fp8"
     ```
   - **磁盘快照隔离专项抽检**：在同一 `--conversation-cache-dir` 下先后启动 `iq4-512k-k8v4` 与 `iq4-512k`（`nvfp4+fp8`），确认启动日志报告 `0 conversations of this model` 且生成不同前缀的 `.bcs` 快照文件。
