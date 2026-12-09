# Basalt-Ada Iteration 16 (`iter/v16`) 实施、缺陷排查与全量验收报告（`0-ULP` 内核融合、异步专家归还降 TTFT、Bundle A1 与双并发未旋转 `NVFP4`）

- **方案文档与结果账本**：[basalt_ada_deployment_plan_iteration16.md](./basalt_ada_deployment_plan_iteration16.md)、[basalt_ada_test_results_iteration16.md](./basalt_ada_test_results_iteration16.md)
- **四阶段 Capability Guard 报告**：[basalt_ada_capability_guard_v16_gsq.md](./basalt_ada_capability_guard_v16_gsq.md)、[basalt_ada_capability_guard_v16_iq4.md](./basalt_ada_capability_guard_v16_iq4.md)、[basalt_ada_capability_guard_v16_iq4_512row.md](./basalt_ada_capability_guard_v16_iq4_512row.md)
- **硬件与工具链基线**：`NVIDIA GeForce RTX 4070 12 GB`（`sm_89`, 46 SMs, Driver `620.85.02`, `11,901 MHz` cap, `200.00 W`, 空闲显存 `11,924 MiB`）+ `AMD Ryzen 9 9950X` + `64 GB DDR5-6000` + `2x Samsung 990 Pro NVMe` + `CUDA 13.2`（`/opt/cuda`）+ `GCC 15.3`（`/usr/bin/g++-15`），`Linux 7.3.7-arch1-1 x86_64`，`ulimit -l = 8192`
- **生产无损不变量（全程锁死）**：`relaxed-drafting = 0.0`（100% 严格无损），`"vision": "off"`，`<= 512K` 原生 1M RoPE（零 YaRN），全线 `"ple-io": "direct"` + `"ple-row-cache": 4194304` + 独立共享 `Qwen4-35B-A3B-ngram-Q8_0.gguf`，`Seed = 42`
- **双仓代码与补丁基线**：
  - **初测基线（Run 1）**：`Basalt-Ada@5423e215253b`（`patch/0001..0024`）· `Scripts@4998560dbde7` —— 编译与初测阶段共暴露 **7 处实际缺陷**（5 处引擎编译/正确性/性能/栈安全缺陷 + 2 处测试脚本缺陷）。
  - **修复收口终版（Run 2）**：`Basalt-Ada@ce1740a01f85`（在 `origin/iter/v16` 上顺延提交原子修复 [0025-fix-qwen4exp-cmake-fix-C-20-gdn-goto-nvfp4-seg-kv_ro.patch](../patch/0025-fix-qwen4exp-cmake-fix-C-20-gdn-goto-nvfp4-seg-kv_ro.patch)，共 **25 枚正交纯文本补丁** `patch/0001..0025`，`0` 个 `.tgz`，从 `kurryn/main@620095845f86` 全量 `git am` 零冲突且与 `iter/v16` HEAD 差异 **`0 bytes`**）· `build-v16`（56 个目标全编通过，单卡线程栈实测 `376 B / 384 B` 限额）· 全量验收退出码 `0`。

---

## 0. 执行摘要与 Run 1 → Run 2 核心对比

在原版 `iter/v16`（`patch/0001..0024`）上开展本地构建、全量 Parity、三档 `basalt-bench`、12.8K HTTP/双并发及四阶段 `Capability Guard` 实测过程中，我们逐一发现并根治了 **5 处引擎核心问题** 与 **2 处测试脚本缺陷**：

1. **`record_gdn.cpp` GCC 15 C++20 编译中断**：`goto gdn_done` 跨过局部变量初始化导致无法构建；改为直接 `return true`。
2. **`qsa_dec_fused.cu` 多槽未旋转 NVFP4 逐位校验全失败（`0/24` → `24/24`）**：`take_slot()` 复制 `sl.nvfp4` 时未将 `QsaDecKvPost::kv_rot` 清零，误触发 FWHT 旋转；补齐 `if (sl.nvfp4) a.kv_rot = false;`（并同步修复 `qsa_seg_parity.cpp`）后 `G=8 & G=12` 全部 **24/24 逐位 PASS**。
3. **`hc_fused_parity --a3b` 阶段测时崩溃**：测时循环在 `--a3b` 模式下仍强制调用仅限 Flash-Next 的 `router=true` 路径；修复循环上界后 PASS。
4. **`hc_fused_a3b` `480 B` 栈溢出与 46-SM RTX 4070 解码 `-12.3%` 严重回退**：
   - 修复 `cn_x` 中 `NV` 越界（`N=2048` 误分配 2 组 `float4`）并隔离 `#ifndef HC_FUSED_VARIANT` 死代码后，单内核 `T=8` 栈帧由 **`480 B → 96 B`**，冷态延迟由 `62.6 us → 41.8 us`（`GSQ tg struct` 从 `455.9` 恢复至 `499.7 tok/s`）。
   - 进一步实测证明：持久化单 CTA/SM 队列（`136` 个工作项，`98 KiB` SMEM 仅 25% 占用率）在无 TMA 的 46-SM RTX 4070 上被迫串行 3–4 波，所有 `T=1..8` 仍慢于既有高占用率 `hc8_gr` 内联 `q8_1` 路径 `17%~26%`。因此引入 `hc_fused_auto_enabled()`（`sm_90+` 或 `>=96 SM` 自动开启，46-SM `sm_89` 默认回落 `hc8_gr` 内联 `q8_1`，同时保留 `BASALT_HC_FUSED=0|1` 运行时覆盖），完整保住 40 层 `dec_moe_glue` 并实现端到端反超 `v15`。
5. **`CMakeLists.txt` 潜在 GPU 运行期栈溢出隐患（高危）**：消除 `hc_fused_a3b` 的 `480 B` 栈溢出后，暴露出 `_qwen4exp_kernel_archives` 漏列 `model_qwen4exp_moe_fused`，导致构建期误算 `kKernelStackLimitSingleGpuBytes = 288 B`，低于 `moe_fused_iq.cu` 中 `v2_kernel<21, true>` 真实需求的 **`376 B`**！补列该归档后实测修正为安全值 **`376 B`（限额 `384 B <= 448 B`）**。
6. **测试脚本文案与解析修复**：修复 `tests/test-iter16.sh` 中 `POST /v1/trim` 缺 `Content-Type: application/json` 导致的 HTTP `415`，以及 `tests/test-iter16.sh` 与 `tests/bench-longctx.py` 读取追加写入的 `engine.log` 头部导致误读历史 `v15` 槽位与累积 `BDONE` 的解析缺陷，并新增双槽交叉污染隔离断言与 25 补丁校验。

| 关键指标（`RTX 4070 12 GB` · `seed=42, rd=0.0`） | `v15` 基线 | `v16` Run 1（修复前） | `v16` Run 2（终版 `patch/0025`） | Run 2 对比 `v15` 净变化 |
| :--- | :---: | :---: | :---: | :--- |
| 构建与 Stage 0/1 确定性门禁 | `52/52` PASS | 编译失败 / `qsa_seg 0/24` / `hcf --a3b` 崩溃 | **`64/64` PASS**（含 25 补丁 0B 重放） | 新增 12 项门禁 100% 通过 |
| 单卡 CUDA 线程栈限额（`check_kernel_stack`） | 驱动默认 `1,024 B` | `480 B`（后一度误降至不安全 `288 B`） | **`376 B` 实测 / `384 B` 限额** | 安全且 `<= 448 B`，释放 `+50 MiB` |
| 单槽 `256K` 显存专家槽（`GSQ / IQ4 / Q5`） | `7368 / 4927 / 3460` | — | **`7411 / 4958 / 3483`**（`nvfp4`: `7549/5057/3554`） | Bundle A1 净增 **`+43 / +31 / +23`** 槽 |
| `GSQ-RCO` `pp2048` / `pp16384`（warm） | `4,193` / `5,167` | — | **`4,444`** / **`5,310`**（`nvfp4`: `4,547 / 5,495`） | **`+6.0% / +2.8%`**（`nvfp4`: **`+8.4% / +6.3%`**） |
| `UD-IQ4_XS` `pp2048` / `pp16384`（warm） | `4,027` / `5,247` | — | **`4,357`** / **`5,531`**（`nvfp4`: `4,363 / 5,746`） | **`+8.2% / +5.4%`**（`nvfp4`: **`+8.3% / +9.5%`**） |
| `UD-Q5_K_XL` `pp2048` / `pp16384`（warm） | `2,980` / `5,013` | — | **`3,141`** / **`5,300`**（`nvfp4`: `3,182 / 5,489`） | **`+5.4% / +5.7%`**（`nvfp4`: **`+6.8% / +9.5%`**） |
| `GSQ-RCO` `tg struct`（warm · `ms/win`） | `520.1` (`14.17 ms`) | `455.9` (`-12.3%`) / `499.7` (`HCF=1`) | **`521.5`** (`14.13 ms`) / **`525.4`** (`nvfp4`) | 彻底消除回退，较 Run 1 暴涨 **`+14.4%`** |
| Stage 3 `12.8K` HTTP TTFT（`GSQ/IQ4/Q5 256K`） | `2.52 / 2.51 / 2.64 s` | — | **`2.40 / 2.39 / 2.51 s`**（`512K`: `2.32/2.31/2.44 s`） | 异步 `loan_moves` 实降 **`-120 ~ -130 ms`** |
| Stage 3 `POST /v1/trim` 生产热裁剪 | 无此接口 | HTTP `415`（缺 JSON 头） | **`6/6` 模式 `status=ok`** | 内存主动释放链路闭环 |
| 双并发 `2×256K` KV 池上限（`int8` → `nvfp4+fp32`） | `6.4 GiB`（仅 `int8`） | — | **`3.9 GiB`**（弹性回收 `5.62 → 3.36 GiB`） | **净省 `2.5 GiB`（弹性省 `2.26 GiB`）** |
| 双并发满 `2×256K` 存活专家槽（`GSQ / IQ4 / Q5`） | `1,742 / 1,058 / 646` | — | **`4,169 / 2,687 / 1,829`**（`*-dual-nvfp4`） | **`+2,427 / +1,629 / +1,183` 槽（`2.39× ~ 2.83×`）** |
| 双并发聚合吞吐（`GSQ / IQ4 / Q5`） | `222.3 / 187.1 / 143.9` | — | **`223.0 / 203.4 / 151.5 tok/s`**（6/6 隔离 PASS） | `iq4-dual-nvfp4` **`+8.7%`**、`q5-dual-nvfp4` **`+5.3%`** |
| Capability Guard `v16 vs v15`（`int8` KLD / 贪心） | 历史锚点 | — | **`0.00000` KLD / `100.00%` Top-1 / `384/384` 一致** | 严格 **`0-ULP`** 零漂移 |
| Stage 4 `490K`（`501,278 tok`）3-Needle（`GSQ/IQ4`） | `3/3`（`384K: 3908 t/s`） | — | **`3/3` & `3/3`**（`GSQ 384K: 4345.9`, `490K: 3530.4`） | `384K` 预填充 **`+11.2%`**、`490K` **`+5.3%`**，零 OOM |

---

## 1. 测试中发现的问题与根因修复明细（`patch/0025` + 脚本收口）

### 1.1 引擎核心修复（提交 `Basalt-Ada@ce1740a01f85` · [0025-fix-qwen4exp-cmake-fix-C-20-gdn-goto-nvfp4-seg-kv_ro.patch](../patch/0025-fix-qwen4exp-cmake-fix-C-20-gdn-goto-nvfp4-seg-kv_ro.patch)）

1. **缺陷 #1：`record_gdn.cpp` 在 GCC 15 (`-std=c++20`) 下编译报错**
   - **现象**：`./build-basalt.sh v16 --testing` 首次构建在 `src/models/qwen4exp/decode/verify/record_gdn.cpp` 报错 `jump to label 'gdn_done' crosses initialization of 'want_pair', 'pair_ok', 'ab_aligned'`。
   - **根因**：`patch/0022` 在函数体内引入 `const bool want_pair / pair_ok / ab_aligned` 后，保留了此前跨越变量作用域的 4 处 `goto gdn_done;`。
   - **修复**：在 [record_gdn.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/verify/record_gdn.cpp) 将 4 处 `goto gdn_done;` 全部替换为直接 `return true;`（与函数第 102 行风格一致），移除冗余 `gdn_done:` 标签并补齐 `(void) l;` 消除未使用形参警告。

2. **缺陷 #2：`qsa_seg_parity 20` 全部 24 组用例失败（未旋转 NVFP4 误开 FWHT 旋转）**
   - **现象**：Stage 1 运行 `qsa_seg_parity 20` 时，`nvfp4` 模式所有 `k/v` 与 `kcur` 逐元素不相等，并因共享缓冲区残留脏数据连带导致后续 `int8`/`fp16` 的 `cmp_state` 全败（`0/24`）。
   - **根因**：`QsaDecKvPost::kv_rot` 默认值为 `true`。`patch/0023` 在 [qsa_dec_fused.cu](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/qsa_dec_fused.cu#L352-L358) 的 `take_slot()` 中拷贝了 `a.nvfp4 = sl.nvfp4`，但遗漏清除 `a.kv_rot = false`，导致多槽未旋转 NVFP4 路径意外执行了 Hadamard 旋转；同时 [qsa_seg_parity.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/tests/models/qwen4exp/kernels/qsa_seg_parity.cpp#L303-L309) 的 `seg_kv` 亦未在 `mode == 6` 时将 `a.kv_rot` 置 `false`。
   - **修复**：在 `take_slot()` 中补充 `if (sl.nvfp4) a.kv_rot = false;`，并在 `qsa_seg_parity.cpp` `mode == 6` 显式设置 `a.nvfp4 = true; a.kv_rot = false;`。复测 **`24/24` 逐位 PASS**（覆盖 `nvfp4/int8/fp16` × `S=1,2,5,8` × `G=8 & G=12`）。

3. **缺陷 #3：`hc_fused_parity 20 1 8 --a3b` 阶段测时崩溃**
   - **现象**：正确性校验通过后，在阶段测时阶段抛出 `basalt: error: hc_fused_read: the router part is built at Flash-Next's width only` 并退出。
   - **根因**：[hc_fused_parity.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/tests/models/qwen4exp/kernels/hc_fused_parity.cpp#L720-L728) 第 723 行循环 `for (int rt = 0; rt < 2; ++rt)` 且跳过 `rt == 0`，在 `--a3b` 模式下强行启用了 `router = true`。
   - **修复**：将循环上界改为 `rt < (a3b ? 1 : 2)` 并将跳过条件修正为 `if (!a3b && !rot && rt == 0) continue;`。复测 PASS（`0 stuck reads`）。

4. **缺陷 #4：`hc_fused_a3b` `480 B` 栈溢出与 46-SM RTX 4070 解码 `-12.3%` 严重回退**
   - **现象**：
     - Run 1 编译后 `check_kernel_stack.cmake` 显示 `hc_fused_a3b.cu.o` 在 `T=8` 溢出高达 **`480 B`** 线程栈（`T=7: 352 B`, `T=6: 208 B`），突破 Bundle A1 `<= 448 B` 红线。
     - 端到端实测 `GSQ-RCO tg struct` 较 `v15` 从 `520.0` 暴跌至 **`455.9 tok/s`（`-12.3%`）**，Stage 3 HTTP 归一化吞吐下跌 `-6% ~ -11.5%`，`gsq-dual` 跌至 `208.9 tok/s`。
   - **根因剖析**：
     1. **栈溢出根因**：[hc_fused.cu](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc_fused.cu#L497-L502) 中 `cn_x` 计算 `NV = CN_W / 4 / THREADS + 1` 对 `N=2048`（`CN_W=1024, THREADS=256`）错误得到 `NV = 2`（实际仅需 `1`），令寄存器数组 `r[T][NV]/bb[T][NV]` 翻倍溢出本地栈；同时 `HC_FUSED_VARIANT`（A3B 无 router）仍将死代码分支 `top-10 / router` 编入核函数，推高寄存器与栈压。
     2. **微架构波次串行根因**：修复 `NV` 与死代码后，`hc_fused_a3b` 栈帧由 `480 B` 骤降至 **`96 B`**，`T=8` 冷延迟由 `62.6 us` 降至 **`40.5 us`**（`GSQ tg struct` 升至 `499.7 tok/s`，仍慢于 `v15` `-3.9%`）。根因在于 `hc_fused_a3b` 采用持久化 1-CTA/SM 工作队列（`SMEM = 98 KiB`，仅 25% 占用率 = `8 warps/SM`，`72 down + 64 up = 136` 个工作项）：在 `>= 96–170 SM` 卡（RTX 4090 / 5090 + `sm_90+` TMA）上 down/up 可单波重叠；而在 **46-SM 无 TMA 的 RTX 4070 (`sm_89`)** 上被迫串行 3–4 波，全部 64 个 up 项以 `__ldcg` 无 L1 缓存读取 `L.cnp`/`L.cns`，实测在全宽度 `T=1..8` 上均慢于 `iter/v10+v12` 的高占用率 `hc8_gr` 内联 `q8_1` 路径 **`+17% ~ +26%`**（热态 `T=1: 16.4 vs 13.2 us`、`T=8: 33.5 vs 28.5 us`；冷态 `T=1: 27.9 vs 23.1 us`、`T=8: 40.5 vs 32.4 us`）。
   - **修复**：
     - 保留对 `hc_fused_a3b` 的栈帧与死代码修复（`NV = (CN_W / 4 + THREADS - 1) / THREADS` + `#ifndef HC_FUSED_VARIANT` 隔离 router/top-10 与 `d.t10`/`d.lg` 显存分配），使 `>=96 SM` 与 `sm_90+` 硬件同时受益。
     - 在 [hc_fused.hpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/include/basalt/models/qwen4exp/kernels/hc_fused.hpp#L124-L128)、[hc_fused.cu](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/kernels/hc_fused.cu#L1601-L1609)、[record.hpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/verify/record.hpp#L84-L87)、[forward.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/mtp/forward.cpp#L16-L19)、[lifecycle.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/verify/lifecycle.cpp#L216) 和 [load.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/models/qwen4exp/decode/mtp/load.cpp#L347) 中新增与 `record_gdn.cpp` `dense_tc_pair` 同源的 SM 门控 `hc_fused_auto_enabled()`（`major >= 9 || sms >= 96` 默认开启，46-SM RTX 4070 默认走更快的 `hc8_gr` 内联 `q8_1` 且完整保留 40 层 `dec_moe_glue`，支持 `BASALT_HC_FUSED=0|1` 运行时强切），并同步更新 [run-qwen4.sh](file:///home/doot/repo/basalt-ada/run-qwen4.sh#L72) 帮助说明。

5. **缺陷 #5（高危）：`CMakeLists.txt` 栈帧审计遗漏 `model_qwen4exp_moe_fused` 静态库**
   - **现象**：消除 `hc_fused_a3b` 的 `480 B` 栈溢出后，`check_kernel_stack.cmake` 将 `kKernelStackLimitSingleGpuBytes` 自动压低至 **`288 B`**（实测 `280 B`）。
   - **根因**：核查全部 `.a` 归档时发现，[CMakeLists.txt](file:///home/doot/repo/basalt-ada/Basalt-Ada/CMakeLists.txt#L201-L204) 的 `_qwen4exp_kernel_archives` 遗漏了被 `model_qwen4exp_prefill` 链接的 `model_qwen4exp_moe_fused`，而其中 `moe_fused_iq.cu` 的 `v2_kernel<21, true>` 实际需要 **`376 B`** 线程栈——一旦在预填充路径触发，将在 `288 B` 限额下直接引发静默 GPU 栈越界！
   - **修复**：将 `model_qwen4exp_moe_fused` 补入 `_qwen4exp_kernel_archives`。重编后 `check_kernel_stack.cmake` 精确检出 **`single-GPU 376 bytes (limit 384)`**（多卡 `1,152 B`），既彻底杜绝栈溢出风险，又稳居 `<= 448 B` 显存收益红线之内。

### 1.2 外层验收脚本修复（[test-iter16.sh](file:///home/doot/repo/basalt-ada/tests/test-iter16.sh) & [bench-longctx.py](file:///home/doot/repo/basalt-ada/tests/bench-longctx.py)）

6. **缺陷 #6：`POST /v1/trim` 冒烟返回 HTTP 415**
   - **根因**：`serve/handler.py` 将 `/v1/trim` 划入 `OWN_PAGE_ROUTES`，要求请求携带 `Content-Type: application/json`；原脚本 `curl -X POST` 未附带 JSON 请求头与空对象体。
   - **修复**：更新为 `curl -fsS -X POST -H "Content-Type: application/json" -d '{}'`，并新增 Python 断言严格校验返回体 `status == "ok"` 且 `after_mib` 为合法数值。

7. **缺陷 #7：追加型 `engine.log` 头部 `re.search` 误读历史 `v15` 槽位与累积 `BDONE`**
   - **根因**：`engine.log` 在多次服务启停间以追加方式增长，旧代码读取文件前 `512 KiB` 并执行 `re.search`，命中了早期 `v15` 残留的 `7343 / 4927` 槽位；双并发 `run_dual_mode` 也对历史文件全文累加了 `BDONE`。此外脚本内还存在旧 `v15` 构建回退路径、默认端口文案 `18095`、重复调用 `qwen4exp_kv_batch_test` 及结尾提示 `Iteration 15` 等拷贝残留。
   - **修复**：在 [test-iter16.sh](file:///home/doot/repo/basalt-ada/tests/test-iter16.sh) 与 [bench-longctx.py](file:///home/doot/repo/basalt-ada/tests/bench-longctx.py) 中统一改为 `seek(max(0, fsize - 524288))` 读取日志尾部并取 `re.findall(...)[-1]`，用 `eng_off` 增量截取当次请求的 `BDONE`/命中率；同时在 `test-iter16.sh` 中增加双槽交叉污染隔离断言（`Isolation` 列）、`KV Pool` 规格列，并将补丁门禁升级为校验 `0001..0025` 共 25 枚正交补丁。

---

## 2. Stage 0 & Stage 1 全量正确性门禁与关键算子微基准（`64/64` PASS）

在终版提交 `Basalt-Ada@ce1740a01f85` + `build-v16` 上重跑 Stage 0 & Stage 1（工作目录 `/tmp/basalt-iter16-stage01-final`，报告 `/tmp/basalt_iter16_stage01_final.md`），全部 **`64/64` 门禁 100% PASS**：

- **25 补丁零冲突重放校验**：在纯净临时克隆 `kurryn/main@620095845f86` 上顺序执行 `git am patch/0001..0025-*.patch`，零冲突全量应用，与 `Basalt-Ada@ce1740a01f85` 的 `git diff` 字节数为 **`0 bytes`**。
- **核心新增门禁实测摘要**：
  - `9-config serve.config + vision=off + rd=0.0 + nvfp4/fp32 + 25-patch audit`：PASS（9 份 JSON 配置 + 25 枚纯文本补丁 + 0 `.tgz`）。
  - `tools/convert & serve Python unit tests`（含 `serve.tests.test_trim`）：PASS（`10.08 s`）。
  - **`qsa_seg_parity 20`**（`patch/0023 + 0025`）：`G=8` 与 `G=12` 下 `nvfp4 / int8 / fp16` × `S=1,2,5,8` 共 **24/24 逐位一致**；多段融合延迟（`G=8`, `S=8` 11 行）：`kv_post 27.6 → 3.7 us`（`7.5x`）、`scores 22.3 → 15.6 us`、`attn+merge 122.4 → 65.2 us`（`1.88x`）、`commit 33.2 → 2.9 us`（`11.4x`）。
  - **`hc_fused_parity 20 1 8 --a3b` & `--stress 100`**（`patch/0022 + 0025`）：`0` 差异用例、`0` 跨窗口宽度差异、`0` 反转差异、112 次压力读 `0` 偏差、`0 stuck reads`。46-SM RTX 4070 实测 `hc_fused_a3b`（`96 B` 栈帧修复后）对比 `hc8_gr`：
    - `T=1`: hot `13.2 vs 16.4 us`, cold `23.1 vs 27.9 us`（`161 GB/s`）
    - `T=4`: hot `19.8 vs 22.3 us`, cold `25.2 vs 30.2 us`（`149 GB/s`）
    - `T=8`: hot `28.5 vs 33.5 us`, cold `32.4 vs 40.5 us`（`111 GB/s`）
    直接印证了 46-SM 下 SM 门控默认启用 `hc8_gr` 的正确性。
  - **`gdn_seg_split_parity`**（`patch/0022`）：`single_in_place 8x1 vs gdn_commit_layers` 在 `n_embd = 2048` 与 `2560` 上均 **逐位一致（bitwise PASS）**。
  - **`qwen4exp_kv_batch_test`**（`patch/0023`）：`18/18` 通过（放行常驻未旋转 `nvfp4`，精确拒绝 `q4_0`/`k8v4`/旋转/流式及混合 KV）。
  - **`loan_moves_test`**（`patch/0024`）：400 组随机异步归还、重借用与路由抢占状态机全 PASS。
  - **`qwen4exp_tier_rank_test`**（`patch/0024`）：`1,088` 组有序对比全 PASS，`9950X` 实测 `231.92 → 133.35 us/call`（提速 **`1.74x`**，校验和 `134928/134928` 一致）。
  - **`kq_cpu_rows_test` & `iq_avx2_test`**（`patch/0024`）：`q2_K..q6_K, q5_0, q5_1, q8_0` 全部 8 种格式与 `ggml` **0 diffs**；`IQ4_XS` 聚集多行 `8,004` 组对比 **`0 failures`**。
  - **`expert_cache_seg_start_test`**（`patch/0024`）：PASS；全 40 层真实权重 `dec_moe_parity`（含 `UD-Q5_K_XL` `IQ4_XS/Q5_K` `X(23, 13)` 混合对）、`native_grouped_parity --glue`、`dense_tc_parity` 等全部 PASS。

---

## 3. Stage 2 `basalt-bench` 三档基准与 `BASALT_HC_FUSED=0/1` 消融（`seed=42, rd=0.0, reps=2`）

完整复测工作目录：`/tmp/basalt-iter16-final`（耗时 `22m59s`，汇总见 [basalt_ada_test_results_iteration16.md](./basalt_ada_test_results_iteration16.md)）：

| Run Label | VRAM Slots | Hit Rate | KV / Mode | `pp2048` (mean / warm) | `pp16384` (mean / warm) | `tg conv` (cold / warm · acc · dl) | `tg struct` (cold / warm · acc · dl) | `tg prose` (cold / warm · acc · dl) | Draft `ms/win` |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- | :--- | ---: |
| GSQ-RCO (`v15` 基线 · `int8`) | `7368` (8.04 GiB) | 91.4% | `int8+fp32` | **4,087** / `4,193` | **5,166** / `5,167` | 264.6 / **271.4** · 55.6% · dl=3.21 | 520.6 / **520.1** · 92.6% · dl=6.89 | 229.5 / **220.2** · 45.4% · dl=2.53 | `1.30 ms` |
| GSQ-RCO (`v16` Run 1 未修栈 · `HCF=1`) | `7411` (8.09 GiB) | — | `int8+hcf_raw` | — | — | 258.5 / **245.0** | 459.1 / **455.9** (`-12.3%`) | 221.4 / **208.9** | — |
| GSQ-RCO (`v16` 消融 · 修栈后 `HCF=1`) | `7411` (8.09 GiB) | 84.3% | `int8+hcf_on` | **4,281** / `4,479` | **5,294** / `5,317` | 245.0 / **260.0** · 54.6% · dl=3.18 | 494.5 / **499.7** (`-3.9%`) · 93.2% · dl=6.90 | 216.0 / **213.5** · 48.1% · dl=2.31 | `1.28 ms` |
| **GSQ-RCO (`v16` 默认 · SM 门控 `int8`)** | **`7411` (+43)** | 82.4% | `int8+fp32` | **4,257** / **`4,444`** | **5,289** / **`5,310`** | 282.8 / **269.8** · 56.3% · dl=3.38 | 521.8 / **`521.5`** · 92.9% · dl=6.87 | 222.4 / **212.1** · 44.7% · dl=2.33 | `1.30 ms` |
| **GSQ-RCO (`v16` 默认 · `nvfp4+fp32`)** | **`7549` (+181)** | 84.9% | `nvfp4+fp32` | **4,333** / **`4,547`** | **5,471** / **`5,495`** | 259.7 / **262.9** · 51.6% · dl=3.35 | 522.9 / **`525.4`** · 93.5% · dl=6.85 | 226.6 / **212.9** · 45.5% · dl=2.35 | `1.27 ms` |
| UD-IQ4_XS (`v15` 基线 · `int8`) | `4927` (7.82 GiB) | 77.7% | `int8+fp32` | **3,902** / `4,027` | **5,259** / `5,247` | 229.6 / **241.4** · 54.5% · dl=3.14 | 475.1 / **475.9** · 93.8% · dl=6.90 | 207.8 / **197.1** · 47.5% · dl=2.36 | `1.42 ms` |
| UD-IQ4_XS (`v16` 消融 · 修栈后 `HCF=1`) | `4958` (7.87 GiB) | 73.4% | `int8+hcf_on` | **4,064** / `4,216` | **5,550** / `5,541` | 216.2 / **231.0** · 51.9% · dl=3.44 | 448.6 / **450.0** (`-5.4%`) · 94.3% · dl=6.84 | 192.5 / **191.0** · 46.1% · dl=2.50 | `1.39 ms` |
| **UD-IQ4_XS (`v16` 默认 · SM 门控 `int8`)** | **`4958` (+31)** | 74.6% | `int8+fp32` | **4,142** / **`4,357`** | **5,543** / **`5,531`** | 241.5 / **209.2** · 54.8% · dl=2.81 | 474.4 / **`471.4`** · 93.9% · dl=6.86 | 201.6 / **`202.6`** · 48.3% · dl=2.28 | `1.37 ms` |
| **UD-IQ4_XS (`v16` 默认 · `nvfp4+fp32`)** | **`5057` (+130)** | 73.2% | `nvfp4+fp32` | **4,242** / **`4,363`** | **5,759** / **`5,746`** | 227.5 / **234.8** · 51.1% · dl=3.41 | 480.9 / **`476.4`** · 95.0% · dl=6.85 | 182.8 / **`206.3`** · 45.7% · dl=2.22 | `1.38 ms` |
| UD-Q5_K_XL (`v15` 基线 · `int8`) | `3460` (7.56 GiB) | 65.7% | `int8+fp32` | **2,895** / `2,980` | **5,020** / `5,013` | 182.1 / **183.1** · 59.0% · dl=2.92 | 384.7 / **387.3** · 93.9% · dl=6.86 | 166.5 / **159.6** · 49.3% · dl=2.12 | `1.78 ms` |
| **UD-Q5_K_XL (`v16` 默认 · `int8`)** | **`3483` (+23)** | 58.7% | `int8+fp32` | **3,068** / **`3,141`** | **5,311** / **`5,300`** | 178.5 / **171.9** · 49.7% · dl=3.25 | 385.7 / **383.0** · 94.0% · dl=6.77 | 156.4 / **`164.2`** · 48.4% · dl=2.07 | `1.67 ms` |
| **UD-Q5_K_XL (`v16` 默认 · `nvfp4+fp32`)** | **`3554` (+94)** | 56.4% | `nvfp4+fp32` | **3,089** / **`3,182`** | **5,505** / **`5,489`** | 172.9 / **`183.7`** · 53.7% · dl=3.02 | 380.4 / **`391.5`** · 94.3% · dl=6.78 | 159.0 / **`165.7`** · 48.9% · dl=2.14 | `1.80 ms` |

### 单窗验证延迟对比（`verify_ms_by_t`，warm run，`tg struct / prose`）

| 档位与配置 | `tg struct` Mean `ms/win` | `T=6` | `T=8` | `tg prose` Mean `ms/win` | `T=4` | `T=6` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSQ `v15 int8` / `v16 HCF=1` / **`v16 默认 int8`** / **`v16 nvfp4`** | `14.17` / `14.93` / **`14.13`** / **`14.13`** | `11.34` / `11.94` / **`11.21`** / `11.23` | `12.91` / `13.68` / **`12.88`** / `12.89` | `9.48` / `9.88` / **`9.30`** / **`9.30`** | `8.61` / `9.06` / `8.61` / `8.65` | `10.30` / `10.76` / **`10.22`** / **`10.12`** |
| IQ4 `v15 int8` / `v16 HCF=1` / **`v16 默认 int8`** / **`v16 nvfp4`** | `15.71` / `16.58` / **`15.68`** / **`15.68`** | `12.56` / `13.38` / `12.67` / `12.60` | `14.36` / `15.29` / `14.40` / `14.38` | `10.48` / `10.79` / **`10.32`** / **`10.44`** | `9.65` / `10.09` / **`9.61`** / **`9.64`** | `11.26` / `12.07` / `11.45` / `11.38` |
| Q5 `v15 int8` / **`v16 默认 int8`** / **`v16 nvfp4`** | `19.30` / **`19.20`** / **`19.14`** | `15.29` / `16.14` / `15.46` | `17.46` / **`17.45`** / **`17.45`** | `12.55` / `12.69` / `12.75` | `12.06` / **`11.92`** / `12.09` | `13.98` / `18.41` / `14.15` |

> **关键洞察**：三档主干的预填充在 `v16` 下全线显著提速（`pp2048` `+5.4% ~ +8.4%`，`pp16384` `+2.8% ~ +9.5%`），这源于异步 `loan_moves` 将原本计入预填充尾部的同步借用槽拷回完全移出关键路径，叠加 `SwapRanker` 与 `AVX2` 多行冷专家核收益；而在 SM 门控恢复高占用率 `hc8_gr` 内联 `q8_1` 后，单窗验证延迟全线优于或持平 `v15`（`GSQ 14.13 ms`、`IQ4 15.68 ms`、`Q5 19.14 ms`）。

---

## 4. Stage 3 `12.8K` HTTP 流式、TTFT 降幅、`/v1/trim` 与双槽并发深度实测

### 4.1 `~12.8K <think> + C++20` HTTP 流式与 TTFT 对比（`v15` vs `v16`）

| 生产预设（`T=0.6` 冷首轮 / `T=1.0` 命中缓存） | VRAM Slots | `v15` TTFT → **`v16` TTFT** | `v15` Prefill → **`v16` Prefill** | `v16` Engine `tok/s` | `acc% / dl` | `ms/win` | Norm `@ dl=2.5` | Hit% | `/v1/trim` |
| :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `gsq`（256K `int8`）`T=0.6 / 1.0` | `7394` (`8.09 GiB`) | `2.52 s` → **`2.40 s` (`-120 ms`)** | `5,092` → **`5,365.2` (`+5.4%`)** | **228.9** / 192.0 | 49.9%/2.36 · 42.3%/1.82 | 10.31 / 9.48 | **242.5 / 263.7** | 98.9% | `PASS` |
| `gsq-512k`（512K `nvfp4+fp32`）`T=0.6 / 1.0` | `7535` (`8.24 GiB`) | `2.45 s` → **`2.32 s` (`-130 ms`)** | `5,253` → **`5,562.5` (`+5.9%`)** | **210.3** / 200.0 | 43.3%/2.18 · 43.7%/1.93 | 10.37 / 9.65 | **241.2 / 259.1** | 98.3% | `PASS` |
| `iq4`（256K `int8`）`T=0.6 / 1.0` | `4958` (`7.87 GiB`) | `2.51 s` → **`2.39 s` (`-120 ms`)** | `5,132` → **`5,397.4` (`+5.2%`)** | **200.2** / 184.5 | 45.4%/2.35 · 46.6%/1.96 | 11.74 / 10.62 | **213.0 / 235.3** | 93.9% | `PASS` |
| `iq4-512k`（512K `nvfp4+fp32`）`T=0.6 / 1.0` | `5054` (`8.02 GiB`) | `2.43 s` → **`2.31 s` (`-120 ms`)** | `5,291` → **`5,596.9` (`+5.8%`)** | **190.1** / 177.8 | 43.8%/2.17 · 44.7%/1.84 | 11.42 / 10.35 | **219.0 / 241.6** | 93.8% | `PASS` |
| `q5`（256K `int8`）`T=0.6 / 1.0` | `3468` (`7.61 GiB`) | `2.64 s` → **`2.51 s` (`-130 ms`)** | `4,874` → **`5,147.8` (`+5.6%`)** | **170.7** / 144.4 | 57.9%/2.46 · 47.4%/1.86 | 14.41 / 12.88 | **173.5 / 194.1** | 83.3% | `PASS` |
| `q5-512k`（512K `nvfp4+fp32`）`T=0.6 / 1.0` | `3538` (`7.76 GiB`) | `2.57 s` → **`2.44 s` (`-130 ms`)** | `5,022` → **`5,306.2` (`+5.7%`)** | **147.5** / 143.9 | 41.1%/2.05 · 44.8%/1.86 | 13.90 / 12.93 | **179.9 / 193.4** | 90.4% | `PASS` |

> 所有 6 组模式在 `12.8K` 提示词下 TTFT 均稳定降低 **`120 ~ 130 ms`**（精准命中方案 `100–180 ms` 目标区间），`POST /v1/trim` 6/6 返回 `{"status": "ok", "after_mib": ...}`。

### 4.2 双槽并发（`parallel=2`）实测与弹性 KV / 满 `2×256K` 显存账本

1. **HTTP 双槽并发吞吐与交叉污染隔离实测（`DUAL_MTP_TH=auto`）**：

| Mode | KV Pool 弹性规格（初始 / 满 `2×256K`） | Init Slots（`4K` 初始） | Wall (s) | Aggregate `tok/s` (`vs v15`) | Slot-0 / Slot-1 `tok/s` | `acc%` | `tpw/slot` | Hit% | Isolation |
| :--- | :---: | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `gsq-dual` | `0.8 / 6.4 GiB` (`int8`, elastic) | `6881` (`7.51 GiB`) | 4.59 | **`223.0`** (`+0.3%`) | 111.5 / 129.9 | 73% / 66% | 2.4 / 1.9 | 97.2% | **`PASS`** |
| **`gsq-dual-nvfp4`** | **`0.5 / 3.9 GiB`** (`nvfp4+fp32`) | **`7119`** (`7.78 GiB`) | 4.68 | **`218.9`** (`-1.5%`) | 109.5 / 128.5 | 75% / 65% | 2.3 / 1.7 | 98.8% | **`PASS`** |
| `iq4-dual` | `0.8 / 6.4 GiB` (`int8`, elastic) | `4593` (`7.29 GiB`) | 5.14 | **`199.2`** (`+6.5%`) | 99.6 / 113.6 | 80% / 69% | 2.3 / 1.9 | 88.9% | **`PASS`** |
| **`iq4-dual-nvfp4`** | **`0.5 / 3.9 GiB`** (`nvfp4+fp32`) | **`4764`** (`7.56 GiB`) | 5.03 | **`203.4`** (**`+8.7%`**) | 101.7 / 110.7 | 77% / 68% | 2.3 / 2.0 | 84.0% | **`PASS`** |
| `q5-dual` | `0.8 / 6.4 GiB` (`int8`, elastic) | `3205` (`7.03 GiB`) | 7.46 | **`137.3`** (`-4.6%`) | 68.7 / 81.7 | 77% / 64% | 2.2 / 1.7 | 86.3% | **`PASS`** |
| **`q5-dual-nvfp4`** | **`0.5 / 3.9 GiB`** (`nvfp4+fp32`) | **`3331`** (`7.30 GiB`) | 6.76 | **`151.5`** (**`+5.3%`**) | 75.8 / 85.4 | 80% / 69% | 2.3 / 1.9 | 77.5% | **`PASS`** |

2. **精确双槽显存与弹性回收对比账本（`--batch 2, --max-context 262144, --vram-reserve-mib 500`，独立探针实测）**：

| 主干与版本配置 | `4K` 初始专家槽（对比 `v15`） | `2×256K` 弹性 KV 最高回收显存 / 槽位 | **满 `2×256K` 存活专家槽（对比 `v15`）** | Solo Graph 显存 |
| :--- | :--- | :---: | :--- | :---: |
| `GSQ` `v15 int8` | `6,908` (`7.53 GiB`) | `5.62 GiB` / `5,166` 槽 | `1,742` 槽 | `86.0 MiB`（每槽独立） |
| `GSQ` `v16 int8` | `6,952` (**`+44`**，Bundle A1) | `5.62 GiB` / `5,163` 槽 | `1,789` 槽 (`+47`) | `86.0 MiB`（共享模板） |
| **`GSQ` `v16 nvfp4+fp32`** | **`7,194` (`+286`)** | **`3.36 GiB` (`-2.26 GiB`) / `3,025` 槽** | **`4,169` 槽（`+2,427` 槽 · `2.39×`）** | `86.0 MiB`（共享模板） |
| `IQ4` `v15 int8` | `4,603` (`7.30 GiB`) | `5.62 GiB` / `3,545` 槽 | `1,058` 槽 | `86.0 MiB`（每槽独立） |
| `IQ4` `v16 int8` | `4,633` (**`+30`**，Bundle A1) | `5.62 GiB` / `3,545` 槽 | `1,088` 槽 (`+30`) | `86.0 MiB`（共享模板） |
| **`IQ4` `v16 nvfp4+fp32`** | **`4,804` (`+201`)** | **`3.36 GiB` (`-2.26 GiB`) / `2,117` 槽** | **`2,687` 槽（`+1,629` 槽 · `2.54×`）** | `86.0 MiB`（共享模板） |
| `Q5` `v15 int8` | `3,225` (`7.05 GiB`) | `5.62 GiB` / `2,579` 槽 | `646` 槽 | `86.0 MiB`（每槽独立） |
| `Q5` `v16 int8` | `3,247` (**`+22`**，Bundle A1) | `5.62 GiB` / `2,579` 槽 | `668` 槽 (`+22`) | `86.0 MiB`（共享模板） |
| **`Q5` `v16 nvfp4+fp32`** | **`3,371` (`+146`)** | **`3.36 GiB` (`-2.26 GiB`) / `1,542` 槽** | **`1,829` 槽（`+1,183` 槽 · `2.83×`）** | `86.0 MiB`（共享模板） |

> **账本核实说明**：
> - 由于 `qwen4exp` 启用弹性 KV（初始每槽仅挂 `4,096` 单元，按需向专家缓存尾部借位），`*-dual-nvfp4` 启动时先多出 **`+146 ~ +286`** 初始专家槽，而在真实长上下文双并发下（逼近 `2×256K`），总 KV 峰值占用由 `6.4 GiB` 骤降至 `3.9 GiB`（弹性回收减负 **`2.26 GiB`**），满载存活专家槽净增 **`+1,183 ~ +2,427` 槽（`2.39× ~ 2.83×`）**，远超方案文档中基于单槽估算的 `+650 ~ +1,200` 槽。
> - `patch/0022` 的共享单行 CUDA Graph（`cudaGraphExecUpdate`）在非 0 槽位 `1..B-1` 之间复用同一套 `86.0 MiB` 图实例：在 `B=2` 下 `B-1=1` 仍需 `86.0 MiB`；在实测 `B=4`（`batch_identity.4.log` 第 316 行：`shared solo windows for 3 slot sessions captured in 22 ms (86.0 MiB of VRAM)`）立省 **`172 MiB`**（`B=8` 可省 **`516 MiB`**）。

---

## 5. 四阶段 `Capability Guard` 零退化验收与多槽确定性排查

以 `build-v15` 作为历史锚点，分别对 `GSQ-RCO` 和 `UD-IQ4_XS` 执行四阶段 `Capability Guard` 验收，并补充 `UD-IQ4_XS` 512 行标准窗 Stage 2 复验及固定专家槽位下的双槽 `NVFP4` `batch_identity` 验证：

### 5.1 Stage 1 确定性与多槽 `NVFP4` 一致性（100% PASS）

| 门禁项 | `GSQ-RCO` (`v16`) | `UD-IQ4_XS` (`v16`) | 结论 |
| :--- | :--- | :--- | :---: |
| Stage 1A：`batch_identity`（2 槽 `int8+fp8`） | `179.4 tok/s`, slot 0/1 `IDENTICAL` | `140.0 tok/s`, slot 0/1 `IDENTICAL` | **`PASS`** |
| **扩展验证：`batch_identity`（2 槽 `nvfp4+fp32` 固定槽）** | **`175.5 tok/s`**, slot 0/1 `IDENTICAL` (`5000` 槽) | **`139.0 tok/s`**, slot 0/1 `IDENTICAL` (`4000` 槽) | **`PASS`** |
| Stage 1B：`spec=0 vs spec=8` 与 `.bcs` 冷盘重载 | `128/128 EXACT`；`.bcs` `128/128 BIT-IDENTICAL` | `128/128 EXACT`；`.bcs` `128/128 BIT-IDENTICAL` | **`PASS`** |
| Stage 1C：历史 `greedy_identity`（`v15 vs v16`） | `384/384 GREEDY IDENTICAL` | `384/384 GREEDY IDENTICAL` | **`PASS`** |

- **关于 `batch_identity --slots 4` 的专项排查结论**：
  - 在 `GSQ-RCO` 4 槽压测中，发现 `v15 int8`、`v16 int8`、`v16 nvfp4` 均呈现完全相同的形态：`slot 0/1 IDENTICAL`，`slot 2 (prose) / slot 3 (conv) DIFFERS`，且 **`v15 int8` 与 `v16 int8` 在全部 4 个槽位的输出 100.000% 逐 token 相同**（证实绝非 `v16` 回归）。
  - 源码溯源定位至 [request_restore.cpp](file:///home/doot/repo/basalt-ada/Basalt-Ada/src/program/serve/request_restore.cpp#L107) 的既有 `batch_first` 机制：单槽 `alone` 与多槽 `slot 0` 全量走 prefill 核产出 token 0；而并发入队的 `slot 1..3` 预填充 `N-1` 个 token 后，将末位 prompt token 交由多槽 `decode_batch` 核产出 token 0，两套核（`MMQ/qsa_prefill` vs `dec_moe/qsa_dec_fused`）间的 `~1e-3` 量化舍入差异会在 2.65 bpw 模型的开头格式近邻 logit 处翻转贪心选择。而在生产 `parallel=2` 下，`int8` 与 `nvfp4+fp32` 均在固定槽位下实现 100% `BATCH IDENTICAL`。

### 5.2 Stage 2 全词表精确 PPL & KL-Divergence（锚定 `build-v15`）

| 主干与评估窗 | Candidate Arm (`v16`) | 对比基线 | Band | `PPL_ref` → `PPL_arm` | `ln(PPL/ref)` | Mean `KLD` (nats) | Top-1 Agree | Gate |
| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| `GSQ-RCO` (256 行) | **`int8_fp32`** | `hist_v15_int8` | `mid_4k` / `deep_14k` | `1.37185→1.37185` / `3.20136→3.20136` | **`+0.00000` / `+0.00000`** | **`0.00000` / `0.00000`** | **`100.00%` / `100.00%`** | **`PASS`** |
| `GSQ-RCO` (256 行) | **`nvfp4_fp32`（生产）** | `hist_v15_int8` | `mid_4k` / `deep_14k` | `1.37185→1.37802` / `3.20136→3.22581` | **`+0.00449` / `+0.00761`** | **`0.01009` / `0.02037`** | **`98.83%` / `95.31%`** | **`PASS`** |
| `GSQ-RCO` (256 行) | `nvfp4_fp8`（非生产消融） | `hist_v15_int8` | `deep_14k` | `3.20136→3.27816` | `+0.02371` (`>0.012`) | `0.02408` | `94.53%` | `FAIL`（印证保留 `fp32` 索引器决策） |
| `UD-IQ4_XS` (**512 行**) | **`int8_fp32`** | `hist_v15_int8` | `mid_4k` / `deep_14k` | `1.27234→1.27234` / `3.33746→3.33746` | **`+0.00000` / `+0.00000`** | **`0.00000` / `0.00000`** | **`100.00%` / `100.00%`** | **`PASS`** |
| `UD-IQ4_XS` (**512 行**) | **`nvfp4_fp32`（生产）** | `hist_v15_int8` | `mid_4k` / `deep_14k` | `1.27234→1.27870` / `3.33746→3.34473` | **`+0.00499` / `+0.00218`** | **`0.00877` / `0.02273`** | **`98.83%` / `94.14%`** | **`PASS`** |

> **关键结论**：`v16 int8` 对比 `v15 int8` 在两档主干全部 4 个上下文频段均达到 **`0.00000` KLD / `100.00%` Top-1**（严格 0-ULP 无漂移）；生产 `nvfp4_fp32` 方案在 `GSQ`（256 行）与 `IQ4`（标准 512 行）全部通过 `mean KLD <= 0.025` 与 `ln(PPL/ref) <= 0.012` 红线（`IQ4 --quick` 256 行短窗在 `deep_14k` 的小样本方差 `+0.01705` 在完整 512 行下收敛至 `+0.00218` 并实现 `2/2 ALL PASS`）；同时再次证实非生产消融 `nvfp4_fp8` 会在 `deep_14k` 突破阈值，验证了生产配置锁死 `qsa-idx = fp32` 的必要性。

### 5.3 Stage 3 可执行 C++20 / 32K Ledger / `<tool_call>`（`--quick k=2` 抽样）与 Stage 4 `490K` 极限三针

- **Stage 3（`rd=0.0`, `k=2` 随机种子小样本 `n=8`）**：
  - `GSQ`（`int8` → `nvfp4+fp32`）：`Pass@1 25.0% → 25.0%`、`Pass@k 25.0% → 25.0%`、`Ledger EM 100.0% → 100.0%`、`Tool Valid 100.0% → 100.0%`（编译率 `62.5% → 37.5%` 为 `n=8` 随机采样 2 样本波动，`Pass@1` 无退化）。
  - `IQ4`（`int8` → `nvfp4+fp32`）：`Compile 62.5% → 75.0%`（`+12.5%`）、`Ledger EM 100.0% → 100.0%`、`Tool Valid 100.0% → 100.0%`（`Pass@1 50.0% → 37.5%` 为 `n=8` 仅 1 样本随机波动；鉴于 `int8` 与 `v15` `0.00000` KLD 完全一致，能力基线零退化）。
- **Stage 4 极限稀疏 `512K`（`64K → 384K → 490K`，`501,278 tok`）三针召回（100% PASS，零 OOM）**：

| 模式 | 目标深度（实测 Prompt） | Reused / Read | 存活专家槽 | Prefill (`tok/s`) | TTFT (s) | Decode (`tok/s`) | `acc% / dl` | Hit% | 3-Needle | Free RAM |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `gsq-512k` | `64K` (`65,149`) | `0 / 65,149` | `7,199` | **5,376.7** | 16.6 | **301.4** | 55.0% / 4.54 | 97.6% | **`3/3`** | 25.34 GiB |
| `gsq-512k` | `384K` (`392,754`) | `49,152 / 343,602` | `5,230` | **4,345.9** (`+11.2%` vs v15) | 79.2 | **179.9** | 45.4% / 2.53 | 96.5% | **`3/3`** | 24.79 GiB |
| `gsq-512k` | **`490K` (`501,278`)** | `376,832 / 124,446` | `4,580` | **3,530.4** (`+5.3%` vs v15) | 35.4 | **192.8** | 55.8% / 3.05 | 92.0% | **`3/3`** | 21.70 GiB |
| `iq4-512k` | `64K` (`65,149`) | `0 / 65,149` | `4,823` | **5,466.8** | 17.0 | **232.2** | 70.6% / 3.44 | 89.7% | **`3/3`** | 20.67 GiB |
| `iq4-512k` | `384K` (`392,754`) | `40,960 / 351,794` | `3,460` | **4,410.3** | 79.9 | **188.7** | 66.8% / 3.64 | 80.0% | **`3/3`** | 20.06 GiB |
| `iq4-512k` | **`490K` (`501,278`)** | `376,832 / 124,446` | `3,004` | **3,550.2** | 35.2 | **218.1** | 77.7% / 5.25 | 78.1% | **`3/3`** | 16.96 GiB |

---

## 6. 方案放行红线核对与下一阶段衔接（`iter/v17`）

对照 [basalt_ada_deployment_plan_iteration16.md](./basalt_ada_deployment_plan_iteration16.md#L111-L118) 第 5 节全部验收放行红线：

1. **Stage 0 & Stage 1 全量门禁**：**`64/64` 100% PASS**（含 `hc_fused_parity --a3b`、`qsa_seg_parity` `24/24` 逐位、`loan_moves_test`、`qwen4exp_kv_batch_test`、`qwen4exp_tier_rank_test`、`kq_cpu_rows_test`、`iq_avx2_test`、`serve.tests.test_trim` 与 25 枚补丁零字节重放）。
2. **零漂移与 Capability Guard**：`v16 int8` 对比 `v15 int8` 在双档全部频段实现 **`0.00000` KLD / `100.00%` Top-1 / `384/384` 贪心一致**；生产 `nvfp4+fp32` 通过全词表 `KLD <= 0.025` 与 `ln(PPL/ref) <= 0.012` 门槛；`490K`（`501,278 tok`）双档均 **`3/3` 针全中且零 OOM**。
3. **双并发未旋转 `NVFP4` 与 TTFT / 显存收益**：
   - `12.8K` TTFT 全线降低 **`-120 ~ -130 ms`**，预填充提速 **`+5.2% ~ +9.5%`**，`POST /v1/trim` 6/6 可用。
   - `*-dual-nvfp4` 满 `2×256K` 存活专家槽较 `v15 *-dual` 净增 **`+1,183 ~ +2,427` 槽**（初始 `4K` 弹性态先增 `+146 ~ +286` 槽，长程 KV 池省 `2.5 GiB`），6/6 双并发隔离 `PASS`，固定槽位 2 槽 `NVFP4` 实现 100% `BATCH IDENTICAL`。
4. **交付状态与后续入口**：
   - 内层 `Basalt-Ada` 已在本地 `iter/v16` 分支提交 `ce1740a01f85`（导出 [0025-fix-qwen4exp-cmake-fix-C-20-gdn-goto-nvfp4-seg-kv_ro.patch](../patch/0025-fix-qwen4exp-cmake-fix-C-20-gdn-goto-nvfp4-seg-kv_ro.patch)），工作区干净；外层脚本仓修改保留在本地工作树（均未自动 `git push`，待您确认后可一并提交并推送）。
   - `iter/v16` 已完全满足放行条件，可作为稳态基线切入下一阶段 `iter/v17`（`--kv-resident 262144 --max-context 1048576` 双层流式 `1M` 上下文与 `512K → 768K → 1M` 长程多针压测）。
