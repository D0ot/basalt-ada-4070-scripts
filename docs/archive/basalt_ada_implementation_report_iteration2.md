# Basalt-Ada Iteration 2 深度调优与 10K 对标实施报告

> **实施日期**：2026-12-05  
> **参考方案**：`basalt_ada_deployment_plan_iteration2.md`  
> **前置基线**：[docs/archive/basalt_ada_implementation_report.md](./basalt_ada_implementation_report.md)（commit `f6b27767fd`，零重编）  
> **本轮范围**：按用户确认执行 **Step 1（纯用户态极限调优 + 10K 真实代码上下文对标）** 与 **Step 4（极速 512K 配置预设落盘与校验）**；**Step 2** 中 `memlock unlimited` 跳过，NVML 显存偏移保留用户已手动生效的配置（实时负载 `11,651 MHz` / 峰值 `11,901 MHz`）；**Step 3**（视觉投影器与高精度权重转换）因高精度权重尚未下载完成暂缓。

---

## 1. 硬件与显存偏移状态核验

在测试前确认显存已完全释放（`0 MiB` 已用 / `11,922 MiB` 空闲），用户手动调整的 NVML 显存频率偏移已在运行期生效：

| 指标 | Iteration 1 基线 | Iteration 2 实测（含用户显存偏移） |
| :--- | :--- | :--- |
| **CUDA 活跃显存频率** | `10,251 MHz`（P2 默认） | **`11,651 MHz`**（峰值 `11,901 MHz`，约 +13.7%） |
| **PCIe 4.0 x16 H2D / RAM 读速** | `26.8 GB/s` / `76.6 GB/s` | `26.8 GB/s` / `76.3 GB/s` |
| **常驻显存专家槽位** | `4,904` 槽（7.78 GiB，48% 专家） | **`5,105` 槽（8.10 GiB，整模型 50% 专家）** |
| **全程 GPU 功耗 / 温度（392 次采样）** | 峰值 `155.75 W`（均值 99.2 W）/ `65 °C` | 峰值 **`145.14 W`**（均值 `88.8 W`）/ **`66 °C`**（均值 `54.4 °C`） |
| **峰值显存占用 / 核心频率** | `11,384 MiB` / `2,595 MHz` | `11,642 MiB`（符合 `vram-reserve 450`）/ `2,595 MHz` |

---

## 2. Step 1.1：`basalt-bench` 四档调优梯队对比（`UD-IQ4_XS`）

所有 Iteration 2 组别均采用 `--kv k8v4 --max-context 524288 --vram-reserve-mib 450 --prefill-cpu-share 0.5 --spec 8 --resident-experts --ple-io ram`（弹性 KV 完整支持 `524,288` cells，零 SSD 专家读取）：

| 档位 / 实验组 | 上下文与 KV | 显存预留 / 频率 | `relaxed-drafting` | `pp16384` (tok/s) | `tg struct` (tok/s · acc% · dl) | `tg conv` (tok/s · acc% · dl) | `tg prose` (tok/s · acc% · dl) |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| **① Iteration 1 基线** | `256K int8` | `700 MiB` · 10,251 MHz | 关闭（严格无损） | **5,193** | 157.5 · 83.2% · 2.20 | 127.1 · 75.6% · 1.35 | 125.1 · 67.4% · 1.26 |
| **② 对照组 A（512K 严格无损）** | `512K k8v4` | `450 MiB` · 11,651 MHz | 关闭（严格无损） | 4,321 | 155.9 · 83.6% · 2.17 | 125.3 · 72.4% · 1.46 | 123.0 · 67.7% · 1.18 |
| **③ 实验组 B（甜点推荐）** | `512K k8v4` | `450 MiB` · 11,651 MHz | **`0.3`** | 4,317 | **159.8** · 81.7% · **2.40** | **133.0** · **78.8%** · **1.55** | 124.6 · **69.6%** · 1.19 |
| **④ 对照组 C（保守阈值）** | `512K k8v4` | `450 MiB` · 11,651 MHz | `0.5` | 4,319 | **159.8** · 81.9% · 2.38 | 128.1 · 74.5% · 1.44 | 121.4 · 66.8% · 1.17 |

### 关键结论

1. **`--relaxed-drafting 0.3` 效果明确优于 `0.5`**：`0.3` 阈值下 `tg conv` 相对严格无损对照组 A 提升 **+6.1%**（`125.3 → 133.0 tok/s`，草稿接受率 `72.4% → 78.8%`），`tg struct` 达 **159.8 tok/s**（平均草稿步长增至 `2.40`）；同时在 `temperature=0` 与 `json_schema`/工具调用区间自动保持 100% 精确。
2. **`--vram-reserve-mib 450` 显著增加常驻槽位**：显存专家槽位由 4,904 增至 **5,105**（+201 槽，整模型 50% 专家常驻显存），`tg struct` 显存专家命中率达 **99.1%**，`tg prose` 达 **98.1%**，`tg conv` 达 **95.5%**。
3. **`k8v4` 预填充代价清晰**：`k8v4` 将 512K 全上下文弹性 KV 压至 5.4 GiB 以内，但在预填充阶段因 Q4_0 Value 旋转与高低半精度拆解注意力，`pp16384` 由 `int8` 的 **5,193 tok/s** 降至 **4,321 tok/s**（约 -16.8%），但依然显著高于 Strata（2,000–2,750 tok/s）。

---

## 3. Step 1.2：10K 真实 C++ 代码上下文同口径对标（对比 Strata 170 tok/s）

使用 `Basalt-Ada/src/core/*.cpp` 拼接 **11,016 tokens** 真实 C++20 源码上下文，要求编写完整无锁环形缓冲区与单元测试（`max_tokens=1024`，`reasoning_effort=low`），服务端采用 `512K k8v4 + vram-reserve 450 + prefill-cpu-share 0.5 + spec 8 + relaxed-drafting 0.3`：

| 测试轮次 | 复用前缀 | 预填充 (PP) | 思考段 Decode (512 tok) | **代码输出段 Decode (509 tok)** | **整轮综合 Decode (1024 tok)** | MTP 接受率 / 步长 | VRAM 命中 / PCIe | 端到端耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: |
| **冷启动 (`temp=0.0`)** | 0 tok | **4,169.7 tok/s** (2.6s) | 119.0 tok/s | **136.7 tok/s** | **127.2 tok/s** | 77% · `dl=2.1` | 96.3% / 1.7% | 10.70 s |
| **暖 KV 贪婪态 (`temp=0.0`)** | 11,012 tok | 0.0 s (命中缓存) | 118.6 tok/s | **144.3 tok/s** | **130.2 tok/s** | 84% · `dl=2.1` | 96.1% / 1.8% | 7.85 s |
| **暖 KV 采样态 (`temp=0.6` + `rd 0.3`)** | 11,012 tok | 0.0 s (命中缓存) | 123.0 tok/s | **143.4 tok/s** | **132.4 tok/s** | 81% · `dl=2.2` | 95.9% / 1.9% | 7.72 s |

### 与 Strata 10K 场景 ~170 tok/s 的根因定量分析

即使在用户将 RTX 4070 显存频率拉升至 **11,651 MHz**（+13.7%）且 VRAM 命中率高达 **96–99%** 的条件下，Basalt-Ada 在 `UD-IQ4_XS` 上的 10K 真实代码解码实测为 **130–132 tok/s（纯代码输出段 143–144 tok/s，短上下文 `struct` 160 tok/s）**，与 Strata 的 ~170 tok/s 仍存在约 15%–22% 差距。日志揭示了三条确切原因：

1. **混合量化格式导致 `device-planned MoE tail` 关闭**：日志明确提示 `warning: the device-planned MoE tail is off: an expert format the kernels do not cover`（Unsloth `UD-IQ4_XS` 不同层混用了 `IQ4_XS`/`Q4_K`），导致每层仍需主机侧同步调度而非全设备端 MoE 尾链融合，因此单靠提高显存带宽对解码加速边际收窄。
2. **MTP 精度与验证步长差异**：Basalt-Ada 将 `qwen4exp` MTP 专家压缩为 `211 MiB Q2_0`（10K 代码平均验证步长 `dl=2.1–2.2`），而 Strata 本地使用的是 `453 MiB IQ4_NL` 独立 MTP 运行时配合 `q4_lite` 专用融合路径。
3. **长上下文综合吞吐优势互补**：Basalt-Ada 的 11K 真实代码冷启动 Prefill 达 **4,170 tok/s**（TTFT 仅 **2.6 秒**，`int8` 256K 档达 **5,193 tok/s**），较 Strata 快约 **2 倍**，在多轮大上下文 Coding Agent 场景中端到端响应时间反而更具优势。

---

## 4. Step 4：生产配置落盘与校验结果

本轮已落盘并通过 `serve.config` + `check_engine_flags` 严格校验以下配置（因高精度包尚未就位，按计划暂不创建 `q5kxl` / `q6kxl` 配置）：

- `/home/doot/repo/basalt-ada/Basalt-Ada/configs/iq4xs_512k_fast.json`（并同步覆盖 `/home/doot/repo/basalt-ada/Basalt-Ada/basalt_config.json`）
- `/home/doot/repo/basalt-ada/basalt-qwen4-ud-iq4-xs-512k-fast.json`（已接入统一启动脚本 `./run-qwen4.sh 512k-fast`）
- 根目录全部 7 套 `basalt-qwen4-ud-iq4-xs-*.json` + `Basalt-Ada/configs/iq4xs_512k_fast.json` + `Basalt-Ada/basalt_config.json` 共 **9 份配置全部 `VALID`**。
- 已将“双引擎日常分工建议”与 Iteration 2 调优结论写入 `AGENT.md` 与 `README.md`。

---

## 5. 收尾清理核验

- 所有测试期间拉起的临时 `basalt` 服务进程与 GPU 遥测后台进程均已干净终止。
- 最终 `nvidia-smi` 确认显存已恢复桌面基线：**`0 MiB` 已用 / `11,922 MiB` 空闲**（功耗 `10.06 W`，温度 `42.9 °C`）。
- 您手动设置的 NVML 显存频率偏移未做任何修改，保持原样保留。
