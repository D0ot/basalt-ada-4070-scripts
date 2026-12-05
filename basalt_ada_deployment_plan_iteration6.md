# Basalt-Ada 本地 Agent 实操方案 — Iteration 6（补丁栈收口 + 全量 `UD-Q5_K_XL` 封装 `DFlash2` + 64 GB 内存安全配置与全无损对标评测）

## 1. 迭代背景与核心目标

在 Iteration 5 中，`UD-IQ4_XS`（`256K int8`）已完成全程 **100% 严格无损**（`relaxed-drafting = 0.0`）调优，`basalt-bench` 达到 `tg struct = 337.6 tok/s`、`tg conv = 187.0 tok/s`、`tg prose = 151.7 tok/s`，11K C++20 采样代码解码达 `201.5 tok/s`。

本轮 **Iteration 6** 在本地 **`Qwen4-35B-A3B-UD-Q5_K_XL`** 双分片（`00001` 主干专家 `25.93 GiB` + `00002` `Q5_1` 逐层词表 `14.31 GiB`）下载就绪后执行，核心完成以下四件事：

1. **补丁栈工程收口（`origin/main..HEAD` 全提交独立可编译 + 闭合短尾窗口异步流竞态）**：修复 Iteration 5 审查指出的 3 处细微工程项，确保 `git bisect` 每一跳均可独立编译通过，且 `QfnRequest::read_windows` 短增量预读路径零异步流竞态。

2. **全量封装 `Qwen4-35B-A3B-UD-Q5_K_XL.basalt` 并注入 `DFlash2` + 校准 5-bit 专属热专家画像**：注意 `convert.py --sections-from` 不会复制 `dflash2/data`，必须先打包 `00001 + 00002` GGUF，再显式执行 `--into ... --dflash2` 注入 `RadixArk/Qwen4-35B-A3B-Dflash2`，并生成适配 `~3,146` 显存槽位的专属热专家排序画像。

3. **建立 64 GB 物理内存安全的单并发与双并发无损生产配置（含 ZRAM 协同检查）**：针对 `UD-Q5_K_XL` 模型本体锁定约 `37.4 GiB` 不可换出内存（`22.48 GiB` 专家页 + `14.31 GiB` `mlock` PLE 词表 + `0.63 GiB` 映射表）的物理特性，精确收紧 RAM 二级缓存水位并联动 `.bcs` NVMe 三级缓存，防止 64 GB 机器在重度桌面或 `parallel = 2` 双并发下触碰 OOM。

4. **全程 100% 严格无损（`rd = 0.0`）基准对标测试**：完成 `UD-Q5_K_XL` vs `UD-IQ4_XS` 同基准吞吐、显存槽位命中率、双流极端内存水位（`VmRSS / VmPin / VmLck`）及高难度 C++20 代码质量对比。

## 2. 执行红线与前置就绪门禁

`agy` 在启动任何打包与测试前必须逐项确认以下门禁：

1. **校验 `UD-Q5_K_XL` 双分片完整落盘且无残留下载进程**：

   * 检查无活跃 `aria2c` / `curl` / `hf` 占用文件，且目录下不存在 `.aria2` 控制文件；

   * 核对精确字节数：

     * `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` = **`27,838,636,640` Bytes**（`25.93 GiB`）

     * `Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf` = **`15,360,344,256` Bytes**（`14.31 GiB`）

   * 若任一分片字节数不符或仍在下载中，立即停止并报告当前进度，严禁对未完成文件执行转换。

2. **全程 100% 严格无损标准**：所有 JSON 配置与所有跑分命令严禁包含 `--relaxed-drafting`（保持 `0.0`）。

3. **保持显卡频率与功耗原样不变**：确认 `clocks.max.memory = 11,901 MHz`、`power.limit = 200.00 W`，严禁重置显卡频率或功耗限制。

4. **磁盘剩余空间检查**：确认 `/mnt/storage/doot/models/basalt` 所在分区剩余可用空间不少于 **`50 GiB`**（`UD-Q5_K_XL.basalt` 成品约 `40.8 GiB` + `--dflash2` 临时 `undo-dir` 约 `1 GiB`）。

```
ps -ef | grep -E "aria2c|curl|wget|hf|basalt" | grep -v grep || true
ls -lh --block-size=1 /mnt/storage/doot/models/unsloth/UD-Q5_K_XL/ /mnt/storage/doot/models/ 2>/dev/null || true
df -h /mnt/storage/doot/models/basalt
free -h
swapon --show || true
zramctl || true
nvidia-smi --query-gpu=name,clocks.mem,clocks.max.mem,power.limit,memory.free --format=csv

```

## 3. Step 1：补丁栈工程收口与 `Q5_1` / `Q5_K` 算子回归门禁

在 `/home/doot/repo/basalt-ada/Basalt-Ada`（`local/sm89-qwen4-patches` 分支）上完成以下 3 项精修并整理清晰的补丁栈：

### 3.1 修复 `0006` 与 `0007` 的中间提交编译依赖顺序

Iteration 5 的 `0006` 在 `src/models/qwen4exp/decode/dflash2.cpp` 中提前调用了 `head_->run_rows_approx(...)`，而 `NativeHead::run_rows_approx` 在 `0007` 才声明定义。请通过 `git rebase -i origin/main` 调整顺序（先在 `0006` 引入 `NativeHead::run_rows_approx` + `q6k_head_parity.cpp` 清理，再在 `0007` 合入 `QfnDflash2` KV 隔离、Pinned Host I/O 与 `d_vhead_scratch_` 接线，或将 `d_vhead_scratch_` 与 `run_rows_approx` 调用统一归入 `0007`），确保从 `0001` 到 `0007` 每一个中间 commit 均可独立编译通过。

### 3.2 闭合短尾窗口预读路径（`commit_verify` / `prompt_windows.cpp`）的异步流与偏移竞态

1. 修改 `src/models/qwen4exp/decode/dflash2.cpp` 中的 `QfnDflash2::commit_verify`（约第 `496~516` 行）：
   将调用 `commit_kv_from_acc` 时的 `host_pos_off` 由默认的 `0` 改为环形窗口内不重叠偏移（当 `n_accepted <= sliding_window_` 时避免连续异步提交覆写同一段 `h_commit_pos_`）：

   ```
   const int64_t host_off = (pos0 >= 0 && n_accepted <= sliding_window_)
                                ? (pos0 % (sliding_window_ - n_accepted + 1))
                                : 0;
   return commit_kv_from_acc(n_accepted, pos0, stream, err, host_off);
   
   ```

2. 修改 `src/models/qwen4exp/serve/prompt_windows.cpp`（第 `45~53` 行）：
   在 `QfnRequest::read_windows` 循环每次调用 `runtime_.dflash2.commit_verify(T, q, runtime_.main_stream, e)` 后同步 `runtime_.main_stream`（短尾增量最多仅循环 1\~4 次，同步开销不足 `0.2 ms`，可彻底消除下一轮 `ver.run` 在 `ver.cs_` 流覆写 `verify_tap_ptr` 与 `main_stream` 读取 `verify_tap_ptr` 之间的跨流竞态）：

   ```
        if (!runtime_.ver.commit(T, e) ||
            (runtime_.mtp_on && !runtime_.mtp.prefill(runtime_.ver.final_R_all(), nxt.data(), T, q, e)) ||
            (runtime_.dflash2_on && (!runtime_.dflash2.commit_verify(T, q, runtime_.main_stream, e) ||
                                     cudaStreamSynchronize(runtime_.main_stream) != cudaSuccess))) return false;
   
   ```

### 3.3 优化同会话检查点回滚滑窗保留（`qfn_restore.cpp`）

修改 `src/models/qwen4exp/serve/qfn_restore.cpp` 第 `19~21` 行：移除 `QfnRequest::checkpoint_mount` 入口处的无条件 `runtime_.dflash2.invalidate();`（保留 `restore_image()` 与 `session_reset()` 中的 `invalidate()`）。这样跨会话恢复（必走 `restore_image()`）依然 100% 隔离脏 KV，而同一活跃会话未切出显存时的前端重新生成/编辑回滚可通过 `QfnDflash2::reset(resume)` 自动保留 `[kv_start_, resume)` 内的合法前缀滑窗。

### 3.4 编译与 `UD-Q5_K_XL` 全算子一致性门禁

编译引擎及全部相关算子测试（新增 **`ple_q5_1_parity`** 校验 `00002` 分片的 `Q5_1` 逐层词表核，以及用真 **`UD-Q5_K_XL-00001`** 权重跑 **`dec_moe_parity`** 校验 `Q5_K + Q6_K` 融合专家核）：

```
cd /home/doot/repo/basalt-ada/Basalt-Ada
cmake --build build-ada -j16 \
  --target basalt basalt-bench \
           q6k_head_parity q6k_vhead_parity q80_vhead_parity \
           ple_q5_1_parity dec_moe_parity qsa_dec_attn_parity

./build-ada/q6k_head_parity
./build-ada/q6k_vhead_parity
./build-ada/q80_vhead_parity
./build-ada/ple_q5_1_parity
./build-ada/dec_moe_parity /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf 0,1,39 --bench
./build-ada/qsa_dec_attn_parity 5

cp -f build-ada/basalt bin/basalt
cp -f build-ada/basalt-bench bin/basalt-bench

```

（请额外用 `git rebase origin/main --exec "cmake --build build-ada -j16 --target basalt"` 或检查提交差异，确认每个中间 commit 均无未声明符号。）

## 4. Step 2：封装 `UD-Q5_K_XL.basalt`、嵌入 `DFlash2` 与校准专家画像

### 4.1 转换双分片 GGUF 并嵌入 `DFlash2`

**重要机制说明**：`UD-Q5_K_XL-00001` 与 `00002` 已自带完整的 40 层主干、第 40 层原生 `MTP` 以及 `14.31 GiB` `Q5_1` `per_layer_token_embd.weight`，因此第一步直接用 `--gguf` 指向 `00001`（转换器会自动发现同目录 `00002`）；第二步必须显式执行 `--into ... --dflash2` 将 `RadixArk/Qwen4-35B-A3B-Dflash2` 写入 `dflash2/data` 段，随后清理临时 `undo-dir`：

```
cd /home/doot/repo/basalt-ada/Basalt-Ada

# 1. 将 UD-Q5_K_XL 00001 + 00002 打包为单文件 .basalt
python3 tools/convert/convert.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --out /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt \
  --workers 16 --force

# 2. 注入 RadixArk DFlash2 块扩散草稿器（约 +515 MiB）
rm -rf /tmp/basalt_q5_dflash2_undo && mkdir -p /tmp/basalt_q5_dflash2_undo
python3 tools/convert/convert.py \
  --into /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt \
  --undo-dir /tmp/basalt_q5_dflash2_undo \
  --dflash2 /mnt/storage/doot/models/unsloth/RadixArk/Qwen4-35B-A3B-Dflash2
rm -rf /tmp/basalt_q5_dflash2_undo

ls -lh --block-size=1 /mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt

```

### 4.2 生成/预热 `UD-Q5_K_XL` 专属热专家画像（`qwen4exp-q5kxl-41x256.prof`）

虽然专家路由拓扑与 `UD-IQ4_XS` 同为 `41x256`（可先复制 `/mnt/storage/doot/models/basalt/qwen4exp-41x256.prof` 作为冷启动种子：`cp -f /mnt/storage/doot/models/basalt/qwen4exp-41x256.prof /mnt/storage/doot/models/basalt/qwen4exp-q5kxl-41x256.prof`），但因为 `UD-Q5_K_XL` 在 12 GB 显存下常驻槽位约为 `~3,146` 槽（比 `UD-IQ4_XS` 精选最核心的前 30.7% 热专家），在测试前先通过混合编程/中文推理预热请求触发一次在线画像落盘，使前 `~3,146` 个显存槽位与 5-bit 路由分布完全贴合。

## 5. Step 3：64 GB 物理内存安全的单并发与双并发生产配置

由于 `UD-Q5_K_XL` 模型常驻锁定内存约 `37.4 GiB`（不可被 ZRAM 换出），必须针对单并发通用场景与双并发场景分别设定差异化的二级 RAM 缓存上限，把重度会话沉淀交给 `32 GiB` NVMe `.bcs` 三级磁盘缓存：

### 5.1 通用单并发生产配置：`basalt-qwen4-ud-q5-k-xl-256k.json`（预计引擎峰值 `~43.5 GiB` RAM）

创建 `/home/doot/repo/basalt-ada/basalt-qwen4-ud-q5-k-xl-256k.json`（并同步至 `Basalt-Ada/configs/`）：

```
{
  "version": 2,
  "models": [
    {
      "model": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt",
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
      "expert-profile": "/mnt/storage/doot/models/basalt/qwen4exp-q5kxl-41x256.prof",
      "expert-profile-save": "/mnt/storage/doot/models/basalt/qwen4exp-q5kxl-41x256.prof",
      "expert-profile-save-every": 10
    }
  ],
  "engine": {
    "resident-experts": true,
    "ram-reserve-mib": 6144,
    "vram-reserve-mib": 450,
    "prefill": "auto",
    "prompt-cache": 6,
    "checkpoint-pool-mib": 2048,
    "conversation-cache-mib": 4096,
    "conversation-cache-slots": 6,
    "conversation-cache-min-free-mib": 6144,
    "conversation-cache-disk-mib": 32768,
    "conversation-cache-dir": "/mnt/storage/doot/models/basalt/conv_cache_q5"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}

```

### 5.2 双并发防爆内存配置：`basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json`（`parallel: 2`）

在 `parallel: 2` 下，引擎自动切换至支持多槽位批处理的 `MTP` 草稿器；当其中一槽冲向超长上下文时，`make_room()` 可能将另一空闲槽暂存至主机内存（最高约 `3.1 GiB`）。为此将 `checkpoint-pool-mib` 收紧至 `1536`、`conversation-cache-mib` 收紧至 `2048`、`conversation-cache-min-free-mib` 抬高至 `8192`，并在极端重度桌面共驻需求下额外提供一份 `"ple-io": "direct"` 低内存备选配置 `basalt-qwen4-ud-q5-k-xl-256k-lowram.json`（立省 `14 GiB` `mlock` 内存，方便实测对比速度损耗）：

```
{
  "version": 2,
  "models": [
    {
      "model": "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-Q5_K_XL.basalt",
      "alias": "qwen4-35b-a3b",
      "gpu": "0",
      "parallel": 2,
      "max-context": 131072,
      "kv": "int8",
      "vision": "off",
      "drafter": "auto",
      "spec": 8,
      "top-k": 20,
      "ple-io": "ram",
      "prefill-cpu-share": 0.5,
      "fit-max-tokens": true,
      "idle-sleep": 1800,
      "expert-profile": "/mnt/storage/doot/models/basalt/qwen4exp-q5kxl-41x256.prof",
      "expert-profile-save": "/mnt/storage/doot/models/basalt/qwen4exp-q5kxl-41x256.prof",
      "expert-profile-save-every": 10
    }
  ],
  "engine": {
    "resident-experts": true,
    "ram-reserve-mib": 6144,
    "vram-reserve-mib": 450,
    "prefill": "auto",
    "prompt-cache": 6,
    "checkpoint-pool-mib": 1536,
    "conversation-cache-mib": 2048,
    "conversation-cache-slots": 6,
    "conversation-cache-min-free-mib": 8192,
    "conversation-cache-disk-mib": 32768,
    "conversation-cache-dir": "/mnt/storage/doot/models/basalt/conv_cache_q5"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}

```

（注：注意将 `UD-Q5_K_XL` 的 `.bcs` 磁盘缓存目录独立设为 `conv_cache_q5`，避免与 `UD-IQ4_XS` 的 `conv_cache` 混放触发快照校验淘汰！同时更新 `/home/doot/repo/basalt-ada/run-qwen4.sh`，支持 `./run-qwen4.sh q5`、`./run-qwen4.sh q5-dual`、`./run-qwen4.sh q5-lowram` 与原有 `iq4` 模式一键切换，并通过 `serve.config.load_config_file` 静态校验。）

## 6. Step 4：全无损基准评测与真实内存水位剖析

所有评测全程保持 `relaxed-drafting = 0.0`，完整采集 `UD-Q5_K_XL` 数据并与 Iteration 5 的 `UD-IQ4_XS` 同表横向对比：

1. **启动期物理内存与显存真实账本采集**：

   * 记录启动日志中的 `NativeHead` 类型与字节数（确认 `Q8_0` 位平面激活）、`DFlash2` 占用、显存热专家常驻槽位数与 GiB 占比、RAM 专家池 `cudaHostRegister / mlock` 状态；

   * 读取 `/proc/<basalt_pid>/status` 中的 `VmRSS`、`VmPin`、`VmLck`、`VmData` 以及系统 `/proc/meminfo` 的 `Unevictable`、`MemAvailable`、`SwapUsed`（若本机已开启 ZRAM，一并记录 `zramctl` 的 `DATA / COMPR / TOTAL` 压缩比）。

2. **`basalt-bench` 严格无损对照（`conv, struct, prose`, `256` tok, `3` runs）**：

   * 测试 `UD-Q5_K_XL` 无损 `dflash2` 组（`--drafter dflash2 --spec 8`）与无损 `mtp` 组（`--drafter mtp --spec 8`）；

   * 对比 `pp2048`、`pp16384`、`tg conv`、`tg struct`、`tg prose`、`acc` 与 `dl`。

3. **11K C++20 真实长上下文 5 场景全无损测试 + 日常 `T = 1.0 + <think>` R1/R2 实测**：

   * 复跑标准 11K C++20 5 场景（Cold `T=0`、Warm `T=0`、Warm `T=0.6`、`<think>+Code T=0.6`、`11K+ 追问 T=0`）以及默认 `T = 1.0 + top_k = 20 + <think>` 的 R1（架构散文）与 R2（C++20 协程线程池），同时验证 `pcie = 0.0%`。

4. **双并发（`parallel: 2`）并发压测 + `ple-io: direct` 省内存模式对比**：

   * 使用 `basalt-qwen4-ud-q5-k-xl-256k-dual-cache.json` 同时发起 2 路 `10K+` 长上下文并发请求，记录双流聚合解码吞吐、显存剩余槽位数、进程峰值 `VmRSS` 及系统剩余可用内存 `MemAvailable`；

   * 快速加跑一组单并发 `"ple-io": "direct"`（NVMe 直读 PLE 词表），实测省下 `14.3 GiB` 锁定内存时的 Prefill 与 Decode 速度变化幅度，为用户日常桌面重负载共驻提供精确量化依据。

5. **导出最新完整补丁包与环境还原**：

   * 导出自 `origin/main` 起的独立可编译补丁集至 `/home/doot/repo/basalt-ada/iteration6_patches.tgz`；

   * 停止测试进程，确认显存归零且 `11,901 MHz` 显存频率设置完好保留。

## 7. 交付物清单（`basalt_ada_implementation_report_iteration6.md`）

请 `agy` 完成后提交 `basalt_ada_implementation_report_iteration6.md` 与 `iteration6_patches.tgz`，包含：

1. 补丁栈整理结果（`git bisect` 全提交独立编译验证 + `ple_q5_1_parity` / `dec_moe_parity (Q5_K_XL)` 等全部 6 项算子门禁输出）；

2. `UD-Q5_K_XL.basalt` 打包体积、section 清单、显存热专家槽位数与 `/proc/<pid>/status` 真实物理内存（`VmRSS / VmPin / VmLck`）账本；

3. `UD-IQ4_XS` vs `UD-Q5_K_XL` 全无损吞吐总表（`basalt-bench` + 11K C++20 五场景 + `T=1.0` 日常场景）；

4. 双并发 `parallel: 2` 并发吞吐与内存峰值表现，以及 `"ple-io": "ram"` vs `"ple-io": "direct"`（省 `14.3 GiB` 内存）实测损益对比；

5. 新增配置文件与 `run-qwen4.sh` 切换命令验证清单。