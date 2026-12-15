# Basalt-Ada Iteration 17 (`iter/v17`): `1M = 1,048,576` Dual-Tier Streaming Context Deployment Plan

## 1. Iteration 17 Scope & Architectural Verdict

Iteration 17 (`iter/v17`) executes a focused, single-theme architectural upgrade: **native `1M` (`1,048,576`-token) Dual-Tier (`12 GB GDDR6X VRAM + 64 GB DDR5-6000 RAM`) QSA Streaming Context** across all three production quantization tiers (`GSQ-RCO-IQ3_XXS`, `UD-IQ4_XS`, and `UD-Q5_K_XL`), while keeping all nine existing `256K` / `512K` / `dual` JSON presets 100% untouched.

| Dimension | `iter/v16` (`512K` Full-Resident) | Unstreamed `1M` (Infeasible on 12 GB) | **`iter/v17` (`1M` Dual-Tier Streamed)** |
| :--- | :---: | :---: | :---: |
| Max Context (`--max-context`) | `524,288` | `1,048,576` | **`1,048,576` (Native RoPE $\theta = 10^7$, 0 YaRN)** |
| QSA KV / Indexer Format | `nvfp4` + `fp32` | `nvfp4` + `fp32` | **Unrotated `nvfp4` (`2,304 B/page`) + `fp32` Indexer** |
| Hot VRAM KV Window (`--kv-resident`) | Full (`524,288`) | Full (`1,048,576`) | **`131,072` (`128K` hot pages via Clock-Sweep)** |
| Fixed QSA VRAM (10 QSA Layers) | `3,510 MiB` | `7,020 MiB` | **`2,025 MiB` (`-1,485 MiB` vs `v16` `512K`!)** |
| Per-Layer Prefill Staging (`m.stage`) | `0 MiB` | `0 MiB` | **`0 MiB` (`-576 MiB` vs pre-v17 streamed `m.stage`)** |
| Mapped Pinned Host KV (`KvHostPools`) | `0 GiB` | `0 GiB` | **`5.625 GiB` DDR5 (`cudaHostAllocMapped`)** |
| Surviving VRAM Expert Slots (`GSQ / IQ4 / Q5`) | `4,480 / 2,935 / 2,190` | `~1,350 / ~775 / ~626` | **`~5,805 / ~3,849 / ~2,852` (`+29%..+31%` vs `512K`!)** |
| `990K` Multi-Turn Follow-Up PCIe K/V Staging | N/A (`> 512K`) | N/A (VRAM collapse) | **`< 30..126 MiB` (`< 5 ms`, down from `5,438 MiB`)** |
| Cold Expert SSD Spill (`file_reads`) | `0.0 MB` | Severe thrashing | **`0.0 MB` across all 3 tiers (`> 25..36 GiB` free RAM)** |

**Explicitly Deferred to `iter/v18+`** (preventing cross-subsystem coupling in a single iteration):
1. `Batched DFlash2` (`parallel=2` dual-slot DFlash2 drafting).
2. `QfnEngine` wide-window continuous-batching scheduler refactor (`kurryn@b79df2a0e`).
3. `DMTP` hybrid `DFlash2 + MTP` speculative drafter (`jesdga95@c64aa23d6`).

## 2. Dual-Upstream Audit & Cherry-Picked Fixes

Both upstream repositories were audited prior to branching `iter/v17`:

| Upstream Commit | Subsystem | Disposition in `iter/v17` | Engineering Rationale |
| :--- | :--- | :---: | :--- |
| `kurryn@57e534e96` | `sampler.cu` (`tail_pair_sync` `bar.sync` → `barrier.sync` + wide-path drawn draft verification) & `iq_kernels.cu` (`Q5_0` `-16 * sumu` offset) | **Ported (`patch/0026`)** | Fixes divergent-warp PTX barrier undefined behavior in `sampler.cu`, verifies speculative drawn drafts on the wide vocabulary path, and fixes `Q5_0` quantized-activation dot-product bias (`-16 * sumu`). Excluded `qfn_decode.cpp` hunk that depended on ungraphed `df2_drawn_n_` rather than our monolithic CUDA-graphed `QfnDflash2`. |
| `jesdga95@81c623d40` | `prefill/gemm.cu` deterministic `64x64` block / `32x32` warp `thin_kernel` (`N <= 256`, `cp.async` 3-stage, `m16n8k16` FP32 accumulate) | **Ported (`patch/0027`)** | Accelerates narrow dense prefill projections (`GDN` gates, `MoE` router `N=256`, shared-expert gate, BF16 `hc_down`) across every `16K` prefill chunk during `1M` ingestion with `0 B` local stack frame. |
| `kurryn@b79df2a0e` | `QfnEngine` continuous-batching wide-window rewrite | **Deferred (`v18+`)** | Large control-plane refactor orthogonal to single-session `1M` QSA streaming. |
| `jesdga95@c64aa23d6` | `DMTP` hybrid drafter | **Deferred (`v18+`)** | Orthogonal speculative decoding theme reserved for `iter/v18`. |

## 3. Root-Cause Diagnosis of Pre-v17 Streamed Prefill & Clock-Sweep Redesign

### 3.1 Three Bottlenecks in Pre-v17 `--kv-resident` Prefill

Before `iter/v17`, `Decode` already possessed a working Clock-Sweep VRAM page cache (`st.map` + `kv_stream_resolve`), whereas `Prefill` (`src/models/qwen4exp/prefill/layout.cpp` and `qsa.cpp`) bypassed `st.map` completely when `st.kv_mode == 1`:

1. **`576 MiB` (`NVFP4`) / `1,152 MiB` (`INT8`) Borrowed `m.stage` VRAM Allocation**:
   `take_stage` allocated a full-context `[0, max_cells)` per-layer device staging buffer (`262,144` pages × `2,304 B = 576 MiB` on `1M NVFP4`), evicting `+350..510` resident MoE expert slots from `ExpertCache` throughout prefill.
2. **$O(N^2)$ Blind `[0, p0)` PCIe H2D Copies Across Chunks (`164.7 GiB` at `990K`)**:
   At the start of every `16K` chunk $c$ at offset $p_0$, `Prefill::Run::Chunk::qsa` copied the **entire** prefix $[0, p_0)$ across all 10 QSA layers from host pinned DDR5 into `m.stage` *before* running sparse Top-K selection:
   $$\text{Bytes}_{\text{blind}}(990\text{K}) = 10 \times \sum_{c=0}^{60} \left(c \cdot 4096 \cdot 2304\text{ B}\right) = 10 \times 1830 \times 9.0\text{ MiB} = 164.7\text{ GiB}$$
   Even worse, a short 64-token multi-turn follow-up at `990K` depth blindly staged $10 \times 543.8\text{ MiB} = 5.44\text{ GiB}$ (`~240 ms` pure PCIe stall) just to attend to at most `512` sparse Top-K blocks (`11.25 MiB` total across 10 layers)!
3. **`SLEEP` / `WAKE` Disabled & Hardcoded `4,224 B` Telemetry**:
   - `load/cache_size.cpp` only enabled VMM-segmented `ExpertCache` when `kv_floor > 0` (elastic resident KV) or `--vram-elastic` was explicitly passed, causing `--idle-sleep` (`SLEEP`) to refuse `1M` streamed sessions (`kv_floor == 0`).
   - `serve/qfn_finish.cpp` multiplied `c.misses` by hardcoded `4224.0` (`INT8` page bytes), over-reporting `NVFP4` (`2,304 B/page`) PCIe RAM traffic by `1.833x`.

### 3.2 `iter/v17` Clock-Sweep Streamed QSA Prefill (`patch/0026` + `patch/0027`)

`iter/v17` unifies `Prefill` and `Decode` onto the exact same per-layer `KvStreamMap` (`st.map`) and `qsa_attn_pools(st)`:

1. **Zero `m.stage` & Zero `m.ident_table` (`layout.cpp`, `lifecycle.cpp`)**:
   `take_stage` is retired (`0 B`), immediately keeping `+350..510` extra MoE experts hot in VRAM during `1M` prefill.
2. **Pre-Claiming Newly Appended Blocks (`kv_stream_claim_append` in `kv_stream.cu`)**:
   For each chunk $[p_0, p_0 + T)$ covering blocks $b \in [b_0, b_1)$, `kv_stream_claim_append` (`1` block × `256` threads, `0 B` stack frame):
   - Marks already-resident blocks (`page_table[b] >= 0`, such as an unaligned tail block $b_0$ when `p0 % 64 != 0`) as recently used (`used[slot] = 1`) **without** re-reading from host RAM.
   - Claims Clock-Sweep VRAM slots for unmapped blocks $[b_0, b_1)$: for a partially filled tail block (`b == b0 && (p0 % page_size) != 0`), copies the existing prefix cells from `st.host` once so subsequent `kv_append*` merges cleanly; for fresh whole blocks (`b > b0` or aligned `b0`), maps the slot with **zero** H2D traffic because `kv_append*` immediately populates both `st` (device slot via `page_table[b]`) and `st.host` (mapped pinned DDR5 via `mirror = &st.host`).
3. **VRAM-Resident `FP32` Sparse Top-K + Sub-Batched Miss Resolution (`qsa.cpp`)**:
   - `st.idx_pooled` (`128 MiB/layer` in `FP32` at `1M`, `1,280 MiB` across 10 layers) stays 100% VRAM-resident, so `qsa_indexer_scores` + `qsa_select_blocks` run at full Ada Tensor/SIMT memory bandwidth with zero host access.
   - Query tokens are partitioned into sub-batches of size:
     $$Q_{\text{step}} = \min\!\left(T,\ \max\!\left(1,\ \left\lfloor \frac{\text{n\_slots} - \min(\text{total\_blocks},\ \lceil T / 64 \rceil + 2)}{516} \right\rfloor\right)\right)$$
     With `kv-resident = 131072` (`n_slots = 32,768` pages) and `T = 16,384` (`256` chunk pages), $Q_{\text{step}} = \min(16384, \lfloor 32510 / 516 \rfloor) = 63$ queries per resolve+attention sub-batch, guaranteeing **zero Clock-Sweep thrashing or overflow** even if every query selects `512` disjoint historical blocks (`63 × 516 = 32,508 <= 32,510` free slots), and working cleanly down to `qsa_kv_resident_min() = 20,480` (`5,120` slots → $Q_{\text{step}} = 9$).
   - Within $[0, 131072]$, every block is already mapped in `st.map`, yielding **`0` H2D misses (`100.00%` VRAM hit rate)**. At `990K` follow-up (`T = 64..128`), only the missed Top-K pages (`< 30..126 MiB` across all 10 layers) are fetched over PCIe (`43x..180x` reduction vs `5,438 MiB`), and `st.map` enters decode token 1 already warm!
4. **Auto-Segmented VMM `ExpertCache` for `SLEEP` / `WAKE` & Exact Format Telemetry (`patch/0026`)**:
   - `load/cache_size.cpp` enables `xcache.set_segment_bytes(vram_segment_mib << 20)` on single-GPU `--serve` whenever `kv_resident > 0` and `vmm::supported()`, unlocking `--idle-sleep`, `POST /v1/vram`, and `SLEEP` / `WAKE` on `1M` presets without requiring `--vram-elastic`.
   - `serve/qfn_finish.cpp` computes exact format block bytes via `kv_block_bytes(qs, qsa_kv_format(...))` (`2,304 B` for unrotated `NVFP4`).

## 4. `1M = 1,048,576` Hardware Memory Budget Ledger (`RTX 4070 12 GB + 64 GB DDR5-6000`)

### 4.1 12 GB GDDR6X VRAM Ledger (`11,924 MiB` Usable Free VRAM)

| VRAM Component | `v16` `512K` Resident (`nvfp4+fp32`) | `v17` `1M` Default (`kv-resident=128K`) | `v17` `1M` Wide Overlay (`kv-resident=256K`) |
| :--- | ---: | ---: | ---: |
| Trunk Non-MoE Weights + GDN Recurrent State (30 layers) + Compute Buffers | `~2,850 MiB` | `~2,850 MiB` | `~2,850 MiB` |
| DFlash2 Listed Draft Head + Monolithic Multi-Width CUDA Graphs | `~590 MiB` | `~590 MiB` | `~590 MiB` |
| QSA `FP32` Pooled Indexer (`10` layers × `max_cells` × `128 B`) | `640 MiB` | **`1,280 MiB`** | `1,280 MiB` |
| QSA Hot `NVFP4` KV Pool (`10` layers × `n_slots` × `2,304 B`) | `2,880 MiB` (`512K`) | **`720 MiB` (`128K`)** | `1,440 MiB` (`256K`) |
| QSA `page_table` (`262,144 × 4 B`) + `KvStreamMap` (`n_slots × 5 B`) | `~0 MiB` | **`~25 MiB`** | `~25 MiB` |
| **Total Fixed QSA VRAM (10 Layers)** | **`3,510 MiB`** | **`2,025 MiB` (`-1,485 MiB`)** | **`2,745 MiB` (`-765 MiB`)** |
| Prefill Per-Layer Staging (`m.stage`) | `0 MiB` | **`0 MiB`** | **`0 MiB`** |
| Driver & Fragmentation Reserve (`vram-reserve-mib`) | `450 MiB` | **`450 MiB`** | `450 MiB` |
| **Remaining VRAM for VMM-Segmented `ExpertCache`** | **`~4,524 MiB`** | **`~6,009 MiB`** | **`~5,289 MiB`** |
| Surviving Hot VRAM Slots — **`GSQ-RCO-IQ3_XXS`** (`~1.035 MiB/slot`) | `4,480` slots (`43.8%`) | **`~5,805` slots (`56.7%`)** | `~5,110` slots (`49.9%`) |
| Surviving Hot VRAM Slots — **`UD-IQ4_XS`** (`~1.561 MiB/slot`) | `2,935` slots (`28.7%`) | **`~3,849` slots (`37.6%`)** | `~3,388` slots (`33.1%`) |
| Surviving Hot VRAM Slots — **`UD-Q5_K_XL`** (`~2.107 MiB/slot`) | `2,190` slots (`21.4%`) | **`~2,852` slots (`27.9%`)** | `~2,510` slots (`24.5%`) |

### 4.2 64 GB DDR5-6000 System RAM Ledger (`--ple-io direct --ple-row-cache 4194304`)

Because `session_init` allocates `KvHostPools` (`5.625 GiB` via `cudaHostAllocMapped`) **before** `cache_size.cpp` queries `host_available_memory()` (`MemAvailable`) to size the `FileExpertSource` RAM complement, there is zero double-counting and **zero SSD expert spill (`0.0 MB` file reads)** across all three packs:

| DDR5 Component | `GSQ-RCO-IQ3_XXS` (`gsq-1m`) | `UD-IQ4_XS` (`iq4-1m`) | `UD-Q5_K_XL` (`q5-1m`) |
| :--- | ---: | ---: | ---: |
| OS + Arch Linux Desktop + Python Server Overhead | `~4.5 GiB` | `~4.5 GiB` | `~4.5 GiB` |
| Mapped Pinned `1M NVFP4` `KvHostPools` (`10 × 262,144 × 2,304 B`) | **`5.625 GiB`** | **`5.625 GiB`** | **`5.625 GiB`** |
| Bounded Direct `Q8_0` Engram/PLE Row Cache (`4,194,304` rows) | `0.54 GiB` | `0.54 GiB` | `0.54 GiB` |
| Cold MoE Expert Complement in DDR5 (`10,240 - VRAM_slots`) | **`~4.6 GiB`** | **`~10.0 GiB`** | **`~15.6 GiB`** |
| Checkpoint + In-RAM Conversation Cache (`checkpoint + conv-cache`) | `~7.0 GiB` cap | `~10.0 GiB` cap | `~8.0 GiB` cap |
| **Steady-State Free / Reclaimable DDR5 (`MemAvailable`)** | **`~41.7 GiB` (`> 36 GiB` w/ cache)** | **`~36.3 GiB` (`> 30 GiB` w/ cache)** | **`~30.7 GiB` (`> 25 GiB` w/ cache)** |
| **Cold Expert SSD Spill (`FileExpertSource` file reads)** | **`0.0 GiB`** | **`0.0 GiB`** | **`0.0 GiB`** |

## 5. Preset Matrix & Repository Layout (`12` JSON Configs + `27` Plain-Text Patches)

All nine existing presets (`qwen4-{gsq,iq4,q5}-{256k,512k,dual}.json`) are preserved byte-for-byte. Three new `1M` presets and corresponding `run-qwen4.sh` modes are added:

| Mode (`./run-qwen4.sh <MODE>`) | Config File | Context / Hot KV | KV + Indexer | Primary Workload |
| :--- | :--- | :---: | :---: | :--- |
| `gsq-1m` / `iq3-1m` | `configs/qwen4-gsq-1m.json` | `1,048,576` / `128K` | `nvfp4` + `fp32` | Highest-speed `1M` whole-repo / multi-book analysis (`~5,805` hot VRAM slots) |
| `iq4-1m` / `1m` | `configs/qwen4-iq4-1m.json` | `1,048,576` / `128K` | `nvfp4` + `fp32` | Default `1M` Coding Agent (`~3,849` hot VRAM slots, `+914` slots vs `iq4-512k`) |
| `q5-1m` | `configs/qwen4-q5-1m.json` | `1,048,576` / `128K` | `nvfp4` + `fp32` | Highest-precision 5-bit `1M` deep research (`~2,852` hot VRAM slots, `0` SSD spill) |
| `{gsq,iq4,q5}-1m-256k` | CLI overlay on `*-1m.json` | `1,048,576` / `256K` | `nvfp4` + `fp32` | Wide `256K` hot VRAM window (`--kv-resident 262144`) for ultra-dense cross-file synthesis |
| `{gsq,iq4,q5}-1m-fp8` | CLI overlay on `*-1m.json` | `1,048,576` / `128K` | `nvfp4` + `fp8` | Maximum VRAM slot density diagnostic (`1,125 MiB` total QSA VRAM at `1M`) |

**Plain-Text Patch Archive (`patch/0001..0027`, `0` `.tgz` tarballs)**:
- `patch/0026-feat-qwen4exp-serve-sampler-harden-1M-streamed-KV-SL.patch`
- `patch/0027-perf-qwen4exp-prefill-stream-QSA-prefill-directly-th.patch`

Both patches replay cleanly with `0-byte` diff on top of `patch/0001..0025` from upstream anchor `620095845f86`.

## 6. Workstation Verification & Acceptance Gates (`tests/test-iter17.sh`)

1. **Stage 0 (Config & Patch Hygiene)**: All 12 v2 JSON configs pass `serve.config.model_settings` & `check_engine_flags`; all 27 plain-text patches (`0001..0027`) verified with zero `.tgz` archives.
2. **Stage 1 (Bitwise CUDA & Layout Parity)**:
   - `kv_stream_parity` (`run_prefill_stream` across `G=8` and `G=12`, `INT8`/`FP16`/`Q4_0`/`NVFP4`, unaligned chunks, `T > kv_resident`): `0` bitwise mismatches vs full-resident pools.
   - `prefill_layout_test` (`nvfp4`, `mixed`, `kquant`, `q2`): `0` failures across `kv_mode = 0` and `kv_mode = 1` with `0 B` `m.stage`.
   - `sampler_parity --selftest / --split / --drawn`, `iq_parity`, `q5_projection_parity`, `expert_cache_segmented_test`, `conversation_snapshot_test`, and `cuobjdump` `sm_89` stack-frame audit (`<= 384 B`).
3. **Stage 2 (`basalt-bench`, `seed=42, rd=0.0`)**:
   - `v17` `512K` matches or improves prefill tok/s vs `v16` `512K` (`thin_kernel` `64x64` narrow GEMM).
   - `v17` `1M` (`--kv-resident 131072`) incurs zero prefill/decode regression within `[0, 128K]` while booting with `+660..+1,325` more hot VRAM expert slots than `512K` full-resident.
4. **Stage 3 (Live `1M` Server Lifecycle)**:
   - `gsq-1m`, `iq4-1m`, and `q5-1m` boot cleanly at `n_ctx = 1,048,576` with `0.0 MB` SSD expert file reads, pass `POST /v1/vram` live segment resize and `POST /v1/trim`, pass `--idle-sleep 4` `SLEEP` → `WAKE` round-trip (`is_sleeping: true` → wake + exact token recall), and reload `512K` `.bcs` snapshots directly inside a `1M` streamed session.
5. **Stage 4 (Progressive `1M` Multi-Needle & Follow-Up TTFT)**:
   - `64K → 256K → 512K → 768K → 990K` (`1,013,760` tokens) 3-needle retrieval (`15/15` exact SHA-256 sentinels across 10%/50%/90% depths), zero `OVERFLOW` warnings in `KV streaming`, and `< 150 MiB` incremental PCIe K/V RAM reads on the `990K` multi-turn follow-up turn.
