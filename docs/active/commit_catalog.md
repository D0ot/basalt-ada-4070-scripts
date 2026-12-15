# Basalt-Ada 内层引擎提交栈子系统目录（`#0001..#0078`）

> 本文件由 `./scripts/sync-iter.py --sync` 直接从内层 `Basalt-Ada` Git 线性提交历史（上游锚点 `KurrynDev13/Basalt-Ada@620095845f86..HEAD`）生成；外层已彻底移除 `patch/` 目录，严禁手工编辑。

## 1. 按子系统分组速查（Agent 改码前先查冲突域）

| 子系统域 | 提交数量 | 涉及序号 |
| :--- | :---: | :--- |
| **DFlash2 / MTP 无损投机解码** | 4 | `0009`, `0012`, `0033`, `0036` |
| **MoE 专家路由 / 融合预填充与解码** | 12 | `0002`, `0007`, `0008`, `0013`, `0029`, `0043`, `0049`, `0055`, `0056`, `0058`, `0060`, `0068` |
| **QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE** | 16 | `0003`, `0011`, `0018`, `0019`, `0020`, `0023`, `0027`, `0028`, `0030`, `0031`, `0048`, `0050`, `0051`, `0063`, `0065`, `0074` |
| **工具链 / 转换器 / Agent 规范与硬件门禁** | 19 | `0001`, `0017`, `0040`, `0052`, `0053`, `0054`, `0059`, `0061`, `0062`, `0064`, `0066`, `0069`, `0071`, `0072`, `0073`, `0075`, `0076`, `0077`, `0078` |
| **持久化服务 / 共享 PLE / 弹性显存与会话快照** | 15 | `0006`, `0015`, `0016`, `0021`, `0024`, `0026`, `0032`, `0035`, `0041`, `0042`, `0044`, `0045`, `0046`, `0047`, `0070` |
| **稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头** | 12 | `0004`, `0005`, `0010`, `0014`, `0022`, `0025`, `0034`, `0037`, `0038`, `0039`, `0057`, `0067` |

## 2. 全栈线性提交序列明细（共 78 笔细粒度自包含提交）

| 序号 | 内层 Commit | 子系统域 | 改动文件数 | 主题摘要（Conventional Commits） |
| :---: | :---: | :--- | :---: | :--- |
| `0001` | `a64beaa0d7e9` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 2 | fix(sm_89, gguf): guard sm_90 cluster tests on Ada and add IQ1_M type name |
| `0002` | `3b32ebb4b45b` | MoE 专家路由 / 融合预填充与解码 | 34 | feat(qwen4exp, convert): support GSQ-RCO mixed i-quant DEC_MOE, IQ1_M gu2, BF16 dense, and PLE sidecar |
| `0003` | `1a71bdc08505` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 19 | perf(qwen4exp): G=8 QSA decode, shared QSA page table, 256-CTA router, and zero-spill GDN |
| `0004` | `8f3c4bb62659` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 8 | perf(qwen4exp): tiled bank-conflict-free cold-L2 hc8 down/up and Half-0 inline q8_1 fusion |
| `0005` | `e73c087502d3` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 30 | perf(qwen4exp): 2048-dim DFlash2 Listed Q6_K/q80p heads, BF16 tail fusion, and async KV commit |
| `0006` | `93dd04ab66a9` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 13 | feat(serve): value-based conversation eviction, split checkpoint hold, and thinking tool-call guard |
| `0007` | `26bda90c33a5` | MoE 专家路由 / 融合预填充与解码 | 2 | perf(qwen4exp): single-CTA multi-warp router top-k and 2048-dim wide GDN mid_chain |
| `0008` | `5ddf5a54b4d0` | MoE 专家路由 / 融合预填充与解码 | 3 | perf(kernels, qwen4exp): unlock 32-row sub8 Down kernel, hb=16 shared hq, and IQ3_S shared LUT for n_ff=512 |
| `0009` | `859cd52238de` | DFlash2 / MTP 无损投机解码 | 4 | perf(qwen4exp): multi-width DFlash2 head CUDA graphs and adaptive 4/7-column Listed head gating |
| `0010` | `2ea196f4559f` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 6 | perf(qwen4exp): fuse Half-1 FFN inline IEEE q8_1 quantization and unlock 40-layer dec_moe_glue on NE=256 |
| `0011` | `8bec11f02581` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 4 | fix(qwen4exp): propagate native 1M orig_ctx, hoist build_rope_table pow, and drop unread RoPE table |
| `0012` | `e818b9624c07` | DFlash2 / MTP 无损投机解码 | 4 | perf(dflash2): capture monolithic multi-width draft CUDA graphs with causal B_eff slicing |
| `0013` | `72dd9319b680` | MoE 专家路由 / 融合预填充与解码 | 6 | perf(shared-expert): fuse verify gate scale into combine and support opt-in dense_tc routing |
| `0014` | `6c699672583d` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 4 | perf(dense-tc): unlock sm_89 occ>=2 cp.async XR whole-tile path, IQ3_S, IQ4_NL, and mask 63 |
| `0015` | `45fd3ac949be` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 4 | perf(moe,serve): preload narrow-window gu2/sub8 weights, cap sub8 CTAs, and adapt dual-slot MTP cutoff |
| `0016` | `78c44c8b5fac` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 12 | feat(qwen4exp,serve): add --ple-model shared Engram table, 4M row cache, and snapshot isolation |
| `0017` | `2afc12bc0702` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 8 | fix(qwen4exp,serve,convert): support shard-2 --ple-model GGUF, canonicalize self-aliases, and add --no-ple |
| `0018` | `1daf48ba51d5` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 52 | feat(qwen4exp): add native unrotated NVFP4 KV cache and FP8 E4M3 QSA indexer keys |
| `0019` | `cfeb28e5304c` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 1 | perf(qsa): pipeline NVFP4 prompt_attn_warp_kernel with cp.async double buffering |
| `0020` | `e23286199fa8` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 14 | test(qwen4exp): expand QSA, MoE, dense_tc, and MMQ parity suites to G=8 (Qwen4-35B-A3B) and G=12 |
| `0021` | `7bc931c43c3f` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 2 | fix(serve): advance emit_a with a in multi-row teacher-forced ppl decode_loop |
| `0022` | `a2e2394d6adb` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 29 | perf(kernels,qwen4exp): unlock sm_89 hc_fused_a3b, in-place split GDN, shared solo graphs, and Q5_K DM tail |
| `0023` | `3b37e8538861` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 11 | feat(qwen4exp): unlock unrotated NVFP4 multi-slot batch windows and QSA segment chain |
| `0024` | `5423e215253b` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 49 | perf(serve,cpu): port async TTFT expert loan return, nth_element swap ranker, TRIM, and Bundle A1 |
| `0025` | `ce1740a01f85` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 11 | fix(qwen4exp,cmake): fix C++20 gdn goto, nvfp4 seg kv_rot, hc_fused_a3b stack/SM-gate, and moe_fused stack audit |
| `0026` | `c80fb9d25e2f` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 9 | feat(qwen4exp,serve,sampler): harden 1M streamed KV SLEEP segmentation, format-exact counters, and sampler/Q5_0 fixes |
| `0027` | `d85b6d816ce5` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 7 | perf(qwen4exp,prefill): stream QSA prefill directly through Clock-Sweep VRAM slots and port 64x64 thin prefill GEMM |
| `0028` | `8c3be7019bc2` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 10 | perf(qsa,prefill): add single-pass BF16 MMA prompt indexer scorer, reach-sized select window, and all-depth partitioned radix top-k |
| `0029` | `d514fbbd181c` | MoE 专家路由 / 融合预填充与解码 | 11 | perf(qwen4exp,prefill): unlock 2048x512 v2 IQ2/IQ3 fused MoE prefill, in-place pointer-table MMQ, and 64K cvec grid |
| `0030` | `fdf46d1c0ad2` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 1 | fix(qsa,tests): validate BF16 prompt scorer against BF16-rounded double reference and FP32 RMS |
| `0031` | `bf662406631b` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 2 | fix(qsa,mmq): eliminate sm_89 stack spills in block_scores_bf16_kernel and point_group_kernel |
| `0032` | `ee303709d516` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 3 | fix(serve): defer adapt_fast during async loan return and add BASALT_ASYNC_LOAN_RETURN toggle |
| `0033` | `cc77873ddbe7` | DFlash2 / MTP 无损投机解码 | 7 | perf(dflash2,qwen4exp): add multi-store dual-slot 16-row batched DFlash2 drafting and batch<=2 auto selection |
| `0034` | `b4a1c2b10f3f` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 26 | perf(verify,qwen4exp): isolate 16-row segmented batch verifier with zero-stack 2-beat host slicing |
| `0035` | `b3f7eaa0bcda` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 12 | perf(serve,qwen4exp): wire dual-slot 16-row DFlash2 concurrent decoding and per-slot DraftPolicy lifecycle |
| `0036` | `c60f47a2b09c` | DFlash2 / MTP 无损投机解码 | 7 | fix(dflash2,serve,verify): isolate DFlash2 draft_stream, guard ov_active capture, fix multi-slot DraftPolicy, and pre-warm 1..16 batch graphs |
| `0037` | `b5a88fd906e2` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 2 | perf(kernels,dense_tc): native single-beat 16-col sm_89 MMA kernels for dense_tc and dense_tc_pair |
| `0038` | `ed698184d1fc` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 6 | perf(kernels,q6k_head): native single-beat 16-col q6k_vhead and q6k_head_mmvq with zero solo arena delta |
| `0039` | `314fcfeb8b57` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 8 | perf(kernels,hc8_gr,bf16): native single-beat 16-row hc8_gr, fused_gr, and bf16_mmvf_multi |
| `0040` | `491bcf08aa09` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 5 | fix(kernels,cmake): eliminate sm_89 stack spills, fix gr_parity linkage, and optimize 16-row hc8_gr, bf16_mmvf, and dense_tc |
| `0041` | `ca2f2da0eff6` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 17 | fix(qwen4exp,serve,kernels): fix folded admit_draft, /v1/trim dual spill, idle dual loan return, and QSA/sampler regressions |
| `0042` | `f3686c57f52c` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 4 | fix(serve): flush ConversationStore writer before trim_ram on /v1/trim |
| `0043` | `4467e8c5e38c` | MoE 专家路由 / 融合预填充与解码 | 22 | chore(cuda): silence sm_89 nvcc, ptxas, and gcc-15 build warnings |
| `0044` | `18e9069ecac7` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 16 | fix(qwen4exp,serve,spec): inherit calibrated DraftPolicy costs, cap 1M sel_win in L2, and harden spill/loop guards |
| `0045` | `0f10519a5d11` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 11 | fix(serve,cache): wire qwen4exp value eviction, unify slot budget, and guard lent restore |
| `0046` | `132dd01aff22` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 11 | fix(serve): propagate think_open across service/responses/logprobs and expand config paths |
| `0047` | `d2f87e9175fb` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 12 | fix(qwen4exp,dflash2,serve): fix df2_dyn_head prob tracking, slot MTP RAII, and kernel safety guards |
| `0048` | `5f3d6a5d560c` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 24 | fix(qwen4exp,qsa,rope): align 1M RoPE precision, fix idx_fp8 NaN/auto policy, and bias NVFP4 V scale |
| `0049` | `70a158f55c85` | MoE 专家路由 / 融合预填充与解码 | 8 | perf(qwen4exp,moe,router): wire dm_down_item KC preload, fix route_warps bounds, and 16-row router |
| `0050` | `3353d9974eea` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 15 | perf(qwen4exp,sm_89): unlock BF16/FP16 FP32-acc MMA for decode/verify QSA and BF16 projections |
| `0051` | `f8bd51977f4c` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 20 | refactor,test(qwen4exp): clean up 122B hardcodings and close parity & PLE test blind spots |
| `0052` | `4066fa187ef8` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 31 | fix,test(qwen4exp,platform,tools): fix static gates, CMake linkage, and 16-row operator parity gaps |
| `0053` | `e8c394422a3c` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 20 | refactor,fix,test(qwen4exp,tools,serve): sink active_geometry to kernels, harden pack/scorer checks, and fix answer_now race |
| `0054` | `cc8ebcaab528` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 4 | fix(convert,qwen4exp): merge mtp dense conversion records, drop dead IQ3_S guards, and align q80_vhead comments |
| `0055` | `c5728a7ec486` | MoE 专家路由 / 融合预填充与解码 | 2 | fix(qwen4exp): slice T>8 verify reference in dec_gdn_parity and guard kDmMaxEnt in dec_moe_parity |
| `0056` | `e4a35da927d4` | MoE 专家路由 / 融合预填充与解码 | 4 | fix(qwen4exp): skip mid_chain_parity with 77 on <sm_90 and guard split-shard up_exps |
| `0057` | `7b9d1b2bfb9c` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 1 | fix(qwen4exp): normalize near-zero dot products by max(1,\|ref\|) in q80_vhead_parity |
| `0058` | `483a7d59daed` | MoE 专家路由 / 融合预填充与解码 | 3 | fix(qwen4exp): reject empty MoE layer sets in dec_moe_parity and clarify verify bounds |
| `0059` | `4eed8a4ebcbc` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 50 | feat(platform,cli): unify latched BASALT_* env parsing, log active overrides, and add --version |
| `0060` | `9c8c44391ff2` | MoE 专家路由 / 融合预填充与解码 | 8 | feat(qwen4exp): decouple BASALT_DEC_MOE_GLUE and skip redundant dm_route q8_1 |
| `0061` | `dbb309db855b` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 19 | docs(cli,convert,models): sync CLI/converter help, header comments, check scripts, and v20 docs |
| `0062` | `dbc94bab26ce` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 5 | fix(qwen4exp,platform,tests): fix sm_89 capture lazy init, env warnings, and v20-fix3 tests |
| `0063` | `e607defe2296` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 8 | fix(qwen4exp,kernels): fix 256K FP32 block threshold, masked-page prompt attn softmax, and 16-row GDN verify |
| `0064` | `d5932584ff4a` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 9 | fix(platform,serve,convert): harden env parsing & DTC_TILE=auto, OutputParser inline calls, and verify_pack MTP checks |
| `0065` | `4937df9e1e04` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 12 | fix(kernels,qwen4exp): fix RoPE kTwoPiLo, BF16 split/MMA parity, dec_moe bounds, and NaN guards |
| `0066` | `1852cdc94ce1` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 15 | fix(serve,platform,cli): fix restore flag, thread_slot leak, vision/env parsing, and CLI version guards |
| `0067` | `06538416302a` | 稠密 Tensor Core / 超连接 hc8_gr / 16 列词表头 | 2 | fix(qwen4exp): handle heterogeneous per-token xq inside hc8_gr_read_multi |
| `0068` | `2caa98db54a6` | MoE 专家路由 / 融合预填充与解码 | 2 | fix(qwen4exp): validate dm_vram_kernel plans in O(1) including start[0] and gptr |
| `0069` | `2338a495ad01` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 3 | refactor(qwen4exp,platform): remove duplicate parse_qsa_prefill_fp32_threshold parser |
| `0070` | `b2fd265137bd` | 持久化服务 / 共享 PLE / 弹性显存与会话快照 | 4 | fix(serve,tests): reject float underflow in env.py and test multi-function parse_tool_call |
| `0071` | `8296d5000605` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 2 | docs(contributing): enforce fine-grained complete commits in AGENTS.md and CONTRIBUTING.md |
| `0072` | `13e3242b7641` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 3 | feat(device,sm_89): add gpu_unlock 2xTC BF16->FP32 throughput probe to basalt-device |
| `0073` | `a15369d65172` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 3 | fix(qwen4exp): track active geometry initialization state before layout checks |
| `0074` | `04ae41ba33ec` | QSA 稀疏注意力 / 流式 NVFP4 KV / 1M RoPE | 3 | perf(qwen4exp): derive QSA prefill score window from 2/3 of detected L2 cache |
| `0075` | `beb50e2e523f` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 2 | feat(tools): add Qwen4 5-tier quantization pack fastpath auditor |
| `0076` | `4e22a5167f6f` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 2 | docs(agents): add unlocked sm_89 2xTC gates and qwen4exp kernel invariants |
| `0077` | `f386c550ce58` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 2 | fix(device,sm_89): fail closed on --require-2x-tc and harden MMA probe cleanup |
| `0078` | `ee485a6da39a` | 工具链 / 转换器 / Agent 规范与硬件门禁 | 2 | fix(tools): guard missing MoE expert tensors and use live type counts in audit_pack_fastpaths |
