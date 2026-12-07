# Basalt-Ada GSQ-RCO (`IQ3_XXS` + `INT8/Q8_0` Engram) 模型打包与审计报告

- **生成时间**：`2026-12-07T09:13:04+08:00`
- **执行主体 (`runner`)**：`agent` | **模式**：`正式打包 + 全量回读校验`
- **双仓版本**：scripts `iter/v10-gsq@0e5185dba39f` | Basalt-Ada `iter/v10-gsq@d47fd61fde66`
- **综合审计结论**：**PASS（全部不变量通过）**

## 1. 关键不变量审计表（Audit Invariants）

| 编号 | 审计项 | 状态 | 实测详情 |
| :---: | :--- | :---: | :--- |
| `INV-1` | GSQ-RCO 主干几何与 DEC_MOE 专家配对完备性 | **PASS** | `arch=qwen4exp, trunk_layers=40, expert_layers=40 all supported by sm_89 DEC_MOE` |
| `INV-2` | QSA BF16 K/V 投影与 Q6_K 输出头识别 | **PASS** | `output.weight=Q6_K, token_embd.weight=BF16, QSA BF16 K/V layers=10/10` |
| `INV-3` | INT8 (Q8_0) Engram / PLE 词表几何与完整性 | **PASS** | `type=Q8_0, shape=[128, 160003584], bytes=21760487424 (20.266 GiB)` |
| `INV-4` | Base .basalt 词表一致性与 DFlash2 源节完备性 | **PASS** | `vocab_match=True, dflash2=True, draft_vocab=engine default BPE+special+ctx fallback (42,304 rows)` |
| `INV-5` | 输出 .basalt 全部 Section 2 MiB 对齐与 Header SHA-256 自洽 | **PASS** | `sections=17, all_2mib_aligned=True, total_gib=38.029` |
| `INV-6` | Q8_0 Engram 未被 --sections-from 覆盖且字节级落盘一致 | **PASS** | `meta.tensors['per_layer_token_embd.weight']={'type': 'Q8_0', 'type_id': 8, 'shape': [128, 160003584], 'bytes': 21760487424, 'offset': 2931802112}` |
| `INV-7` | DFlash2 草稿器、vision/mmproj 与 hc8 8-bit 超连接表就位 | **PASS** | `dflash2_in_pack=True, vision_mmproj=True, hc8_entries=250, conversions={'F32->BF16': 80, 'Q8_0->BF16': 240, 'BF16->F16': 1} (max_abs_err=0.015625)` |
| `INV-8` | convert.py --verify 全量源张量与 Section 密码学回读校验 | **PASS** | `exit_code=0, duration=44s` |

## 2. 输入源权重指纹（只读未修改）

| 角色 | 文件名 | 大小 (GiB) | 首尾 64 MiB + 长度 SHA-256 指纹 |
| :--- | :--- | ---: | :--- |
| 主干 GGUF (`--gguf`) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `14.471` | `e8d15a0905dd265d1e2e3a62543bc55fac7e1cdfbb340027c6b316d903e619dc` |
| Engram 词表 (`--engram`) | `Qwen4-35B-A3B-ngram-Q8_0.gguf` | `20.266` | `916048d95ac227543c950e369b0126f9fe21fb5b95ff6c4a2d5e35dd87edbd5b` |
| 视觉投影器 (`--mmproj`) | `mmproj-Qwen4-35B-A3B-BF16.gguf` | `0.841` | `f5727b4dded7c96c5816428ce0119c9f35df3076c22002de5b1f9a66fffc059f` |
| 草稿源 (`--sections-from`) | `Qwen4-35B-A3B-UD-IQ4_XS.basalt` | `31.201` | `59798fb6170a23fbd1dd1f3435905b0b41c8f644e435164795899e9d327fd54c` |

## 3. 输出 `.basalt` Section 布局与 SHA-256 清单

- **输出路径**：`/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`（`38.029 GiB`，模型名 `Qwen4 35B A3B GSQ-RCO`）
- **构建耗时**：`117 s` | **`--verify` 回读耗时**：`44 s`（退出码 `0`）
- **`--compat-bf16` 转换统计**：`{"F32->BF16": 80, "Q8_0->BF16": 240, "BF16->F16": 1}`（最大绝对误差 `0.015625`）

| Section 名称 | 偏移量 (Bytes) | 大小 (MiB) | 2 MiB 对齐 | Header SHA-256 |
| :--- | ---: | ---: | :---: | :--- |
| `tokenizer/chat_template.jinja` | `2097152` | `0.01` | `YES` | `fa5c7fb06ab489f8...` |
| `tokenizer/merges.txt` | `4194304` | `3.20` | `YES` | `4ba698529766c7a2...` |
| `tokenizer/token_type.json` | `8388608` | `0.71` | `YES` | `4b6efcb161206684...` |
| `tokenizer/tokenizer.json` | `10485760` | `0.00` | `YES` | `8579a4c1b35f3bba...` |
| `tokenizer/vocab.json` | `12582912` | `5.47` | `YES` | `4ba64f0332abcfb0...` |
| `dense` | `18874368` | `1782.15` | `YES` | `91a03984bc98782a...` |
| `dense.index` | `1889533952` | `0.08` | `YES` | `91cfe5d65fa10d93...` |
| `experts` | `1891631104` | `11548.00` | `YES` | `9fa4381385c53adb...` |
| `experts.layout` | `14000586752` | `0.00` | `YES` | `f3d59ddf0059bf19...` |
| `gguf` | `14002683904` | `23548.40` | `YES` | `e2a822048551ddfc...` |
| `mtp/dense` | `38696648704` | `65.91` | `YES` | `7d2a895e9d96f549...` |
| `mtp/dense.index` | `38765854720` | `0.00` | `YES` | `6d7f0f4a1a326a4b...` |
| `mtp/experts` | `38767951872` | `216.00` | `YES` | `1687f05f695e2895...` |
| `dflash2/data` | `38994444288` | `514.88` | `YES` | `e914eb40f680d0f4...` |
| `hc8` | `39535509504` | `359.76` | `YES` | `b5427f63fa4c4e49...` |
| `vision/mmproj` | `39921385472` | `861.00` | `YES` | `93d26db1c905ea7f...` |
| `meta` | `40825257984` | `7.81` | `YES` | `5a2b59f12e8fce5b...` |

