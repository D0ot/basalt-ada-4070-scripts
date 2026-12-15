# 从零读懂 Qwen4-35B-A3B 与 Basalt-Ada 无损推理优化：纯小白到 CUDA 源码精读指南

本指南面向**完全没有深度学习、Transformer 或 CUDA 基础**的读者，从“文字如何变成一排数字”讲起，一步步串联起**标准 Transformer 原理、现代显卡推理的内存墙物理账本、`Qwen4-35B-A3B` 的五大前沿架构改造、上游 `Basalt-Ada` 异构推理引擎设计**，直到彻底看懂本仓库从早期线性实验一路收敛至 **`iter/v20` (`v20-fix-test` / `v20-fix3`) 的 58 枚正交主题补丁栈（`patch/0001..0058`）**，是如何把单张 RTX 4070 12 GB 的 100% 严格无损吞吐从最初的 `132 tok/s` 一路推上**单流 `529.2 tok/s`、双流并发 `652.4 / 720.1 tok/s` 与 `1M`（`1,048,576`）双层流式长上下文**的。

## 0. 开篇破壁：把高频黑话翻译成大白话

在阅读任何论文或源码前，先把下面 8 个最常碰到的概念对应到你手头这台工作站（**RTX 4070 12 GB + Ryzen 9 9950X + 64 GB DDR5 + PCIe 4.0 NVMe**）的物理现实上：

| 常见术语 | 一句话大白话直觉 | 在本机 RTX 4070 推理中的真实含义 | 
| ----- | ----- | ----- | 
| **Token（词元）** | 模型不直接认汉字或英文单词，而是用词表把文本切成常见词块并编上号（约 15 万至 25 万个编号） | 一段 11,000 词的 C++20 代码加提示词，切出来大约是 `13,800` 个整数编号 | 
| **Embedding（词嵌入向量）** | 给每个词元编号分配一串固定长度的小数坐标，意思相近的词在高维空间里离得近 | 在 `Qwen4-35B-A3B` 中，每个词的主干特征长度是 **`n_embd = 2048`** 个浮点数 | 
| **权重矩阵与线性投影** | 神经网络的“知识”就是一张张巨大的数字表格；用输入向量乘以表格（矩阵乘法），就把特征变换到了新空间 | 模型所谓的“35B 参数”，就是约 350 亿个训练好的表格数字 | 
| **Prefill vs Decode** | Prefill（预填充）是一口气并行读完整个输入长文；Decode（解码）是一个词接一个词往外蹦 | Prefill 能把几千个词打包做大矩阵乘法（本机达 `5,252 tok/s`）；Decode 每次只算寥寥几个词，极易卡在搬运权重上 | 
| **KV Cache（键值缓存）** | 蹦第 1001 个词时，把前 1000 个词算过的中间检索笔记存下来复用，免得把前文从头重算一遍 | 上下文拉到 `256K` 时这份笔记体积很大，因此生产配置用 `--kv int8` 将其压缩一半存进显存 | 
| **Dense vs MoE** | Dense（稠密模型）每蹦一个词都要动用全部参数；MoE（混合专家）像医院分诊，每层从几百个专科小网络里只挑几个对口的出诊 | `Qwen4-35B-A3B` 总参数 35B，但每个词只激活 `8 + 1` 个小专家，实际计算量仅约 **3B**（即 `A3B`） | 
| **量化（Quantization）** | 原始权重用 16 位小数（`BF16`，每参数 2 字节）存储太占地方，按每 32 或 256 个数一组共享缩放比例，压成 4 位或 5 位整数 | `UD-IQ4_XS` 约 4.3 bit/参数（主包 `19.11 GiB`），`UD-Q5_K_XL` 约 5.5 bit/参数（主包 `25.93 GiB`） | 
| **SM / CTA / Warp / 共享内存** | 显卡里有多个车间（4070 有 **46 个 SM**）；任务切成线程块（**CTA**）派给车间；每 **32 个线程组成一个 Warp** 齐步走；车间内配有一块超快小黑板（**Shared Memory**，最大 `99 KiB`） | 算子写得快不快，就看 46 个 SM 分活均不均匀、32 个线程读显存是不是排成连续一排（合并访存），以及有没有用好车间小黑板 | 

## 1. 第一篇：从零看懂标准 Transformer（基准坐标系）

所有现代大模型都是从经典 Decoder-only Transformer（如 GPT 系列）演化而来的。先花 10 分钟建立这个“基准模型”的全貌，后面看 Qwen4 的改动就会一目了然。

### 1.1 自回归生成的本质：下一个词概率预测机

大语言模型做的事情在数学上极其纯粹：给定前面的词元序列 $t_1, t_2, \dots, t_k$，经过 $L$ 层结构相同的神经网络块加工后，输出词表里全部 $V$ 个候选词作为“下一个词 $t_{k+1}$”的概率分布，从中采样出一个词，拼回末尾，再循环预测 $t_{k+2}$。

```
flowchart LR
    T["输入词元编号 (t₁..tₖ)"] --> E["词嵌入查表 (2048维向量)"]
    E --> B["堆叠 L 层 Transformer Block"]
    B --> N["最终归一化 (RMSNorm)"]
    N --> H["词表头投影 (LM Head)"]
    H --> S["采样下一个词 (tₖ₊₁)"]

```

### 1.2 标准 Transformer 一层里面有什么？

每一层标准 Transformer 只干两件事——**“跨词交流信息（Self-Attention）”**与**“单羽独立深加工（FFN）”**，并用一条残差高速公路（Residual Stream）把它们串起来：

1. **残差连接与前置归一化（Pre-RMSNorm）**：
   主干向量 $x$ 像一条主传送带从第 1 层一直通到最后一层。每进一个子模块前，先做一次均方根归一化 $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot w_{\text{norm}}$ 控制数值幅度，算完的结果**直接加回主传送带**：
   

   $$
   x \leftarrow x + \text{SubLayer}(\text{RMSNorm}(x))
   $$

2. **多头自注意力（Multi-Head Self-Attention）与 GQA**：
   单独一个词（比如代词 `it` 或代码里的变量 `ptr`）不知道自己指代前文哪个实体。自注意力为每个位置算出三个向量：

   * **Query（**$Q$**，当前词想找什么特征）**

   * **Key（**$K$**，历史每个词身上的标签）**

   * **Value（**$V$**，历史每个词实际携带的内容）**

   用当前词的 $Q$ 去和前面所有词的 $K$ 做点积打分，除以 $\sqrt{d_k}$ 后做 $\text{softmax}$ 归一化成总和为 $1$ 的注意力权重，再对历史 $V$ 加权求和：
   

   $$
   \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
   $$

   
   为了让模型记住词与词的先后距离，在算点积前会对 $Q$ 和 $K$ 施加**旋转位置编码（RoPE）**——相当于按位置角度拨动二维指针，两个词相隔多远，夹角就差多少。而在现代模型中，常让多个 $Q$ 头共享同一组 $K, V$ 头（称为 **GQA，分组查询注意力**），能把显存里的 KV Cache 体积砍掉数倍而几乎不伤智力。

3. **SwiGLU 前馈神经网络（FFN / MLP）**：
   注意力层帮当前词收集完上下文信息后，FFN 负责对当前词单独做非线性特征提取：
   

   $$
   \text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}, \quad \text{其中 } \text{SiLU}(z) = \frac{z}{1 + e^{-z}}
   $$

## 2. 第二篇：推理硬件物理账本（为什么显卡算力过剩却还是嫌慢？）

理解所有推理优化的唯一钥匙，是算清楚计算量（FLOPs）**与**数据搬运量（Bytes）的比值：

* 你的 **RTX 4070** 拥有极强的张量算力（硬件解锁双倍 `BF16/FP16 -> FP32` 累加后 200W 稳态达 `89.82 TFLOPS`），但显存容量是 **`12 GB`**，默认频率有效带宽约 `493 GB/s`（`11,901 MHz` 下实测上限约 **`548 GB/s`**）；

* 主机 **64 GB DDR5-6000** 双通道内存实测读取带宽约为 **`76.6 GB/s`**（约为显存的 $\frac{1}{6.4}$）；

* 主槽 **PCIe 4.0 x16** 实测传输带宽为 **`26.8 GB/s`**，而主板第 2 条芯片组插槽 **PCIe 4.0 x4** 带宽约为 **`7 GB/s`**。

这就引出了大模型推理最核心的物理现象——**解码期的显存带宽墙（Memory-Bandwidth Bound）**：

1. **为什么单步解码完全卡在带宽上？**
   假设模型每生成一个词需要读取 $2 \text{ GiB}$ 激活权重。哪怕显卡算得再快（0 秒算完），光把这 $2 \text{ GiB}$ 数据从 `493 GB/s` 的显存里读出来一遍，物理保底时间也要 $\frac{2 \text{ GiB}}{493 \text{ GB/s}} \approx 4.1 \text{ ms}$。算力有九成以上都在干等显存喂数据！

2. **为什么同样是 30B 级模型，单张 4070 跑 35B MoE 飞快，跑 27B Dense 却会卡死？**

   * **`Qwen4-35B-A3B`（稀疏 MoE）**：总包虽有 `19.11 GiB`（IQ4），但每层 256 个专家里最常用的高频专家高度集中。`Basalt-Ada` 把最热的 `4,941` 个专家（`7.88 GiB`）常驻显存，命中率高达 `92% ~ 95%`；每个词只激活约 `1.8 GiB` 权重，极少数未命中的冷专家切片交给 16 核 Ryzen 9950X 在 DDR5 内存里顺手算完，PCIe 几乎不堵车。

   * **`27B Dense`（稠密模型）**：4-bit 权重约 `15 GiB`，单张 12 GB 显卡塞满后必有约 `5 GiB` 稠密层溢到内存里。而 Dense 模型**每生成一个词都必须把这 `5 GiB` 内存权重完整读算一遍**——光内存读取就要耗掉 $\frac{5 \text{ GiB}}{76.6 \text{ GB/s}} \approx 65 \text{ ms}$，单步速度直接跌到 `11 ~ 13 tok/s`。一旦换成**双 RTX 4070（合计 `24 GB` 显存）做层切分（Layer Split）**，全部 `15 GiB` 权重 100% 住进 `493 GB/s` 显存，单步耗时立降到 `~33 ms`，配合投机解码更是能获得 **`3x ~ 5x`** 的质变加速。

## 3. 第三篇：拆解 `Qwen4-35B-A3B`（`qwen4exp`）的五大架构革新

打开本地 `Basalt-Ada/src/models/qwen4exp/meta.hpp` 与 `include/basalt/models/qwen4exp/decode/layout.hpp`，可以看到 `Qwen4-35B-A3B` 的精确几何契约：`n_embd = 2048`、`n_layers = 40`。相比第 1 篇的标准 GPT，它做了五项脱胎换骨的升级：

```
flowchart TB
    R0["4流残差轨道 R (4 × 2048 = 8192 维)"] --> GR1["超连接前置读取 gr_read (8192 → 256 → 2048)"]
    GR1 --> MIX["序列混合层: 30层 GDN 线性递推 或 10层 QSA 全注意力"]
    MIX --> GW1["延迟门控注入 + 第二次超连接读取 gr_read"]
    GW1 --> FORK["主流: 256选Top-8 路由专家 MoE | 侧流: 1个门控共享专家"]
    FORK --> PLE["叠加 PLE 逐层外部词表特征 + 超连接写回 gr_write"]
    PLE --> NEXT["进入下一层 (共 40 层) → 词表头 + DFlash2 5层投机验证"]

```

### 3.1 升级一：4 流门控超连接（Hyper-Connections，`hc = 4, hc_lr = 256`）

标准 Transformer 只有 1 条 `2048` 维残差流，层数深了容易出现“浅层特征被深层覆盖”的跷跷板效应。Qwen4（源自论文 [Hyper-Connections](https://arxiv.org/abs/2409.19606)）把主干残差扩成了 **4 条并行的 `2048` 维车道（合计 `8192` 维状态** $R$**）**，但子模块内部依然只算 `2048` 维：

1. **进子模块前（`gr_read`）**：先把 4 条车道各自做 RMSNorm 得到 $x_n \in \mathbb{R}^{8192}$，通过低秩下投影矩阵 $W_{\text{down}} \in \mathbb{R}^{256 \times 8192}$ 压缩到 `256` 维瓶颈向量 $\text{lo} = \text{SiLU}((W_{\text{down}} x_n)/4)$，再经上投影 $W_{\text{up}} \in \mathbb{R}^{8192 \times 256}$ 生成逐元素门控，把 4 条车道动态加权融合成 1 条 `2048` 维向量 `mixed` 送入注意力或 MoE，同时顺手算出 4 个写回门控标量 `inject`。

2. **出子模块后（`gr_write`）**：子模块算出的 `2048` 维结果 `bo` 乘上 $2\,\sigma(\text{inject}_c / 4)$ 后分别写回 4 条车道（在实现上常把这一步延迟融合进**下一次 `gr_read` 的开头**，省掉一次 `8192` 维显存读写！）。全模型 40 层每层进 Attention 读一次、进 MoE 读一次，加上最终输出前读一次，**每个验证窗口一共执行 81 次 `gr_read`**。

### 3.2 升级二：3:1 混合序列层（30 层 `GDN` + 10 层 `QSA`）

全模型 40 层按 `qsa_interval = 4` 严格交替：每 4 层里，前 3 层是 **GDN**，第 4 层（层号 `3, 7, 11, ..., 39`）是 **QSA**。

* **30 层 GDN（Gated DeltaNet，源自论文 [Gated Delta Networks](https://arxiv.org/abs/2412.06464)）**：
  传统注意力之所以在长文本下变慢且爆显存，是因为要存下每个历史词的 $K, V$。GDN 改用**固定大小的状态矩阵** $S_t \in \mathbb{R}^{128 \times 128}$（共 `ssm_k_heads = 16` 个键头、`ssm_v_heads = 32` 个值头）：

  1. 输入先经过宽度为 `ssm_d_conv = 4` 的一维因果短卷积 + SiLU，捕捉局部词组特征；

  2. 对每个时间步，结合自适应遗忘门 $\alpha_t \in (0, 1)$ 与精准擦写率 $\beta_t$，按 **Delta 规则**更新记忆矩阵：
     

     $$
     S_t = S_{t-1}\,\alpha_t\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top
     $$

     
     直观理解：先用 $\alpha_t$ 衰减过时记忆，再用 $I - \beta_t k_t k_t^\top$ 把旧状态里与当前键 $k_t$ 冲突的旧值精准擦掉，最后写入新关联 $\beta_t v_t k_t^\top$，查询输出即为 $S_t^\top q_t$。**无论上下文是 4K 还是 512K，这 30 层的状态体积恒定不变，解码耗时也是严格的常数** $O(1)$**！**

* **10 层 QSA（Query-Selected / Indexed GQA）**：
  纯线性状态矩阵毕竟容量有限，难以一字不差地背出十万字前的一串随机密码。因此每隔 3 层插入 1 层真全注意力（`n_head = 16` 个查询头、`n_head_kv = 2` 个键值头、`head_dim = 256`），并额外配有一组轻量级 `idx_q_heads = 4, idx_key_dim = 128` 的索引头（Indexer）辅助长序列检索。40 层里只有这 10 层需要存 KV Cache，显存开销天生只有同尺寸传统模型的四分之一。

### 3.3 升级三：细粒度稀疏 MoE + 门控共享专家（`256` 选 `8` + `1`）

参考 [DeepSeekMoE](https://arxiv.org/abs/2401.06066) 的设计哲学，每一层的 FFN 被拆分为两部分并发执行：

* **1 个门控共享专家（Shared Expert，`n_ff = 512`）**：每个词必过，专门承载通用语法和高频常识，避免 256 个路由专家重复学习相同的基础知识；

* **256 个细粒度路由专家（Routed Experts，`n_ff = 512`）**：由一个 `[2048, 256]` 的 BF16 路由器（Router）为当前词打分，选出得分最高的 **Top-8** 个专家做 SwiGLU 计算并加权汇总。

### 3.4 升级四：PLE / Engram 逐层外部知识表（`per_layer_token_embd.weight`）

生僻专有名词、冷门 API 名称如果全靠神经网络权重硬背，会浪费大量宝贵显存。Qwen4 将一张庞大的 N-gram 词元表（`ple_head_dim = 128`）独立存放在第 2 分片中（IQ4 为 `10.73 GiB`，Q5 为 `14.31 GiB`），解码时直接按输入词元编号从内存（`--ple-io ram`）或 NVMe 固态硬盘异步直读（`--ple-io direct`）取出对应行，经小型门控投影叠加进各层残差，**用廉价内存/SSD 空间换取了大容量静态知识**。

### 3.5 升级五：双层无损投机解码（原生 `MTP` + 5 层 `DFlash2` 块扩散草稿器）

为了打破第 2 篇提到的“单步解码显存带宽墙”，本地 `.basalt` 模型包同时内嵌了两套草稿机制（原理见 [Speculative Decoding](https://arxiv.org/abs/2211.17192)）：

* **原生 1 层 `MTP v2`（Multi-Token Prediction）**：单步轻量自回归草稿头（可通过 `--drafter mtp` 显式启用作 A/B 对照）；

* **5 层 `DFlash2` 块扩散草稿器（Block Diffusion Drafter，单流与双流默认主力）**：读取主模型中间层的隐藏特征，用一个极轻量的 5 层网络**一次性并行预测后面 7 个位置的草稿词**，连同上一步刚确认的最后 1 个词拼成宽度 **`T = 8` 的验证窗口**送进主模型。主模型只从显存搬一次权重就同时算出全部 8 个位置的真实概率分布，逐位做严格拒绝采样——猜对的一口气全部收下（例如结构化代码平均每窗一次收下 `6.8` 个词！），哪怕第一个就猜错也保底产出 1 个由主模型真实分布重采样的正确词，**数学上 100% 严格无损（`relaxed-drafting = 0.0`）**。自 `iter/v19..v20` 起，`parallel = 2` 双并发同样默认启用 3-store 双槽独立滑窗 `DFlash2`（把两槽各自 `8` 个候选拼成最多 `T = 16` 行的原生单拍验证窗口），将双并发无损吞吐推至 `720.1 tok/s`。

## 4. 第四篇：上游 `Basalt-Ada` 引擎已经做了哪些系统基建？

在看我们的补丁之前，要先知道上游 `Basalt-Ada` 为什么底子极强：

1. **自适应显存热专家分级缓存（Adaptive Expert Tier，`src/core/expert_tier.cpp`）**：
   启动时根据离线校准的专家激活频率画像（`.prof`），把最热的专家优先塞满剩余显存（在本机 12 GB 卡上，IQ4 常驻 **`4,941` 个槽位**，Q5 常驻 **`3,476` 个槽位**），其余专家驻留在锁页主机内存中。解码时命中的专家在 GPU 本地跑，未命中的零星专家通过门铃机制（Doorbell）唤醒 Ryzen 9950X 的 AVX-512 线程池并发计算，并随对话话题变化后台动态换入新热专家。

2. **弹性 KV 池（`kv-pool`）与三级 `.bcs` 会话快照（`src/models/qwen4exp/serve/`）**：
   会话刚启动只预占 `32K` KV 空间，长对话按需向热专家池借显存、聊完立刻归还；空闲 15 秒自动卸载回内存，并将 GDN 递推状态与 KV 缓存持久化到磁盘 `conv_cache`，使多轮 Coding Agent 追问达到 **`50,000 ~ 79,000 tok/s`** 的缓存复用预填充速度。

3. **分段 CUDA Graph + PDL 硬件级核间重叠 + `DEC_HC8`**：
   将每层的 GPU 算子录制成 CUDA Graph 消除 CPU 发射延迟；启用 Ada/Hopper 硬件支持的 **PDL（Programmatic Dependent Launch）**，让前一个算子收尾写回显存的同时后一个算子提前启动预取权重；并把 81 处超连接的 BF16 矩阵压缩为 8-bit 副本（`DEC_HC8`），节省显存以多塞热专家。

4. **原生单进程多卡协同（`docs/architecture/multi-gpu.md`）**：
   支持 `--gpu 0,1 --gpu-mode peer`（副卡承接溢出的次热专家并分担长文预填充）与 `--gpu-mode split`（按层切分流水线），同一进程内两张卡 **100% 共享唯一一份主机内存池与 PLE 词表**。

## 5. 第五篇：从早期线性探索到 `iter/v20` 58 枚正交补丁栈（`0001`–`0058`）到底优化了什么？

**一句话抓总纲**：上游代码最初是围绕 122B 的 `Qwen3.8-Flash-Next`（`n_embd = 2560, G = 12, Top-10`）和 Blackwell（`sm_120`）调优的，多处高速 CUDA 融合核把维度硬编码成了 `2560`，导致 `2048` 维的 `Qwen4-35B-A3B` 在 RTX 4070（`sm_89`）上悄悄退回到了慢速通用路径，或出现了多流抢占与宽窗口退化。

下面先按早期四次里程碑（自 `iter/v12` 起已无损收敛入正交基础补丁 `patch/0001..0006`）回顾打通 `2048` 维主干的核心思路，再在 **5.5 节**串联起 `patch/0007..0058` 直达 `iter/v20-fix3` 的完整架构演进：

### 5.1 第一阶段（`0001`–`0004`）：解锁 `2048` 维主干高速算子

| 补丁编号 | 核心修改文件 | 解决的痛点与 CUDA 优化手段 | 对应验证单测 | 
| ----- | ----- | ----- | ----- | 
| **`0001`** | `dec_moe.cu`、`dec_moe_kernels.cuh` | 原生寄存器驻留 MoE 解码核（`DEC_MOE`）与 `gu2`（`KC = 64`）原本只放行 `2560` 维，导致 `2048` 维退回慢速专家路径。补丁补齐 `2048` 维分块模板，直接打通 4-bit / 5-bit 热专家高速核 | `dec_moe_parity` | 
| **`0002`** | `qsa_dec_attn.cu` | 10 层 QSA 解码注意力核原本写死查询分组比 `G = 12`（`24 / 2`），而 35B 模型为 `G = 8`（`16 / 2`）。通过将 `G` 模板化，解锁 `G = 8` 高速 Flash-Decoding 注意力核 | `qsa_dec_attn_parity 5` | 
| **`0003`** | `tests/.../dec_moe_parity.cpp` | 修复 `sm_89` 下无硬件 TMA 指令时的条件编译守卫与单测链接依赖，建立真权重逐比特门禁基线 | `dec_moe_parity` | 
| **`0004`** | `q6k_head.cu`、`q80_vhead.cu` | 词表多达二十余万行，验证头投影极吃带宽。为 `2048` 维解锁两阶段 `Q6_K` 与 `Q8_0` 验证头（`vhead`），大幅压缩每步 Logits 计算耗时 | `q6k_head_parity`、`q80_vhead_parity` | 

### 5.2 第二阶段（`0005`–`0008`）：打通 `DFlash2` 无损投机与多会话并发安全

| 补丁编号 | 核心修改文件 | 解决的痛点与工程修复 | 对应验证单测 | 
| ----- | ----- | ----- | ----- | 
| **`0005`** | `dflash2.cpp`、`sampling.cpp` | 修复 `DFlash2` 在采样模式下提案温度错配导致的接受率暴跌，并打通草稿器完整推理链路，使 `tg struct` 首破 `326 tok/s` | `draft_policy_test` | 
| **`0006`** | `q6k_head.cu`、`dflash2.cpp` | 为 `DFlash2` 草稿打分接入 `q6k_vhead` 近似快速打分路径，减少草稿阶段冗余带宽消耗 | `q6k_head_parity` | 
| **`0007`** | `dflash2.cpp`、`conversation_*.cpp` | 多会话切换或恢复 `.bcs` 快照时，`DFlash2` 的滑动窗口 KV 未随会话隔离，造成跨会话接受率污染；补丁实现滑窗状态严格隔离并锁页主机 I/O | Stage 3 多轮压测 | 
| **`0008`** | `commit.cpp`、`dflash2.cpp` | 修复极短验证窗口（如仅接受 1 词）下的异步 CUDA 流竞态，并在同一会话连续追问时保留检查点 KV | `tests/test-iter8.sh` | 

### 5.3 第三阶段（`0009`–`0012`）：攻克宽窗口 `T=8` 边际斜率与 `Listed` 稀疏词表头

在引入 5-bit `UD-Q5_K_XL` 后，我们通过剖析固定窗口耗时 `verify_ms_by_t` 发现：当 `T` 从 2 扩到 8 时，有几个原本针对 `T=1` 写的算子耗时呈线性翻倍，拖累了长 `<think>` 推理链吞吐：

| 补丁编号 | 核心修改文件 | 解决的痛点与 CUDA 优化手段 | 对应验证单测 | 
| ----- | ----- | ----- | ----- | 
| **`0009`** | `q80p.cuh`、`dflash2.cpp` | `DFlash2` 其实只需要对最高频的 `42,304` 个候选词算分数（`Listed` 模式，仅为全词表的约 $\frac{1}{6}$），但 `q80p` 位平面格式缺少映射子集核而被迫算全词表（`Whole`）。补齐 `q80p_mmvq_rows_multi`，使 Q5 草稿头耗时骤降约 75% | `q80_vhead_parity` | 
| **`0010`** | `verify_kernels.cu` | 原 `fused_router_bf16_256_top8_kernel` 用 `grid = T` 启动单线程块，导致 `T=8` 时 `1 MiB` 路由权重被重复冷读 8 次且仅用满 8/46 个 SM！重构为 **256-CTA 权重共享核 `router_bf16_256_gemv_multi_kernel` + PDL `route`**，权重只读 1 次同时算完 8 个词，40 层总耗时压至 **`0.404 ms`** | `route_window_parity` | 
| **`0011`** | `commit.cpp`、`dflash2.cpp` | 验证结束提交状态的异步小图 `commit_graph`（`cm_`）与下一轮 `DFlash2` 的 split-K 矩阵乘在 GPU 上并发争抢 SM 与 L2 缓存；新增 `order_stream_after_commit` 用 GPU Event 定序，零主机阻塞消除抖动 | `tests/test-iter8.sh` | 
| **`0012`** | `q6k_head.cu`、`dflash2.cpp` | 为 `UD-IQ4_XS` 的 `Q6_K` 词表头补齐双缓冲预取子集核 `q6k_head_mmvq_rows_multi`（`NC = 1..8`），使 IQ4 也启用 `42,304` 行 `Listed` 草稿头，多省出显存将热专家扩至 **`4,941` 槽** | `q6k_head_parity` | 

### 5.4 第四阶段（`0013` 收口与 `iter/v10` 预告）：30 层融合 GDN 与超连接访存实战教训

* **`0013`（解锁 30 层 `2048` 维融合 GDN 递推 + `z` 侧流并发 `gdnf = 3`）**：
  `gdn_window.cu` 里原本已有把 `alpha/beta/gate` 投影、4 阶卷积、L2 归一化与 `128×128` 状态递推合为一体的超级融合核 `dec_gdn_rec_split` + `dec_gdn_rec_norm`（`T=8` 动态共享内存 `92,160 B` 刚好低于 Ada 的 `99 KiB` 上限，16 个键头 CTA 只占 16 个 SM，正好留出另外 30 个 SM 给侧流 `sh_cs_` 并发计算 `attn_gate (z)` 投影！），但 `record_gdn.cpp` 门禁只写了 `N == 2560`。我们在补齐 `cp.async` 16B 对齐守卫、次正规数 `abs.ftz.f32` 逐字节对齐与 `NJ = 8` 展开核后放开 `2048` 维，每窗直接砍掉 **90 次小核启动**，将本机无损纪录推至 **IQ4 `350.2 tok/s` / Q5 热态 `288.1 tok/s`**。

* **极具教学价值的反面案例与 `iter/v10` 靶点（来自 `hc8_parity --bench` 实测）**：
  在 Iteration 9 实验中途，我们曾尝试把 `hc8_up` 从 `8 列/CTA`（256 个 CTA）改成 `32 列/CTA`（64 个 CTA）以顺带省掉仅耗时 `1.55 us` 的 `Q8_1` 量化启动。结果在 **46 个 SM** 的 RTX 4070 上，`64` 个 CTA 分成“18 个 SM 干两份活 + 28 个 SM 干一份活后空转等待”，有效利用率跌至 `69.6%`，导致 `T=8` 反而慢了 `0.3 ms`！同时微基准揪出了真正的金矿：当前 `hc8_down` 每个线程间隔 128 字节跨步读内存，导致 `T=8` 有效带宽跌到仅 `50 ~ 74 GB/s`（甚至慢于 `N=2560` `fused_gr.cu` 用共享内存分块读近 3 倍大 BF16 权重的 `152 GB/s`）。这正是下一轮 `iter/v10` 要动手的**三阶段共享内存分块重构**靶点。

### 5.5 第五阶段（正交收敛栈 `patch/0001..0058`，`iter/v10` → `iter/v20-fix3`）：迈向百万上下文与单拍 16 行双并发

自 `iter/v12` 起，上述早期线性补丁被零字节等价收敛为正交基础补丁 `0001..0006`，并在此之上逐轮推进至 `iter/v20` / `iter/v20-fix3` 的 **58 枚正交主题补丁（`patch/0001..0058`）** 及配置层消融解耦：

| 补丁区间 | 对应迭代 | 解决的核心物理瓶颈与微架构突破 | 代表实测战果（RTX 4070 12 GB） |
| :--- | :---: | :--- | :--- |
| **`0001..0011`** | `v10–v12` | `hc8_gr` `uint4` 零冲突分块 + 27 段 `GSQ-RCO` 异构 MoE + 单 CTA 多 warp 路由 + 32 行 `sub8` Down + Half-1 内联 IEEE `q8_1` 40 层 `dec_moe_glue` + 原生 1M `orig_ctx`（砍除 `128 MiB` 死 RoPE 表） | 单流 `GSQ` 突破 `500+ tok/s`，消除 `<=512K` 误开 YaRN |
| **`0012..0017`** | `v13–v14` | Monolithic 多宽度 `DFlash2` CUDA Graph + `dense_tc` 解锁 `IQ3_S/IQ4_NL` + 外部独立共享 `Q8_0` Engram 表（`--ple-model` + `--ple-io direct` `4M` 行缓存） | 每套配置省下 `14–20 GiB` 主机内存，PPL 改善 `-0.99%` |
| **`0018..0025`** | `v15–v16` | 原生未旋转 `NVFP4` KV（`512K` 省 `1,210 MiB` 显存）+ `cp.async` 双缓冲预填充 + 多槽分段 `NVFP4` 批窗口 + 异步 TTFT 借调专家归还 + `POST /v1/trim` | `GSQ 512K` 常驻热专家增至 `7,549` 槽 |
| **`0026..0032`** | `v17–v18` | `1M`（`1,048,576`）双层流式 KV（`128K` 热显存窗）+ Clock-Sweep 直通预填充 + 单趟 `BF16 MMA` 稀疏索引打分 + 分区基数 Top-K + v2 `2048×512` 融合 IQ2/IQ3 预填充 | `pp16384` 跃升至 `7,166 tok/s`，`1,013K` 深度 `36/36` 三针全中（冷预填 `2,916 tok/s`） |
| **`0033..0036`** | `v19` | 3-store 双槽独立滑窗 `DFlash2` + `kVerifyMaxT=8 / kBatchVerifyMaxT=16` 单流 `+0 B` 物理隔离 + 独立 `draft_stream_` 与 `ov_active` 图捕获保护 | 双并发吞吐较 `MTP v2` 翻倍至 `~642 tok/s` |
| **`0037..0040`** | **`v20`** | **`sm_89` 原生单拍 `1..16` 行验证核**：`dense_tc` `NB=2` + `launch_s` 高 L1 余量、`q6k_vhead` `NB=2`、`hc8_gr` 双子趟 `R=3` + 双流配对防 I-cache 抖动、`bf16_mmvf_multi_nr` `NR=2/4` 根治 `128 KiB` L1 冲刷，`353/353` 受检核 `0 B` 栈帧 | `gsq-dual` 达 **HTTP `652.4` / 引擎 `720.1 tok/s`**（双代码 `+25.6%`），`iq4-dual` 达 **`567.0 / 631.8 tok/s`** |
| **`0041..0058`** | **`v20` 收口** | **稳定性、1M 精度与静态门禁收口**：`DraftPolicy` 校准成本继承、`/v1/trim` 双槽同步落盘、`ConversationCache` 值驱逐与借调恢复守卫、`1M` 4 段纯 FP32 `2*pi` 模归约 RoPE + `16x` NVFP4 V-bias、`dm_down_item` `KC` 预取 + 16 行单拍路由、可选 `sm_89` Tensor Core QSA/BF16 投影、`active_geometry` 下沉与全量静态架构边界门禁 | **`32/32` 门禁全通**、`10/10` `BATCH IDENTICAL`、`q5-dual` 提升至 **`297.7 / 213.9 tok/s`** |
| **`iter/v20-fix3`** | **`v20-fix3`** | **统一锁存配置层与正交消融解耦**：`basalt::platform::env` 跨平台锁存解析 + 启动活跃覆盖日志 + `-DBASALT_VERSION` / `--version`；`BASALT_DEC_MOE_GLUE` 与 `DmRouteArgs::skip_xq` 正交解耦（消除 `dm_route` 重复 `q8_1` 量化）；CLI/转换器/文档全量对齐 | 消除裸 `getenv`/`_dupenv_s` 分裂解析，解锁 `sm_89` 6 组正交 Half-1 FFN / `dec_moe_glue` 消融 |

## 6. 第六篇：纯小白 7 阶通关学习计划与本地源码导航索引

建议按以下 **7 个阶梯**循序渐进，每学完一阶就在本地跑一行命令验证体感：

### 6.1 外部经典公开课与必读论文路线（按先后顺序）

1. **第 1 阶（2–3 小时，零代码建立几何直觉）**

   * 动画课：[3Blue1Brown: Attention in Transformers](https://www.3blue1brown.com/lessons/attention)

   * 图解文章：[The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)

2. **第 2 阶（3–4 小时，亲手写 200 行微型 GPT 贯通标准架构）**

   * 视频实战：[Let's build GPT: from scratch, in code, spelled out (Andrej Karpathy)](https://www.youtube.com/watch?v=kCc8FmEb1nY)

   * 残差流视角：[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

3. **第 3 阶（4–5 小时，读懂 Qwen4 三大核心结构论文的前言与方法节）**

   * 细粒度 + 共享专家 MoE：[DeepSeekMoE: Towards Ultimate Expert Specialization (arXiv:2401.06066)](https://arxiv.org/abs/2401.06066)

   * 线性状态递推 GDN：[Gated Delta Networks: Improving Mamba2 with Delta Rule (arXiv:2412.06464)](https://arxiv.org/abs/2412.06464)

   * 4 流门控超连接：[Hyper-Connections (arXiv:2409.19606)](https://arxiv.org/abs/2409.19606)

4. **第 4 阶（2 小时，搞懂无损投机采样数学保证）**

   * 投机解码奠基论文：[Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192)

5. **第 5 阶（4–6 小时，从零入门 CUDA 合并访存、共享内存分块与 Warp 规约）**

   * 实战神作：[How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance (Simon Boehm)](https://siboehm.com/articles/22/CUDA-MMM)

### 6.2 本地双仓库源码精读导航与动手实验表

完成前 5 阶热身后，在 `/home/doot/repo/basalt-ada` 下按此表逐站走读源码：

| 走读站次 | 模块主题 | 必读源码路径（内层 `Basalt-Ada/` 或外层仓） | 本地一键实验与观察命令 | 
| ----- | ----- | ----- | ----- | 
| **第 1 站** | 模型维度契约与 3:1 层规律 | `Basalt-Ada/src/models/qwen4exp/meta.hpp`、`Basalt-Ada/include/basalt/models/qwen4exp/decode/layout.hpp` | 查看 `geometry_from_gguf` 如何解析 `2048` 维、40 层与 `is_qsa_layer` | 
| **第 2 站** | 单层验证图串并联总控 | `Basalt-Ada/src/models/qwen4exp/decode/verify/record_layer.cpp` | 追踪一层内 `gr_read → GDN/QSA → gr_read → Router + 侧流 Shared Expert → MoE → gr_write` 的完整录制顺序 | 
| **第 3 站** | 30 层融合 GDN 与 10 层流式 QSA | `Basalt-Ada/src/models/qwen4exp/decode/verify/record_gdn.cpp`、`Basalt-Ada/src/kernels/cuda/gdn_window.cu`、`patch/0018-*.patch`、`patch/0028-*.patch` | `./Basalt-Ada/build-v20/dec_gdn_parity` 与 `./Basalt-Ada/build-v20/qsa_seg_parity` | 
| **第 4 站** | 原生单拍 16 行稠密 TC、路由与寄存器 MoE | `Basalt-Ada/src/models/qwen4exp/kernels/dense_tc.cu`、`native_bf16.cu`、`dec_moe.cu`、`patch/0037-*.patch`、`patch/0040-*.patch` | `./Basalt-Ada/build-v20/dense_tc_parity`、`./Basalt-Ada/build-v20/route_window_parity` 与 `./Basalt-Ada/build-v20/dec_moe_parity` | 
| **第 5 站** | 零冲突超连接 `hc8_gr` 1..16 行宽核 | `Basalt-Ada/src/models/qwen4exp/kernels/hc8_gr.cu`、`patch/0004-*.patch`、`patch/0039-*.patch`、`patch/0040-*.patch` | `./Basalt-Ada/build-v20/hc8_parity --bench`（观察 `T=1..16` 双子趟 `R=3` 与双流配对宽核延迟） | 
| **第 6 站** | Direct `Q8_0` PLE、单/双槽 `DFlash2` 与 16 列词表头 | `Basalt-Ada/src/models/qwen4exp/kernels/q6k_head.cu`、`Basalt-Ada/src/models/qwen4exp/decode/dflash2.cpp`、`patch/0016-*.patch`、`patch/0033-*.patch`、`patch/0038-*.patch` | `./Basalt-Ada/build-v20/q6k_vhead_parity 65536 5`、`./Basalt-Ada/build-v20/dual_dflash2_plan_test` | 
| **第 7 站** | 12 套配置矩阵与四阶段确定性回归 | 外层 `configs/qwen4-*.json`、`run-qwen4.sh`、`build-basalt.sh`、`tests/test-iter20.sh` | `./tests/test-iter20.sh --stage0-only` 或 `./tests/test-iter20.sh --quick` | 
