# 附录 C 名词解释

> 读源码时最大的障碍往往不是算法，而是命名——同一个缩写在不同上下文里可能指向完全不同的概念。

本附录收录了阅读 llama.cpp 源码时最常遇到的术语，按英文字母排序。每个条目包含中文解释、在源码中的定义位置，以及本书中对应的章节。

---

### Arena

**内存竞技场分配器**。一种内存管理策略：预先分配一大块连续内存，后续的小块分配只需移动指针，释放时一次性回收整块内存。ggml 的 `ggml_context` 内部使用 arena 分配器管理张量内存，避免了频繁的 `malloc` / `free` 调用。

- **源码位置**：`ggml/src/ggml.c` 中 `ggml_init()` 的内存池初始化
- **相关章节**：第 9 章（内存管理）

---

### AVX2

**Advanced Vector Extensions 2**。Intel 处理器的 SIMD 指令集扩展，支持 256 位宽的向量运算。llama.cpp 在 x86 平台上大量使用 AVX2 指令加速量化矩阵乘法，是 CPU 推理性能的关键。

- **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 中的 `#ifdef __AVX2__` 分支
- **相关章节**：第 4 章（量化基础）、第 8 章（K-Quant）

---

### Backend

**计算后端**。llama.cpp 的硬件抽象层，统一封装了 CPU、CUDA、Metal、Vulkan 等不同计算设备的接口。每个 backend 需要实现 buffer 分配、数据传输、graph 计算等一组标准操作。

- **源码位置**：`ggml/include/ggml-backend.h`（接口定义）；`ggml/src/ggml-backend-reg.cpp`（后端注册）
- **相关章节**：第 13 章（后端抽象层）

---

### Batch

**推理批次**。将多个序列或多个 token 打包在一起送入模型并行计算的机制。`llama_batch` 结构体定义了一个 batch 中的 token 列表、位置编码、序列 ID 和 logits 标志。

- **源码位置**：`include/llama.h` 中 `struct llama_batch` 的定义
- **相关章节**：第 18 章（Batched Inference）

---

### BPW

**Bits Per Weight**（每权重比特数）。衡量量化格式压缩率的核心指标。例如 Q4_0 的 BPW 约为 4.5（32 个 4-bit 权重 + 1 个 16-bit scale = 144 bit / 32 = 4.5）。BPW 越低，模型文件越小，但精度损失越大。

- **源码位置**：`ggml/include/ggml.h` 中 `ggml_type_size()` / `ggml_blck_size()` 可推算
- **相关章节**：第 4 章（量化基础）、附录 B（量化速查表）

---

### CGGraph

**Computation Graph**（计算图）。`ggml_cgraph` 结构体表示一个有向无环图（DAG），其中节点是张量，边是算子依赖关系。推理时先构建计算图，再通过 `ggml_backend_graph_compute()` 一次性求值。

- **源码位置**：`ggml/include/ggml.h` 中 `struct ggml_cgraph`；图构建于 `src/llama-graph.cpp`
- **相关章节**：第 6 章（张量与计算图）

---

### Context

**上下文对象**。在 ggml 层面，`ggml_context` 是内存分配和张量生命周期管理的容器；在 llama 层面，`llama_context` 封装了 KV Cache、推理状态和 backend 实例等运行时信息。

- **源码位置**：`ggml/include/ggml.h` 中 `struct ggml_context`；`include/llama.h` 中 `llama_context`
- **相关章节**：第 9 章（内存管理）、第 7 章（推理主循环）

---

### CUDA

**Compute Unified Device Architecture**。NVIDIA 的 GPU 通用计算平台。llama.cpp 的 CUDA 后端实现了量化矩阵乘法、softmax、RoPE 等核心算子的 GPU 内核。

- **源码位置**：`ggml/src/ggml-cuda/` 目录，入口文件 `ggml-cuda.cu`
- **相关章节**：第 14 章（CUDA 后端）

---

### Dequantize

**反量化**。将量化格式（如 Q4_0）的整数数据恢复为浮点数的过程。推理时通常在矩阵乘法内核中 on-the-fly 执行反量化，而非预先转换整个张量。

- **源码位置**：`ggml/src/ggml-quants.c` 中的 `dequantize_row_q4_0()` 等函数
- **相关章节**：第 4 章（量化基础）

---

### Draft Model

**草稿模型**。Speculative Decoding 中使用的小型快速模型。它快速生成若干候选 token，再由大模型验证。验证通过的 token 直接采纳，从而减少大模型的前向计算次数。

- **源码位置**：`examples/speculative/speculative.cpp`；`src/llama-sampling.cpp` 中的验证逻辑
- **相关章节**：第 19 章（Speculative Decoding）

---

### Embedding

**嵌入向量**。将离散 token 映射为连续向量空间中的稠密向量。在 Transformer 中既指 input embedding（token → vector），也指模型输出的隐层表示。llama.cpp 支持通过 `llama_get_embeddings()` 提取嵌入向量。

- **源码位置**：`include/llama.h` 中 `llama_get_embeddings()`；embedding 层权重 `token_embd.weight`
- **相关章节**：第 5 章（模型加载）、第 7 章（推理主循环）

---

### Flash Attention

**闪存注意力**。一种 IO 感知的注意力计算算法，通过分块计算（tiling）减少 HBM 访问次数，将注意力计算的内存复杂度从 O(n²) 降至 O(n)。llama.cpp 在部分后端中实现了 flash attention 优化。

- **源码位置**：`ggml/src/ggml-cuda/fattn*.cu`（CUDA Flash Attention 内核）；`ggml/src/ggml-cpu/ops.cpp` 中的 CPU 实现
- **相关章节**：第 10 章（KV Cache）、第 14 章（CUDA 后端）

---

### GBNF

**GGML BNF Grammar**。llama.cpp 定义的一种类 BNF 语法格式，用于约束模型输出必须符合特定结构（如 JSON schema）。采样时语法规则作为 mask 过滤不合法的 token。

- **源码位置**：`common/grammar-parser.h` / `common/grammar-parser.cpp`；`src/llama-grammar.cpp`
- **相关章节**：第 12 章（采样器链）

---

### GGML

**Georgi Gerganov Machine Learning**。llama.cpp 的底层张量计算库，使用纯 C 编写。提供张量定义、计算图构建、量化格式和多后端调度等核心功能。是 llama.cpp 以及 whisper.cpp 等项目的共享基础设施。

- **源码位置**：`ggml/` 目录，核心头文件 `ggml/include/ggml.h`
- **相关章节**：第 6 章（张量与计算图）、第 9 章（内存管理）

---

### GGUF

**GGML Unified Format**。llama.cpp 使用的模型文件格式，取代了早期的 GGML / GGJT 格式。GGUF 文件由 magic number、版本号、metadata KV 对和张量数据四部分组成，支持自描述的元信息存储。

- **源码位置**：`ggml/include/gguf.h`（格式定义）；`ggml/src/gguf.cpp`（读写实现）
- **相关章节**：第 3 章（GGUF 文件格式）

---

### GQA

**Grouped-Query Attention**（分组查询注意力）。介于 MHA 和 MQA 之间的注意力机制：将 query head 分组，每组共享一组 key/value head。LLaMA-2 70B 使用 8 组 GQA（64 个 query head，8 个 KV head），在保持质量的同时减少 KV Cache 大小。

- **源码位置**：`src/llama-model.cpp` 中注意力计算的 head 分组逻辑
- **相关章节**：第 10 章（KV Cache）

---

### Grammar

**语法约束**。参见 **GBNF**。Grammar 机制允许用户定义 token 级别的生成规则，确保模型输出符合预期格式。

- **源码位置**：`src/llama-grammar.h` / `src/llama-grammar.cpp`
- **相关章节**：第 12 章（采样器链）

---

### K-Quant

**K-Quantization**。llama.cpp 第二代量化方案，以 super-block 结构对量化参数本身也进行量化，在同等 BPW 下显著优于基础量化。名称中的 K 来自 "k-quants" 这一社区称呼。

- **源码位置**：`ggml/src/ggml-quants.h` 中 `block_q2_K` 到 `block_q6_K` 结构体
- **相关章节**：第 8 章（K-Quant 与 IQ 系列）

---

### KV Cache

**Key-Value 缓存**。Transformer 自回归解码中，缓存已计算的 key 和 value 张量以避免重复计算。llama.cpp 使用 Ring Buffer 策略管理 KV Cache 的分配和复用，支持上下文长度扩展。

- **源码位置**：`src/llama-kv-cache.h` / `src/llama-kv-cache.cpp`
- **相关章节**：第 10 章（KV Cache）

---

### LoRA

**Low-Rank Adaptation**（低秩适配）。一种参数高效的微调方法，将权重更新分解为两个低秩矩阵的乘积。llama.cpp 支持运行时动态加载和卸载 LoRA adapter，无需合并权重。

- **源码位置**：`src/llama-adapter.h` / `src/llama-adapter.cpp`
- **相关章节**：第 20 章（LoRA 热加载与模型合并）

---

### Metal

**Apple Metal**。Apple 平台的 GPU 编程框架。llama.cpp 的 Metal 后端使用 Metal Shading Language 编写计算着色器，在 macOS 和 iOS 设备上利用 Apple Silicon 的统一内存架构实现高效推理。

- **源码位置**：`ggml/src/ggml-metal/ggml-metal.m`（Objective-C 桥接层）；`ggml/src/ggml-metal/ggml-metal.metal`（shader）
- **相关章节**：第 15 章（Metal 后端）

---

### Mirostat

**一种自适应采样算法**。通过信息论中的"惊异度"（surprise）概念动态调整采样温度，使生成文本的 perplexity 保持在目标范围内。llama.cpp 实现了 Mirostat v1 和 v2 两个版本。

- **源码位置**：`src/llama-sampling.cpp` 中的 Mirostat 采样逻辑
- **相关章节**：第 12 章（采样器链）

---

### MMap

**Memory-Mapped File**（内存映射文件）。使用操作系统的 `mmap()` 系统调用将 GGUF 文件直接映射到进程地址空间，避免了传统 `read()` 调用的内存拷贝开销。这是 llama.cpp 默认的模型加载方式。

- **源码位置**：`ggml/src/ggml-impl.h` 中的 mmap 封装；`src/llama-mmap.h` / `src/llama-mmap.cpp`
- **相关章节**：第 5 章（模型加载流程）

---

### MQA

**Multi-Query Attention**（多查询注意力）。所有 query head 共享一组 key/value head 的注意力变体，KV Cache 大小降至 MHA 的 1/n_heads。常见于 Falcon 等模型。

- **源码位置**：与 GQA 共享实现路径，KV head 数量为 1 时即为 MQA
- **相关章节**：第 10 章（KV Cache）

---

### NEON

**ARM NEON**。ARM 处理器的 SIMD 指令集，支持 128 位宽的向量运算。在 Apple Silicon、Android 设备和树莓派上，NEON 是 llama.cpp CPU 推理加速的主要手段。

- **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 中的 `#ifdef __ARM_NEON` 分支
- **相关章节**：第 4 章（量化基础）

---

### Op

**算子（Operation）**。ggml 计算图中的基本运算单元。每个 `ggml_tensor` 的 `op` 字段记录了产生该张量的算子类型（如 `GGML_OP_MUL_MAT`、`GGML_OP_SOFT_MAX`、`GGML_OP_ROPE` 等）。

- **源码位置**：`ggml/include/ggml.h` 中 `enum ggml_op` 的完整枚举
- **相关章节**：第 6 章（张量与计算图）

---

### Perplexity

**困惑度**。语言模型的标准评价指标，衡量模型对测试文本的"困惑"程度。值越低表示模型越好。计算方式为交叉熵损失的指数：PPL = exp(loss)。常用于对比不同量化格式的精度损失。

- **源码位置**：`examples/perplexity/perplexity.cpp`
- **相关章节**：第 4 章（量化基础）、附录 B（量化速查表）

---

### Quantize

**量化**。将高精度浮点权重（F32 / F16）转换为低比特整数表示的过程，以减少模型大小和内存占用。llama.cpp 提供 `llama-quantize` 命令行工具执行模型量化。

- **源码位置**：`examples/quantize/quantize.cpp`（CLI 工具）；`src/llama-quant.cpp`（量化核心逻辑）
- **相关章节**：第 4 章（量化基础）、第 8 章（K-Quant）

---

### Ring Buffer

**环形缓冲区**。KV Cache 使用的循环写入策略：当缓冲区写满时，新的 KV 数据覆盖最早的数据（或根据策略选择淘汰位置），实现固定内存下的无限长序列生成。

- **源码位置**：`src/llama-kv-cache.cpp` 中的 slot 分配与回收逻辑
- **相关章节**：第 10 章（KV Cache）

---

### RMSNorm

**Root Mean Square Layer Normalization**。LLaMA 系列模型使用的归一化方法，相比 LayerNorm 省去了减均值步骤，只做除以 RMS 值的缩放。计算更简单且效果相当。

- **源码位置**：`ggml/include/ggml.h` 中 `ggml_rms_norm()`；CPU 实现于 `ggml/src/ggml-cpu/ops.cpp`
- **相关章节**：第 7 章（推理主循环）

---

### RoPE

**Rotary Position Embedding**（旋转位置编码）。通过对 query 和 key 向量施加旋转变换来编码位置信息的方法。相比绝对位置编码，RoPE 具有更好的外推性和相对位置感知能力。

- **源码位置**：`ggml/include/ggml.h` 中 `ggml_rope()`；`ggml/src/ggml-cpu/ops.cpp` 中的实现
- **相关章节**：第 11 章（RoPE）

---

### Sampler

**采样器**。将模型输出的 logits 转换为最终 token 的组件。llama.cpp 实现了一条采样器链（sampler chain），支持 Temperature、Top-K、Top-P、Min-P、Mirostat、Grammar 等多种策略的组合。

- **源码位置**：`src/llama-sampling.h` / `src/llama-sampling.cpp`
- **相关章节**：第 12 章（采样器链）

---

### Scratch Buffer

**临时缓冲区**。计算图求值期间用于存放中间结果的临时内存。与张量数据的长期存储不同，scratch buffer 在每次 graph compute 后即可释放复用。

- **源码位置**：`ggml/src/ggml-backend.cpp` 中的 buffer 分配逻辑
- **相关章节**：第 9 章（内存管理）

---

### SIMD

**Single Instruction, Multiple Data**（单指令多数据）。一类并行计算指令，用一条指令同时处理多个数据元素。llama.cpp 的 CPU 推理性能高度依赖 SIMD 指令集：x86 平台使用 AVX2 / AVX-512，ARM 平台使用 NEON。

- **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 中的平台特定优化
- **相关章节**：第 4 章（量化基础）

---

### Slot

**推理槽位**。`llama-server` 中的并发管理单元。每个 slot 持有独立的 KV Cache 和解码状态，可服务一个客户端请求。server 通过 slot 池实现多请求并发处理。

- **源码位置**：`examples/server/server.cpp` 中的 `server_slot` 结构
- **相关章节**：第 17 章（HTTP Server）

---

### Speculative Decoding

**投机解码**。一种推理加速技术：用小模型（draft model）快速猜测若干后续 token，再用大模型（target model）并行验证。在数学上保证生成分布与单独使用大模型完全一致。

- **源码位置**：`examples/speculative/speculative.cpp`；`src/llama-sampling.cpp` 中的接受/拒绝逻辑
- **相关章节**：第 19 章（Speculative Decoding）

---

### SwiGLU

**Swish-Gated Linear Unit**。LLaMA 系列模型在 feed-forward 层使用的激活函数，将 Swish 激活与门控线性单元结合。相比 ReLU 和 GELU，SwiGLU 在同等参数量下表现更优。

- **源码位置**：`src/llama-graph.cpp` 中 FFN 层的构建逻辑（`ggml_silu()` + 门控乘法）
- **相关章节**：第 7 章（推理主循环）

---

### Tensor

**张量**。多维数组的数学抽象，是 ggml 中所有数据和计算的核心载体。`ggml_tensor` 结构体包含数据类型、维度形状、步长、算子类型和数据指针等字段。

- **源码位置**：`ggml/include/ggml.h` 中 `struct ggml_tensor`
- **相关章节**：第 6 章（张量与计算图）

---

### Token

**词元**。文本被分词器切分后的最小单位。一个 token 可以是一个字、一个子词、一个标点符号或一个特殊标记。llama.cpp 使用 BPE / SentencePiece 等分词算法。

- **源码位置**：`src/llama-vocab.h` / `src/llama-vocab.cpp`（分词器实现）
- **相关章节**：第 7 章（推理主循环）

---

### Top-K

**Top-K 采样**。从 logits 中仅保留概率最高的 K 个 token，将其余 token 的概率置零后重新归一化再采样。K 值越小生成越确定性，越大越多样。

- **源码位置**：`src/llama-sampling.cpp` 中的 `llama_sampler_top_k` 实现
- **相关章节**：第 12 章（采样器链）

---

### Top-P

**Top-P 采样（Nucleus Sampling）**。按概率从高到低排列 token，累计概率达到阈值 P 时截断。相比 Top-K，Top-P 能根据概率分布的"形状"自适应调整候选集大小。

- **源码位置**：`src/llama-sampling.cpp` 中的 `llama_sampler_top_p` 实现
- **相关章节**：第 12 章（采样器链）

---

### Transformer

**Transformer 架构**。基于自注意力机制的序列到序列模型架构（Vaswani et al., 2017）。LLaMA 系列使用 decoder-only Transformer，由 N 个相同的层堆叠而成，每层包含自注意力 + RMSNorm + SwiGLU FFN。

- **源码位置**：`src/llama-graph.cpp` 中整个前向传播的计算图构建
- **相关章节**：第 7 章（推理主循环）

---

### Vulkan

**Vulkan API**。Khronos Group 维护的跨平台 GPU 计算与图形 API。llama.cpp 的 Vulkan 后端通过 compute shader 实现矩阵运算，支持 NVIDIA、AMD、Intel 和部分移动端 GPU。

- **源码位置**：`ggml/src/ggml-vulkan/ggml-vulkan.cpp`；compute shader 位于 `ggml/src/ggml-vulkan/vulkan-shaders/`
- **相关章节**：第 16 章（Vulkan 后端）

---

### YaRN

**Yet another RoPE extensioN**。一种 RoPE 位置编码的上下文长度扩展方法，通过对不同频率分量施加不同的缩放因子（NTK-aware interpolation + attention scaling），在不重新训练的情况下将模型的上下文长度扩展至数倍。

- **源码位置**：`ggml/src/ggml-cpu/ops.cpp` 中 `ggml_rope` 的 YaRN 模式（`GGML_ROPE_TYPE_YARN`）
- **相关章节**：第 11 章（RoPE）
