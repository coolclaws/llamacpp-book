# 第 12 章 GQA/MQA 注意力

> 用更少的 KV Head 换取等量的推理质量，这是工程与算法的精妙平衡。

自注意力机制是 Transformer 的灵魂，但其 KV Cache 的内存开销随模型规模和上下文长度线性增长。Multi-Query Attention（MQA）和 Grouped Query Attention（GQA）通过减少 Key/Value 头的数量，在几乎不损失模型质量的前提下大幅降低内存占用和推理延迟。LLaMA 2 70B 采用 GQA，Falcon 采用 MQA，这些设计选择直接影响了 llama.cpp 的注意力实现。本章将深入分析 llama.cpp 中 GQA/MQA 的实现细节、KV Cache 管理策略以及 Flash Attention 的集成。

---

## 12.1 从 MHA 到 GQA/MQA

标准 Multi-Head Attention（MHA）为每个注意力头分配独立的 Query、Key、Value 投影。假设有 $n_h$ 个头，维度为 $d_k$，则 KV Cache 的大小为 $2 \times n_h \times d_k \times L$（$L$ 为序列长度）。

MQA 将所有注意力头共享同一组 Key 和 Value，KV 头数降为 1；GQA 则将 $n_h$ 个 Query 头分为 $n_g$ 组，每组共享一对 KV 头。

```cpp
// llama.cpp 中模型参数的定义
struct llama_hparams {
    uint32_t n_head;      // Query 头数，例如 32
    uint32_t n_head_kv;   // KV 头数，例如 8（GQA）或 1（MQA）
    uint32_t n_embd_head; // 每头维度，例如 128
    // GQA 分组数 = n_head / n_head_kv = 32 / 8 = 4
};
```

> **源码位置**：`src/llama-hparams.h` 第 30-60 行

当 `n_head_kv == n_head` 时退化为标准 MHA，`n_head_kv == 1` 时为 MQA，介于两者之间即为 GQA。这种统一的参数化设计使得 llama.cpp 无需为不同注意力变体编写独立代码。

---

## 12.2 KV Head 复用策略

GQA/MQA 的关键在于：多个 Query 头需要访问同一组 KV 数据。llama.cpp 通过 tensor 视图操作实现 KV Head 的广播复制，避免了显式的内存拷贝。

```cpp
// 构建注意力计算图时的 KV 头广播
// Q: [n_embd_head, n_head,    N]
// K: [n_embd_head, n_head_kv, N]
// 通过 ggml_reshape + ggml_repeat 将 K 从 n_head_kv 广播到 n_head
struct ggml_tensor * k_repeated = ggml_repeat(ctx, k,
    ggml_new_tensor_3d(ctx, k->type, n_embd_head, n_head, N));

// 或者更高效地：利用 ggml_mul_mat 的广播语义
// 当 K 的第二维为 n_head_kv 时，ggml_mul_mat 自动将其广播到 n_head
struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
```

> **源码位置**：`src/llama-graph.cpp` 第 1200-1280 行

在实际实现中，llama.cpp 优先使用 `ggml_mul_mat` 的隐式广播能力。CPU 后端和 CUDA 后端均支持 KV 维度的自动广播，无需手动 repeat。这使得 GQA 的计算效率接近 MHA，而内存占用仅为 $n_{head\_kv} / n_{head}$ 倍。

---

## 12.3 KV Cache 环形缓冲区

为了支持长序列推理而不浪费内存，llama.cpp 采用环形缓冲区（ring buffer）管理 KV Cache。当缓冲区填满时，新的 KV 数据覆盖最旧的位置。

```cpp
// KV Cache 的核心数据结构
struct llama_kv_cache {
    uint32_t head;     // 当前写入位置
    uint32_t size;     // 缓冲区总容量（slot 数）
    uint32_t used;     // 已使用的 slot 数

    std::vector<llama_kv_cell> cells; // 每个 slot 的元信息
    std::vector<struct ggml_tensor *> k_l; // 每层的 Key cache tensor
    std::vector<struct ggml_tensor *> v_l; // 每层的 Value cache tensor
};
```

> **源码位置**：`src/llama-kv-cache.h` 第 40-80 行

每个 `llama_kv_cell` 记录该位置存储的 token 位置信息和序列归属。在 `llama_kv_cache_find_slot` 函数中，系统搜索连续的空闲 slot 来放置新的 KV 数据；当没有足够的连续空间时，通过碎片整理（defragmentation）将已用 slot 紧凑排列。

```cpp
// 碎片整理：将有效 KV 数据向前紧凑
void llama_kv_cache_defrag(struct llama_kv_cache & cache) {
    // 遍历所有 cell，将非空 cell 移动到前部连续位置
    // 同时更新 cell 的位置映射关系
}
```

> **源码位置**：`src/llama-kv-cache.cpp` 第 300-380 行

---

## 12.4 Flash Attention 集成

Flash Attention 通过分块计算和在线 softmax 算法，将注意力计算的内存复杂度从 $O(N^2)$ 降至 $O(N)$。llama.cpp 在多个后端集成了 Flash Attention 支持。

```cpp
// 构建注意力图时选择是否使用 Flash Attention
if (cparams.flash_attn && model.arch_supports_flash_attn) {
    // 使用 ggml_flash_attn_ext：融合 QKV 计算
    cur = ggml_flash_attn_ext(ctx, q, k, v, kq_mask, kq_scale, kq_max_len);
} else {
    // 常规路径：分步计算 Q*K^T -> softmax -> *V
    struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
    kq = ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale);
    cur = ggml_mul_mat(ctx, v, kq);
}
```

> **源码位置**：`src/llama-graph.cpp` 第 1350-1420 行

Flash Attention 在 CUDA 后端通过调用优化的 kernel 实现，在 Metal 后端通过 SIMD group 矩阵运算实现。CPU 后端也提供了基于分块的 Flash Attention 实现，虽然加速不如 GPU 明显，但仍能显著减少峰值内存占用。开启 Flash Attention 时，中间的 $N \times N$ 注意力矩阵无需完整实例化，对长上下文推理尤为关键。

---

## 12.5 内存节省分析

以 LLaMA 2 70B 为例进行内存节省分析。该模型有 64 个 Query 头和 8 个 KV 头（GQA-8），每头维度 128，共 80 层。

```cpp
// MHA 模式下的 KV Cache 大小（FP16）
// 2 * 64 * 128 * 80 * ctx_len * 2 bytes
// ctx_len = 4096 时约 10.7 GB

// GQA-8 模式下的 KV Cache 大小（FP16）
// 2 * 8 * 128 * 80 * ctx_len * 2 bytes
// ctx_len = 4096 时约 1.3 GB

// 节省比例：1 - 8/64 = 87.5%
```

结合量化 KV Cache（llama.cpp 支持 Q8_0 和 Q4_0 量化的 KV），内存占用可进一步降低。Q8_0 量化将每个值从 2 字节压缩到约 1.1 字节，Q4_0 更是压缩到约 0.6 字节。GQA + KV 量化的组合使得 70B 模型在消费级硬件上运行成为可能。

---

## 本章小结

1. GQA 和 MQA 通过减少 KV 头数来降低 KV Cache 的内存占用，llama.cpp 用统一的 `n_head`/`n_head_kv` 参数覆盖 MHA、GQA、MQA 三种模式。
2. KV Head 的广播复用通过 `ggml_mul_mat` 的隐式广播实现，避免了显式拷贝的开销。
3. 环形缓冲区配合碎片整理机制，实现了 KV Cache 的高效空间管理。
4. Flash Attention 将注意力计算的内存复杂度从 $O(N^2)$ 降至 $O(N)$，多个后端均已支持。
5. GQA-8 相比 MHA 可节省 87.5% 的 KV Cache 内存，结合量化可进一步压缩至原始大小的十分之一以下。
