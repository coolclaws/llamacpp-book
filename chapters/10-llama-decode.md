# 第 10 章 llama_decode 主流程

> 从一串 token ID 到一组概率分布，`llama_decode` 是连接语言与数学的桥梁。

前面几章我们分别剖析了张量、计算图、前向传播、CPU 优化和内存管理。本章将这些组件串联起来，完整走一遍 `llama_decode` 的主流程——这是 llama.cpp 推理的核心入口函数。我们将跟随一个 token batch 从输入到 logits 输出的完整旅程。

---

## 10.1 llama_decode 入口

### 10.1.1 函数签名

`llama_decode` 是 llama.cpp 暴露给上层的核心推理接口：

```cpp
int32_t llama_decode(
    struct llama_context * ctx,
    struct llama_batch     batch
);
```

> **源码位置**：`src/llama.cpp` 第 200-230 行

`llama_batch` 封装了一次推理请求：一组 token ID、它们在序列中的位置、以及哪些位置需要输出 logits。`llama_context` 则包含了模型权重、KV Cache、计算图缓冲区等所有推理所需的状态。

### 10.1.2 主流程概览

`llama_decode` 的内部流程可以分为六个阶段：Token Embedding 查找、逐层 Transformer 前向传播（包含 attention 和 FFN）、最终的 RMSNorm 归一化、输出投影得到 logits。整个过程构建一张计算图，然后一次性执行。

```cpp
// 简化的 llama_decode 主逻辑
// 1. 构建计算图
struct ggml_cgraph * gf = llama_build_graph(ctx, batch);
// 2. 分配内存
ggml_backend_sched_alloc_graph(ctx->sched, gf);
// 3. 执行计算
ggml_backend_sched_graph_compute(ctx->sched, gf);
```

> **源码位置**：`src/llama.cpp` 第 240-280 行

---

## 10.2 Token Embedding 查找

### 10.2.1 从 token ID 到向量

推理的第一步是将输入的 token ID 转换为稠密向量表示。模型的 `token_embd` 权重矩阵形状为 `[n_vocab, n_embd]`，每个 token ID 对应其中的一行。

```cpp
// Embedding 查找：本质上是矩阵的行索引
struct ggml_tensor * inpL = ggml_get_rows(ctx0,
    model.tok_embd,  // [n_vocab, n_embd] 嵌入矩阵
    inp_tokens        // [n_tokens] 输入 token ID
);
// 结果 inpL 的形状为 [n_embd, n_tokens]
```

> **源码位置**：`src/llama.cpp` 第 3200-3220 行

`ggml_get_rows` 操作根据索引从矩阵中提取对应行，输出形状为 `[n_embd, n_tokens]`。这个操作支持量化权重——如果 `tok_embd` 以 Q4_0 存储，提取时会自动反量化为 F32。对于一个 batch 中的多个 token，`ggml_get_rows` 一次性提取所有行，比逐个查找更高效。

---

## 10.3 逐层 Transformer 前向

### 10.3.1 层循环结构

embedding 向量作为第一层的输入，经过 `n_layer` 层 Transformer Block 的处理。每一层的结构是相同的：

```cpp
for (int il = 0; il < n_layer; il++) {
    struct ggml_tensor * cur = inpL;  // 当前层输入

    // 1. Attention 子层
    //    a. RMSNorm
    //    b. QKV 投影
    //    c. RoPE 位置编码
    //    d. Attention 计算
    //    e. 输出投影 + 残差连接

    // 2. FFN 子层
    //    a. RMSNorm
    //    b. SwiGLU 前馈网络
    //    c. 残差连接

    inpL = cur;  // 传递到下一层
}
```

> **源码位置**：`src/llama.cpp` 第 3250-3500 行

### 10.3.2 Attention 计算

在每一层的 Attention 子层中，输入首先经过 RMSNorm 归一化，然后通过三个线性投影得到 Query、Key、Value 向量：

```cpp
// QKV 投影
struct ggml_tensor * Qcur = ggml_mul_mat(ctx0, model.layers[il].wq, cur);
struct ggml_tensor * Kcur = ggml_mul_mat(ctx0, model.layers[il].wk, cur);
struct ggml_tensor * Vcur = ggml_mul_mat(ctx0, model.layers[il].wv, cur);
```

Q 和 K 随后经过 RoPE（Rotary Position Embedding）编码注入位置信息。新计算的 K 和 V 被写入 KV Cache，然后从缓存中读取完整的 K、V 序列用于 attention score 计算。最终通过 `ggml_flash_attn_ext` 或手动的 QK^T -> softmax -> V 流程完成注意力计算。

---

## 10.4 RMSNorm 归一化

### 10.4.1 数学定义

RMSNorm（Root Mean Square Normalization）是 LLaMA 模型使用的归一化方法，比 LayerNorm 更简洁高效：

```
RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma
```

### 10.4.2 ggml 实现

在 ggml 中，RMSNorm 通过 `ggml_rms_norm` 操作实现：

```cpp
// Attention 子层前的归一化
struct ggml_tensor * cur = ggml_rms_norm(ctx0, inpL, norm_eps);
// 乘以可学习的缩放参数 gamma
cur = ggml_mul(ctx0, cur, model.layers[il].attn_norm);
```

> **源码位置**：`src/llama.cpp` 第 3260-3280 行

`ggml_compute_forward_rms_norm` 的实际计算逻辑先求每行元素的平方均值，取倒数平方根，然后逐元素相乘。这个操作是逐行独立的，因此多线程实现中按行拆分给各线程。RMSNorm 在每个 Transformer Block 中出现两次：一次在 Attention 之前，一次在 FFN 之前。最终输出层之前还有一次额外的 RMSNorm。

---

## 10.5 SwiGLU 前馈网络

### 10.5.1 SwiGLU 结构

LLaMA 使用 SwiGLU 作为前馈网络（FFN）的激活函数，替代了传统 Transformer 的 ReLU。SwiGLU 的计算涉及三个权重矩阵：

```
FFN(x) = (swish(x * W_gate) ⊙ (x * W_up)) * W_down
```

其中 `swish(z) = z * sigmoid(z)`，`⊙` 表示逐元素相乘。

### 10.5.2 计算图构建

在 ggml 中，SwiGLU FFN 被分解为以下操作序列：

```cpp
// Gate 路径
struct ggml_tensor * gate = ggml_mul_mat(ctx0,
    model.layers[il].ffn_gate, cur);     // x * W_gate
gate = ggml_silu(ctx0, gate);            // swish 激活

// Up 路径
struct ggml_tensor * up = ggml_mul_mat(ctx0,
    model.layers[il].ffn_up, cur);       // x * W_up

// 逐元素相乘
struct ggml_tensor * par = ggml_mul(ctx0, gate, up);

// Down 投影
cur = ggml_mul_mat(ctx0,
    model.layers[il].ffn_down, par);     // 降维回 n_embd
```

> **源码位置**：`src/llama.cpp` 第 3400-3440 行

SwiGLU 引入了三个矩阵（而非传统 FFN 的两个），但中间维度从 `4 * n_embd` 降低到了 `(8/3) * n_embd`（通常取 11008），总参数量大致相当。三次矩阵乘法是每层 FFN 的计算瓶颈——其中 `ffn_gate` 和 `ffn_up` 可以并行执行，因为它们的输入相同且互不依赖。

---

## 10.6 残差连接与 Logits 输出

### 10.6.1 残差连接

每个 Transformer Block 的 Attention 子层和 FFN 子层都使用残差连接（residual connection）。这意味着子层的输出会加回到子层的输入上：

```cpp
// Attention 子层的残差连接
struct ggml_tensor * ffn_inp = ggml_add(ctx0, attn_out, inpL);

// FFN 子层的残差连接
inpL = ggml_add(ctx0, ffn_out, ffn_inp);
```

> **源码位置**：`src/llama.cpp` 第 3380-3460 行

残差连接在数学上极为简单——只是逐元素加法，但它对深层网络的训练和推理至关重要。它确保了梯度可以直接流过多层网络，也使得每一层只需学习"增量修正"而非完整的变换。

### 10.6.2 最终归一化与 Logits 投影

经过所有 Transformer 层后，最终的隐藏状态经过一次 RMSNorm 归一化，然后通过输出投影矩阵映射到词表维度：

```cpp
// 最终 RMSNorm
cur = ggml_rms_norm(ctx0, inpL, norm_eps);
cur = ggml_mul(ctx0, cur, model.output_norm);

// Logits 投影：[n_embd, n_tokens] -> [n_vocab, n_tokens]
cur = ggml_mul_mat(ctx0, model.output, cur);
// cur 即为最终的 logits
```

> **源码位置**：`src/llama.cpp` 第 3500-3530 行

输出的 `cur` 形状为 `[n_vocab, n_tokens]`，其中每一列是一个 token 位置上的 logits 向量。上层采样逻辑（如 temperature、top-k、top-p）将基于这些 logits 选择下一个 token。只有 `llama_batch` 中标记了 `logits = true` 的位置才会实际输出 logits，在生成场景下通常只有最后一个位置需要。

### 10.6.3 batch 处理

`llama_decode` 天然支持 batch 处理：一次可以输入多个 token。在 prefill 阶段（处理完整 prompt），整个 prompt 的所有 token 作为一个 batch 送入，矩阵乘法的 N 维度等于 batch 中的 token 数量。这比逐 token 推理高效得多，因为矩阵乘法在 N 较大时可以更好地利用 SIMD 并行度和缓存。在 decode 阶段（逐 token 生成），batch size 为 1，此时矩阵乘法退化为矩阵向量乘，计算模式和优化策略也随之不同。

---

## 本章小结

1. `llama_decode` 是 llama.cpp 的核心推理入口，接收 `llama_batch`（token ID + 位置 + logits 掩码），输出 logits 概率分布
2. Token Embedding 通过 `ggml_get_rows` 从嵌入矩阵中按 ID 提取对应行向量，支持量化权重的自动反量化
3. 每层 Transformer Block 包含 Attention 和 FFN 两个子层，各自前置 RMSNorm 归一化，各自附带残差连接
4. SwiGLU 前馈网络使用三个投影矩阵（gate、up、down），以 `swish` 门控机制替代传统的 ReLU 激活
5. 最终隐藏状态经 RMSNorm 后通过输出投影矩阵映射到词表维度，得到用于采样的 logits 向量
6. batch 处理在 prefill 阶段显著提升吞吐量，decode 阶段则退化为矩阵向量乘，两阶段的性能特征截然不同
