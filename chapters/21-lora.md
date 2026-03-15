# 第 21 章 LoRA 推理

> 用不到百分之一的参数，撬动整个模型的行为。

LoRA（Low-Rank Adaptation）是当前最流行的大模型微调技术之一。它的核心思想是冻结预训练权重，只训练两个低秩矩阵来表示权重的增量更新。llama.cpp 在推理端完整支持 LoRA adapter 的加载与应用，使用户可以在不修改基础模型文件的情况下切换不同的微调版本。本章将深入分析 LoRA 推理的完整链路。

---

## 21.1 LoRA 原理

LoRA 的数学基础非常直观。对于预训练模型中的某个权重矩阵 $W_0 \in \mathbb{R}^{d \times k}$，LoRA 不直接修改它，而是引入一个低秩分解的增量：

```
W = W_0 + alpha * B @ A
```

其中 $A \in \mathbb{R}^{r \times k}$、$B \in \mathbb{R}^{d \times r}$，$r$ 是秩（rank），通常取 8、16 或 64，远小于 $d$ 和 $k$（可能是 4096 或更大）。`alpha` 是缩放因子，控制 adapter 对原始权重的影响强度。

```cpp
// LoRA 的前向传播等价计算
// 原始：y = x @ W_0^T
// LoRA：y = x @ W_0^T + alpha * x @ A^T @ B^T
//          = x @ (W_0 + alpha * B @ A)^T
```

由于 $r \ll d$，LoRA adapter 的参数量极小。以 Llama-7B 为例，rank=16 的 LoRA adapter 通常只有几十 MB，而基础模型有 13 GB（FP16）。训练时只需更新 A 和 B 矩阵，梯度计算量和显存占用大幅减少。

---

## 21.2 Adapter 文件格式

llama.cpp 支持 GGUF 格式的 LoRA adapter 文件。Adapter 文件的结构与模型文件类似，包含元数据和张量数据：

```cpp
// GGUF LoRA adapter 文件的关键元数据
// general.type = "adapter"
// general.architecture = "llama"
// adapter.type = "lora"
// adapter.lora.alpha = 16.0

// 张量命名约定：
// blk.{layer}.attn_q.weight.loraA  -> A 矩阵
// blk.{layer}.attn_q.weight.loraB  -> B 矩阵
// blk.{layer}.attn_v.weight.loraA
// blk.{layer}.attn_v.weight.loraB
// blk.{layer}.ffn_gate.weight.loraA
// blk.{layer}.ffn_gate.weight.loraB
// ...
```

> **源码位置**：`src/llama-adapter.cpp` 第 30-80 行

每个被适配的权重矩阵对应两个张量：`loraA` 和 `loraB`。不是所有权重都需要 adapter——典型配置只适配注意力层的 Q、K、V 投影矩阵，更激进的配置会额外适配 FFN 层。adapter 的张量可以使用与基础模型不同的量化类型，例如基础模型用 Q4_K_M 而 adapter 用 F16。

---

## 21.3 Adapter 加载

LoRA adapter 的加载由 `llama_lora_adapter_init` 函数完成：

```cpp
// LoRA adapter 加载流程
struct llama_lora_adapter * llama_lora_adapter_init(
    struct llama_model * model,
    const char * path_lora) {

    // 1. 打开 GGUF 文件并读取元数据
    gguf_context * gguf = gguf_init_from_file(path_lora, gguf_params);
    float alpha = gguf_get_val_f32(gguf, "adapter.lora.alpha");

    // 2. 创建 adapter 对象
    llama_lora_adapter * adapter = new llama_lora_adapter;
    adapter->alpha = alpha;

    // 3. 遍历所有张量，匹配到基础模型的对应权重
    for (int i = 0; i < gguf_get_n_tensors(gguf); i++) {
        const char * name = gguf_get_tensor_name(gguf, i);
        // 解析张量名，确定目标层和矩阵类型（A 或 B）
        // 如 "blk.0.attn_q.weight.loraA" -> layer=0, target=attn_q, type=A
        adapter->ab_map[target_name] = { tensorA, tensorB };
    }
    return adapter;
}
```

> **源码位置**：`src/llama-adapter.cpp` 第 100-180 行

加载过程会验证 adapter 与基础模型的兼容性，包括架构类型和词表大小。张量数据可以通过 mmap 方式映射到内存，避免不必要的拷贝。加载完成后，adapter 对象被关联到模型上，但此时尚未修改任何权重。

---

## 21.4 权重合并计算

LoRA 权重的实际应用发生在推理的计算图构建阶段。llama.cpp 采用"运行时合并"策略，在构建计算图时动态插入 LoRA 计算节点：

```cpp
// 构建包含 LoRA 的计算图
struct ggml_tensor * llm_build_lora_mm(
    struct ggml_context * ctx,
    struct ggml_tensor * W,      // 基础权重
    struct ggml_tensor * x,      // 输入
    struct llama_lora_adapter * adapter) {

    // 基础计算：y = x @ W^T
    struct ggml_tensor * y = ggml_mul_mat(ctx, W, x);

    // 查找是否有对应的 LoRA adapter
    auto it = adapter->ab_map.find(W->name);
    if (it != adapter->ab_map.end()) {
        auto & [A, B] = it->second;
        float scale = adapter->alpha / (float) A->ne[0]; // alpha / rank

        // LoRA 增量：delta = scale * x @ A^T @ B^T
        struct ggml_tensor * xA = ggml_mul_mat(ctx, A, x);
        struct ggml_tensor * xAB = ggml_mul_mat(ctx, B, xA);
        xAB = ggml_scale(ctx, xAB, scale);

        y = ggml_add(ctx, y, xAB);
    }
    return y;
}
```

> **源码位置**：`src/llama.cpp` 第 6800-6850 行

这种方法的优势在于基础权重完全不被修改。每次前向推理时，LoRA 的贡献作为独立的计算分支添加到计算图中。缩放因子 `alpha / rank` 是标准的 LoRA 缩放公式，确保不同 rank 下 adapter 的影响强度大致一致。

计算效率方面，由于 LoRA 的 rank 很小，`x @ A^T` 产生的中间结果维度为 `(seq_len, rank)`，后续的 `@ B^T` 计算量也很小。相比直接修改整个权重矩阵，运行时计算的额外开销通常不到 5%。

---

## 21.5 多 Adapter 支持

llama.cpp 支持同时加载和应用多个 LoRA adapter，每个 adapter 可以设置独立的缩放系数：

```cpp
// 加载多个 adapter 并设置不同权重
llama_lora_adapter * adapter1 = llama_lora_adapter_init(model, "adapter_chat.gguf");
llama_lora_adapter * adapter2 = llama_lora_adapter_init(model, "adapter_code.gguf");

// 设置 adapter 权重（缩放系数）
llama_lora_adapter_set(ctx, adapter1, 0.8f);  // 80% 强度
llama_lora_adapter_set(ctx, adapter2, 0.5f);  // 50% 强度
```

> **源码位置**：`include/llama.h` 第 900-920 行

多 adapter 的合并是线性叠加的：

```
W = W_0 + s1 * alpha1 * B1 @ A1 + s2 * alpha2 * B2 @ A2
```

其中 `s1`、`s2` 是用户设定的缩放系数。这允许将不同能力的 adapter 进行混合，例如将"对话能力 adapter"和"编程能力 adapter"按比例叠加。

用户还可以在运行时动态移除 adapter：

```cpp
// 移除指定 adapter
llama_lora_adapter_remove(ctx, adapter1);

// 清除所有 adapter
llama_lora_adapter_clear(ctx);
```

由于 LoRA 不修改基础权重，移除操作是即时生效的——只需从计算图中去掉对应的分支即可。这种灵活性使得 llama.cpp 可以在同一个基础模型上为不同用户或不同任务动态切换 adapter，无需重新加载模型。

---

## 本章小结

1. LoRA 通过低秩分解 $W = W_0 + \alpha \cdot B \times A$ 实现高效微调，adapter 参数量远小于原始模型。
2. Adapter 文件采用 GGUF 格式，包含 loraA 和 loraB 张量对，以及 alpha 缩放元数据。
3. 加载过程通过张量名匹配将 adapter 关联到基础模型的对应权重，支持 mmap 映射。
4. 运行时合并在计算图中动态插入 LoRA 分支，基础权重保持不变，额外计算开销极小。
5. 多 adapter 支持线性叠加和独立缩放，可在运行时动态加载和移除，无需重新加载模型。
