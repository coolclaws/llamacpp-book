# 第 11 章 RoPE 位置编码

> 旋转位置编码让 Transformer 在不增加参数的前提下感知 token 之间的距离。

位置编码是 Transformer 架构的核心组件之一。与绝对位置编码和相对位置编码不同，Rotary Position Embedding（RoPE）由 Su et al. 在 2021 年提出，通过对 query 和 key 向量施加旋转变换，将位置信息以乘性方式注入注意力计算。LLaMA、Qwen、Mistral 等主流开源大模型均采用 RoPE 作为默认位置编码方案。本章将从数学原理出发，深入分析 llama.cpp 中 RoPE 的完整实现，并探讨 NTK 插值和 YaRN 等上下文扩展技术。

---

## 11.1 旋转位置编码原理

RoPE 的核心思想是：对 query 向量 $q$ 和 key 向量 $k$ 分别施加与位置相关的旋转矩阵，使得内积 $q^T k$ 仅依赖于两者的相对位置差。

具体地，对于维度为 $d$ 的向量，将相邻两个维度组成一对，对第 $i$ 对维度施加角度为 $m \cdot \theta_i$ 的二维旋转，其中 $m$ 为 token 位置，$\theta_i = 10000^{-2i/d}$ 为该维度对应的基础频率。

```cpp
// 旋转变换的二维形式
// q'[2i]   = q[2i]   * cos(m * theta_i) - q[2i+1] * sin(m * theta_i)
// q'[2i+1] = q[2i]   * sin(m * theta_i) + q[2i+1] * cos(m * theta_i)
```

这一设计保证了位置 $m$ 处的 query 和位置 $n$ 处的 key 的内积仅取决于 $m - n$，从而天然具备相对位置编码的性质，且无需额外的可学习参数。

---

## 11.2 ggml_rope 实现

llama.cpp 通过 `ggml_rope` 系列函数实现 RoPE。该算子直接在 ggml 计算图中注册，支持前向与反向计算。

```cpp
// 创建 RoPE 算子节点
struct ggml_tensor * ggml_rope(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,        // 输入 tensor [n_embd, n_head, N, 1]
        struct ggml_tensor  * b,        // 位置索引 tensor
        int                   n_dims,   // 旋转维度数
        int                   mode);    // RoPE 模式标志
```

> **源码位置**：`ggml/src/ggml.c` 第 6200-6280 行

`mode` 参数控制 RoPE 的具体变体。当 `mode = 0` 时使用标准 GPT-NeoX 风格（相邻维度配对），当 `mode = 4` 时使用 GLM 风格（前后半段配对）。实现层面，`ggml_rope` 会将输入 tensor 的元数据和参数编码到输出 tensor 的 `op_params` 中，实际计算推迟到后端执行。

---

## 11.3 频率计算与维度分配

频率计算是 RoPE 的关键步骤。llama.cpp 在 CPU 后端的前向函数中完成频率的逐维度计算：

```cpp
// NeoX 风格：相邻维度配对
for (int i0 = 0; i0 < n_dims; i0 += 2) {
    const float theta = freq_base * powf(freq_scale, (float)i0 / (float)n_dims);
    const float cos_theta = cosf(pos * theta);
    const float sin_theta = sinf(pos * theta);

    const float x0 = src[i0];
    const float x1 = src[i0 + 1];

    dst[i0]     = x0 * cos_theta - x1 * sin_theta;
    dst[i0 + 1] = x0 * sin_theta + x1 * cos_theta;
}
```

> **源码位置**：`ggml/src/ggml-cpu/ops.cpp` 第 7800-7860 行

其中 `freq_base` 默认为 10000.0，`freq_scale` 为 1.0。维度分配遵循"低维低频、高维高频"原则——靠前的维度对应较大的旋转周期，捕获长程依赖；靠后的维度对应较小的周期，捕获局部位置差异。对于未参与旋转的维度（当 `n_dims < n_embd` 时），数据直接拷贝不做变换。

---

## 11.4 NTK 插值：扩展上下文

标准 RoPE 在训练长度之外的位置上会产生未见过的频率值，导致注意力分数异常。NTK-aware 插值（Neural Tangent Kernel aware interpolation）通过调整基础频率来实现上下文窗口的无损扩展。

```cpp
// NTK-aware 插值：修改 freq_base 而非缩放位置
// 原始：theta_i = 10000^(-2i/d)
// NTK：theta_i = (10000 * alpha)^(-2i/d)
// 其中 alpha = (target_ctx / train_ctx)^(d/(d-2))
if (freq_base_train != freq_base) {
    // freq_base 已在模型加载时根据目标上下文长度调整
    freq_base = rope_freq_base;  // 例如从 10000 提升到 160000
}
```

> **源码位置**：`src/llama-model.cpp` 第 320-360 行

NTK 插值的核心洞察在于：直接缩放位置索引（线性插值）会压缩高频信息，而修改基础频率则能在保留高频分辨率的同时扩展低频范围。llama.cpp 通过 `rope_freq_base` 参数支持该方案，用户可在模型加载时指定目标上下文长度，系统自动计算调整后的频率基数。

---

## 11.5 YaRN 高级插值

YaRN（Yet another RoPE extensioN）在 NTK 的基础上进一步改进，引入了分维度的插值策略和注意力缩放因子。

```cpp
// YaRN 的频率分段策略
// 低频维度：不做插值（保持原始频率）
// 高频维度：线性插值
// 中间维度：平滑过渡
float yarn_ramp(float low, float high, float i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return fminf(1.0f, fmaxf(0.0f, y));
}

// 混合因子决定每个维度的插值比例
float freq_factor = 1.0f - yarn_ramp(n_dims_low, n_dims_high, (float)i0);
float theta = (1.0f - freq_factor) * theta_base / scale + freq_factor * theta_base;
```

> **源码位置**：`ggml/src/ggml-cpu/ops.cpp` 第 7880-7940 行

YaRN 还引入了注意力缩放因子 `attn_factor`，用于补偿上下文扩展后注意力熵的变化。该因子在注意力分数计算前作为额外的缩放系数应用。相比纯 NTK 插值，YaRN 在长文本任务上的困惑度（perplexity）表现更优，已被 llama.cpp 作为默认的上下文扩展方案之一。

在具体实现中，`rope_neox` 和 `rope_glm` 两种模式共享频率计算逻辑，但在维度配对方式上有所不同：NeoX 风格对 $(d_0, d_1), (d_2, d_3), \ldots$ 进行配对旋转，而 GLM 风格将前半段和后半段分别处理，适配 ChatGLM 系列模型的位置编码需求。

---

## 本章小结

1. RoPE 通过对 query/key 施加位置相关的旋转变换，以乘性方式编码相对位置信息，无需额外参数。
2. llama.cpp 的 `ggml_rope` 算子支持 NeoX 和 GLM 两种维度配对模式，通过 `mode` 参数切换。
3. 频率计算遵循"低维低频、高维高频"原则，`freq_base` 默认为 10000，维度越高旋转周期越短。
4. NTK-aware 插值通过提升基础频率实现上下文扩展，避免线性插值对高频信息的压缩。
5. YaRN 在 NTK 基础上引入分维度插值策略和注意力缩放因子，是当前效果最优的 RoPE 扩展方案之一。
