# 第 17 章 采样器链

> 从 logits 到 token，采样器链是语言模型"开口说话"的最后一公里。

当模型完成前向推理、输出一组 logits 之后，如何从这些原始分数中选出下一个 token，是文本生成质量的关键。llama.cpp 将采样过程抽象为一条链式管道——采样器链（sampler chain），每个采样器依次对候选 token 的概率分布进行变换，最终由末端采样器做出离散选择。本章将深入剖析这条链的设计与实现。

---

## 17.1 llama_sampler 接口

llama.cpp 为所有采样器定义了统一的接口结构体 `llama_sampler`，其核心是一组函数指针：

```cpp
// 采样器接口的核心虚函数表
struct llama_sampler_i {
    const char *           (*name)  (const struct llama_sampler * smpl);
    void                   (*accept)(      struct llama_sampler * smpl, llama_token token);
    void                   (*apply) (      struct llama_sampler * smpl, llama_token_data_array * cur_p);
    void                   (*reset) (      struct llama_sampler * smpl);
    void                   (*free)  (      struct llama_sampler * smpl);
};
```

> **源码位置**：`include/llama.h` 第 1050-1080 行

其中 `apply` 是核心方法，它接收一个 `llama_token_data_array`（包含所有候选 token 的 id、logit 和概率），并就地修改这个数组——或者调整概率，或者裁剪候选集。`accept` 方法在一个 token 被最终选定后调用，用于更新采样器内部状态（如重复惩罚需要记录已生成的 token）。

每个具体采样器通过 `llama_sampler_init_xxx` 工厂函数创建，返回一个 `llama_sampler` 指针。这种面向接口的设计让采样器可以自由组合。

---

## 17.2 采样器链设计

采样器链的实现位于 `llama_sampler_chain`，本质上是一个采样器的有序数组：

```cpp
struct llama_sampler_chain {
    llama_sampler_chain_params params;
    std::vector<struct llama_sampler *> samplers;
};
```

> **源码位置**：`src/llama-sampling.cpp` 第 30-50 行

当调用 `llama_sampler_chain_apply` 时，链会按顺序遍历 `samplers` 数组，依次调用每个采样器的 `apply` 方法。这意味着前一个采样器的输出就是后一个采样器的输入，形成了一条处理管道：

```cpp
// 链式调用：依次应用每个采样器
for (auto * smpl : chain->samplers) {
    smpl->iface->apply(smpl, cur_p);
}
```

用户通过 `llama_sampler_chain_add` 向链中追加采样器，顺序即为执行顺序。典型的链配置为：重复惩罚 → Temperature → Top-K → Top-P → 最终采样（贪心或随机）。

---

## 17.3 Temperature 缩放

Temperature 是最基础的采样参数。它通过缩放 logits 来控制概率分布的"锐利度"：

```cpp
// Temperature 采样器的 apply 实现
static void llama_sampler_temp_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    const float temp = ((llama_sampler_temp *) smpl->ctx)->temp;
    for (size_t i = 0; i < cur_p->size; i++) {
        cur_p->data[i].logit /= temp;  // logit 除以温度
    }
}
```

> **源码位置**：`src/llama-sampling.cpp` 第 400-420 行

当 Temperature 趋近 0 时，分布退化为 one-hot（等价于贪心解码）；当 Temperature 大于 1 时，分布趋于均匀，输出更加随机和多样。llama.cpp 还实现了 `temp_ext`（动态温度），根据 token 熵自适应调整温度。

---

## 17.4 Top-K 与 Top-P

**Top-K** 采样只保留概率最高的 K 个候选 token，裁掉长尾噪声：

```cpp
// Top-K：排序后截断到前 K 个
static void llama_sampler_top_k_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    const int32_t k = ((llama_sampler_top_k *) smpl->ctx)->k;
    llama_sampler_top_k_impl(cur_p, k);  // 排序 + 截断
}
```

> **源码位置**：`src/llama-sampling.cpp` 第 250-280 行

**Top-P**（又称 nucleus sampling）则根据累积概率阈值进行截断。它先将 token 按概率降序排列，然后从头累加，直到累积概率超过阈值 P 为止，丢弃后续所有 token：

```cpp
// Top-P：按累积概率截断
for (size_t i = 0; i < cur_p->size; i++) {
    cum_prob += cur_p->data[i].p;
    if (cum_prob >= p && i >= min_keep - 1) {
        cur_p->size = i + 1;
        break;
    }
}
```

此外，llama.cpp 还实现了 **Min-P** 和 **Typical Sampling**。Min-P 设定一个相对于最大概率的下限（如 `min_p = 0.05` 表示丢弃概率低于最高概率 5% 的 token），在高确定性场景下自动收窄候选集；Typical Sampling 则基于信息论，保留那些"信息量接近期望值"的 token。

---

## 17.5 Mirostat 自适应采样

Mirostat 是一种基于控制论的采样算法，目标是让输出文本的困惑度（perplexity）稳定在目标值附近。llama.cpp 实现了 Mirostat v1 和 v2 两个版本：

```cpp
// Mirostat v2 核心逻辑
static void llama_sampler_mirostat_v2_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    llama_sampler_mirostat_v2 * ctx = (llama_sampler_mirostat_v2 *) smpl->ctx;
    llama_sampler_softmax_impl(cur_p);  // 先做 softmax
    // 根据当前 mu 值计算截断阈值
    float mu = ctx->mu;
    // ... 选择 surprise 值最接近 mu 的 token
    // 更新 mu：mu = mu - eta * (surprise - tau)
}
```

> **源码位置**：`src/llama-sampling.cpp` 第 500-560 行

Mirostat v2 维护一个内部状态 `mu`，每次采样后根据选中 token 的 surprise 值（负对数概率）与目标 `tau` 的差值来更新 `mu`。学习率 `eta` 控制调整速度。这使得模型在"太确定"时倾向选择更意外的 token，反之亦然，实现自适应控制。

---

## 17.6 重复惩罚与采样器排序

重复惩罚采样器通过降低已出现 token 的 logit 来抑制重复生成：

```cpp
// 对最近 last_n 个 token 施加惩罚
for (size_t i = 0; i < cur_p->size; i++) {
    if (token_in_penalty_window(cur_p->data[i].id)) {
        if (cur_p->data[i].logit > 0) {
            cur_p->data[i].logit /= penalty_repeat;
        } else {
            cur_p->data[i].logit *= penalty_repeat;
        }
        cur_p->data[i].logit -= penalty_freq * freq_count - penalty_present;
    }
}
```

> **源码位置**：`src/llama-sampling.cpp` 第 100-150 行

其中 `penalty_repeat` 是乘性惩罚，`penalty_freq` 按频次施加额外惩罚，`penalty_present` 则是存在性惩罚（只要出现过就施加固定值）。该采样器的 `accept` 方法会将新 token 追加到滑动窗口中。

采样器的排列顺序至关重要。默认顺序将重复惩罚放在 Temperature 之前，因为惩罚应作用于原始 logits 而非缩放后的值。用户可通过 `--samplers` 参数自定义排序，例如 `top_k;top_p;temp` 或 `min_p;temp`，灵活调整生成行为。

---

## 本章小结

1. `llama_sampler` 通过统一的 `apply` / `accept` 接口实现了采样器的多态性，工厂函数负责创建具体实例。
2. 采样器链以有序数组形式组织多个采样器，依次执行形成管道，顺序可由用户配置。
3. Temperature 通过除以温度值缩放 logits，控制输出的随机程度。
4. Top-K 按数量截断候选集，Top-P 按累积概率截断，Min-P 按相对概率过滤。
5. Mirostat 通过控制论反馈机制维持稳定的困惑度，适合长文本生成。
6. 重复惩罚包含乘性、频次和存在性三种机制，应在 Temperature 缩放之前施加。
