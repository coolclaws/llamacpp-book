# 第 22 章 投机解码与并行解码

> 用小模型"猜"，用大模型"验"，以算力换时延。

自回归语言模型的推理存在一个根本矛盾：每个 token 必须等前一个 token 生成后才能开始计算，导致生成速度受限于单步推理延迟而非硬件吞吐。投机解码（Speculative Decoding）巧妙地打破了这个串行瓶颈——让一个快速的小模型提前"猜测"多个未来 token，再用目标大模型一次性验证，在数学上保证输出分布与原始模型完全一致。本章将详细分析这一加速技术的原理与实现。

---

## 22.1 投机解码原理

投机解码的理论基础由 Leviathan 等人于 2023 年提出。其核心思想可以类比为"先写草稿再审核"：

```
传统自回归：  [t1] -> [t2] -> [t3] -> [t4] -> [t5]  （5 步串行）

投机解码：
  Draft:      [t1, t2, t3, t4, t5]  （小模型快速猜测 5 个 token）
  Verify:     [✓,  ✓,  ✓,  ✗,  -]  （大模型一次性验证）
  Result:     [t1, t2, t3, t4']      （接受前 3 个，用大模型的 t4' 替换）
```

关键在于验证步骤。大模型对整个候选序列做一次前向推理（prompt evaluation 模式），得到每个位置的完整概率分布。然后逐位比较 draft token 是否"可接受"——如果 draft 模型在某位置选择的 token 概率低于目标模型给出的概率，则按一定概率拒绝。一旦某个 token 被拒绝，该位置及其后续所有 token 都被丢弃，用目标模型的分布重新采样。

```cpp
// 投机解码的高层流程
while (n_generated < n_predict) {
    // 1. Draft 阶段：小模型快速生成 K 个候选 token
    std::vector<llama_token> draft = draft_model_generate(ctx_draft, K);

    // 2. Verify 阶段：大模型一次性评估所有候选
    llama_decode(ctx_target, llama_batch_from_tokens(draft));

    // 3. Accept/Reject：逐个检查并决定接受或拒绝
    int n_accepted = speculative_accept(ctx_target, draft);
    // n_accepted 个 token 被确认，至少保证输出 1 个 token
}
```

---

## 22.2 Draft Model 与验证

Draft model 的选择直接影响投机解码的加速效果。理想的 draft model 应该满足两个条件：推理速度远快于目标模型，且输出分布与目标模型尽量接近。

```cpp
// llama-speculative 中的 draft model 初始化
llama_model * model_target = llama_model_load_from_file(params.model.c_str(), mparams);
llama_model * model_draft  = llama_model_load_from_file(params.model_draft.c_str(), mparams_draft);

// 为两个模型分别创建上下文
llama_context * ctx_target = llama_init_from_model(model_target, cparams_target);
llama_context * ctx_draft  = llama_init_from_model(model_draft,  cparams_draft);
```

> **源码位置**：`examples/speculative/speculative.cpp` 第 50-100 行

常见的 draft model 配对策略包括：使用同一模型家族的小号版本（如 Llama-70B + Llama-7B）、使用更低量化精度的同一模型（如 Q8_0 + Q2_K），或使用专门为投机解码训练的蒸馏模型。

验证阶段利用了大模型 prompt evaluation 的高吞吐特性。由于 prompt eval 可以并行处理整个序列（batch size = K），其耗时远低于 K 次自回归生成。假设一次 prompt eval（K 个 token）的耗时约等于 2-3 次自回归生成，那么只要平均接受率超过 50%，投机解码就有正收益。

---

## 22.3 llama-speculative 实现

llama.cpp 在 `examples/speculative` 目录下提供了完整的投机解码实现：

```cpp
// 主循环的核心结构
while (n_remaining > 0) {
    // Step 1: 使用 draft model 生成 n_draft 个候选 token
    llama_batch batch_draft = llama_batch_init(n_draft, 0, 1);
    for (int i = 0; i < n_draft; i++) {
        llama_token id = llama_sampler_sample(smpl_draft, ctx_draft, -1);
        draft_tokens.push_back(id);
        llama_batch_add(batch_draft, id, n_past_draft + i, {0}, true);
        llama_decode(ctx_draft, batch_draft);
        llama_batch_clear(batch_draft);
    }

    // Step 2: 将原始 token + draft tokens 一起送入 target model
    llama_batch batch_target = llama_batch_init(n_draft + 1, 0, 1);
    for (int i = 0; i <= n_draft; i++) {
        llama_batch_add(batch_target, tokens[i], n_past_target + i, {0}, true);
    }
    llama_decode(ctx_target, batch_target);

    // Step 3: 验证每个 draft token
    int n_accept = 0;
    for (int i = 0; i < n_draft; i++) {
        float p_target = get_prob(ctx_target, i, draft_tokens[i]);
        float p_draft  = get_prob(ctx_draft,  i, draft_tokens[i]);

        // 接受条件
        if (p_target >= p_draft || rand_uniform() < p_target / p_draft) {
            n_accept++;
        } else {
            break;  // 拒绝后停止
        }
    }
}
```

> **源码位置**：`examples/speculative/speculative.cpp` 第 150-250 行

实现中有几个关键细节需要注意。首先，draft model 和 target model 必须使用相同的 tokenizer，否则 token id 的含义不一致将导致验证失效。其次，两个模型的 KV cache 需要独立管理——当 draft token 被拒绝时，draft model 的 KV cache 需要回滚到拒绝点。

---

## 22.4 接受-拒绝采样

接受-拒绝机制是投机解码理论正确性的核心保证。对于 draft model 提出的 token $x$，接受概率为：

```cpp
// 接受概率计算
// p(x) = target 模型给出的概率
// q(x) = draft 模型给出的概率
float accept_prob = std::min(1.0f, p_target[x] / p_draft[x]);

// 如果被拒绝，从修正分布中重新采样
// p_adjusted(x) = max(0, p_target(x) - p_draft(x))
// 然后归一化
if (!accepted) {
    for (int i = 0; i < n_vocab; i++) {
        adjusted[i] = std::max(0.0f, p_target[i] - p_draft[i]);
    }
    normalize(adjusted);
    token = sample_from(adjusted);
}
```

> **源码位置**：`examples/speculative/speculative.cpp` 第 260-310 行

这个设计保证了一个关键性质：无论 draft model 的质量如何，投机解码的最终输出分布与仅使用 target model 的输出分布完全一致。证明的直觉是：接受时使用 target 分布，拒绝时使用补偿分布，两者加权后恰好等于 target 分布本身。

当 draft model 与 target model 的分布高度一致时，接受率接近 100%，加速效果最大。反之，如果两个模型的分布差异很大，大部分 draft token 会被拒绝，退化为普通的自回归生成（但不会更慢，因为至少保证每轮输出一个 token）。

---

## 22.5 加速效果分析

投机解码的加速比取决于三个核心因素：

```
加速比 ≈ 平均接受长度 / (draft 生成耗时 + 验证耗时)
       ≈ E[accepted] / (K * t_draft + t_verify)
```

其中 `K` 是每轮猜测的 token 数，`t_draft` 是 draft model 生成单个 token 的耗时，`t_verify` 是 target model 验证整批 token 的耗时。典型场景下的性能表现：

```
# 实测数据示例（Llama-70B-Q4 + Llama-7B-Q4，RTX 4090）
| K (draft) | Accept Rate | Speedup |
|-----------|-------------|---------|
|     3     |    75%      |  1.8x   |
|     5     |    70%      |  2.2x   |
|     8     |    65%      |  2.5x   |
|    12     |    60%      |  2.3x   |  <- K 过大反而下降
```

K 值存在一个最优区间：太小则无法充分利用 target model 的并行处理能力，太大则后面的 draft token 接受率急剧下降（误差累积效应）。实践中 K = 5-8 通常是较好的选择。

加速效果还与生成内容的可预测性有关。对于确定性较高的文本（如代码补全、格式化输出），draft model 的猜测准确率高，加速效果显著。对于创造性较强的文本（如创意写作），加速效果会有所下降。

---

## 22.6 Prompt Lookup 解码

除了使用 draft model，llama.cpp 还支持一种更轻量的投机策略——Prompt Lookup 解码。它利用输入 prompt 本身作为 draft 来源：

```cpp
// Prompt Lookup 解码
// 在已有 prompt 和生成历史中查找匹配当前上下文的片段
std::vector<llama_token> prompt_lookup_draft(
    const std::vector<llama_token> & all_tokens,
    int n_context,
    int n_draft) {

    std::vector<llama_token> draft;
    // 取最近 n_context 个 token 作为查找模式
    auto pattern = std::vector<llama_token>(
        all_tokens.end() - n_context, all_tokens.end());

    // 在 prompt 中搜索匹配的子序列
    for (size_t i = 0; i + n_context < all_tokens.size() - n_context; i++) {
        if (std::equal(pattern.begin(), pattern.end(), all_tokens.begin() + i)) {
            // 找到匹配！取后续 token 作为 draft
            for (int j = 0; j < n_draft && i + n_context + j < all_tokens.size(); j++) {
                draft.push_back(all_tokens[i + n_context + j]);
            }
            break;
        }
    }
    return draft;
}
```

> **源码位置**：`examples/lookup/lookup.cpp` 第 30-70 行

Prompt Lookup 的原理是：如果 prompt 中存在与当前生成上下文相似的片段，那么 prompt 中紧跟该片段的 token 很可能也是模型接下来会生成的内容。这在摘要、翻译和代码编辑等任务中特别有效——因为输出往往会大量复用输入内容。

这种方法的优势是完全不需要额外的 draft model，零额外内存开销。缺点是只能在 prompt 内容与输出内容有重叠时才有效。llama.cpp 通过 `--lookup-ngram-min` 参数控制最小匹配长度，避免过短的匹配引入噪声。

---

## 本章小结

1. 投机解码通过"小模型猜测 + 大模型验证"的范式，将串行的自回归生成转化为部分并行，数学上保证输出分布不变。
2. Draft model 应与 target model 使用相同的 tokenizer，常见配对策略包括同族小模型和低量化版本。
3. llama-speculative 实现了完整的 draft-verify 循环，包括 KV cache 的独立管理和回滚机制。
4. 接受-拒绝采样通过 `min(1, p_target/p_draft)` 和修正分布保证输出的分布一致性。
5. 加速比受 draft 长度、接受率和模型速度比共同影响，K = 5-8 通常为最优区间。
6. Prompt Lookup 解码利用输入内容作为 draft 来源，无需额外模型，在摘要和翻译任务中效果显著。
