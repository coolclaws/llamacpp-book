# 第 18 章 Grammar 约束

> 让模型在自由生成的同时，严格遵守你指定的语法规则。

大语言模型的输出本质上是自由文本——它可以生成任何 token 序列。然而在实际应用中，我们常常需要模型的输出符合特定格式，例如合法的 JSON、SQL 语句或函数调用参数。llama.cpp 的 Grammar 约束机制通过在采样阶段实施语法掩码，从根本上保证输出的结构合法性。

---

## 18.1 GBNF 语法格式

llama.cpp 采用 GBNF（GGML BNF）格式来描述语法规则。GBNF 是对经典 BNF 的扩展，支持正则表达式风格的字符类和重复量词：

```
# JSON 值的 GBNF 语法定义
root   ::= value
value  ::= object | array | string | number | "true" | "false" | "null"
object ::= "{" ws (pair ("," ws pair)*)? ws "}"
pair   ::= string ws ":" ws value
array  ::= "[" ws (value ("," ws value)*)? ws "]"
string ::= "\"" ([^"\\] | "\\" .)* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
ws     ::= [ \t\n]*
```

> **源码位置**：`grammars/json.gbnf`

每条规则由规则名、`::=` 和一个或多个备选项组成。备选项之间用 `|` 分隔，支持 `*`（零或多次）、`+`（一或多次）、`?`（零或一次）等量词。字符类 `[a-z]` 和取反 `[^"]` 的语义与正则表达式一致。

---

## 18.2 语法解析与编译

GBNF 字符串的解析由 `llama_grammar_init` 触发，内部经历词法分析、规则编译两个阶段：

```cpp
// 语法解析入口
struct llama_grammar * llama_grammar_init(
    const char * grammar_str,
    const char * grammar_root) {
    // 1. 解析 GBNF 字符串为规则列表
    auto parsed = grammar_parser::parse(grammar_str);
    // 2. 找到根规则
    auto root_it = parsed.symbol_ids.find(grammar_root);
    // 3. 构建初始状态栈
    std::vector<std::vector<llama_grammar_element>> stacks =
        grammar_compute_initial_stacks(parsed.rules, root_it->second);
    // 4. 返回 grammar 对象
    return new llama_grammar { parsed.rules, stacks, {} };
}
```

> **源码位置**：`src/llama-grammar.cpp` 第 500-550 行

解析器将每条 GBNF 规则转换为 `llama_grammar_element` 数组。每个 element 包含类型（字符范围、规则引用、备选项结束等）和值。编译后的规则本质上是一个确定性下推自动机（PDA）的描述——它可以处理递归嵌套结构（如 JSON 对象内嵌对象），这是正则表达式无法做到的。

---

## 18.3 Token 掩码机制

Grammar 约束的核心在于采样阶段的 token 掩码。Grammar 采样器实现了 `llama_sampler` 接口，在 `apply` 方法中对不合法的 token 设置负无穷 logit：

```cpp
// Grammar 采样器的 apply 方法
static void llama_sampler_grammar_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    llama_sampler_grammar * ctx = (llama_sampler_grammar *) smpl->ctx;
    if (ctx->grammar) {
        // 遍历所有候选 token
        for (size_t i = 0; i < cur_p->size; i++) {
            // 将 token 解码为 UTF-8 字符序列
            const std::string & text = llama_token_to_piece(ctx->vocab, cur_p->data[i].id);
            // 检查该字符序列是否被当前语法状态接受
            if (!llama_grammar_accept_str(ctx->grammar, text)) {
                cur_p->data[i].logit = -INFINITY;  // 掩码：设为负无穷
            }
        }
    }
}
```

> **源码位置**：`src/llama-sampling.cpp` 第 650-700 行

这个过程的关键是 `llama_grammar_accept_str` 函数。它不会修改语法状态，只是测试给定的字符序列能否从当前状态栈出发被部分或完全接受。被掩码的 token 经过 softmax 后概率为零，保证不会被采样到。

值得注意的是，token 和字符并非一一对应——一个 token 可能包含多个 UTF-8 字符，甚至是不完整的字符。Grammar 引擎需要正确处理这些边界情况，包括部分匹配的 token（token 的前缀匹配了语法，但 token 尚未结束）。

---

## 18.4 Grammar 状态跟踪

当一个 token 被最终采样选中后，Grammar 采样器的 `accept` 方法会推进语法状态：

```cpp
// 接受 token 后更新语法状态
static void llama_sampler_grammar_accept(struct llama_sampler * smpl, llama_token token) {
    llama_sampler_grammar * ctx = (llama_sampler_grammar *) smpl->ctx;
    if (ctx->grammar) {
        const std::string & text = llama_token_to_piece(ctx->vocab, token);
        // 逐字符推进状态栈
        for (char c : text) {
            llama_grammar_accept_char(ctx->grammar, c);
        }
    }
}
```

> **源码位置**：`src/llama-sampling.cpp` 第 710-730 行

语法状态由一组"栈"（stacks）表示，每个栈代表自动机的一条可能执行路径。随着字符逐个消耗，不匹配的路径被淘汰，新的路径因规则引用的展开而产生。当所有栈都到达某条规则的末尾且根规则也完成时，语法接受完毕。

状态跟踪的正确性至关重要。如果状态推进出错，后续所有 token 的掩码判断都会失效，可能导致输出从某处开始偏离预期格式。

---

## 18.5 结构化输出生成

Grammar 约束最常见的应用场景是结构化输出生成，特别是 JSON 模式。llama-server 提供了便捷的 JSON mode 支持：

```cpp
// 服务器端 JSON mode 的实现
if (params.json_schema != "") {
    // 将 JSON Schema 转换为 GBNF 语法
    auto grammar_str = json_schema_to_grammar(params.json_schema);
    smpl = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
} else if (params.grammar != "") {
    // 直接使用用户提供的 GBNF 语法
    smpl = llama_sampler_init_grammar(vocab, params.grammar.c_str(), "root");
}
```

> **源码位置**：`examples/server/server.cpp` 第 1200-1230 行

llama.cpp 内置了 JSON Schema 到 GBNF 的转换器，可以根据用户提供的 JSON Schema 自动生成对应的 GBNF 规则。这意味着用户只需要描述期望的 JSON 结构，无需手写语法规则。

在实际使用中，Grammar 约束与采样器链无缝集成——Grammar 采样器通常被添加到链的靠前位置，在 Temperature 和 Top-K/Top-P 之前执行掩码。这确保了概率重分配只在合法 token 之间进行，既保证格式正确，又保留了生成的多样性。

---

## 本章小结

1. GBNF 是 llama.cpp 的语法描述格式，支持递归规则、字符类和量词，表达能力超越正则表达式。
2. 语法解析将 GBNF 编译为下推自动机描述，初始状态栈从根规则展开。
3. Token 掩码通过将不合法 token 的 logit 设为负无穷来实现硬约束，保证输出 100% 符合语法。
4. Grammar 状态随着 token 的逐字符消耗而推进，维护多条并行执行路径。
5. JSON Schema 可自动转换为 GBNF 语法，实现开箱即用的结构化 JSON 输出。
