# 第 20 章 llama-cli 与 llama-bench

> 命令行是 llama.cpp 的第一个用户界面，也是最忠实的性能度量衡。

llama-cli（原名 main）是 llama.cpp 项目中最经典的交互式推理工具，而 llama-bench 则是专门用于基准测试的性能分析工具。两者一个面向日常使用，一个面向性能调优，共同构成了 llama.cpp 命令行生态的核心。本章将分析这两个工具的架构与实现细节。

---

## 20.1 llama-cli 交互模式

llama-cli 支持两种主要运行模式：交互模式（interactive）和单次生成模式（one-shot）。交互模式下，用户可以进行多轮对话：

```cpp
// llama-cli 主循环（交互模式）
int main(int argc, char ** argv) {
    gpt_params params;
    gpt_params_parse(argc, argv, params);

    // 加载模型和上下文
    llama_model * model = llama_model_load_from_file(params.model.c_str(), mparams);
    llama_context * ctx = llama_init_from_model(model, cparams);

    // 处理系统提示词
    if (!params.prompt.empty()) {
        eval_prompt(ctx, params.prompt);
    }

    // 交互主循环
    while (true) {
        std::string input = read_user_input();  // 从 stdin 读取
        if (input == "/quit") break;

        // Tokenize 并追加到上下文
        std::vector<llama_token> tokens = llama_tokenize(ctx, input, false);
        eval_tokens(ctx, tokens);

        // 生成回复
        while (!should_stop()) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            printf("%s", llama_token_to_piece(model, id).c_str());
            eval_token(ctx, id);
        }
    }
}
```

> **源码位置**：`examples/main/main.cpp` 第 200-350 行

交互模式的核心在于 KV cache 的累积——每轮对话的上下文不会清除，新输入追加到已有序列之后。当 KV cache 即将满时，llama-cli 会自动触发上下文截断或滑动窗口策略，丢弃最早的部分 token 以腾出空间。

单次生成模式则更简单：读取 prompt、生成指定数量的 token、输出结果后退出。这种模式适合脚本化批处理任务。

---

## 20.2 命令行参数解析

llama-cli 拥有极其丰富的命令行参数体系，参数解析由 `gpt_params_parse` 函数统一处理：

```cpp
// 常用参数结构
struct gpt_params {
    std::string model = "";          // -m, --model
    std::string prompt = "";         // -p, --prompt
    int n_predict = -1;              // -n, 生成 token 数
    int n_ctx = 4096;                // -c, 上下文长度
    int n_batch = 2048;              // -b, batch 大小
    int n_gpu_layers = 0;            // -ngl, GPU 卸载层数
    float temp = 0.8f;              // --temp
    float top_p = 0.95f;            // --top-p
    int top_k = 40;                 // --top-k
    float repeat_penalty = 1.1f;    // --repeat-penalty
    std::string grammar = "";       // --grammar
    std::string lora_adapter = "";  // --lora
    // ... 上百个参数
};
```

> **源码位置**：`common/common.h` 第 50-200 行

参数解析采用手写的命令行解析器，支持短参数（如 `-m`）和长参数（如 `--model`）两种形式。部分关键参数如 `--n-gpu-layers` 直接影响模型加载策略，`--ctx-size` 决定 KV cache 的最大容量，而 `--flash-attn` 则切换注意力计算的实现方式。

参数体系还支持通过文件加载预设配置：

```bash
# 使用参数文件
./llama-cli --config params.txt
```

---

## 20.3 对话模板与格式化

为了正确处理多轮对话，llama-cli 需要将用户输入格式化为模型期望的模板格式：

```cpp
// 聊天模板应用
static std::string apply_chat_template(
    const llama_model * model,
    const std::vector<chat_message> & messages,
    bool add_generation_prompt) {

    // 从模型元数据中读取模板
    const char * tmpl = llama_model_chat_template(model);

    // 使用 Jinja2 风格的模板引擎渲染
    // ChatML 格式示例输出：
    // <|im_start|>system\nYou are helpful.<|im_end|>\n
    // <|im_start|>user\nHello<|im_end|>\n
    // <|im_start|>assistant\n
    std::string result = llama_chat_apply_template(tmpl, messages, add_generation_prompt);
    return result;
}
```

> **源码位置**：`common/common.cpp` 第 800-850 行

不同模型家族使用不同的对话模板：Llama 系列使用 `[INST]...[/INST]` 格式，ChatML 使用 `<|im_start|>...<|im_end|>` 格式，Gemma 使用 `<start_of_turn>...<end_of_turn>` 格式等。模板信息通常嵌入在 GGUF 文件的元数据中，llama-cli 会自动检测并应用。用户也可以通过 `--chat-template` 参数手动指定。

---

## 20.4 llama-bench 性能测试

llama-bench 是 llama.cpp 的官方基准测试工具，专注于测量推理性能的核心指标：

```cpp
// llama-bench 的测试矩阵
struct bench_params {
    std::vector<std::string> model;     // 支持多模型对比
    std::vector<int> n_prompt;          // prompt 长度列表，如 512,1024
    std::vector<int> n_gen;             // 生成长度列表，如 128,256
    std::vector<int> n_batch;           // batch 大小列表
    std::vector<int> n_gpu_layers;      // GPU 层数列表
    int reps = 3;                       // 重复次数（取平均）
};
```

> **源码位置**：`examples/llama-bench/llama-bench.cpp` 第 50-100 行

llama-bench 采用笛卡尔积的方式组合所有参数维度，自动生成测试矩阵。对于每组参数组合，它分别测量 prompt evaluation（预填充）和 text generation（自回归生成）两个阶段的性能：

```cpp
// 测量 prompt eval 性能
double t_start = ggml_time_us();
llama_decode(ctx, llama_batch_get_one(tokens.data(), n_prompt));
double t_end = ggml_time_us();
double pp_speed = n_prompt / ((t_end - t_start) / 1e6);  // tokens/sec

// 测量 generation 性能
t_start = ggml_time_us();
for (int i = 0; i < n_gen; i++) {
    llama_decode(ctx, llama_batch_get_one(&token, 1));
}
t_end = ggml_time_us();
double tg_speed = n_gen / ((t_end - t_start) / 1e6);  // tokens/sec
```

结果以表格形式输出，支持 Markdown 和 CSV 格式，方便在不同硬件和量化方案之间进行横向比较。

---

## 20.5 性能指标解读

理解 llama-bench 输出的指标对于性能调优至关重要：

```
| model       |  size | backend | ngl | pp512  | tg128  |
|-------------|------:|---------|----:|-------:|-------:|
| llama-7B Q4 | 3.6GB | CUDA    |  35 | 3250.5 |  125.3 |
| llama-7B Q8 | 6.7GB | CUDA    |  35 | 2980.1 |  108.7 |
| llama-7B F16|13.0GB | CUDA    |  35 | 2650.3 |   95.2 |
```

**pp512**（prompt processing 512 tokens）反映预填充阶段的吞吐量，单位为 tokens/sec。这个阶段是计算密集型的，通常受限于 GPU 的矩阵乘法算力，因此 pp 速度通常远高于 tg 速度。

**tg128**（text generation 128 tokens）反映自回归生成阶段的速度。这个阶段每步只处理一个 token，是典型的内存带宽瓶颈场景——GPU 的计算单元大部分时间在等待权重数据从显存传输到计算核心。

两个指标的比值通常在 20-50 倍之间。量化等级对 tg 的影响更为显著，因为更小的权重意味着更少的内存搬运量。`n_gpu_layers` 参数的效果也很直观：当所有层都卸载到 GPU 时性能最优，部分卸载则需要在 CPU 和 GPU 之间来回传输中间结果。

---

## 本章小结

1. llama-cli 支持交互式多轮对话和单次生成两种模式，通过 KV cache 累积实现上下文保持。
2. 命令行参数体系覆盖模型加载、上下文配置、采样参数等上百个选项，支持文件预设。
3. 对话模板从 GGUF 元数据自动加载，支持 ChatML、Llama、Gemma 等多种格式。
4. llama-bench 通过笛卡尔积测试矩阵自动化性能基准测试，分别测量 pp 和 tg 两阶段。
5. pp 速度反映计算吞吐、tg 速度反映内存带宽，两者的分析对硬件选型和量化方案选择具有指导意义。
