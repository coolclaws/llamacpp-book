# 第 19 章 llama-server

> 一个可执行文件，就是一整套 OpenAI 兼容的推理服务。

llama-server 是 llama.cpp 生态中最重要的用户入口之一。它将模型推理能力封装为 HTTP 服务，提供与 OpenAI API 兼容的接口，使得任何支持 OpenAI SDK 的应用程序都能无缝切换到本地推理。本章将从架构到实现，全面剖析这个轻量级但功能完备的推理服务器。

---

## 19.1 服务器架构

llama-server 基于 cpp-httplib 这个轻量级 C++ HTTP 库构建，整体架构分为三层：

```cpp
// 服务器初始化主流程
int main(int argc, char ** argv) {
    // 1. 解析参数并加载模型
    server_params params;
    server_params_parse(argc, argv, params);

    llama_model * model = llama_model_load_from_file(params.model.c_str(), mparams);
    llama_context * ctx = llama_init_from_model(model, cparams);

    // 2. 初始化 HTTP 服务器
    httplib::Server svr;

    // 3. 注册路由
    svr.Post("/v1/chat/completions", handle_chat_completions);
    svr.Post("/v1/completions",      handle_completions);
    svr.Post("/v1/embeddings",       handle_embeddings);
    svr.Get ("/health",              handle_health);

    // 4. 启动监听
    svr.listen(params.hostname, params.port);
}
```

> **源码位置**：`examples/server/server.cpp` 第 3000-3100 行

服务器在启动时完成模型加载（这通常是最耗时的步骤），之后通过事件循环处理 HTTP 请求。内部维护一个 `server_context` 对象，管理所有推理 slot 和请求队列。cpp-httplib 使用线程池处理并发连接，每个请求在独立线程中执行路由回调。

---

## 19.2 OpenAI 兼容 API

llama-server 实现了 OpenAI API 的核心端点，使得 ChatGPT 生态的工具链可以直接对接：

```cpp
// /v1/chat/completions 处理逻辑
static void handle_chat_completions(const httplib::Request & req, httplib::Response & res) {
    json body = json::parse(req.body);

    // 1. 提取消息列表并应用聊天模板
    std::vector<chat_message> messages = parse_messages(body["messages"]);
    std::string prompt = apply_chat_template(messages);

    // 2. 解析采样参数
    float temperature = body.value("temperature", 0.7f);
    int max_tokens    = body.value("max_tokens", 256);

    // 3. 创建推理任务并加入队列
    server_task task;
    task.prompt = prompt;
    task.params.temp = temperature;
    task.params.n_predict = max_tokens;

    // 4. 根据 stream 参数选择输出模式
    if (body.value("stream", false)) {
        handle_streaming(task, res);
    } else {
        handle_blocking(task, res);
    }
}
```

> **源码位置**：`examples/server/server.cpp` 第 1800-1900 行

响应格式严格遵循 OpenAI 的 JSON 结构，包括 `choices` 数组、`usage` 统计（prompt_tokens、completion_tokens）以及 `finish_reason` 字段。对于 Chat Completions，服务器内部调用模型的聊天模板（chat template）将消息列表转换为模型期望的 prompt 格式，如 ChatML 或 Llama 格式。

---

## 19.3 请求队列与 Slot 并发

为了支持多用户并发访问，llama-server 实现了 slot 机制。每个 slot 代表一个独立的推理上下文：

```cpp
// Slot 结构体定义
struct server_slot {
    int id;
    int id_task;
    enum slot_state state;  // IDLE, PROCESSING

    llama_context * ctx;
    llama_batch batch;

    // KV cache 区间：每个 slot 占用 KV cache 的一个连续段
    int n_past;     // 已处理的 token 数
    int ga_i;       // group-attention 索引

    std::string prompt;
    std::vector<llama_token> tokens;
    // ...
};
```

> **源码位置**：`examples/server/server.cpp` 第 200-280 行

服务器启动时根据 `--parallel` 参数创建固定数量的 slot（默认为 1）。所有 slot 共享同一个 `llama_context`，但各自拥有独立的 KV cache 区间。请求队列 `server_queue` 负责接收新任务并分配到空闲 slot：

```cpp
// 主循环：调度任务到空闲 slot
void server_context::update_slots() {
    for (auto & slot : slots) {
        if (slot.state == SLOT_STATE_IDLE && !queue.empty()) {
            server_task task = queue.pop();
            slot.state = SLOT_STATE_PROCESSING;
            slot.prompt = task.prompt;
            slot_init_batch(slot);
        }
        if (slot.state == SLOT_STATE_PROCESSING) {
            slot_decode_step(slot);  // 执行一步解码
        }
    }
}
```

这个主循环在独立线程中运行，每次迭代处理所有活跃 slot 的一步解码。由于多个 slot 共享模型权重和计算图，内存开销远小于启动多个独立进程。

---

## 19.4 SSE 流式输出

流式输出通过 Server-Sent Events（SSE）协议实现，客户端在请求中设置 `"stream": true` 即可启用：

```cpp
// SSE 流式响应
static void handle_streaming(server_task & task, httplib::Response & res) {
    res.set_header("Content-Type", "text/event-stream");
    res.set_header("Cache-Control", "no-cache");

    res.set_chunked_content_provider("text/event-stream",
        [&task](size_t offset, httplib::DataSink & sink) {
            while (true) {
                server_task_result result = task.next_result();
                if (result.stop) {
                    // 发送结束标记
                    sink.write("data: [DONE]\n\n", 15);
                    sink.done();
                    return false;
                }
                // 构造 SSE 数据帧
                json chunk = format_chat_chunk(result);
                std::string data = "data: " + chunk.dump() + "\n\n";
                sink.write(data.c_str(), data.size());
            }
        }
    );
}
```

> **源码位置**：`examples/server/server.cpp` 第 2000-2060 行

每生成一个 token，服务器就构造一个符合 OpenAI 格式的 SSE 数据帧发送给客户端。每帧包含一个 `delta` 对象，其中 `content` 字段为新生成的文本片段。流式输出的关键优势是首 token 延迟（Time-to-First-Token）极低——用户无需等待完整响应生成完毕就能看到输出开始出现。

---

## 19.5 Embedding 端点

除了文本生成，llama-server 还提供文本嵌入（embedding）服务：

```cpp
// /v1/embeddings 处理逻辑
static void handle_embeddings(const httplib::Request & req, httplib::Response & res) {
    json body = json::parse(req.body);
    std::string input = body["input"];

    // 1. Tokenize 输入
    std::vector<llama_token> tokens = llama_tokenize(ctx, input, true);

    // 2. 前向推理（仅 prompt eval，无需生成）
    llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));

    // 3. 提取嵌入向量
    float * embd = llama_get_embeddings(ctx);
    int n_embd = llama_n_embd(model);

    // 4. 可选：L2 归一化
    normalize_embedding(embd, n_embd);

    // 5. 构造响应
    json response = {
        {"object", "list"},
        {"data", {{{"embedding", std::vector<float>(embd, embd + n_embd)}}}},
    };
    res.set_content(response.dump(), "application/json");
}
```

> **源码位置**：`examples/server/server.cpp` 第 2200-2260 行

嵌入端点需要模型在编译时启用 pooling 支持。服务器使用模型最后一层的隐藏状态（通常是所有 token 的平均池化或 CLS token 的输出）作为文本的向量表示。返回的向量维度与模型的 `n_embd` 一致，可直接用于语义搜索、聚类等下游任务。

---

## 本章小结

1. llama-server 基于 cpp-httplib 构建，启动时加载模型，之后通过 HTTP 路由处理推理请求。
2. OpenAI 兼容 API 覆盖 Chat Completions、Completions 和 Embeddings 端点，支持现有工具链无缝对接。
3. Slot 机制允许多个请求共享同一个模型上下文，通过独立 KV cache 区间实现并发推理。
4. SSE 流式输出在每个 token 生成后立即推送，显著降低首 token 延迟。
5. Embedding 端点通过前向推理提取文本向量，支持 L2 归一化和批量请求。
