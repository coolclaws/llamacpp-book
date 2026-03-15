# 第 9 章 内存管理

> 在大模型推理中，内存不是充裕的资源而是稀缺的约束——每一字节都值得精心规划。

一个 7B 参数的模型即使以 4-bit 量化存储，也需要约 3.5 GB 内存。再加上 KV Cache、中间激活值和工作缓冲区，内存管理的质量直接决定了能否在有限硬件上运行大模型。本章将剖析 ggml 的 arena 分配器、后端缓冲区系统、KV Cache 的内存布局以及 scratch buffer 的复用策略。

---

## 9.1 ggml_context 与 arena 分配

### 9.1.1 arena 分配器的设计哲学

ggml 没有为每个张量单独调用 `malloc`，而是采用了 arena（竞技场）分配模式：预先分配一大块连续内存，然后在其中线性地"切割"出每个张量的空间。这种方式有三个优势：分配速度极快（只需移动指针）、无内存碎片、释放时一次 `free` 全部回收。

`ggml_context` 就是这个 arena 的管理者：

```cpp
struct ggml_context {
    size_t mem_size;          // arena 总大小
    void * mem_buffer;        // arena 起始地址
    bool   mem_buffer_owned;  // 是否由 context 负责释放
    int    n_objects;         // 已分配的对象数
    struct ggml_object * objects_begin; // 对象链表头
    struct ggml_object * objects_end;   // 对象链表尾
};
```

> **源码位置**：`ggml/src/ggml.c` 第 200-230 行

每次通过 `ggml_new_tensor()` 创建张量时，ggml 在 arena 中顺序分配空间，既包括 `ggml_tensor` 结构体本身，也包括其 `data` 指向的数据区域。所有分配都被串联在 `ggml_object` 链表上，用于遍历和调试。

### 9.1.2 对象头 ggml_object

每个分配的对象前面都有一个 `ggml_object` 头部：

```cpp
struct ggml_object {
    size_t offs;               // 在 arena 中的偏移
    size_t size;               // 对象大小（含对齐填充）
    struct ggml_object * next; // 链表下一个对象
    enum ggml_object_type type; // TENSOR 或 GRAPH 或 WORK_BUFFER
};
```

> **源码位置**：`ggml/src/ggml.c` 第 180-195 行

这种设计使得所有张量的元数据和数据在内存中紧密排列，对 CPU 缓存友好。

---

## 9.2 ggml_init 与内存池

### 9.2.1 初始化接口

使用 ggml 的第一步是调用 `ggml_init()` 创建上下文：

```cpp
struct ggml_init_params params = {
    .mem_size   = 256 * 1024 * 1024, // 256 MB
    .mem_buffer = NULL,               // NULL 则内部 malloc
    .no_alloc   = false,              // 是否只分配元数据
};
struct ggml_context * ctx = ggml_init(params);
```

> **源码位置**：`ggml/src/ggml.c` 第 550-600 行

当 `mem_buffer` 为 `NULL` 时，`ggml_init()` 内部调用 `malloc` 分配指定大小的内存块。也可以传入外部预分配的缓冲区——这在需要精确控制内存来源时很有用，例如使用 `mmap` 映射的文件区域。

### 9.2.2 no_alloc 模式

`no_alloc = true` 是一种特殊模式：只为 `ggml_tensor` 结构体分配空间，不为其 `data` 分配内存。此时 `data` 指针为 `NULL`，需要后续由后端缓冲区（backend buffer）负责分配。这种模式在 llama.cpp 的推理流程中被广泛使用——计算图的张量结构在一个 context 中创建，而实际的数据存储由 backend buffer 系统管理。

---

## 9.3 后端缓冲区 ggml_backend_buffer

### 9.3.1 后端抽象

llama.cpp 引入了后端（backend）抽象来支持多种计算设备（CPU、CUDA、Metal 等）。每种后端有自己的缓冲区类型 `ggml_backend_buffer_type`，负责在对应设备上分配和管理内存：

```cpp
struct ggml_backend_buffer {
    struct ggml_backend_buffer_type * buft; // 缓冲区类型（决定分配策略）
    void * context;                         // 后端特定的上下文
    size_t size;                            // 缓冲区大小
};
```

> **源码位置**：`ggml/include/ggml-backend.h` 第 40-60 行

对于 CPU 后端，缓冲区就是普通的 `malloc` 内存，可能带有特定的对齐要求。对于 CUDA 后端，缓冲区是 GPU 显存中的一块区域，通过 `cudaMalloc` 分配。Metal 后端则使用 `MTLBuffer` 对象。后端缓冲区的统一接口使得上层代码可以透明地在不同设备上运行。

### 9.3.2 张量数据的后端分配

当使用 `no_alloc` 模式创建完计算图后，通过 `ggml_backend_alloc_ctx_tensors()` 为所有张量在指定后端上分配数据空间：

```cpp
// 在 CPU 后端上为 ctx 中的所有张量分配数据
ggml_backend_buffer_t buf =
    ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
```

> **源码位置**：`ggml/src/ggml-backend.cpp` 第 500-540 行

分配器会扫描 context 中所有 `data == NULL` 的张量，按顺序在后端缓冲区中为它们分配空间，并将 `data` 指针指向缓冲区中的对应位置。

---

## 9.4 KV Cache 内存布局

### 9.4.1 KV Cache 的作用

在自回归生成过程中，每个 token 的推理都需要用到之前所有 token 的 Key 和 Value 向量。KV Cache 将这些向量缓存起来，避免重复计算。对于一个 32 层、hidden_size 为 4096 的模型，缓存 2048 个 token 的 KV 需要约 `32 * 2 * 2048 * 4096 * 2 = 1 GB`（FP16 格式）。

### 9.4.2 内存组织

llama.cpp 中的 KV Cache 使用两个大型连续张量存储所有层的 Key 和 Value：

```cpp
struct llama_kv_cache {
    std::vector<struct ggml_tensor *> k_l; // 每层的 K cache 张量
    std::vector<struct ggml_tensor *> v_l; // 每层的 V cache 张量
    struct ggml_backend_buffer * buf;       // 后端缓冲区
    int32_t  n;                            // 当前已缓存的 token 数
    uint32_t size;                         // 最大容量（token 数）
    // ...
};
```

> **源码位置**：`src/llama-kv-cache.h` 第 30-70 行

每层的 K 和 V 张量形状为 `[n_embd_head, n_head, n_ctx_max]`，其中 `n_ctx_max` 是最大上下文长度。新 token 的 K/V 被写入缓存的当前位置，位置指针随之前移。当缓存满时，需要通过 ring buffer 环形覆盖或者 context shifting 策略来管理。

### 9.4.3 量化 KV Cache

为了减少内存占用，llama.cpp 支持将 KV Cache 量化为 Q8_0 甚至 Q4_0 格式。这可以将内存需求降低 2-4 倍，代价是微小的精度损失。通过启动参数 `--cache-type-k q8_0 --cache-type-v q8_0` 即可启用。

---

## 9.5 scratch buffer 与中间结果

### 9.5.1 中间结果的内存挑战

Transformer 的前向传播中会产生大量中间张量：attention score 矩阵、softmax 输出、FFN 中间层等。如果为每个中间张量独立分配内存，峰值内存将远超模型参数本身的大小。

### 9.5.2 缓冲区复用策略

ggml 的后端分配器（`ggml_gallocr`）通过分析计算图的依赖关系，实现了中间结果缓冲区的智能复用：

```cpp
// ggml_gallocr：基于图的内存分配器
struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts;  // 各后端的缓冲区类型
    int * node_alloc;                     // 节点到缓冲区的映射
    // ...
};
// 分配器会为计算图预规划内存
ggml_gallocr_alloc_graph(galloc, graph);
```

> **源码位置**：`ggml/src/ggml-alloc.c` 第 300-400 行

分配器的核心逻辑是：当一个张量的所有消费者（依赖它的后续节点）都已执行完毕后，该张量占用的内存即可被回收，分配给后续的新张量使用。这类似于编译器中的寄存器分配算法——在生命周期不重叠的张量之间共享同一块内存。

通过这种策略，即使计算图包含数百个中间张量，实际的峰值内存只取决于同时"存活"的张量数量。在典型的 Transformer 推理中，这通常只需要额外几十 MB 的空间。

---

## 本章小结

1. `ggml_context` 采用 arena 分配模式，在预分配的连续内存块中线性分配张量，实现零碎片、快速分配和一次性释放
2. `no_alloc` 模式将张量元数据和数据存储的分配解耦，为多后端支持奠定基础
3. `ggml_backend_buffer` 提供统一的缓冲区抽象，使 CPU、CUDA、Metal 等后端可以透明地管理各自设备上的内存
4. KV Cache 以每层两个连续张量的方式组织，支持量化存储以降低内存占用
5. `ggml_gallocr` 通过分析计算图的张量生命周期实现内存复用，将峰值内存控制在远低于所有中间结果之和的水平
