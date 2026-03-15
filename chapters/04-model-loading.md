# 第 4 章 模型加载

> 模型加载不只是读文件——它是将磁盘上的字节变为内存中可计算张量的桥梁。

当用户运行 `llama-cli -m model.gguf` 时，程序需要将数十 GB 的模型文件高效地加载到内存中，并将每个张量正确绑定到 Transformer 的相应层。这个过程涉及文件解析、内存映射、张量校验、名称映射等多个环节。本章将沿着代码调用链，从入口函数到底层实现，完整梳理模型加载的全过程。

---

## 4.1 加载入口：llama_model_load

### 4.1.1 调用链概览

模型加载的入口是 `llama_model_load_from_file` 函数，它是 `llama.h` 公共 API 的一部分：

```cpp
// include/llama.h
struct llama_model * llama_model_load_from_file(
    const char * path_model,
    struct llama_model_params params
);
```

这个函数的内部调用链如下：

```
llama_model_load_from_file()      // 公共 API 入口
  └─→ llama_model_load()          // 内部加载逻辑
        ├─→ llama_model_loader()  // 构造加载器，解析 GGUF 头
        ├─→ llm_load_arch()       // 识别模型架构
        ├─→ llm_load_hparams()    // 读取超参数
        ├─→ llm_load_vocab()      // 加载词表
        ├─→ llm_load_tensors()    // 加载张量权重（核心）
        └─→ llm_load_print_meta() // 打印模型元信息
```

> **源码位置**：`src/llama-model.cpp` 中 `llama_model_load` 函数

### 4.1.2 参数结构

`llama_model_params` 控制加载行为的关键选项：

```cpp
struct llama_model_params {
    int32_t n_gpu_layers;          // 卸载到 GPU 的层数
    enum llama_split_mode split_mode; // 分片策略
    bool use_mmap;                 // 是否使用 mmap
    bool use_mlock;                // 是否锁定内存
    bool check_tensors;            // 是否校验张量数据
    llama_progress_callback progress_callback; // 进度回调
    // ...
};
```

---

## 4.2 llama_model_loader 类

### 4.2.1 加载器职责

`llama_model_loader` 是模型加载的核心工具类，负责封装 GGUF 文件的解析细节。它在构造时完成文件头解析，并提供按名称获取张量的接口。

```cpp
// src/llama-model-loader.h（逻辑结构）
struct llama_model_loader {
    struct gguf_context * meta;    // GGUF 元数据上下文
    std::vector<llama_tensor_weight> weights; // 所有张量的描述
    std::vector<std::string> files; // 文件路径列表（支持分片）
    bool use_mmap;

    // 核心方法
    const char * get_tensor_name(int i);
    struct ggml_tensor * create_tensor(
        struct ggml_context * ctx,
        const std::string & name,
        const std::vector<int64_t> & ne
    );
    void load_all_data(/* ... */);
};
```

> **源码位置**：`src/llama-model-loader.h` 和 `src/llama-model-loader.cpp`

### 4.2.2 构造过程

加载器的构造函数完成以下工作：

1. 打开 GGUF 文件并调用 `gguf_init_from_file` 解析文件头与元数据
2. 遍历所有张量描述信息，构建 `weights` 列表
3. 检测是否存在分片文件（如 `model-00001-of-00003.gguf`）
4. 初始化 mmap 映射（如果启用）

---

## 4.3 mmap 内存映射

### 4.3.1 为什么用 mmap

对于动辄数十 GB 的模型文件，传统的 `read()` 系统调用意味着将全部数据从磁盘拷贝到用户空间内存。而 `mmap`（Memory-Mapped File）将文件直接映射到进程的虚拟地址空间，带来三个关键优势：

1. **零拷贝**：数据不需要从内核缓冲区复制到用户空间
2. **按需加载**：只有被访问的页面才会从磁盘读入（由 OS 页面错误机制驱动）
3. **共享内存**：多个进程可以共享同一份物理内存中的模型数据

```cpp
// src/llama-mmap.cpp（简化逻辑）
struct llama_mmap {
    void * addr;      // 映射起始地址
    size_t size;      // 映射大小

    llama_mmap(const char * fname) {
        int fd = open(fname, O_RDONLY);
        size = file_size(fd);
        addr = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
    }
};
```

> **源码位置**：`src/llama-mmap.cpp` 包含 `llama_mmap` 和 `llama_mlock` 的实现

### 4.3.2 mlock 与内存锁定

在启用 `use_mlock` 选项时，加载器会调用 `mlock()` 将映射的内存页锁定在物理 RAM 中，防止被操作系统换出到 swap 分区。这对延迟敏感的推理场景至关重要——你不会希望推理过程中因为页面换出而产生数百毫秒的停顿。

---

## 4.4 权重读取与校验

### 4.4.1 张量创建流程

加载器通过 `create_tensor` 方法为每个权重创建 ggml 张量：

```cpp
// 简化的张量创建流程
struct ggml_tensor * llama_model_loader::create_tensor(
    struct ggml_context * ctx,
    const std::string & name,
    const std::vector<int64_t> & ne
) {
    // 1. 在 weights 列表中查找该名称的张量
    auto * w = get_weight(name);

    // 2. 校验形状是否匹配
    if (w->ne != ne) {
        throw std::runtime_error("shape mismatch");
    }

    // 3. 在 ggml context 中创建张量
    struct ggml_tensor * tensor = ggml_new_tensor(ctx, w->type, ne.size(), ne.data());
    ggml_set_name(tensor, name.c_str());

    return tensor;
}
```

### 4.4.2 数据校验

当 `check_tensors` 选项启用时，加载器会在读取每个张量后执行数据完整性检查——遍历所有元素，检测是否存在 NaN 或 Inf 值。这在调试量化问题时非常有用，但会显著增加加载时间。

> **源码位置**：`src/llama-model-loader.cpp` 中 `load_all_data` 函数包含校验逻辑

---

## 4.5 张量名称映射

### 4.5.1 统一命名规范

不同来源的模型使用不同的张量命名规范。例如 HuggingFace 格式中叫 `model.layers.0.self_attn.q_proj.weight` 的张量，在 GGUF 中被映射为 `blk.0.attn_q.weight`。

llama.cpp 在转换脚本中完成这个映射：

```cpp
// GGUF 标准张量名称示例
"token_embd.weight"           // 词嵌入
"blk.0.attn_q.weight"        // 第 0 层 Query 权重
"blk.0.attn_k.weight"        // 第 0 层 Key 权重
"blk.0.attn_v.weight"        // 第 0 层 Value 权重
"blk.0.attn_output.weight"   // 第 0 层注意力输出
"blk.0.ffn_up.weight"        // 第 0 层 FFN 上投影
"blk.0.ffn_down.weight"      // 第 0 层 FFN 下投影
"blk.0.attn_norm.weight"     // 第 0 层注意力归一化
"output_norm.weight"          // 最终归一化
"output.weight"               // 输出投影（LM Head）
```

> **源码位置**：`src/llama-arch.cpp` 中定义了各架构的张量名称映射表

### 4.5.2 架构适配

`llama-arch.cpp` 中为每种模型架构维护了一张映射表，将统一的内部名称映射到该架构实际使用的张量名称。这使得推理代码只需使用内部名称，而不必关心底层模型的具体命名习惯。

---

## 4.6 分片模型支持

### 4.6.1 为什么需要分片

当模型文件超过操作系统或文件系统的大小限制（如 FAT32 的 4 GB 限制），或者需要将不同层分布到不同设备时，就需要将模型拆分为多个文件。

### 4.6.2 分片机制

GGUF 支持将一个模型拆分为多个分片文件，命名约定为：

```
model-00001-of-00003.gguf
model-00002-of-00003.gguf
model-00003-of-00003.gguf
```

加载器在构造时自动检测分片模式。第一个分片包含完整的元数据，后续分片只包含部分张量数据。加载器会合并所有分片的张量信息，构建统一的权重列表。

```cpp
// 分片检测逻辑（简化）
// 如果路径匹配 *-00001-of-*.gguf 模式，
// 则自动扫描同目录下的其余分片文件
```

### 4.6.3 进度回调

对于大型模型，加载过程可能持续数十秒。`progress_callback` 允许调用者实时获取加载进度，用于显示进度条等用户界面反馈：

```cpp
// 进度回调函数签名
typedef bool (*llama_progress_callback)(float progress, void * user_data);
// progress 范围 [0.0, 1.0]
// 返回 false 可取消加载
```

---

## 本章小结

1. 模型加载从 `llama_model_load_from_file` 入口开始，依次完成架构识别、超参数读取、词表加载和张量权重加载
2. `llama_model_loader` 类封装了 GGUF 解析细节，提供按名称创建和加载张量的接口
3. mmap 内存映射实现了零拷贝、按需加载和多进程共享，是处理大模型文件的关键技术
4. 张量名称通过架构映射表从 GGUF 标准名称转换为内部统一名称，实现多架构兼容
5. 分片模型支持允许将大模型拆分为多个文件，加载器自动检测并合并所有分片
6. 进度回调机制提供了加载过程的实时反馈，并支持取消操作
