# 第 2 章 Repo 结构与模块依赖

> 理解一个项目最好的方式，是先看清它的骨架。

llama.cpp 的仓库结构经历了从单文件到多模块的演进过程。如今，项目已拥有清晰的分层架构：底层张量计算库 ggml、中间模型抽象层 src、上层应用工具 examples，以及贯穿其中的公共库 common。本章将逐层剖析这些模块的职责边界与依赖关系，为后续深入源码阅读奠定结构性认知。

---

## 2.1 顶层目录一览

克隆 `ggml-org/llama.cpp` 仓库后，顶层目录结构如下：

```
llama.cpp/
├── CMakeLists.txt          # 顶层构建入口
├── LICENSE
├── Makefile                # 传统 Make 构建（逐步废弃）
├── ggml/                   # 核心张量计算库
├── src/                    # llama 模型层
├── include/                # 公共头文件（llama.h 等）
├── common/                 # 公共工具库
├── examples/               # 各类推理工具与示例
├── tests/                  # 单元测试与集成测试
├── scripts/                # 辅助脚本（转换、量化等）
├── models/                 # 模型相关说明
├── docs/                   # 文档
└── .github/                # CI/CD 配置
```

> **源码位置**：`CMakeLists.txt` 顶层文件定义了各子目录的包含顺序与编译选项

每个子目录有明确的职责边界。下面我们逐一解析核心模块。

---

## 2.2 ggml/ 核心张量库

### 2.2.1 ggml 的定位

ggml（Georgi Gerganov Machine Learning）是 llama.cpp 的计算基础设施。它是一个纯 C 编写的张量计算库，类似于一个极度精简的 NumPy 或底层 PyTorch。

```
ggml/
├── include/
│   └── ggml.h              # 核心公共 API
├── src/
│   ├── ggml.c              # CPU 张量运算实现
│   ├── ggml-alloc.c        # 内存分配器
│   ├── ggml-backend.c      # 后端抽象层
│   └── ggml-quants.c       # 量化/反量化函数
└── src/ggml-cuda/           # CUDA 后端
    ggml-metal/              # Metal 后端
    ggml-vulkan/             # Vulkan 后端
    ggml-sycl/               # SYCL 后端
```

### 2.2.2 核心设计

ggml 的核心数据结构是 `ggml_tensor`，定义于 `ggml/include/ggml.h`：

```cpp
// ggml/include/ggml.h
struct ggml_tensor {
    enum ggml_type type;      // 数据类型（F32, F16, Q4_0 等）
    int     n_dims;           // 维度数
    int64_t ne[GGML_MAX_DIMS]; // 每维大小
    size_t  nb[GGML_MAX_DIMS]; // 每维步长（字节）
    void *  data;             // 数据指针
    char    name[GGML_MAX_NAME]; // 张量名称
    // ...
};
```

> **源码位置**：`ggml/include/ggml.h` 中 `ggml_tensor` 结构体定义

ggml 采用**计算图（Computation Graph）**模式：先构建计算图，再统一执行。这种延迟执行的设计使得后端优化和内存规划成为可能。

---

## 2.3 src/ 模型层

### 2.3.1 模型层职责

`src/` 目录是 llama.cpp 的模型抽象层，负责将 ggml 的张量运算组装为完整的 Transformer 模型推理流程。

```
src/
├── llama.cpp                # 核心：模型加载、推理、采样
├── llama-model.cpp          # 模型结构定义
├── llama-context.cpp        # 推理上下文管理
├── llama-sampling.cpp       # 采样策略
├── llama-vocab.cpp          # 词表处理
├── llama-grammar.cpp        # 语法约束采样
├── llama-kv-cache.cpp       # KV 缓存管理
└── llama-mmap.cpp           # 内存映射支持
```

> **源码位置**：`src/llama-model.cpp` 包含各架构（LLaMA, Mistral, Qwen 等）的层定义

### 2.3.2 多架构支持

llama.cpp 并不仅支持 LLaMA 模型。通过 `src/llama-arch.cpp` 中的架构注册机制，它支持数十种 Transformer 变体，包括 GPT-2、Falcon、Phi、Qwen、Gemma 等。每种架构通过张量名称映射表与通用推理流程对接。

---

## 2.4 examples/ 工具集

### 2.4.1 工具分布

`examples/` 目录包含了基于 llama 库构建的各类应用工具：

| 工具 | 路径 | 功能 |
|------|------|------|
| llama-cli | `examples/main/` | 命令行交互式推理 |
| llama-server | `examples/server/` | HTTP API 服务器（兼容 OpenAI 格式） |
| llama-bench | `examples/llama-bench/` | 性能基准测试 |
| llama-perplexity | `examples/perplexity/` | 困惑度评估 |
| llama-quantize | `examples/quantize/` | 模型量化工具 |
| llama-embedding | `examples/embedding/` | 文本嵌入提取 |

> **源码位置**：`examples/main/main.cpp` 是最常用的命令行推理入口

### 2.4.2 工具与库的关系

所有 examples 都是 `libllama` 的消费者。它们通过 `include/llama.h` 暴露的公共 API 调用模型功能，不直接接触 ggml 层的内部实现。这种分层确保了 API 的稳定性。

---

## 2.5 common/ 公共库

`common/` 目录提供了跨工具共享的实用功能：

```
common/
├── common.h / common.cpp     # 参数解析、日志、通用工具
├── sampling.h / sampling.cpp  # 采样参数封装
├── chat.h / chat.cpp          # 对话模板处理
├── json.hpp                   # nlohmann JSON 库（唯一的"依赖"）
└── base64.hpp                 # Base64 编解码
```

> **源码位置**：`common/common.h` 定义了 `common_params` 结构体，包含所有命令行参数

`common` 库充当 examples 和 libllama 之间的桥梁——它将复杂的库 API 封装为对应用层友好的高层接口。

---

## 2.6 构建系统与编译选项

### 2.6.1 CMake 构建

llama.cpp 使用 CMake 作为主构建系统。典型的构建流程为：

```bash
cmake -B build \
    -DGGML_CUDA=ON \        # 启用 CUDA 后端
    -DGGML_METAL=ON \       # 启用 Metal 后端
    -DBUILD_SHARED_LIBS=ON  # 构建动态库
cmake --build build -j$(nproc)
```

### 2.6.2 关键 CMake 选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `GGML_CUDA` | OFF | NVIDIA GPU 加速 |
| `GGML_METAL` | 自动检测 | Apple GPU 加速 |
| `GGML_VULKAN` | OFF | Vulkan GPU 加速 |
| `GGML_BLAS` | OFF | BLAS 矩阵运算库 |
| `LLAMA_BUILD_TESTS` | ON | 编译测试 |
| `LLAMA_BUILD_EXAMPLES` | ON | 编译示例工具 |

> **源码位置**：`ggml/CMakeLists.txt` 定义了后端选项，`CMakeLists.txt` 顶层文件汇总所有选项

---

## 2.7 模块依赖关系

整个项目的依赖关系可以用一个清晰的层次图表示：

```
┌─────────────────────────────────┐
│         examples/tools          │  ← 应用层
├─────────────────────────────────┤
│            common/              │  ← 公共工具层
├─────────────────────────────────┤
│      src/ (libllama)            │  ← 模型抽象层
│    include/llama.h              │
├─────────────────────────────────┤
│      ggml/ (libggml)            │  ← 张量计算层
│  ggml-cuda / ggml-metal / ...   │  ← 可选加速后端
└─────────────────────────────────┘
```

依赖规则严格**自顶向下、单向依赖**：

- `examples` 依赖 `common` 和 `libllama`
- `common` 依赖 `libllama`
- `libllama`（src/）依赖 `libggml`（ggml/）
- `libggml` 不依赖任何上层模块

这种分层使得 ggml 可以独立用于其他项目（如 whisper.cpp），而 libllama 也可以被第三方应用直接链接使用。

---

## 本章小结

1. llama.cpp 采用清晰的四层架构：ggml 张量库 → src 模型层 → common 公共库 → examples 应用工具
2. ggml 是纯 C 编写的底层张量计算引擎，采用计算图模式实现延迟执行
3. src/ 模型层将 ggml 运算组装为完整的 Transformer 推理流程，支持数十种模型架构
4. examples/ 中的所有工具仅通过 `llama.h` 公共 API 与模型层交互，保持了接口稳定性
5. CMake 构建系统通过编译选项控制可选后端，核心库保持零外部依赖
6. 模块依赖严格单向自顶向下，确保各层可独立复用
