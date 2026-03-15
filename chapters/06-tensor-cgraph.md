# 第 6 章 ggml_tensor 与计算图

> 张量是数据的容器，计算图是意图的蓝图——真正的计算，发生在图被"求值"的那一刻。

在深度学习框架中，张量（tensor）与计算图（computation graph）是两个最核心的抽象。ggml 选择了一种极简但高效的设计：每个 `ggml_tensor` 既是数据载体，也是计算图中的节点；而 `ggml_cgraph` 则将这些节点串联成一张有向无环图（DAG），等待最终的一次性求值。本章将逐一拆解这些结构的内部细节。

---

## 6.1 ggml_tensor 结构体

### 6.1.1 核心字段总览

`ggml_tensor` 是 ggml 中最重要的数据结构，几乎所有的计算都围绕它展开。其定义精炼而信息密集：

```cpp
struct ggml_tensor {
    enum ggml_type    type;       // 数据类型：F32, F16, Q4_0, Q8_0 ...
    int64_t           ne[GGML_MAX_DIMS]; // 各维度的元素数量
    size_t            nb[GGML_MAX_DIMS]; // 各维度的步长（字节）
    enum ggml_op      op;         // 产生此张量的操作
    struct ggml_tensor * src[GGML_MAX_SRC]; // 操作的输入张量
    void *            data;       // 指向实际数据的指针
    char              name[GGML_MAX_NAME]; // 调试用名称
    // ...
};
```

> **源码位置**：`ggml/include/ggml.h` 第 580-620 行

这里有几个关键设计决策值得注意。`type` 字段不仅决定了数据的存储格式，还影响后续计算选择哪个内核函数。`src` 数组记录了该张量的"父节点"，使得整个计算图可以从任意输出节点反向追溯到所有输入。`name` 字段虽然不参与计算，但在调试和可视化时极为有用——你可以通过 `ggml_set_name()` 为关键张量命名。

### 6.1.2 data 指针与内存归属

`data` 指针并不意味着 `ggml_tensor` 拥有这块内存。实际上，张量的内存由 `ggml_context` 统一管理（详见第 9 章）。张量本身只是持有一个指向 arena 分配器中某段连续内存的引用。这种设计避免了逐个张量分配/释放的开销。

---

## 6.2 维度与步长

### 6.2.1 ne 数组：形状描述

`GGML_MAX_DIMS` 被定义为 4，意味着 ggml 最多支持四维张量。对于一个形状为 `[4096, 32, 1, 1]` 的矩阵，`ne[0] = 4096` 表示最内层维度（列数），`ne[1] = 32` 表示行数。未使用的维度默认为 1。

### 6.2.2 nb 数组：步长语义

步长（stride）定义了沿每个维度移动一个元素需要跳过的字节数。对于行优先（row-major）的 F32 张量：

```cpp
nb[0] = sizeof(float);              // 4 字节
nb[1] = nb[0] * ne[0];              // 一行的字节数
nb[2] = nb[1] * ne[1];              // 一个矩阵的字节数
nb[3] = nb[2] * ne[2];              // 一个三维块的字节数
```

> **源码位置**：`ggml/src/ggml.c` 第 1150-1170 行

步长机制的巧妙之处在于，转置操作不需要搬运数据——只需交换 `ne` 和 `nb` 的对应元素。`ggml_transpose()` 正是这样实现的，它返回一个新的 tensor 视图（view），`data` 指针不变，仅维度和步长被重新排列。

---

## 6.3 ggml_op 操作枚举

### 6.3.1 枚举定义

`ggml_op` 枚举列出了 ggml 支持的所有计算操作，从基本算术到复杂的矩阵运算：

```cpp
enum ggml_op {
    GGML_OP_NONE = 0,
    GGML_OP_DUP,
    GGML_OP_ADD,
    GGML_OP_MUL,
    GGML_OP_MUL_MAT,    // 矩阵乘法——LLM 推理的核心
    GGML_OP_ROPE,        // 旋转位置编码
    GGML_OP_SOFT_MAX,    // Softmax 归一化
    GGML_OP_NORM,        // 层归一化
    GGML_OP_RMS_NORM,    // RMS 归一化
    // ... 共约 70+ 种操作
};
```

> **源码位置**：`ggml/include/ggml.h` 第 420-510 行

每种操作都有对应的构建函数（如 `ggml_mul_mat()`）和计算函数（如 `ggml_compute_forward_mul_mat()`）。构建函数负责创建新的 tensor 节点并连接到计算图中；计算函数则在求值阶段实际执行运算。

---

## 6.4 计算图 ggml_cgraph

### 6.4.1 结构定义

计算图是张量操作的宏观组织方式：

```cpp
struct ggml_cgraph {
    int n_nodes;                   // 需要计算的节点数
    int n_leafs;                   // 叶子节点数（输入/常量）
    struct ggml_tensor ** nodes;   // 计算节点数组
    struct ggml_tensor ** leafs;   // 叶子节点数组
    struct ggml_tensor ** grads;   // 梯度张量（训练用）
    // ...
};
```

> **源码位置**：`ggml/include/ggml.h` 第 640-660 行

`nodes` 数组按拓扑排序存储——即如果节点 A 依赖节点 B，则 B 一定排在 A 前面。这保证了顺序遍历 `nodes` 时，每个节点的输入都已就绪。`leafs` 则存放那些没有 `op`（即 `GGML_OP_NONE`）的张量，通常是模型权重或输入数据。

### 6.4.2 图的构建过程

当你调用 `ggml_mul_mat(ctx, weight, input)` 时，函数并不执行矩阵乘法，而是：创建一个新的 `ggml_tensor`，将其 `op` 设为 `GGML_OP_MUL_MAT`，将 `src[0]` 指向 `weight`，`src[1]` 指向 `input`。随后通过 `ggml_build_forward_expand()` 将这个新节点加入 `ggml_cgraph`。

```cpp
struct ggml_tensor * result = ggml_mul_mat(ctx, weight, input);
ggml_build_forward_expand(graph, result);  // 递归展开并加入图
```

> **源码位置**：`ggml/src/ggml.c` 第 3200-3250 行

---

## 6.5 惰性求值模型

### 6.5.1 构建与执行分离

ggml 采用经典的惰性求值（lazy evaluation）模式：先构建完整的计算图，然后一次性执行。这种分离带来三个关键优势。第一，编译期可以对图进行优化，例如算子融合。第二，内存规划可以提前完成——在执行前就确定每个中间结果需要多少空间，并复用 scratch buffer。第三，多线程调度可以在全局视角下分配任务，而非逐操作启停线程。

### 6.5.2 图的可视化

ggml 提供了 `ggml_graph_dump_dot()` 函数，可以将计算图导出为 Graphviz DOT 格式：

```cpp
ggml_graph_dump_dot(graph, NULL, "llama-graph.dot");
// 终端执行：dot -Tpng llama-graph.dot -o llama-graph.png
```

> **源码位置**：`ggml/src/ggml.c` 第 5800-5900 行

在导出的图中，每个节点显示张量名称、形状和操作类型。叶子节点用绿色标记，计算节点用黄色标记，带有梯度的节点则额外标注蓝色边框。这对理解模型推理流程极有帮助——你会清晰地看到 token embedding 如何经过层层 attention 和 FFN，最终到达 logits 输出。

---

## 本章小结

1. `ggml_tensor` 是 ggml 的核心数据结构，通过 `type`、`ne`、`nb`、`op`、`src` 等字段同时承载数据描述和计算图连接信息
2. 步长（stride）机制使得转置、切片等操作可以零拷贝完成，只需调整元数据
3. `ggml_op` 枚举定义了约 70 余种操作，每种操作对应"构建函数 + 计算函数"的二元组合
4. `ggml_cgraph` 以拓扑排序的 `nodes` 数组组织计算图，保证依赖关系的正确执行顺序
5. 惰性求值模型将图的构建与执行分离，为内存规划、算子融合和多线程调度创造了优化空间
