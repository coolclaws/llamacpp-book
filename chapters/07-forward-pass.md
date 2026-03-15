# 第 7 章 前向传播

> 计算图是静态的蓝图，前向传播是让数据在图上奔流的那一刻。

上一章我们了解了计算图的构建过程——张量被创建、操作被记录、依赖被连接。但此时尚无任何实际计算发生。本章将深入前向传播的执行阶段：从 `ggml_graph_compute()` 的入口开始，经过线程池调度、拓扑排序遍历、算子分发，直到矩阵乘法的多线程实现。

---

## 7.1 ggml_graph_compute 入口

### 7.1.1 函数签名与职责

`ggml_graph_compute()` 是执行计算图的顶层入口。它接收一个已构建好的计算图和一个执行计划：

```cpp
enum ggml_status ggml_graph_compute(
    struct ggml_cgraph  * cgraph,
    struct ggml_cplan   * cplan
);
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 2100-2150 行

在调用此函数之前，需要先通过 `ggml_graph_plan()` 生成执行计划 `ggml_cplan`。该计划包含两个关键信息：所需的工作缓冲区大小（`work_size`）和建议的线程数（`n_threads`）。工作缓冲区用于存放某些操作的中间结果，例如矩阵乘法中分块累加的临时空间。

```cpp
struct ggml_cplan plan = ggml_graph_plan(graph, n_threads);
plan.work_data = (uint8_t *)malloc(plan.work_size);
ggml_graph_compute(graph, &plan);
```

### 7.1.2 执行流程概览

`ggml_graph_compute()` 的内部逻辑可以概括为三步。首先，初始化线程池并唤醒所有工作线程。其次，主线程与工作线程协作，按拓扑顺序遍历计算图中的每个节点。最后，所有节点计算完成后，同步线程并返回。

---

## 7.2 线程池与工作分配

### 7.2.1 ggml_threadpool 结构

ggml 维护一个轻量级线程池来执行多线程计算。线程池在初始化时创建固定数量的工作线程，每个线程对应一个 `ggml_compute_state` 结构：

```cpp
struct ggml_compute_state {
    ggml_thread_t       thrd;       // 线程句柄
    int                 ith;        // 线程编号（0 为主线程）
    struct ggml_threadpool * threadpool;
};
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 350-380 行

主线程（`ith = 0`）既参与计算，也负责协调工作进度。工作线程在无任务时通过自旋等待（spin wait）或条件变量挂起，避免频繁的线程创建销毁开销。

### 7.2.2 任务拆分策略

并非所有操作都需要多线程。ggml 为每种 `ggml_op` 定义了 `nth`（所需线程数）的计算规则。轻量级操作如 `GGML_OP_ADD` 在数据量较小时可能只用单线程；而 `GGML_OP_MUL_MAT` 通常会使用全部可用线程。在每个节点执行前，主线程会计算该节点的 `nth`，然后只唤醒必要数量的工作线程。

```cpp
// 伪代码：节点级别的线程数决策
int nth = ggml_get_n_tasks(node, n_threads);
// 只有 thread_id < nth 的线程参与此节点的计算
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 2000-2050 行

---

## 7.3 拓扑排序执行

### 7.3.1 执行顺序保证

计算图的 `nodes` 数组在构建阶段已经按拓扑排序排列。前向传播只需按数组下标 0, 1, 2, ... 逐个执行节点，即可保证每个节点的所有依赖在它之前完成。这种设计省去了运行时的依赖检查和动态调度开销。

```cpp
for (int i = 0; i < cgraph->n_nodes; i++) {
    struct ggml_tensor * node = cgraph->nodes[i];
    // 计算当前节点
    ggml_compute_forward(node, ...);
    // 线程屏障：确保所有线程完成当前节点后再继续
    ggml_barrier(threadpool);
}
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 2160-2220 行

### 7.3.2 线程屏障同步

每个节点计算完成后，所有参与的线程需要在 barrier 处同步。ggml 使用基于原子操作的自旋 barrier 实现，避免了 pthread barrier 在某些平台上的兼容性问题。主线程在 barrier 后负责推进到下一个节点，并决定新的线程分配方案。

---

## 7.4 算子分发 ggml_compute_forward

### 7.4.1 分发逻辑

`ggml_compute_forward()` 是一个大型 switch-case 分发函数，根据张量的 `op` 字段调用对应的计算实现：

```cpp
static void ggml_compute_forward(struct ggml_compute_params * params,
                                  struct ggml_tensor * tensor) {
    switch (tensor->op) {
        case GGML_OP_ADD:
            ggml_compute_forward_add(params, tensor);
            break;
        case GGML_OP_MUL_MAT:
            ggml_compute_forward_mul_mat(params, tensor);
            break;
        case GGML_OP_RMS_NORM:
            ggml_compute_forward_rms_norm(params, tensor);
            break;
        // ... 每种 op 对应一个分支
    }
}
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 1800-1950 行

### 7.4.2 per-op 计算函数

每个具体的计算函数接收 `ggml_compute_params`，其中包含线程编号 `ith` 和总线程数 `nth`。函数内部根据这两个值将工作负载均匀拆分。例如对于逐元素的 `GGML_OP_ADD`，每个线程处理输出张量中连续的一段行；对于归一化操作，则可能按 batch 维度拆分。

```cpp
// 典型的行级并行拆分
const int ir0 = (ith * nrows) / nth;      // 起始行
const int ir1 = ((ith + 1) * nrows) / nth; // 结束行
for (int ir = ir0; ir < ir1; ir++) {
    // 处理第 ir 行
}
```

---

## 7.5 多线程矩阵乘法

### 7.5.1 为何矩阵乘法是瓶颈

在 Transformer 推理中，矩阵乘法（`GGML_OP_MUL_MAT`）占据了 80% 以上的计算时间。一个 7B 参数的模型每层包含 Q、K、V 投影和 FFN 上下投影，每次推理需要执行数十次大规模矩阵乘法。因此，矩阵乘法的多线程优化是前向传播性能的关键。

### 7.5.2 分块并行策略

`ggml_compute_forward_mul_mat()` 将矩阵乘法沿输出矩阵的行维度拆分给多个线程。每个线程独立计算若干行的点积，无需线程间通信：

```cpp
// 矩阵乘法中的线程分工
// C[M, N] = A[M, K] * B[K, N]
// 线程 ith 负责计算 C 的第 ir0 到 ir1 行
const int dr = (ne1 + nth - 1) / nth;  // 每线程的行数
const int ir0 = dr * ith;
const int ir1 = MIN(ir0 + dr, ne1);
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 1100-1250 行

对于量化权重（如 Q4_0），点积计算会调用专用的量化内核函数 `ggml_vec_dot_q4_0_q8_0()`，将反量化和点积融合在一起，避免先反量化再做浮点运算的额外内存开销。输入向量在计算前被临时量化为 Q8_0 格式，存放在 `cplan.work_data` 缓冲区中。

### 7.5.3 cache 友好性

ggml 的矩阵乘法实现还考虑了 CPU 缓存的友好性。权重矩阵按行存储，点积沿行方向连续访问，充分利用了 L1/L2 cache 的预取机制。对于量化格式，每个 block（如 Q4_0 的 32 个元素 + 1 个 scale）恰好占据一小段连续内存，进一步提升了缓存命中率。

---

## 本章小结

1. `ggml_graph_compute()` 是前向传播的入口，需要先通过 `ggml_graph_plan()` 生成包含工作缓冲区大小和线程数的执行计划
2. 线程池通过 `ggml_compute_state` 管理工作线程，避免了反复创建销毁线程的开销
3. 计算图的 `nodes` 数组已按拓扑排序，前向传播仅需顺序遍历，每个节点执行后通过原子 barrier 同步
4. `ggml_compute_forward()` 通过 switch-case 分发到具体操作的计算函数，每个函数内部按 `ith/nth` 拆分并行工作
5. 矩阵乘法是推理的性能瓶颈，ggml 通过行维度拆分、量化内核融合和 cache 友好的内存布局来优化其多线程执行
