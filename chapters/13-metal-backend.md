# 第 13 章 Metal 后端

> Apple Silicon 的统一内存架构让 CPU 与 GPU 之间的数据零拷贝成为现实。

Metal 是 Apple 平台的原生 GPU 编程框架，也是 llama.cpp 在 macOS 和 iOS 上的首选加速后端。得益于 Apple Silicon 的统一内存架构（Unified Memory Architecture），Metal 后端无需在 CPU 和 GPU 之间显式传输数据，大幅降低了推理延迟。本章将详细分析 llama.cpp 的 Metal 后端实现，包括初始化流程、Shader 编译、计算图分发和缓冲区管理。

---

## 13.1 Metal 后端架构

llama.cpp 的 Metal 后端以 ggml 后端接口为基础，实现了 `ggml_backend` 的标准方法集。整体架构分为三层：接口适配层、资源管理层和 Shader 执行层。

```cpp
// Metal 后端的核心上下文结构
struct ggml_backend_metal_context {
    id<MTLDevice>       device;        // Metal 设备
    id<MTLCommandQueue> queue;         // 命令队列
    id<MTLLibrary>      library;       // 编译后的 Shader 库

    // 预编译的 compute pipeline 缓存
    id<MTLComputePipelineState> kernels[GGML_METAL_KERNEL_TYPE_COUNT];

    int n_buffers;                     // 缓冲区数量
    struct ggml_backend_metal_buffer buffers[GGML_METAL_MAX_BUFFERS];
};
```

> **源码位置**：`ggml/src/ggml-metal/ggml-metal.m` 第 80-140 行

后端通过 `ggml_backend_metal_init` 注册到 ggml 后端系统，之后计算图调度器可自动将支持的算子分配到 Metal 后端执行。

---

## 13.2 ggml_metal_init 初始化

初始化过程包括设备获取、Shader 库加载和 Pipeline 编译三个阶段：

```cpp
// 阶段一：获取默认 Metal 设备
id<MTLDevice> device = MTLCreateSystemDefaultDevice();

// 阶段二：加载预编译的 metallib 或从源码编译
NSString * src = [NSString stringWithContentsOfFile:path_source
                           encoding:NSUTF8StringEncoding error:&error];
MTLCompileOptions * options = [MTLCompileOptions new];
options.preprocessorMacros = @{ @"QK_K" : @(256) }; // 量化块大小
library = [device newLibraryWithSource:src options:options error:&error];

// 阶段三：为每种算子创建 compute pipeline
for (int i = 0; i < GGML_METAL_KERNEL_TYPE_COUNT; i++) {
    id<MTLFunction> func = [library newFunctionWithName:kernel_names[i]];
    kernels[i] = [device newComputePipelineStateWithFunction:func error:&error];
}
```

> **源码位置**：`ggml/src/ggml-metal/ggml-metal.m` 第 200-380 行

初始化时会根据设备能力选择合适的 Shader 变体。例如，M1 及以上芯片支持 SIMD group 矩阵运算（simdgroup_matrix），对应的矩阵乘法 kernel 会自动启用。编译预处理宏用于适配不同的量化格式（如 `QK_K=256` 对应 k-quant 系列）。

---

## 13.3 Metal Shader 编译

llama.cpp 的 Metal Shader 使用 Metal Shading Language（MSL）编写，包含了数十种针对不同数据类型和量化格式的计算 kernel。

```cpp
// 矩阵乘法 kernel 示例（量化 Q4_0 × FP16）
kernel void kernel_mul_mat_q4_0_f16(
    device const void  * src0,   // 量化权重
    device const half  * src1,   // FP16 输入
    device       float * dst,    // FP32 输出
    constant   int64_t & ne00,   // 维度参数
    // ... 更多参数
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]]) {
    // 反量化 + 点积计算
    // 使用 simdgroup reduce 求和
}
```

> **源码位置**：`ggml/src/ggml-metal/ggml-metal.metal` 第 2000-2200 行

Shader 文件的组织遵循"一个算子一个 kernel"的原则，矩阵乘法为每种量化类型组合生成独立的 kernel。llama.cpp 还利用了 Metal 的 function specialization 机制，在 pipeline 创建时根据常量参数生成特化版本，减少运行时分支开销。

---

## 13.4 计算图 GPU 分发

计算图执行时，Metal 后端遍历 ggml 计算图中的每个节点，将其分发到 GPU：

```cpp
// 计算图执行的核心循环
for (int i = 0; i < gf->n_nodes; i++) {
    struct ggml_tensor * node = gf->nodes[i];

    // 创建 compute command encoder
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];

    // 根据算子类型选择 pipeline 和参数
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            [encoder setComputePipelineState:ctx->kernels[kernel_type]];
            [encoder setBuffer:id_src0 offset:offs_src0 atIndex:0];
            [encoder setBuffer:id_src1 offset:offs_src1 atIndex:1];
            [encoder setBuffer:id_dst  offset:offs_dst  atIndex:2];
            // 设置 threadgroup 尺寸并分发
            [encoder dispatchThreadgroups:groups
                    threadsPerThreadgroup:threads];
            break;
        // ... 其他算子
    }
    [encoder endEncoding];
}
[command_buffer commit];
[command_buffer waitUntilCompleted];
```

> **源码位置**：`ggml/src/ggml-metal/ggml-metal.m` 第 1200-1800 行

llama.cpp 会在一个 command buffer 中批量编码多个算子的 dispatch 命令，利用 Metal 的隐式依赖追踪确保正确的执行顺序。这种批量提交方式减少了 CPU-GPU 同步开销。

---

## 13.5 统一内存与缓冲区管理

Apple Silicon 的统一内存架构是 Metal 后端的最大优势。CPU 和 GPU 共享同一块物理内存，无需 PCIe 传输：

```cpp
// 使用 MTLResourceStorageModeShared 创建共享缓冲区
id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:data
                            length:size
                            options:MTLResourceStorageModeShared
                            deallocator:nil];
```

> **源码位置**：`ggml/src/ggml-metal/ggml-metal.m` 第 500-560 行

`MTLResourceStorageModeShared` 标志让 Metal 缓冲区直接映射到已有的 CPU 内存地址，实现真正的零拷贝。这意味着模型权重加载后无需额外的 GPU 上传步骤，tensor 的 CPU 地址和 GPU 地址指向同一块内存。llama.cpp 还维护了一个缓冲区注册表，将 ggml tensor 的地址范围映射到对应的 MTLBuffer 对象，避免重复创建。

---

## 13.6 支持的算子列表

Metal 后端支持 ggml 中绝大多数的核心算子，覆盖了 LLM 推理的完整计算路径：

```cpp
// 支持的主要算子类别
// 矩阵运算：MUL_MAT, MUL_MAT_ID (MoE), OUT_PROD
// 逐元素运算：ADD, MUL, SCALE, SILU, GELU, RELU
// 归一化：NORM, RMS_NORM, GROUP_NORM
// 位置编码：ROPE
// 注意力：FLASH_ATTN_EXT (Flash Attention)
// 数据操作：CPY, CONT, RESHAPE, PERMUTE, TRANSPOSE
// 特殊：CONV_1D, POOL_1D, ARGSORT, SUM_ROWS
```

> **源码位置**：`ggml/src/ggml-metal/ggml-metal.m` 第 800-1000 行

对于不支持的算子，ggml 后端调度器会自动将其回退到 CPU 执行。Metal 后端还支持 `MUL_MAT_ID` 算子，这是 Mixture of Experts（MoE）模型中的条件矩阵乘法，根据路由结果选择性地执行不同专家的矩阵运算。

---

## 本章小结

1. Metal 后端基于 ggml 后端接口实现，分为接口适配层、资源管理层和 Shader 执行层三层架构。
2. 初始化过程包含设备获取、MSL Shader 编译和 compute pipeline 创建，支持根据芯片能力选择 Shader 变体。
3. 计算图执行通过批量编码 dispatch 命令到 command buffer 实现，利用 Metal 隐式依赖追踪保证执行顺序。
4. Apple Silicon 统一内存架构允许 CPU/GPU 共享缓冲区，实现模型数据零拷贝访问。
5. Metal 后端覆盖了 LLM 推理所需的全部核心算子，不支持的算子自动回退到 CPU 执行。
