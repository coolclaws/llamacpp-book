# 第 14 章 CUDA 后端

> NVIDIA GPU 的并行计算能力是大模型推理加速的主力引擎。

CUDA 后端是 llama.cpp 性能最强的 GPU 加速方案，充分利用 NVIDIA GPU 的大规模并行架构和成熟的 CUDA 生态。与 Metal 后端的统一内存不同，CUDA 后端需要显式管理主机内存与显存之间的数据传输，但其 cuBLAS 库和自定义 kernel 在矩阵运算上的吞吐量远超其他方案。本章将分析 CUDA 后端的架构设计、核心 kernel 实现、多 GPU 支持和内存优化策略。

---

## 14.1 CUDA 后端架构

llama.cpp 的 CUDA 后端代码组织在 `ggml/src/ggml-cuda/` 目录下，按功能模块拆分为多个源文件：

```cpp
// CUDA 后端的目录结构
// ggml-cuda.cu          — 后端入口与计算图分发
// mmq.cu / mmvq.cu      — 量化矩阵乘法 kernel
// fattn*.cu             — Flash Attention kernel 族
// rope.cu               — RoPE kernel
// softmax.cu            — Softmax kernel
// norm.cu               — LayerNorm / RMSNorm kernel
// binbuf.cu             — 二进制操作 kernel
// quantize.cu           — 量化/反量化 kernel
```

> **源码位置**：`ggml/src/ggml-cuda/` 目录

后端上下文维护了 CUDA 设备信息、流（stream）、cuBLAS 句柄和显存池：

```cpp
struct ggml_cuda_device_info {
    int     device_count;           // GPU 数量
    struct  cuda_device_info {
        int     cc;                 // Compute Capability
        size_t  smpb;              // 每 SM 最大共享内存
        bool    vmm;               // 是否支持虚拟内存管理
        size_t  total_vram;        // 总显存
    } devices[GGML_CUDA_MAX_DEVICES];
};
```

> **源码位置**：`ggml/src/ggml-cuda/common.cuh` 第 60-100 行

---

## 14.2 cuBLAS 矩阵乘法

对于 FP16 和 FP32 的标准矩阵乘法，llama.cpp 直接调用 cuBLAS 库获得接近峰值的计算性能：

```cpp
// cuBLAS GEMM 调用路径
void ggml_cuda_op_mul_mat_cublas(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,  // 权重矩阵
    const ggml_tensor * src1,  // 输入矩阵
    ggml_tensor * dst) {

    // 如果权重为量化格式，先反量化到 FP16
    if (src0->type != GGML_TYPE_F16) {
        to_fp16_cuda(src0_data, src0_f16, nrows_src0 * ne00, stream);
    }

    // 调用 cublasGemmEx 执行混合精度矩阵乘法
    cublasGemmEx(ctx.cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        ne01, ne11, ne10,       // M, N, K
        &alpha_f16,
        src0_f16, CUDA_R_16F, ne00,
        src1_f16, CUDA_R_16F, ne10,
        &beta_f16,
        dst_f16,  CUDA_R_16F, ne01,
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
```

> **源码位置**：`ggml/src/ggml-cuda/ggml-cuda.cu` 第 1600-1700 行

cuBLAS 路径适用于 batch size 较大的场景（如 prefill 阶段）。Tensor Core 的利用使得 FP16 GEMM 在 A100 上可达 312 TFLOPS，是 FP32 的数倍。

---

## 14.3 自定义 CUDA Kernel

对于量化矩阵乘法，cuBLAS 无法直接处理 Q4_0、Q5_1 等自定义量化格式。llama.cpp 为此编写了专门的 CUDA kernel：

```cpp
// 量化矩阵乘法 kernel（Q4_0 示例）
template <int qk, int qi, typename block_type>
__global__ void mul_mat_q(
    const void * __restrict__ vx,   // 量化权重
    const float * __restrict__ y,   // FP32 输入
    float * __restrict__ dst,       // FP32 输出
    const int ncols_x, const int nrows_x, const int ncols_y) {

    // 每个 warp 处理一行输出
    const int row = blockIdx.x * blockDim.y + threadIdx.y;

    // 在 warp 内并行反量化并累加点积
    float sum = 0.0f;
    for (int i = threadIdx.x; i < ncols_x / qk; i += WARP_SIZE) {
        const block_type * bx = (const block_type *)vx + row * (ncols_x / qk) + i;
        // 反量化并计算部分点积
        sum += dequant_and_dot(bx, y + i * qk, qk);
    }
    // warp 内规约求和
    sum = warp_reduce_sum(sum);
}
```

> **源码位置**：`ggml/src/ggml-cuda/mmq.cu` 第 200-350 行

除矩阵乘法外，RoPE、Softmax、RMS Norm 等算子也有专门的 CUDA kernel。这些 kernel 针对 GPU 架构精心优化，利用共享内存、warp 级原语和内存合并访问（coalesced access）来最大化吞吐量。

---

## 14.4 多 GPU 支持

llama.cpp 支持将模型分布在多张 GPU 上，通过张量并行（tensor parallelism）的方式加速推理：

```cpp
// 多 GPU 张量分配策略
// 按层将权重分配到不同 GPU
for (int il = 0; il < n_layer; il++) {
    int device = il * n_gpu / n_layer;  // 简单的均匀分配
    ggml_backend_tensor_set_device(model.layers[il].attn_q, device);
    ggml_backend_tensor_set_device(model.layers[il].attn_k, device);
    // ... 其他权重
}
```

> **源码位置**：`src/llama-model.cpp` 第 800-880 行

多 GPU 场景下，不同层的计算在各自 GPU 上执行，层间数据通过 NVLink 或 PCIe 传输。llama.cpp 使用 CUDA 的 peer-to-peer 内存访问（P2P）和异步拷贝来隐藏传输延迟。用户通过 `--tensor-split` 参数控制各 GPU 的负载比例，支持异构 GPU 配置。

---

## 14.5 CUDA Graph 优化

CUDA Graph 将一系列 kernel 调用和内存操作记录为静态图，后续执行时直接回放，消除了逐个 kernel 调用的 CPU 开销：

```cpp
// CUDA Graph 捕获流程
if (use_cuda_graph && !graph_captured) {
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    // 执行一次完整的计算图（所有 kernel 调用被记录）
    ggml_backend_cuda_graph_compute(backend, cgraph);

    cudaStreamEndCapture(stream, &cuda_graph);
    cudaGraphInstantiate(&graph_instance, cuda_graph, NULL, NULL, 0);
    graph_captured = true;
}

// 后续执行直接回放
cudaGraphLaunch(graph_instance, stream);
```

> **源码位置**：`ggml/src/ggml-cuda/ggml-cuda.cu` 第 2200-2280 行

CUDA Graph 在 decode 阶段（逐 token 生成）尤为有效，因为此时计算图的形状固定。在 A100 上，CUDA Graph 可将 decode 阶段的 kernel launch 开销降低 30-50%，对于小 batch size 的场景提升尤为显著。当计算图结构变化时（如序列长度改变），需要重新捕获。

---

## 14.6 显存管理与池化

高效的显存管理对 CUDA 后端至关重要。llama.cpp 实现了自定义的显存池来避免频繁的 `cudaMalloc`/`cudaFree` 调用：

```cpp
// 显存池的基本结构
struct ggml_cuda_pool {
    struct pool_block {
        void * ptr;      // 显存地址
        size_t size;     // 块大小
        bool   in_use;   // 是否正在使用
    };
    std::vector<pool_block> blocks;

    // 分配：优先从空闲块中找到足够大的块
    void * alloc(size_t size) {
        for (auto & block : blocks) {
            if (!block.in_use && block.size >= size) {
                block.in_use = true;
                return block.ptr;
            }
        }
        // 没有合适的空闲块，调用 cudaMalloc
        void * ptr;
        cudaMalloc(&ptr, size);
        blocks.push_back({ptr, size, true});
        return ptr;
    }
};
```

> **源码位置**：`ggml/src/ggml-cuda/ggml-cuda.cu` 第 400-480 行

对于支持虚拟内存管理（VMM）的 GPU（Compute Capability 7.0+），llama.cpp 还提供了基于 `cuMemCreate` 和 `cuMemMap` 的虚拟内存池，可以在不浪费物理显存的情况下预留大块连续虚拟地址空间，按需映射物理内存页。这种方式特别适合 KV Cache 等大小动态变化的缓冲区。

---

## 本章小结

1. CUDA 后端按功能模块组织代码，包含矩阵乘法、Flash Attention、RoPE 等数十个优化 kernel。
2. cuBLAS 用于 FP16/FP32 的标准 GEMM，Tensor Core 加速使 prefill 阶段吞吐量可达数百 TFLOPS。
3. 自定义 CUDA kernel 直接处理 Q4_0 等量化格式的矩阵乘法，无需全量反量化。
4. 多 GPU 支持通过按层分配权重和 P2P 传输实现，用户可通过 `--tensor-split` 控制负载分配。
5. CUDA Graph 消除了 decode 阶段的 kernel launch 开销，对小 batch size 场景提升显著。
6. 自定义显存池和虚拟内存管理机制避免频繁分配释放，保障推理过程中显存使用的稳定性。
