# 第 16 章 OpenCL 与 SYCL

> 在 GPU 后端百花齐放的时代，可移植性本身就是一种竞争力。

除了 Metal、CUDA 和 Vulkan，llama.cpp 还提供了 OpenCL 和 SYCL 两个后端，分别面向移动/嵌入式设备和 Intel 加速器生态。OpenCL 作为最早的跨平台异构计算标准，在 ARM Mali、Qualcomm Adreno 等移动 GPU 上有着广泛的支持；SYCL 则是面向 Intel GPU 和加速器的现代 C++ 编程模型，通过 oneAPI 工具链提供高级别的抽象。本章将分析这两个后端的实现，并对 llama.cpp 的四大 GPU 后端进行横向对比。

---

## 16.1 OpenCL 后端

OpenCL（Open Computing Language）是 Khronos Group 制定的异构计算框架，支持 CPU、GPU、FPGA 等多种设备。llama.cpp 的 OpenCL 后端实现在 `ggml-opencl.cpp` 中。

```cpp
// OpenCL 后端初始化
cl_platform_id platform;
clGetPlatformIDs(1, &platform, NULL);

cl_device_id device;
clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);

cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);

// 从源码编译 OpenCL kernel
const char * kernel_src = "...";
cl_program program = clCreateProgramWithSource(context, 1, &kernel_src, NULL, &err);
clBuildProgram(program, 1, &device, "-cl-mad-enable", NULL, NULL);
```

> **源码位置**：`ggml/src/ggml-opencl/ggml-opencl.cpp` 第 200-300 行

OpenCL kernel 使用 OpenCL C 语言编写，语法接近 C99 并扩展了向量类型和工作组函数。与 Vulkan 的预编译 SPIR-V 不同，OpenCL kernel 通常在运行时从源码编译，这增加了首次启动时间但简化了构建流程。

```cpp
// OpenCL 矩阵乘法 kernel 示例
__kernel void kernel_mul_mat_f32(
    __global const float * src0,
    __global const float * src1,
    __global float * dst,
    const int ne00, const int ne01, const int ne10) {

    const int ir = get_global_id(0);  // 行索引
    const int ic = get_global_id(1);  // 列索引

    float sum = 0.0f;
    for (int k = 0; k < ne00; k++) {
        sum += src0[ir * ne00 + k] * src1[k * ne10 + ic];
    }
    dst[ir * ne10 + ic] = sum;
}
```

> **源码位置**：`ggml/src/ggml-opencl/kernels/` 目录

OpenCL 后端支持的量化格式相对有限，主要覆盖 Q4_0 和 Q4_1 等基础格式。在移动设备上，OpenCL 的主要优势是驱动支持广泛——几乎所有 Android 设备的 GPU 都提供 OpenCL 驱动，使得 llama.cpp 可以在手机和平板上利用 GPU 加速。

---

## 16.2 SYCL 与 oneAPI

SYCL 是基于 C++ 的异构编程模型，Intel 的 oneAPI 工具链提供了其主要实现（DPC++）。llama.cpp 的 SYCL 后端面向 Intel Arc GPU、Data Center GPU Max 系列以及 Intel CPU 的集成显卡。

```cpp
// SYCL 后端的设备选择与队列创建
#include <sycl/sycl.hpp>

void ggml_sycl_init() {
    // 枚举所有 SYCL 设备
    auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);

    for (auto & dev : devices) {
        std::string name = dev.get_info<sycl::info::device::name>();
        size_t mem = dev.get_info<sycl::info::device::global_mem_size>();

        // 创建有序队列
        sycl::queue q(dev, sycl::property::queue::in_order());
        device_queues.push_back(q);
    }
}
```

> **源码位置**：`ggml/src/ggml-sycl/ggml-sycl.cpp` 第 300-380 行

SYCL 的最大优势是使用标准 C++ 编写 kernel，无需学习专门的着色语言：

```cpp
// SYCL kernel 示例：RMS Norm
void rms_norm_sycl(const float * x, float * dst, int ne00, int nrows,
                   float eps, sycl::queue & q) {
    q.parallel_for(sycl::nd_range<1>(nrows * 256, 256),
        [=](sycl::nd_item<1> item) {
            int row = item.get_group(0);
            int tid = item.get_local_id(0);

            // 计算均方根
            float sum = 0.0f;
            for (int i = tid; i < ne00; i += 256) {
                sum += x[row * ne00 + i] * x[row * ne00 + i];
            }
            // 工作组内规约
            sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<>());
            float scale = sycl::rsqrt(sum / ne00 + eps);

            // 归一化
            for (int i = tid; i < ne00; i += 256) {
                dst[row * ne00 + i] = x[row * ne00 + i] * scale;
            }
        });
}
```

> **源码位置**：`ggml/src/ggml-sycl/norm.cpp` 第 100-160 行

SYCL 后端通过 oneAPI 的 oneMKL 库调用 Intel GPU 上优化的 GEMM 实现，类似于 CUDA 后端使用 cuBLAS。在 Intel Arc A770 等消费级显卡上，SYCL 后端可以提供接近 CUDA 在同价位 NVIDIA 显卡上的推理性能。

---

## 16.3 Kernel 移植性

四个 GPU 后端的 kernel 在算法层面高度相似，但在语言和 API 层面存在显著差异。以 Softmax 为例，对比不同后端的实现模式：

```cpp
// CUDA: 使用 __shared__ 和 warp 原语
__global__ void softmax_kernel(float * x, int n) {
    __shared__ float shared_max;
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        max_val = fmaxf(max_val, x[i]);
    max_val = warpReduceMax(max_val);
    // ...
}

// Vulkan GLSL: 使用 shared 和 subgroup 操作
shared float shared_max;
void main() {
    float max_val = -1.0/0.0;
    for (uint i = gl_LocalInvocationID.x; i < n; i += gl_WorkGroupSize.x)
        max_val = max(max_val, x[i]);
    max_val = subgroupMax(max_val);
    // ...
}

// SYCL: 使用 C++ lambda 和 group 函数
q.parallel_for(nd_range, [=](nd_item<1> item) {
    float max_val = -INFINITY;
    for (int i = item.get_local_id(0); i < n; i += item.get_local_range(0))
        max_val = std::max(max_val, x[i]);
    max_val = sycl::reduce_over_group(item.get_group(), max_val, sycl::maximum<>());
    // ...
});
```

可以看到，核心算法（求最大值、规约、指数计算）完全相同，差异仅在于线程索引获取方式、共享内存声明语法和规约原语名称。llama.cpp 目前各后端独立维护 kernel 代码，尚未引入统一的代码生成工具。这意味着新增算子或优化时需要在多个后端同步修改。

---

## 16.4 四大 GPU 后端对比

以下从多个维度对比 llama.cpp 的四大 GPU 后端：

```cpp
// 特性对比表
// ┌──────────┬──────────┬──────────┬──────────┬──────────┐
// │ 特性     │ Metal    │ CUDA     │ Vulkan   │ SYCL     │
// ├──────────┼──────────┼──────────┼──────────┼──────────┤
// │ 平台     │ Apple    │ NVIDIA   │ 跨平台   │ Intel    │
// │ 语言     │ MSL      │ CUDA C++ │ GLSL     │ C++      │
// │ 编译     │ 运行时   │ 构建时   │ 构建时   │ 构建时   │
// │ 统一内存 │ 是       │ 否       │ 否       │ 部分     │
// │ 量化支持 │ 完整     │ 完整     │ 完整     │ 完整     │
// │ Flash Attn│ 是      │ 是       │ 是       │ 是       │
// │ 多 GPU   │ 否       │ 是       │ 部分     │ 部分     │
// │ 成熟度   │ 高       │ 最高     │ 中       │ 中       │
// │ 性能     │ 高       │ 最高     │ 中高     │ 中高     │
// └──────────┴──────────┴──────────┴──────────┴──────────┘
```

在实际选择中，用户通常无需纠结：Apple 设备用 Metal，NVIDIA GPU 用 CUDA，AMD GPU 用 Vulkan，Intel GPU 用 SYCL。llama.cpp 的后端自动检测机制会在编译时根据可用的 SDK 和驱动选择合适的后端，用户也可以通过命令行参数 `--gpu-backend` 显式指定。

四个后端在 ggml 层面共享同一套计算图表示和后端接口，这意味着模型代码完全不需要关心底层使用哪个 GPU 后端。这种解耦设计是 llama.cpp 能够快速支持新硬件平台的关键。

---

## 本章小结

1. OpenCL 后端面向移动和嵌入式设备，驱动支持广泛，kernel 在运行时从源码编译。
2. SYCL 后端通过 Intel oneAPI 工具链支持 Intel GPU，使用标准 C++ 编写 kernel，配合 oneMKL 实现高效 GEMM。
3. 四个 GPU 后端的 kernel 在算法层面高度一致，差异主要在语言语法和线程模型 API 上。
4. Metal 适用于 Apple 平台，CUDA 性能最优但限于 NVIDIA，Vulkan 覆盖最广，SYCL 聚焦 Intel 生态。
5. ggml 的统一后端接口使得模型代码与 GPU 后端完全解耦，是 llama.cpp 支持多硬件平台的架构基础。
