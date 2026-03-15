# 第 15 章 Vulkan 后端

> 当 Metal 仅属于 Apple，CUDA 仅属于 NVIDIA 时，Vulkan 为所有 GPU 打开了一扇门。

Vulkan 是 Khronos Group 制定的跨平台 GPU 计算与图形 API，支持 NVIDIA、AMD、Intel 以及移动端 GPU。对于无法使用 CUDA 的 AMD 和 Intel 用户，Vulkan 后端是 llama.cpp 提供的重要加速选择。相比 OpenCL，Vulkan 提供了更底层的 GPU 控制能力和更现代的驱动架构。本章将分析 llama.cpp 的 Vulkan 后端实现，包括 Compute Shader 编写、命令缓冲区管理、描述符集绑定和管线缓存机制。

---

## 15.1 Vulkan 后端定位

Vulkan 后端的核心定位是跨平台 GPU 加速。在 llama.cpp 的 GPU 后端家族中，Vulkan 覆盖面最广：

```cpp
// Vulkan 后端的设备选择逻辑
// 枚举所有可用的 Vulkan 物理设备
uint32_t device_count = 0;
vkEnumeratePhysicalDevices(instance, &device_count, nullptr);
std::vector<VkPhysicalDevice> devices(device_count);
vkEnumeratePhysicalDevices(instance, &device_count, devices.data());

// 按设备类型排序：独立显卡 > 集成显卡 > 其他
for (auto & dev : devices) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(dev, &props);
    // 优先选择 DISCRETE_GPU
}
```

> **源码位置**：`ggml/src/ggml-vulkan/ggml-vulkan.cpp` 第 400-480 行

Vulkan 后端的性能通常介于 CUDA 和 CPU 之间。在 AMD 显卡上，Vulkan 是目前唯一直接支持的 GPU 后端（ROCm 的 HIP 后端需要单独的编译配置）。在 Windows 和 Linux 上，Vulkan 驱动的兼容性和稳定性近年来已大幅改善。

---

## 15.2 Compute Shader 与 SPIR-V

Vulkan 的 Compute Shader 使用 GLSL 编写，编译为 SPIR-V 中间表示后加载到 GPU 执行：

```cpp
// GLSL Compute Shader 示例：矩阵乘法
#version 450
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 256) in;

layout(binding = 0) readonly buffer  A { float data_a[]; };
layout(binding = 1) readonly buffer  B { float data_b[]; };
layout(binding = 2) writeonly buffer C { float data_c[]; };

layout(push_constant) uniform Params {
    uint M, N, K;
};

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint row = gid / N;
    uint col = gid % N;
    float sum = 0.0;
    for (uint i = 0; i < K; i++) {
        sum += data_a[row * K + i] * data_b[i * N + col];
    }
    data_c[row * N + col] = sum;
}
```

> **源码位置**：`ggml/src/ggml-vulkan/vulkan-shaders/` 目录

llama.cpp 的 Vulkan Shader 涵盖了所有核心算子的多种数据类型变体。Shader 文件在构建阶段由 `glslc` 编译为 SPIR-V 字节码，以二进制形式嵌入到可执行文件中。每种量化格式（Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 等）都有对应的反量化和矩阵乘法 Shader。

```cpp
// SPIR-V 字节码加载与 Shader Module 创建
VkShaderModuleCreateInfo shader_info = {};
shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
shader_info.codeSize = spv_size;
shader_info.pCode = spv_data;
vkCreateShaderModule(device, &shader_info, nullptr, &shader_module);
```

> **源码位置**：`ggml/src/ggml-vulkan/ggml-vulkan.cpp` 第 800-860 行

---

## 15.3 命令缓冲区管理

Vulkan 的执行模型基于命令缓冲区（Command Buffer）。所有 GPU 操作必须先记录到命令缓冲区，然后提交到队列执行：

```cpp
// 计算图执行流程
VkCommandBuffer cmd_buf;
vkAllocateCommandBuffers(device, &alloc_info, &cmd_buf);
vkBeginCommandBuffer(cmd_buf, &begin_info);

// 逐节点记录 dispatch 命令
for (int i = 0; i < cgraph->n_nodes; i++) {
    struct ggml_tensor * node = cgraph->nodes[i];
    // 绑定 pipeline、描述符集、push constants
    vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                            layout, 0, 1, &desc_set, 0, nullptr);
    vkCmdPushConstants(cmd_buf, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(params), &params);
    vkCmdDispatch(cmd_buf, group_x, group_y, group_z);

    // 插入内存屏障保证依赖顺序
    vkCmdPipelineBarrier(cmd_buf, src_stage, dst_stage, 0,
                         1, &mem_barrier, 0, nullptr, 0, nullptr);
}

vkEndCommandBuffer(cmd_buf);
vkQueueSubmit(queue, 1, &submit_info, fence);
```

> **源码位置**：`ggml/src/ggml-vulkan/ggml-vulkan.cpp` 第 3200-3400 行

与 Metal 的隐式依赖追踪不同，Vulkan 要求开发者显式插入 pipeline barrier 来管理操作间的内存依赖。llama.cpp 在每个有数据依赖的 dispatch 之间插入计算到计算的内存屏障，确保前一个 kernel 的写入对后续 kernel 可见。

---

## 15.4 描述符集与张量绑定

Vulkan 使用描述符集（Descriptor Set）将 GPU 缓冲区绑定到 Shader 中的 binding 点：

```cpp
// 描述符集的创建与更新
VkDescriptorBufferInfo buf_infos[3] = {
    { buffer_src0, offset_src0, size_src0 },  // binding 0: 输入 A
    { buffer_src1, offset_src1, size_src1 },  // binding 1: 输入 B
    { buffer_dst,  offset_dst,  size_dst  },  // binding 2: 输出
};

VkWriteDescriptorSet writes[3];
for (int i = 0; i < 3; i++) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = desc_set;
    writes[i].dstBinding = i;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &buf_infos[i];
    writes[i].descriptorCount = 1;
}
vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
```

> **源码位置**：`ggml/src/ggml-vulkan/ggml-vulkan.cpp` 第 2600-2700 行

由于 Vulkan 描述符集的创建和更新成本较高，llama.cpp 实现了描述符集池（Descriptor Pool）来复用描述符集。池预先分配大量描述符集，每帧（每次计算图执行）重置并重新绑定，避免了反复创建销毁的开销。

---

## 15.5 管线缓存与设备选择

Compute Pipeline 的创建涉及 Shader 编译和硬件配置，耗时较长。llama.cpp 通过管线缓存（Pipeline Cache）加速后续创建：

```cpp
// 创建管线缓存
VkPipelineCacheCreateInfo cache_info = {};
cache_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
// 如果存在之前保存的缓存数据，加载它
cache_info.initialDataSize = saved_cache_size;
cache_info.pInitialData = saved_cache_data;
vkCreatePipelineCache(device, &cache_info, nullptr, &pipeline_cache);

// 使用缓存创建 compute pipeline
VkComputePipelineCreateInfo pipe_info = {};
pipe_info.stage.module = shader_module;
pipe_info.stage.pName = "main";
pipe_info.layout = pipeline_layout;
vkCreateComputePipelines(device, pipeline_cache, 1, &pipe_info, nullptr, &pipeline);
```

> **源码位置**：`ggml/src/ggml-vulkan/ggml-vulkan.cpp` 第 1000-1080 行

管线缓存可以序列化到磁盘，下次启动时直接加载，跳过重复的 Shader 编译过程。在设备选择方面，llama.cpp 支持通过环境变量 `GGML_VK_DEVICE` 指定 GPU 索引，也支持自动选择计算能力最强的设备。对于多 GPU 系统，用户可以明确指定使用哪一张显卡。

---

## 本章小结

1. Vulkan 后端是 llama.cpp 覆盖面最广的 GPU 加速方案，支持 NVIDIA、AMD、Intel 及移动端 GPU。
2. Compute Shader 使用 GLSL 编写并编译为 SPIR-V，每种量化格式有独立的 Shader 变体。
3. 命令缓冲区管理需要显式插入 pipeline barrier 来处理操作间的内存依赖，不同于 Metal 的隐式追踪。
4. 描述符集将 GPU 缓冲区绑定到 Shader 的 binding 点，通过描述符池实现高效复用。
5. 管线缓存可序列化到磁盘，避免重复的 Shader 编译开销，显著缩短后续启动时间。
