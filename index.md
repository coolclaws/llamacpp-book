---
layout: home

hero:
  name: "llama.cpp 源码解析"
  text: "纯 C/C++ 实现的本地 LLM 推理引擎"
  tagline: GGUF 格式、量化与多平台加速深度剖析——从张量计算到 Transformer 推理，全面解读 llama.cpp 的架构设计与实现细节
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: 查看目录
      link: /contents
    - theme: alt
      text: GitHub
      link: https://github.com/coolclaws/llamacpp-book

features:
  - icon:
      src: /icons/tensor.svg
    title: GGML 张量引擎
    details: 深入 ggml 核心张量库，解析计算图构建、前向传播调度、SIMD 优化内核的完整实现，理解纯 C 实现的高性能张量计算。

  - icon:
      src: /icons/quantize.svg
    title: 量化与 GGUF 格式
    details: 剖析 GGUF 文件格式设计、Q4_0/Q4_K_M/Q8_0 等量化方案、分块量化策略与精度-速度权衡的工程实践。

  - icon:
      src: /icons/gpu.svg
    title: 多平台 GPU 加速
    details: 覆盖 Metal、CUDA、Vulkan、OpenCL/SYCL 四大后端，掌握跨平台 GPU 计算图分发与 shader/kernel 调度机制。

  - icon:
      src: /icons/llama.svg
    title: 推理与采样
    details: 解读 llama_decode 主流程、RoPE 位置编码、GQA 注意力、采样器链与 Grammar 约束，从源码理解完整的 token 生成管线。
---
