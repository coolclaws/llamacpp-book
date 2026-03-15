# 第 8 章 CPU 优化

> 相同的算法在不同指令集上可以有数量级的性能差异——向量化是 CPU 推理的生命线。

llama.cpp 的设计哲学之一是"纯 CPU 也能跑大模型"。为了实现这一目标，ggml 在底层大量使用了 SIMD（Single Instruction, Multiple Data）向量化指令。本章将剖析 ggml 如何在 x86 和 ARM 两大平台上利用硬件特性加速量化推理，以及平台检测和自动选择机制。

---

## 8.1 SIMD 优化策略

### 8.1.1 为什么需要 SIMD

标量代码一次处理一个浮点数，而 SIMD 指令可以一次处理 4 个（SSE）、8 个（AVX2）甚至 16 个（AVX-512）浮点数。对于矩阵乘法中的点积操作，这意味着理论上 8-16 倍的吞吐量提升。在量化推理场景下，SIMD 的优势更加显著：反量化和点积可以在寄存器内一步完成，省去了中间的内存往返。

### 8.1.2 ggml 的分层抽象

ggml 没有选择依赖编译器的自动向量化，而是手写了各个平台的 SIMD 内联函数（intrinsics）。代码通过预处理宏进行分层：

```cpp
#if defined(__AVX512F__)
    // AVX-512 实现：512 位寄存器
#elif defined(__AVX2__)
    // AVX2 实现：256 位寄存器
#elif defined(__ARM_NEON)
    // ARM NEON 实现：128 位寄存器
#else
    // 标量回退实现
#endif
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 第 1-50 行

这种分层保证了代码在任何平台上都能编译运行，同时在支持高级指令集的硬件上获得最佳性能。标量回退实现虽然慢，但确保了正确性和可移植性。

---

## 8.2 x86：AVX2 与 AVX-512

### 8.2.1 AVX2 点积实现

AVX2 提供了 256 位宽的 SIMD 寄存器，每个寄存器可容纳 8 个 32 位浮点数或 32 个 8 位整数。对于 Q4_0 量化格式的点积，ggml 使用了一种精巧的实现方式：

```cpp
// Q4_0 与 Q8_0 的 AVX2 点积（简化）
__m256 acc = _mm256_setzero_ps();       // 8 个 float 累加器

for (int i = 0; i < nb; i++) {
    // 加载 Q4_0 的 32 个 4-bit 权重，拆分为两组 8-bit 值
    const __m128i bx = _mm_loadu_si128((const __m128i *)x[i].qs);
    const __m256i by = _mm256_loadu_si256((const __m256i *)y[i].qs);

    // 低 4 位和高 4 位分离
    const __m256i bx_lo = _mm256_and_si256(
        _mm256_cvtepu8_epi16(bx), _mm256_set1_epi16(0x0F));
    // 减去零点偏移 8
    const __m256i bx_sub = _mm256_sub_epi16(bx_lo, _mm256_set1_epi16(8));

    // 整数乘加并水平累加
    const __m256i dot = _mm256_maddubs_epi16(by, bx_sub);
    // 乘以 scale 并累加到浮点累加器
    const __m256 scale = _mm256_set1_ps(
        GGML_FP16_TO_FP32(x[i].d) * GGML_FP16_TO_FP32(y[i].d));
    acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sum_i32), acc);
}
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 第 3500-3600 行

关键技巧在于 `_mm256_maddubs_epi16` 指令——它将无符号 8 位与有符号 8 位逐对相乘再两两相加，单条指令完成 32 次乘法和 16 次加法。

### 8.2.2 AVX-512 的额外优势

AVX-512 将寄存器宽度从 256 位扩展到 512 位，理论吞吐量翻倍。此外，AVX-512 VNNI 扩展提供了 `_mm512_dpbusd_epi32` 指令，可以在一条指令中完成 uint8 与 int8 的点积并累加到 int32，非常适合量化推理场景。

```cpp
#if defined(__AVX512VNNI__)
    __m512i sum = _mm512_dpbusd_epi32(sum, a_u8, b_i8);
#endif
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 第 3300-3350 行

---

## 8.3 ARM NEON 与 Apple Silicon

### 8.3.1 NEON 基础

ARM NEON 提供 128 位 SIMD 寄存器，可同时处理 4 个 float32 或 16 个 int8。虽然寄存器宽度不及 AVX2，但 ARM 处理器通常有更多的执行单元和更高的时钟效率，尤其是 Apple Silicon 的 M 系列芯片。

```cpp
// ARM NEON 的 Q4_0 x Q8_0 点积（简化）
float32x4_t sumv0 = vdupq_n_f32(0.0f);

for (int i = 0; i < nb; i++) {
    const int8x16_t qx = vld1q_s8(x[i].qs);
    const int8x16_t qy = vld1q_s8(y[i].qs);

    // 4-bit 拆分与偏移修正
    const int8x16_t qx_lo = vandq_s8(qx, vdupq_n_s8(0x0F));
    const int8x16_t qx_sub = vsubq_s8(qx_lo, vdupq_n_s8(8));

    // 逐对乘加
    const int16x8_t p0 = vmull_s8(vget_low_s8(qx_sub), vget_low_s8(qy));
    const int16x8_t p1 = vmull_high_s8(qx_sub, qy);
    int32x4_t sumi = vpaddlq_s16(vaddq_s16(p0, p1));

    sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(sumi),
                       vdupq_n_f32(scale_x * scale_y));
}
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 第 3400-3480 行

### 8.3.2 Apple Silicon 的 dotprod 扩展

Apple M1 及之后的芯片支持 ARM dotprod 扩展指令 `vdotq_s32`，可以在一条指令中完成 16 个 int8 乘法并累加为 4 个 int32。ggml 通过 `__ARM_FEATURE_DOTPROD` 宏检测此能力：

```cpp
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t sumi = vdotq_s32(vdupq_n_s32(0), qx_s8, qy_s8);
#else
    // 回退到 vmull + vpaddl 组合
#endif
```

这使得 Apple Silicon 上的量化推理速度极为可观——7B 模型的 Q4_0 推理在 M2 芯片上可以达到每秒 30+ tokens。

---

## 8.4 量化矩阵乘法内核

### 8.4.1 ggml_vec_dot 函数族

量化矩阵乘法的核心是 `ggml_vec_dot` 函数族。每种量化类型组合都有专门的点积函数：

```cpp
// 函数指针表中的典型条目
// Q4_0 权重与 Q8_0 激活的点积
void ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs,
    const void * vx, size_t bx,
    const void * vy, size_t by,
    int nrc);
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 第 3450-3620 行

函数内部根据编译时检测到的指令集选择最优实现。这种设计将量化格式的复杂性封装在单个函数内部——上层矩阵乘法代码只需调用对应的 `vec_dot` 函数，无需关心底层指令集差异。

### 8.4.2 输入的在线量化

矩阵乘法中，权重是预先量化好的（存储在模型文件中），但输入激活值通常是 F32 格式。ggml 会在矩阵乘法执行时将输入向量在线量化为 Q8_0 格式，存放在工作缓冲区中。Q8_0 的量化极为简单——找最大绝对值作为 scale，然后逐元素除以 scale 并四舍五入为 int8。

---

## 8.5 平台检测与自动选择

### 8.5.1 编译时检测

ggml 主要依赖编译时的宏检测来选择指令集路径。CMake 构建系统会根据目标平台设置相应的编译选项：

```cpp
// 编译时平台检测宏
#if defined(__AVX__)       // x86 AVX
#if defined(__AVX2__)      // x86 AVX2
#if defined(__AVX512F__)   // x86 AVX-512 Foundation
#if defined(__ARM_NEON)    // ARM NEON
#if defined(__ARM_FEATURE_DOTPROD)  // ARM dot product
#if defined(__ARM_FEATURE_MATMUL_INT8)  // ARM i8mm
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu-quants.c` 第 10-40 行

### 8.5.2 运行时能力查询

除了编译时检测，ggml 还提供了运行时查询 CPU 特性的接口。`ggml_cpu_has_avx2()`、`ggml_cpu_has_neon()` 等函数返回当前硬件的实际能力，用于日志输出和功能验证。这些信息在程序启动时打印，帮助用户确认是否启用了最优代码路径。

```cpp
// 启动时的特性打印
printf("AVX2   = %d\n", ggml_cpu_has_avx2());
printf("NEON   = %d\n", ggml_cpu_has_neon());
printf("F16C   = %d\n", ggml_cpu_has_f16c());
```

> **源码位置**：`ggml/src/ggml-cpu/ggml-cpu.cpp` 第 300-340 行

---

## 本章小结

1. ggml 采用手写 SIMD intrinsics 而非依赖编译器自动向量化，通过预处理宏实现多平台分层，并保留标量回退路径
2. x86 平台上，AVX2 的 `_mm256_maddubs_epi16` 和 AVX-512 VNNI 的 `_mm512_dpbusd_epi32` 是量化点积的核心指令
3. ARM 平台上，NEON 配合 dotprod 扩展的 `vdotq_s32` 指令使 Apple Silicon 获得极高的量化推理性能
4. `ggml_vec_dot` 函数族为每种量化类型组合提供专用点积内核，封装了指令集差异
5. 平台检测以编译时宏为主、运行时查询为辅，CMake 构建系统负责根据目标平台配置正确的编译选项
