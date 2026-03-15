import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'llama.cpp 源码解析',
  description: '纯 C/C++ 实现的本地 LLM 推理引擎——GGUF 格式、量化与多平台加速深度剖析',
  lang: 'zh-CN',

  base: '/',

  head: [
    ['link', { rel: 'icon', type: 'image/png', href: '/logo.png' }],
    ['meta', { name: 'theme-color', content: '#f59e0b' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:title', content: 'llama.cpp 源码解析' }],
    ['meta', { property: 'og:description', content: '纯 C/C++ 实现的本地 LLM 推理引擎——GGUF 格式、量化与多平台加速深度剖析' }],
  ],

  themeConfig: {
    logo: { src: '/logo.png', alt: 'llama.cpp' },

    nav: [
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: '目录', link: '/contents' },
      { text: 'GitHub', link: 'https://github.com/coolclaws/llamacpp-book' },
    ],

    sidebar: [
      {
        text: '前言',
        items: [
          { text: '关于本书', link: '/' },
          { text: '完整目录', link: '/contents' },
        ],
      },
      {
        text: '第一部分：宏观认知',
        collapsed: false,
        items: [
          { text: '第 1 章　项目概览与设计哲学', link: '/chapters/01-overview' },
          { text: '第 2 章　Repo 结构与模块依赖', link: '/chapters/02-repo-structure' },
        ],
      },
      {
        text: '第二部分：GGUF 格式',
        collapsed: false,
        items: [
          { text: '第 3 章　GGUF 格式设计', link: '/chapters/03-gguf-format' },
          { text: '第 4 章　模型加载', link: '/chapters/04-model-loading' },
          { text: '第 5 章　量化格式', link: '/chapters/05-quantization' },
        ],
      },
      {
        text: '第三部分：GGML 张量库',
        collapsed: false,
        items: [
          { text: '第 6 章　ggml_tensor 与计算图', link: '/chapters/06-tensor-cgraph' },
          { text: '第 7 章　前向传播', link: '/chapters/07-forward-pass' },
          { text: '第 8 章　CPU 优化', link: '/chapters/08-cpu-optimization' },
          { text: '第 9 章　内存管理', link: '/chapters/09-memory-management' },
        ],
      },
      {
        text: '第四部分：Attention 与 Transformer',
        collapsed: false,
        items: [
          { text: '第 10 章　llama_decode 主流程', link: '/chapters/10-llama-decode' },
          { text: '第 11 章　RoPE 位置编码', link: '/chapters/11-rope' },
          { text: '第 12 章　GQA/MQA 注意力', link: '/chapters/12-gqa-mqa' },
        ],
      },
      {
        text: '第五部分：多平台加速',
        collapsed: false,
        items: [
          { text: '第 13 章　Metal 后端', link: '/chapters/13-metal-backend' },
          { text: '第 14 章　CUDA 后端', link: '/chapters/14-cuda-backend' },
          { text: '第 15 章　Vulkan 后端', link: '/chapters/15-vulkan-backend' },
          { text: '第 16 章　OpenCL 与 SYCL', link: '/chapters/16-opencl-sycl' },
        ],
      },
      {
        text: '第六部分：采样与生成',
        collapsed: false,
        items: [
          { text: '第 17 章　采样器链', link: '/chapters/17-sampler-chain' },
          { text: '第 18 章　Grammar 约束', link: '/chapters/18-grammar' },
        ],
      },
      {
        text: '第七部分：工具与生态',
        collapsed: false,
        items: [
          { text: '第 19 章　llama-server', link: '/chapters/19-llama-server' },
          { text: '第 20 章　llama-cli 与 llama-bench', link: '/chapters/20-cli-bench' },
        ],
      },
      {
        text: '第八部分：高级特性',
        collapsed: false,
        items: [
          { text: '第 21 章　LoRA 推理', link: '/chapters/21-lora' },
          { text: '第 22 章　投机解码与并行解码', link: '/chapters/22-speculative-decoding' },
        ],
      },
      {
        text: '附录',
        collapsed: true,
        items: [
          { text: '附录 A：推荐阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录 B：量化格式速查表', link: '/chapters/appendix-b-quantization-table' },
          { text: '附录 C：名词解释', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],

    outline: {
      level: [2, 3],
      label: '本页目录',
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/coolclaws/llamacpp-book' },
    ],

    footer: {
      message: '基于 MIT 协议发布',
      copyright: 'Copyright © 2025-present',
    },

    search: {
      provider: 'local',
    },
  },

  markdown: {
    lineNumbers: true,
  },
})
