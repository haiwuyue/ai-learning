# AI学习：从零手写 GPT-2 推理加速与架构演进

本仓库是知乎专栏 **[AI学习](https://www.zhihu.com/column/c_2093407548099530840)**（作者：**[慢慢前进](https://www.zhihu.com/people/the-brave-one)**）的配套开源代码库。

项目基于精简的 GPT-2 源码出发，循序渐进地手写并验证了现代大语言模型推理优化与前沿架构的核心机制，包括 **Transformer 基础结构、KV Cache、投机解码（Speculative Decoding）、MoE、MTP、Hybrid（Attention + Gated DeltaNet）以及 SWA（滑动窗口注意力）**，后续会随着我的学习逐渐增加。

---

## 知乎文章与源码对照表

| 序号 | 专题 | 源码文件 | 配套知乎文章 |
| :-: | :--- | :--- | :--- |
| 01 | GPT-2 / Transformer 基础实现 | [`01_gpt2_base.py`](./01_gpt2_base.py) | [nlp-transformer初步](https://zhuanlan.zhihu.com/p/2083569711946715233) |
| 02 | KV Cache 推理缓存 | [`02_gpt2_kv_cache.py`](./02_gpt2_kv_cache.py) | [KV cache和投机推理(简单的贪心取样)加速大模型](https://zhuanlan.zhihu.com/p/2093387857054517065) |
| 03 | 投机解码（Speculative Decoding） | [`03_gpt2_speculative.py`](./03_gpt2_speculative.py) | [大模型加速中的投机解码](https://zhuanlan.zhihu.com/p/2094195385782874882) |
| 04 | MoE（混合专家模型） | [`04_gpt2_moe.py`](./04_gpt2_moe.py) | [MTP与MoE](https://zhuanlan.zhihu.com/p/2096380951697871456) |
| 05 | MTP（Multi-Token Prediction） | [`05_gpt2_mtp.py`](./05_gpt2_mtp.py) | [MTP与MoE](https://zhuanlan.zhihu.com/p/2096380951697871456) |
| 06 | Hybrid 混合架构（Attention + GDN） | [`06_gpt2_hybrid_gdn.py`](./06_gpt2_hybrid_gdn.py) | *Hybrid混合架构与GDN（Gated DeltaNet）学习*（即将发布） |
| 07 | SWA（滑动窗口注意力 + KV Cache） | [`07_gpt2_swa.py`](./07_gpt2_swa.py) | *Hybrid混合架构与GDN（Gated DeltaNet）学习*（即将发布） |

---

## 目录结构

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── encoder.py                     # OpenAI BPE 分词器
├── utils.py                       # GPT-2 权重下载与加载工具
├── 01_gpt2_base.py                # 基础 GPT-2 实现
├── 02_gpt2_kv_cache.py            # 加入 KV Cache 加速自回归生成
├── 03_gpt2_speculative.py         # 投机解码（Draft + Target 模型协同推理）
├── 04_gpt2_moe.py                 # 教学版 MoE FFN 路由实现
├── 05_gpt2_mtp.py                 # 教学版 Multi-Token Prediction 实现
├── 06_gpt2_hybrid_gdn.py          # Attention + Gated DeltaNet (GDN) 混合架构
└── 07_gpt2_swa.py                 # 滑动窗口注意力 (Sliding Window Attention)

```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行核心脚本

首次运行时，`utils.py` 会自动下载对应的 GPT-2 权重（支持 `124M`、`355M`、`774M`、`1558M`）到本地 `models/` 目录：

```bash
# 基础 GPT-2 生成
python 01_gpt2_base.py "你的提示词" --n_tokens_to_generate 40 --model_size "124M"

# KV Cache 加速推理
python 02_gpt2_kv_cache.py "你的提示词" --n_tokens_to_generate 40 --model_size "124M"

# 投机解码（Draft=124M, Target=1558M，两个模型都能随意切换）
python 03_gpt2_speculative.py "你的提示词" --n_tokens_to_generate 40 --draft_model_size "124M" --target_model_size "1558M"

# Hybrid (Attention + GDN) 架构演示
python 06_gpt2_hybrid_gdn.py "你的提示词" --architecture=hybrid --hybrid_pattern="gdn,attention" --n_tokens_to_generate 20 --model_size "124M"

# SWA 滑动窗口注意力演示
python 07_gpt2_swa.py "你的提示词" --n_tokens_to_generate 20 --model_size "124M"
```


## 致谢与协议

- 基础 GPT-2 与 BPE 分词器代码源自 [OpenAI GPT-2](https://github.com/openai/gpt-2) 与 Jay Mody 的 [picoGPT](https://github.com/jaymody/picoGPT)。
- 本仓库遵循 [MIT License](./LICENSE)。
- 如果这个学习仓库对你有帮助，欢迎点一个 **Star**，也欢迎关注我的知乎专栏 **[AI学习](https://www.zhihu.com/column/c_2093407548099530840)** 一起交流！
