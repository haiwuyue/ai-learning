"""以 NSL-gpt2(task2).py 为模板的滑动窗口 Attention + KV Cache 教学实现。

保留 gelu / softmax / layer_norm / linear / ffn / attention / mha /
transformer_block / gpt2 / generate / main 的计算层次和逐 head 写法。

窗口 W 包含当前位置：位置 t 只能读取 max(0, t-W+1) <= j <= t。
window_size=0 表示全历史 Attention，可用于对照。

与原模板的接口差别：gpt2 只接收本次新增 token，并显式返回
(logits, cache)，不使用全局 kvcache。缓存另存累计 length，避免
淘汰 K/V 后误用缓存长度作为位置编码。参数需先经 to_tensors 转换。

这是所有层均使用 SWA 的模型，不包含 GDN、MoE 或投机推理。
本实现用普通矩阵乘法加窗口 mask；分块 prefill 限制临时矩阵大小，
并不是 FlashAttention 或专用稀疏 kernel。GPT-2 原权重未经窗口适配，
窗口截断可能改变输出质量，GPT-2 的位置编码上限仍然存在。
"""

import math
import time

import torch


def gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x):
    return torch.softmax(x, dim=-1)


def layer_norm(x, g_b, eps=1e-5):
    m = x.mean(dim=-1, keepdim=True)
    s = ((x - m) ** 2).mean(dim=-1, keepdim=True)
    return g_b['g'] * (x - m) / torch.sqrt(s + eps) + g_b['b']


def linear(x, w_b):
    return x @ w_b['w'] + w_b['b']


def ffn(x, mlp):
    return linear(gelu(linear(x, mlp['c_fc'])), mlp['c_proj'])


def to_tensors(params):
    """加载后转换一次，模型计算统一使用 CPU float32 Tensor。"""
    if isinstance(params, dict):
        return {key: to_tensors(value) for key, value in params.items()}
    if isinstance(params, list):
        return [to_tensors(value) for value in params]
    return torch.as_tensor(params, dtype=torch.float32)


def validate_window(window_size):
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 0:
        raise ValueError('window_size 必须为非负整数；0 表示全历史 Attention')


def attention(q, k, v, mask, past=None, window_size=128):
    """一个 head：先用完整的本次所需 K/V 计算，再淘汰缓存。

    q: [M,D]；当前 k,v: [M,D]；过去 k,v: [L,D]。
    不能先只留最后 W 个 key 再计算：同一 chunk 的较早 query
    需要自己的窗口，可能仍要读取更早的 key。
    """
    if past is not None:
        k = torch.cat((past['k'], k), dim=0)
        v = torch.cat((past['v'], v), dim=0)
    scores = q @ k.T / math.sqrt(k.shape[-1])
    out = softmax(scores.masked_fill(mask, float('-inf'))) @ v

    if window_size:
        # 切片本身是 view，会保留底层大 Tensor；clone 才真正释放旧存储。
        new_cache = {'k': k[-window_size:].clone(), 'v': v[-window_size:].clone()}
    else:
        new_cache = {'k': k, 'v': v}
    return out, new_cache


def mha(x, attn, n_head, past=None, past_length=0, window_size=128):
    """[M,C] -> [M,C]；保留原模板的拆头、逐 head 计算、合并结构。"""
    projected = linear(x, attn['c_attn'])
    qkv = projected.chunk(3, dim=-1)
    qkv_heads = [part.chunk(n_head, dim=-1) for part in qkv]
    qkv_heads = list(zip(*qkv_heads))

    cache_length = 0 if past is None else past[0]['k'].shape[0]
    # 例如累计已处理1000个位置、实际缓存128个，缓存从绝对位置872开始。
    key_start = past_length - cache_length
    query_positions = past_length + torch.arange(x.shape[0], device=x.device)
    key_positions = key_start + torch.arange(cache_length + x.shape[0], device=x.device)
    q_pos, k_pos = query_positions[:, None], key_positions[None, :]

    # 每个 query 既不能看未来，也不能看窗口左界之前的位置。
    mask = k_pos > q_pos
    if window_size:
        mask = mask | (k_pos < q_pos - window_size + 1)

    out_heads, new_heads = [], []
    for head_idx, (q, k, v) in enumerate(qkv_heads):
        head_past = None if past is None else past[head_idx]
        out, head_cache = attention(q, k, v, mask, head_past, window_size)
        out_heads.append(out)
        new_heads.append(head_cache)
    return linear(torch.cat(out_heads, dim=-1), attn['c_proj']), new_heads


def transformer_block(x, block, n_head, past=None, past_length=0, window_size=128):
    mixed, cache = mha(layer_norm(x, block['ln_1']), block['attn'], n_head,
                       past, past_length, window_size)
    x = x + mixed
    x = x + ffn(layer_norm(x, block['ln_2']), block['mlp'])
    return x, cache


def gpt2(inputs, params, n_head, pastkvcache=None, window_size=128):
    """输入本次新增 token；返回 logits 和新缓存。

    cache['length'] 是累计处理数；各 head 缓存只保存最后 min(length,W)
    个位置。window_size=0 时不截断。改变窗口后必须从 prompt 重新计算。
    """
    validate_window(window_size)
    if len(inputs) == 0:
        raise ValueError('inputs 不能为空')
    if n_head < 1 or params['wte'].shape[1] % n_head:
        raise ValueError('隐藏维度必须能被 n_head 整除')
    past_length = 0 if pastkvcache is None else pastkvcache['length']
    end = past_length + len(inputs)
    if end > params['wpe'].shape[0]:
        raise ValueError('超出 GPT-2 位置编码长度；SWA 不会自动扩展位置编码')
    if pastkvcache is not None:
        if pastkvcache['window_size'] != window_size:
            raise ValueError('改变窗口后需要从 prompt 重新 prefill')
        if len(pastkvcache['layers']) != len(params['blocks']):
            raise ValueError('缓存层数不匹配')

    x = params['wte'][inputs] + params['wpe'][past_length:end]
    new_layers = []
    for block_idx, block in enumerate(params['blocks']):
        past = None if pastkvcache is None else pastkvcache['layers'][block_idx]
        x, cache = transformer_block(x, block, n_head, past, past_length, window_size)
        new_layers.append(cache)
    logits = layer_norm(x, params['ln_f']) @ params['wte'].T
    return logits, {'length': end, 'window_size': window_size, 'layers': new_layers}


@torch.inference_mode()
def generate(inputs, params, n_head, n_tokens_to_generate, window_size=128,
             prefill_chunk_size=128):
    """分块 prefill，再做普通贪心 decode；不修改调用者的 inputs。"""
    validate_window(window_size)
    if not isinstance(prefill_chunk_size, int) or isinstance(prefill_chunk_size, bool) or prefill_chunk_size < 1:
        raise ValueError('prefill_chunk_size 必须是正整数')
    if n_tokens_to_generate < 0:
        raise ValueError('n_tokens_to_generate 不能为负数')
    if len(inputs) == 0:
        raise ValueError('prompt 编码后不能为空')
    if len(inputs) + n_tokens_to_generate > params['wpe'].shape[0]:
        raise ValueError('prompt 加生成长度超过 GPT-2 位置编码上限')
    if n_tokens_to_generate == 0:
        return []

    cache = None
    for start in range(0, len(inputs), prefill_chunk_size):
        chunk = inputs[start:start + prefill_chunk_size]
        logits, cache = gpt2(chunk, params, n_head, cache, window_size)

    output_ids = []
    for step in range(n_tokens_to_generate):
        next_id = int(torch.argmax(logits[-1]).item())
        output_ids.append(next_id)
        # 最后一个预测无需再次 forward；它尚未写入缓存。
        if step + 1 < n_tokens_to_generate:
            logits, cache = gpt2([next_id], params, n_head, cache, window_size)
    return output_ids


def main(prompt: str, n_tokens_to_generate: int = 5, model_size: str = '124M',
         models_dir: str = 'models', window_size: int = 128,
         prefill_chunk_size: int = 128):
    from utils import load_encoder_hparams_and_params

    validate_window(window_size)
    encoder, hparams, params = load_encoder_hparams_and_params(model_size, models_dir)
    params = to_tensors(params)
    input_ids = encoder.encode(prompt)
    if window_size:
        print(f'SWA: window={window_size} (including current position); prefill chunk={prefill_chunk_size}')
        print('GPT-2 weights have not been adapted to SWA; truncation may change output quality.')
    else:
        print(f'Full causal Attention baseline; prefill chunk={prefill_chunk_size}')
    start = time.perf_counter()
    output_ids = generate(input_ids, params, hparams['n_head'], n_tokens_to_generate,
                          window_size, prefill_chunk_size)
    print(f'Time taken to generate {n_tokens_to_generate} tokens: {time.perf_counter() - start:.2f}s')
    return encoder.decode(output_ids)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
