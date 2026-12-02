"""GPT-2 / Attention + Gated Delta Rule 教学推理。

hybird 是原文件名，通常拼写为 hybrid。这里实现 GDN 核心递推，
不是论文完整 GDN：省略 short convolution、输出门及额外输出归一化。
GPT-2 的 QKV 可用来演示数据流，但新门参数未经训练，不能保证生成质量。
"""

import math
import time
import warnings

import torch
import torch.nn.functional as F


def gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def layer_norm(x, g_b, eps=1e-5):
    m = x.mean(dim=-1, keepdim=True)
    s = ((x - m) ** 2).mean(dim=-1, keepdim=True)
    return g_b['g'] * (x - m) / torch.sqrt(s + eps) + g_b['b']


def linear(x, w_b):
    return x @ w_b['w'] + w_b['b']


def ffn(x, mlp):
    return linear(gelu(linear(x, mlp['c_fc'])), mlp['c_proj'])


def to_tensors(params):
    """加载后只转换一次，后面的计算统一使用 CPU float32 Tensor。"""
    if isinstance(params, dict):
        return {k: to_tensors(v) for k, v in params.items()}
    if isinstance(params, list):
        return [to_tensors(v) for v in params]
    return torch.as_tensor(params, dtype=torch.float32)


def configure_mixers(params, n_head, architecture='attention',
                     hybrid_pattern='gdn,attention', seed=42):
    """指定各层 mixer；gdn,attention 表示 GDN 与 Attention 交替堆叠。

    门参数只初始化一次，不能每次 forward 都重新初始化。
    seed 固定教学实验；不改变 torch 全局随机数生成器。
    """
    if architecture not in ('attention', 'hybrid'):
        raise ValueError('architecture 必须是 attention 或 hybrid')
    pattern = [name.strip().lower() for name in hybrid_pattern.split(',')]
    if architecture == 'attention':
        pattern = ['attention']
    if not pattern or any(name not in ('attention', 'gdn') for name in pattern):
        raise ValueError('hybrid_pattern 只能包含 gdn 和 attention')
    n_embd = params['wte'].shape[1]
    if n_head < 1 or n_embd % n_head:
        raise ValueError('n_embd 必须能被 n_head 整除')
    generator = torch.Generator().manual_seed(seed)
    for i, block in enumerate(params['blocks']):
        block['mixer_type'] = pattern[i % len(pattern)]
        if block['mixer_type'] == 'gdn' and 'gdn' not in block:
            # 每个 token、每个 head 各有一个 alpha 和 beta。
            block['gdn'] = {
                'alpha': {
                    'w': torch.randn(n_embd, n_head, generator=generator) * 0.02,
                    'b': torch.full((n_head,), 2.0),
                },
                'beta': {
                    'w': torch.randn(n_embd, n_head, generator=generator) * 0.02,
                    'b': torch.zeros(n_head),
                },
            }
    return params


def project_qkv(x, attn, n_head):
    # [T, C] -> 3 * [T, H, D]，C = H * D。
    return [part.reshape(x.shape[0], n_head, -1)
            for part in linear(x, attn['c_attn']).chunk(3, dim=-1)]


def mha(x, attn, n_head, past=None):
    q, k, v = [part.transpose(0, 1) for part in project_qkv(x, attn, n_head)]
    # q,k,v: [H,T,D]；Attention 层的历史随 token 数增长。
    past_length = 0 if past is None else past['k'].shape[1]
    if past is not None:
        k = torch.cat((past['k'], k), dim=1)
        v = torch.cat((past['v'], v), dim=1)
    # 既支持单 token decode，也支持带历史缓存的多 token chunk。
    query_positions = past_length + torch.arange(q.shape[1], device=x.device)
    key_positions = torch.arange(k.shape[1], device=x.device)
    mask = key_positions[None, :] > query_positions[:, None]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(mask, float('-inf'))
    out = torch.softmax(scores, dim=-1) @ v
    out = out.transpose(0, 1).reshape(x.shape[0], -1)
    return linear(out, attn['c_proj']), {'type': 'attention', 'k': k, 'v': v}


def gated_delta_step(q, k, v, alpha, beta, state):
    """一个 token 的所有 head 同时更新；state: [H,D_key,D_value]。

    使用论文状态矩阵的转置形式，以匹配本项目的行向量习惯：
      decayed = alpha * state
      error   = v - k @ decayed
      state   = decayed + beta * outer(k, error)
      output  = q @ state
    这里更新的是推理状态，不是通过反向传播更新模型参数。
    """
    decayed = alpha[:, None, None] * state
    old_value = torch.einsum('hd,hdv->hv', k, decayed)
    delta = beta[:, None] * (v - old_value)
    state = decayed + k[:, :, None] * delta[:, None, :]
    out = torch.einsum('hd,hdv->hv', q, state)
    return out, state


def gdn(x, attn, gates, n_head, past=None):
    q, k, v = project_qkv(x, attn, n_head)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    # 教学版使用 sigmoid 控制衰减，未复现论文的 Mamba2 衰减参数化。
    alpha = torch.sigmoid(linear(x, gates['alpha']))  # [T,H]
    beta = torch.sigmoid(linear(x, gates['beta']))    # [T,H]
    state = (x.new_zeros(n_head, k.shape[-1], v.shape[-1])
             if past is None else past['state'])
    outputs = []
    for t in range(x.shape[0]):
        out, state = gated_delta_step(q[t], k[t], v[t], alpha[t], beta[t], state)
        outputs.append(out)
    out = torch.stack(outputs).reshape(x.shape[0], -1)
    # GDN 层只保存固定形状的 S，不保存完整 K/V 历史。
    return linear(out, attn['c_proj']), {'type': 'gdn', 'state': state}


def transformer_block(x, block, n_head, past=None):
    normalized = layer_norm(x, block['ln_1'])
    mixer_type = block.get('mixer_type', 'attention')
    if past is not None and past['type'] != mixer_type:
        raise ValueError('修改层类型后需要重新 prefill，不能复用原缓存')
    if mixer_type == 'gdn':
        mixed, cache = gdn(normalized, block['attn'], block['gdn'], n_head, past)
    else:
        mixed, cache = mha(normalized, block['attn'], n_head, past)
    x = x + mixed
    x = x + ffn(layer_norm(x, block['ln_2']), block['mlp'])
    return x, cache


def gpt2(inputs, params, n_head, pastkvcache=None):
    """只传入本次新增 token，返回 (logits, 新缓存)。无全局 cache。

    第一次：gpt2(prompt_ids, ..., pastkvcache=None)
    后续：  gpt2([next_id], ..., pastkvcache=cache)
    注意与旧文件不同：后续不再传整个 inputs，避免 GDN 重复处理历史。
    """
    if len(inputs) == 0:
        raise ValueError('inputs 不能为空')
    past_length = 0 if pastkvcache is None else pastkvcache['length']
    end = past_length + len(inputs)
    if end > params['wpe'].shape[0]:
        raise ValueError('超出 GPT-2 位置编码长度；GDN 不会自动解除这个限制')
    blocks = params['blocks']
    if pastkvcache is not None and len(pastkvcache['layers']) != len(blocks):
        raise ValueError('缓存层数不匹配')
    x = params['wte'][inputs] + params['wpe'][past_length:end]
    new_layers = []
    for i, block in enumerate(blocks):
        past = None if pastkvcache is None else pastkvcache['layers'][i]
        x, layer_cache = transformer_block(x, block, n_head, past)
        new_layers.append(layer_cache)
    logits = layer_norm(x, params['ln_f']) @ params['wte'].T
    return logits, {'length': end, 'layers': new_layers}


@torch.inference_mode()
def generate(inputs, params, n_head, n_tokens_to_generate):
    if n_tokens_to_generate < 0:
        raise ValueError('n_tokens_to_generate 不能为负数')
    if not inputs:
        raise ValueError('prompt 编码后不能为空')
    if len(inputs) + n_tokens_to_generate > params['wpe'].shape[0]:
        raise ValueError('prompt 加生成长度超过 n_ctx')
    cache = None
    new_inputs = list(inputs)
    output_ids = []
    for _ in range(n_tokens_to_generate):
        logits, cache = gpt2(new_inputs, params, n_head, pastkvcache=cache)
        next_id = int(torch.argmax(logits[-1]).item())
        output_ids.append(next_id)
        new_inputs = [next_id]
    return output_ids


def main(prompt: str, n_tokens_to_generate: int = 5, model_size: str = '124M',
         models_dir: str = 'models', architecture: str = 'attention',
         hybrid_pattern: str = 'gdn,attention', seed: int = 42):
    from utils import load_encoder_hparams_and_params

    encoder, hparams, params = load_encoder_hparams_and_params(model_size, models_dir)
    params = to_tensors(params)
    configure_mixers(params, hparams['n_head'], architecture, hybrid_pattern, seed)
    layer_types = [block['mixer_type'] for block in params['blocks']]
    print('Layer mixers:', ', '.join(layer_types))
    if 'gdn' in layer_types:
        warnings.warn('教学版 GDN 门未经训练，GPT-2 权重也未适配 GDN；输出仅用于观察推理流程。')
    input_ids = encoder.encode(prompt)
    start = time.perf_counter()
    output_ids = generate(input_ids, params, hparams['n_head'], n_tokens_to_generate)
    print(f'Time taken to generate {n_tokens_to_generate} tokens: {time.perf_counter() - start:.2f}s')
    return encoder.decode(output_ids)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
