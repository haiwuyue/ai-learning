import numpy as np 
import torch 
import time 
import math 
torch.set_printoptions(8) 
 
def gelu(x): 
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * torch.add(x, 0.044715 * torch.pow(x, 3)))) 
def softmax(x): 
    return torch.exp(x - torch.max(x, dim=-1, keepdim=True)[0]) / torch.sum(torch.exp(x - torch.max(x, dim=-1, keepdim=True)[0]), dim=-1, keepdim=True) 
def layer_norm(x, g_b, eps:float = 1e-5): 
    g, b = torch.Tensor(g_b['g']), torch.Tensor(g_b['b']) 
    m = torch.sum(x, dim=-1, keepdim=True) / x.shape[-1] 
    s = torch.sum(torch.pow(x - m, 2), dim=-1, keepdim=True) / x.shape[-1] 
    return g * (x - m) / torch.sqrt(s + eps) + b 
def linear(x, w_b): 
    w, b = w_b['w'], w_b['b'] 
    return x @ w + b 
def ffn(x, mlp):  
    w_b1, w_b2 = mlp['c_fc'], mlp['c_proj'] 
    return linear(gelu(linear(x, w_b1)), w_b2) 
 
def attention(q, k, v, mask, pastkvcache=None, head_idx=None, block_idx=None):  
    if pastkvcache is None: 
        kvcache[block_idx][head_idx][0] = k 
        kvcache[block_idx][head_idx][1] = v 
        return softmax(q @ k.T / math.sqrt(k.shape[-1]) + mask) @ v 
    else: 
        kvcache[block_idx][head_idx][0] = torch.cat((pastkvcache[block_idx][head_idx][0], k), dim=0) 
        kvcache[block_idx][head_idx][1] = torch.cat((pastkvcache[block_idx][head_idx][1], v), dim=0) 
 
        k = kvcache[block_idx][head_idx][0] 
        v = kvcache[block_idx][head_idx][1] 
        return softmax(q @ k.T / math.sqrt(k.shape[-1])) @ v 
 
def mha(x, attn, n_head, pastkvcache=None, block_idx=None):  # [n_seq, n_embd] -> [n_seq, n_embd] 
    c_attn, c_proj = attn['c_attn'], attn['c_proj'] 
    # qkv projection 
    x = linear(x, c_attn)  # [n_seq, n_embd] -> [n_seq, 3*n_embd] 
    qkv = x.chunk(3, dim=-1)   
 
    # Split into heads 
    qkv_heads = [qkv_part.chunk(n_head, dim=-1) for qkv_part in qkv]  # 3 * [n_seq, n_embd] -> 3 * n_head * [n_seq, n_embd/n_head] 
    qkv_heads = list(zip(*qkv_heads))  # [3, n_head, n_seq, n_embd/n_head] 
 
    if pastkvcache is None: 
        causal_mask = torch.triu(torch.full((x.shape[0], x.shape[0]), float('-inf')), diagonal=1) 
    else: 
        causal_mask = None 
 
    # Perform attention over each head 
    out_heads = [attention(q, k, v, causal_mask, pastkvcache, head_idx=head_idx, block_idx=block_idx) for head_idx, (q, k, v) in enumerate(qkv_heads)]  
     
    x = torch.cat(out_heads, dim=-1)  
    x = linear(x, c_proj)  # 组装到一起然后进行线性变换 
     
    return x 
 
def transformer_block(x, block, n_head, pastkvcache=None, block_idx=None):  # [n_seq, n_embd] -> [n_seq, n_embd] 
    mlp, attn, ln_1, ln_2 = block['mlp'], block['attn'], block['ln_1'], block['ln_2'] 
    # multi-head causal self attention 
    x = x + mha(layer_norm(x, ln_1), attn, n_head=n_head, pastkvcache=pastkvcache, block_idx=block_idx)  # [n_seq, n_embd] -> [n_seq, n_embd] 
 
    # position-wise feed forward network 
    x = x + ffn(layer_norm(x, ln_2), mlp)  # [n_seq, n_embd] -> [n_seq, n_embd] 
 
    return x 
 
def gpt2(inputs, params, n_head, pastkvcache=None):  # [n_seq] -> [n_seq, n_vocab] 
    wte, wpe, blocks, ln_f = params['wte'], params['wpe'], params['blocks'], params['ln_f'] 
    # token + positional embeddings 
    if pastkvcache is None: 
        x = wte[inputs] + wpe[range(len(inputs))] 
    else: 
        x = wte[inputs[-1:]] + wpe[len(inputs)-1:len(inputs)]  
 
    x = torch.Tensor(x) 
    # forward pass through n_layer transformer blocks 
    global kvcache 
    kvcache = [[[None, None] for _ in range(n_head)] for _ in range(len(blocks))] 
    for block_idx, block in enumerate(blocks): 
        x = transformer_block(x, block, n_head=n_head, pastkvcache=pastkvcache, block_idx=block_idx)  
    # projection to vocab 
    x = layer_norm(x, ln_f)  # [n_seq, n_embd] -> [n_seq, n_embd] 
    return x @ wte.T  # [n_seq, n_embd] -> [n_seq, n_vocab] 
 
def generate(inputs, params, n_head, n_tokens_to_generate): 
    from tqdm import tqdm 
    global kvcache 
    kvcache = None 
 
    for _ in range(n_tokens_to_generate):  # auto-regressive decode loop 
        logits = gpt2(inputs, params, n_head=n_head, pastkvcache=kvcache)  # model forward pass 
        next_id = np.argmax(logits[-1])  # greedy sampling 
        inputs.append(int(next_id))  # append prediction to input 
 
    return inputs[len(inputs) - n_tokens_to_generate :]  # only return generated ids 
 
 
def main(prompt: str, n_tokens_to_generate: int = 5, model_size: str = "124M", models_dir: str = "models"): 
    from utils import load_encoder_hparams_and_params 
 
    # load encoder, hparams, and params from the released open-ai gpt-2 files 
    encoder, hparams, params = load_encoder_hparams_and_params(model_size, models_dir) 
 
    # encode the input string using the BPE tokenizer 
    input_ids = encoder.encode(prompt) 
 
    # make sure we are not surpassing the max sequence length of our model 
    assert len(input_ids) + n_tokens_to_generate < hparams["n_ctx"] 
 
    # generate output ids 
    start = time.time() 
    output_ids = generate(input_ids, params, hparams["n_head"], n_tokens_to_generate) 
    end = time.time() 
    print(f"Time taken to generate {n_tokens_to_generate} tokens: {end - start:.2f}s") 
 
    # decode the ids back into a string 
    output_text = encoder.decode(output_ids) 
    return output_text 
 
if __name__ == "__main__": 
    import fire 
    fire.Fire(main)