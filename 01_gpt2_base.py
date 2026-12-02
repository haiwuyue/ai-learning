import numpy as np
import torch
import time
import math
torch.set_printoptions(8)
g=torch.Generator().manual_seed(2147483647)
def gelu(x):
    return 0.5*x*(1+torch.tanh(math.sqrt(2/math.pi)*torch.add(x, 0.044715*torch.pow(x,3))))


def softmax(x):
    return torch.exp(x-torch.max(x,dim=-1,keepdim=True)[0])/torch.sum(torch.exp(x-torch.max(x,dim=-1,keepdim=True)[0]),dim=-1,keepdim=True)


def layer_norm(x, g_b, eps:float = 1e-5):
    g, b = torch.Tensor(g_b['g']), torch.Tensor(g_b['b'])
    m=torch.sum(x,dim=-1,keepdim=True)/x.shape[-1]
    s=torch.sum(torch.pow(x-m,2),dim=-1,keepdim=True)/x.shape[-1]
    return g*(x-m)/torch.sqrt(s+eps)+b
    

def linear(x, w_b):  # [m, in], [in, out], [out] -> [m, out]
    w, b = w_b['w'], w_b['b']
    return x@w+b  

def ffn(x, mlp):  # [n_seq, n_embd] -> [n_seq, n_embd]
    w_b1, w_b2 = mlp['c_fc'], mlp['c_proj']
    return linear(gelu(linear(x,w_b1)),w_b2)
def attention(q, k, v, mask):  # [n_q, d_k], [n_k, d_k], [n_k, d_v], [n_q, n_k] -> [n_q, d_v]
    return softmax(q@k.T/math.sqrt(k.shape[-1])+mask)@v

def mha(x, attn, n_head):  # [n_seq, n_embd] -> [n_seq, n_embd]
    c_attn, c_proj = attn['c_attn'], attn['c_proj']
    # qkv projection
    x = linear(x, c_attn)  # [n_seq, n_embd] -> [n_seq, 3*n_embd]
    
    qkv = x.chunk(3, dim=-1) 

    # Split into heads
    qkv_heads = [qkv_part.chunk(n_head, dim=-1) for qkv_part in qkv]  # 3 * [n_seq, n_embd] -> 3 * n_head * [n_seq, n_embd/n_head]
    qkv_heads = list(zip(*qkv_heads))  # [3, n_head, n_seq, n_embd/n_head]

    # Causal mask to hide future inputs from being attended to
    """
        Task: Construct mask matrix
        Notes: 
            | 0  -inf -inf ... -inf |
            | 0    0  -inf ... -inf |
            | 0    0    0  ... -inf |
            |...  ...  ... ...  ... | 
            | 0    0    0  ...   0  |
        Mask is a tensor whose dimension is [n_seq, n_seq]
    """
    causal_mask = torch.triu(torch.full((x.shape[0], x.shape[0]), float('-inf')), diagonal=1) # need to modify

    # Perform attention over each head
    out_heads = [attention(q, k, v, causal_mask) for q, k, v in qkv_heads]  # n_head * [n_seq, n_embd/n_head]
    
    # Merge heads
    x = torch.cat(out_heads, dim=-1) 
    
    # Out projection
    x = linear(x, c_proj)  # [n_seq, n_embd] -> [n_seq, n_embd]
    
    return x


def transformer_block(x, block, n_head):  # [n_seq, n_embd] -> [n_seq, n_embd]
    mlp, attn, ln_1, ln_2 = block['mlp'], block['attn'], block['ln_1'], block['ln_2']
    
    # multi-head causal self attention
    x = x + mha(layer_norm(x, ln_1), attn, n_head=n_head)  # [n_seq, n_embd] -> [n_seq, n_embd]

    # position-wise feed forward network
    x = x + ffn(layer_norm(x, ln_2), mlp)  # [n_seq, n_embd] -> [n_seq, n_embd]

    return x


def gpt2(inputs, params, n_head):  # [n_seq] -> [n_seq, n_vocab]
    wte, wpe, blocks, ln_f = params['wte'], params['wpe'], params['blocks'], params['ln_f']
    # token + positional embeddings
    x = wte[inputs] + wpe[range(len(inputs))]  # [n_seq] -> [n_seq, n_embd]
    
    x = torch.Tensor(x)
    # forward pass through n_layer transformer blocks
    for block in blocks:
        x = transformer_block(x, block, n_head=n_head)  # [n_seq, n_embd] -> [n_seq, n_embd]

    # projection to vocab
    x = layer_norm(x, ln_f)  # [n_seq, n_embd] -> [n_seq, n_embd]
    return x @ wte.T  # [n_seq, n_embd] -> [n_seq, n_vocab]


def generate(inputs, params, n_head, n_tokens_to_generate):
    from tqdm import tqdm

    for _ in tqdm(range(n_tokens_to_generate), "generating"):  # auto-regressive decode loop
        logits = gpt2(inputs, params, n_head=n_head)  # model forward pass
        p=torch.softmax(logits[-1],dim=-1)
        next_id = torch.multinomial(p,num_samples=1,replacement=True,generator=g).item()  # greedy sampling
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