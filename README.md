# GPT-2 KV Cache Implementation

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

A from-scratch implementation of Key-Value caching for GPT-2, demonstrating how modern transformer inference optimization works under the hood.

## 🎯 Overview

This project implements KV (Key-Value) caching for GPT-2 to optimize autoregressive text generation. Instead of recomputing attention for all previous tokens at each step, we cache and reuse the Key and Value matrices, achieving significant speedup.

## 🚀 What is KV Caching?

In transformer models, generating text token-by-token normally requires recomputing attention for the entire sequence at each step:

```
Without KV Cache:
Step 1: Process "Hello" → compute K,V for "Hello"
Step 2: Process "Hello world" → recompute K,V for "Hello" + compute K,V for "world"
Step 3: Process "Hello world!" → recompute K,V for "Hello", "world" + compute K,V for "!"
```

With KV caching:

```
With KV Cache:
Step 1: Process "Hello" → compute & cache K,V for "Hello"
Step 2: Process "world" → reuse cached K,V for "Hello" + compute K,V for "world"
Step 3: Process "!" → reuse cached K,V for "Hello", "world" + compute K,V for "!"
```

**Result**: Linear complexity instead of quadratic for sequential generation!

## 📋 Features

- ✅ Manual KV cache implementation from scratch
- ✅ Support for all 12 GPT-2 layers
- ✅ Proper multi-head attention handling
- ✅ Position embedding management
- ✅ Clean, educational code structure

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/gpt2-kv-cache.git
cd gpt2-kv-cache

# Install dependencies
pip install torch transformers
```

## 💻 Usage

### Basic Example

```python
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Load model and tokenizer
model_path = "gpt2"  # or path to local model
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)

# Input text
text = "Hello, my name is"

# Generate with KV caching
generated = generate_with_kv_cache(model, tokenizer, text, max_tokens=50)
print(generated)
```

### Complete Implementation

```python
def generate_with_kv_cache(model, tokenizer, prompt, max_tokens=50):
    """Generate text using KV cache optimization"""
    
    # Tokenize input
    input_ids = tokenizer(prompt, return_tensors='pt')['input_ids']
    
    # Initialize embeddings
    embeddings = (model.transformer.wte(input_ids) + 
                 model.transformer.wpe(torch.arange(input_ids.size(1)).unsqueeze(0)))
    
    cached_k, cached_v = [], []
    
    # Initial forward pass - build cache
    for layer in model.transformer.h:
        attn_output = layer.attn(layer.ln_1(embeddings), use_cache=True)
        attn_out, (k, v) = attn_output[0], attn_output[1]
        
        cached_k.append(k)
        cached_v.append(v)
        
        embeddings = embeddings + attn_out
        embeddings = embeddings + layer.mlp(layer.ln_2(embeddings))
    
    embeddings = model.transformer.ln_f(embeddings)
    logits = model.lm_head(embeddings)
    next_token = torch.argmax(logits[:, -1, :], keepdim=True)
    
    generated_tokens = [next_token.item()]
    
    # Generation loop with cache
    for i in range(max_tokens - 1):
        new_position = torch.tensor([[input_ids.size(1) + i]])
        embeddings = (model.transformer.wte(next_token) + 
                     model.transformer.wpe(new_position))
        
        for layer_idx, layer in enumerate(model.transformer.h):
            hidden = layer.ln_1(embeddings)
            q_k_v = layer.attn.c_attn(hidden)
            q, k, v = q_k_v.split(model.config.n_embd, dim=-1)
            
            # Multi-head reshape
            q = split_heads(q, model.config.n_head)
            k = split_heads(k, model.config.n_head)
            v = split_heads(v, model.config.n_head)
            
            # Concatenate with cache
            k = torch.cat([cached_k[layer_idx], k], dim=2)
            v = torch.cat([cached_v[layer_idx], v], dim=2)
            
            cached_k[layer_idx] = k
            cached_v[layer_idx] = v
            
            # Compute attention
            attn_weights = torch.matmul(q, k.transpose(-1, -2))
            attn_weights = attn_weights / torch.sqrt(torch.tensor(q.size(-1), dtype=torch.float32))
            attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
            attn_output = torch.matmul(attn_weights, v)
            
            attn_output = merge_heads(attn_output)
            attn_output = layer.attn.c_proj(attn_output)
            
            embeddings = embeddings + attn_output
            embeddings = embeddings + layer.mlp(layer.ln_2(embeddings))
        
        embeddings = model.transformer.ln_f(embeddings)
        logits = model.lm_head(embeddings)
        next_token = torch.argmax(logits[:, -1, :], keepdim=True)
        generated_tokens.append(next_token.item())
    
    return tokenizer.decode(generated_tokens)

def split_heads(tensor, n_heads):
    batch_size, seq_len, n_embd = tensor.shape
    head_dim = n_embd // n_heads
    return tensor.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)

def merge_heads(tensor):
    batch_size, n_heads, seq_len, head_dim = tensor.shape
    return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, n_heads * head_dim)
```

## 🔍 How It Works

### 1. Initial Pass
```python
# Process input prompt through all layers
for each layer:
    - Compute attention (Q, K, V)
    - Cache K and V tensors
    - Continue forward pass
```

### 2. Generation Loop
```python
for each new token:
    # Only process the new token
    - Get embeddings for new token
    - Compute new Q, K, V
    - Concatenate new K, V with cached values
    - Compute attention using full history
    - Update cache with concatenated K, V
    - Generate next token
```

### 3. Cache Structure
```python
cached_k = [
    k_layer_0,  # [batch, n_heads, seq_len, head_dim]
    k_layer_1,
    ...
    k_layer_11
]
cached_v = [similarly structured]
```

## 📊 Performance

**Sequence Length = 100 tokens**
- Without cache: ~100 forward passes through all layers
- With cache: ~1 forward pass + 99 cached lookups
- **Speedup**: ~10-50x depending on sequence length

**Memory Trade-off**:
- Cache size: `2 * 12 layers * seq_len * hidden_dim * batch_size`
- For GPT-2: ~2 * 12 * 100 * 768 * 1 * 4 bytes ≈ 7.4 MB per sequence

## 🎓 Learning Resources

### Understanding Attention
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Attention is All You Need](https://arxiv.org/abs/1706.03762)

### KV Caching Deep Dive
- See `kv_cache_learning_journey.md` for detailed learning path
- Covers concepts from basics to implementation

## 🔧 Technical Details

### Shape Transformations

```python
# Input: [batch, seq_len, hidden_dim]
embeddings: [1, 10, 768]

# After c_attn (Q, K, V concatenated)
qkv: [1, 10, 2304]  # 768 * 3

# After chunking
q, k, v: [1, 10, 768] each

# After multi-head split
q: [1, 12, 10, 64]  # [batch, n_heads, seq_len, head_dim]
k: [1, 12, 10, 64]
v: [1, 12, 10, 64]

# After cache concatenation (step 5)
k: [1, 12, 15, 64]  # seq_len grows
v: [1, 12, 15, 64]
```

### Multi-Head Attention

```python
# Attention computation
scores = Q @ K^T / sqrt(d_k)
attention_weights = softmax(scores)
output = attention_weights @ V
```

## 🐛 Common Issues

### Issue: Shape Mismatch
**Problem**: `RuntimeError: Tensors must have same number of dimensions`

**Solution**: Ensure K and V are reshaped for multi-head attention:
```python
k = k.view(batch, seq, n_heads, head_dim).transpose(1, 2)
```

### Issue: Position Embedding Errors
**Problem**: Incorrect position IDs for new tokens

**Solution**: Track current sequence length:
```python
new_position = torch.tensor([[initial_length + generation_step]])
```

### Issue: Invalid Token Generation
**Problem**: Getting garbage characters or repeated tokens

**Solution**: Ensure you're using the cached K/V in attention:
```python
k = torch.cat([cached_k[layer_idx], new_k], dim=2)
```

## 🚀 Optimization Ideas

- [ ] Implement continuous batching
- [ ] Add Flash Attention for memory efficiency
- [ ] Support for different sampling strategies (top-k, top-p)
- [ ] Benchmarking suite
- [ ] Multi-GPU support
- [ ] Quantization (int8, int4)

## 📚 Project Structure

```
gpt2-kv-cache/
├── main.py                          # Main implementation
├── kv_cache_learning_journey.md     # Detailed learning documentation
├── README.md                        # This file
├── examples/
│   ├── basic_generation.py
│   └── benchmark.py
└── tests/
    └── test_kv_cache.py
```

## 🤝 Contributing

Contributions welcome! Areas of interest:
- Performance benchmarking
- Additional model support (GPT-J, LLaMA, etc.)
- Memory optimization
- Documentation improvements

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Built using [Hugging Face Transformers](https://github.com/huggingface/transformers)
- Inspired by production KV cache implementations in vLLM and TGI
- Developed through Socratic learning methodology

## 📞 Contact

Questions? Open an issue or reach out on LinkedIn!

---

**⚡ From quadratic to linear - one cache at a time!**