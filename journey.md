# Building KV Cache for GPT-2: A Learning Journey

## Overview
This document chronicles the process of learning and implementing Key-Value (KV) caching for GPT-2 from scratch, exploring the fundamental concepts behind efficient transformer inference.

## Table of Contents
1. [Understanding the Basics](#understanding-the-basics)
2. [Initial Setup](#initial-setup)
3. [Exploring Model Internals](#exploring-model-internals)
4. [Understanding Q, K, V](#understanding-q-k-v)
5. [The Core Concept of KV Caching](#the-core-concept-of-kv-caching)
6. [Implementation Challenges](#implementation-challenges)
7. [Final Working Implementation](#final-working-implementation)
8. [Key Learnings](#key-learnings)

## Understanding the Basics

### What is KV Caching?
When generating text autoregressively (one token at a time), transformers recompute attention for all previous tokens at each step. KV caching optimizes this by storing and reusing the Key and Value matrices from previous tokens.

### Why KV Caching Matters
- **Without caching**: For each new token, recompute K and V for ALL previous tokens
- **With caching**: Only compute K and V for the new token, concatenate with cached values
- **Result**: Significant speedup during inference, especially for long sequences

## Initial Setup

Started with a basic GPT-2 template:

```python
from transformers import GPT2Tokenizer, GPT2Model

model_path = "/Volumes/hard/HF_Models/GPT2"
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2Model.from_pretrained(model_path)

text = "Replace me by any text you'd like."
encoded_input = tokenizer(text, return_tensors='pt')
output = model(**encoded_input)
```

### Key Question Explored
*What's actually inside that output object?*

**Answer**: The model returns intermediate representations (hidden states/embeddings), not direct token predictions. For predictions, we need `GPT2LMHeadModel`.

## Exploring Model Internals

### Understanding Model Architecture
GPT-2 structure discovered:
```
GPT2LMHeadModel
├── transformer
│   ├── wte (word token embeddings)
│   ├── wpe (word position embeddings)
│   └── h (12 transformer blocks)
│       └── [0-11] GPT2Block
│           ├── ln_1 (Layer Norm)
│           ├── attn (Attention)
│           │   ├── c_attn (creates Q, K, V)
│           │   └── c_proj (output projection)
│           ├── ln_2 (Layer Norm)
│           └── mlp (Feed-forward)
└── lm_head (language modeling head)
```

### Accessing K and V
Initial approach to extract Q, K, V:
```python
embeddings = model.transformer.wte(input_ids) + model.transformer.wpe(position_ids)

q_k_v = model.transformer.h[0].attn.c_attn(embeddings)
q, k, v = q_k_v.chunk(3, dim=-1)
```

**Discovery**: `c_attn` outputs shape `[batch, seq_len, 2304]` where `2304 = 768 * 3` (Q, K, V concatenated)

## Understanding Q, K, V

### What Each Represents
Refined understanding through questioning:

- **Q (Query)**: "What am I looking for?"
- **K (Key)**: "What do I contain/represent?" (for matching)
- **V (Value)**: "What information/meaning do I carry?"

All three are derived from the same input tokens, just transformed differently.

### Key Insight
V doesn't represent "the next possible word" - it contains the **meaning/information of existing tokens**. The attention mechanism uses Q and K to decide which V's to gather information from.

## The Core Concept of KV Caching

### The Fundamental Principle
When generating "hello world" from "hello":

1. Position matters: "hello" at position 0 stays at position 0
2. Once computed, K and V for "hello at position 0" **never change**
3. For "world", we only need to compute its K and V
4. Concatenate: `full_k = [k_hello, k_world]`

### Why Only K and V?
- **Q (Query)** changes each step - it's asking questions about the current token
- **K and V** represent past context - they're fixed once computed
- Cache K and V, recompute Q for each new token

### Multi-Layer Caching
GPT-2 has 12 layers, so we need:
```python
cached_k = []  # List of 12 tensors, one per layer
cached_v = []  # List of 12 tensors, one per layer
```

Each layer maintains its own K and V cache.

## Implementation Challenges

### Challenge 1: Shape Mismatches
**Problem**: K and V exist in two forms:
- 3D: `[batch, seq_len, hidden_dim]` - easier to concatenate
- 4D: `[batch, num_heads, seq_len, head_dim]` - needed for multi-head attention

**Solution**: Cache in 3D format, reshape to 4D when needed:
```python
# Cache in 3D
cached_k[layer_idx] = k  # [1, seq_len, 768]

# Reshape for attention
k_4d = k.view(batch, seq_len, n_heads, head_dim).transpose(1, 2)
```

### Challenge 2: Passing Cache to Layers
**Problem**: How to make the model use cached K/V?

**Attempts**:
1. Pass `layer_past` parameter - shape mismatches
2. Use `use_cache=True` - returns None
3. Modify model internals - too complex

**Final Solution**: Manually implement attention mechanism

### Challenge 3: Position Embeddings
**Problem**: Each new token needs correct position embedding

**Solution**:
```python
new_position = torch.tensor([[initial_length + i]])
embeddings = model.transformer.wte(next_token) + model.transformer.wpe(new_position)
```

### Challenge 4: Invalid Token Generation
**Problem**: Getting garbage tokens like `���` or repeated "the"

**Root Cause**: Calling `layer(embeddings)` which computes its own K/V, ignoring our cached values

**Solution**: Manually compute attention using cached K/V

## Final Working Implementation

### Complete Flow

#### 1. Initial Pass (Build Cache)
```python
embeddings = model.transformer.wte(input_ids) + model.transformer.wpe(positions)
cached_k = []
cached_v = []

for layer_idx, layer in enumerate(model.transformer.h):
    attn_output = layer.attn(layer.ln_1(embeddings), use_cache=True)
    attn_out, (k, v) = attn_output[0], attn_output[1]
    
    cached_k.append(k)
    cached_v.append(v)
    
    # Complete layer forward
    embeddings = embeddings + attn_out
    embeddings = embeddings + layer.mlp(layer.ln_2(embeddings))

# Get first prediction
embeddings = model.transformer.ln_f(embeddings)
logits = model.lm_head(embeddings)
next_token = torch.argmax(logits[:, -1, :], keepdim=True)
```

#### 2. Generation Loop (Use Cache)
```python
for i in range(num_tokens):
    # Get embeddings for new token
    new_position = torch.tensor([[initial_length + i]])
    embeddings = model.transformer.wte(next_token) + model.transformer.wpe(new_position)
    
    for layer_idx, layer in enumerate(model.transformer.h):
        hidden = layer.ln_1(embeddings)
        
        # Compute Q, K, V for new token
        q_k_v = layer.attn.c_attn(hidden)
        q, k, v = q_k_v.split(n_embd, dim=-1)
        
        # Reshape for multi-head attention
        q = split_heads(q)  # [batch, n_heads, 1, head_dim]
        k = split_heads(k)
        v = split_heads(v)
        
        # Concatenate with cache
        k = torch.cat([cached_k[layer_idx], k], dim=2)
        v = torch.cat([cached_v[layer_idx], v], dim=2)
        
        # Update cache
        cached_k[layer_idx] = k
        cached_v[layer_idx] = v
        
        # Compute attention
        attn_weights = torch.matmul(q, k.transpose(-1, -2))
        attn_weights = attn_weights / sqrt(head_dim)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # Merge heads and project
        attn_output = merge_heads(attn_output)
        attn_output = layer.attn.c_proj(attn_output)
        
        # Residual connections
        embeddings = embeddings + attn_output
        embeddings = embeddings + layer.mlp(layer.ln_2(embeddings))
    
    # Final prediction
    embeddings = model.transformer.ln_f(embeddings)
    logits = model.lm_head(embeddings)
    next_token = torch.argmax(logits[:, -1, :], keepdim=True)
```

### Helper Functions
```python
def split_heads(tensor):
    """Reshape from [batch, seq, n_embd] to [batch, n_heads, seq, head_dim]"""
    batch_size, seq_len, _ = tensor.shape
    tensor = tensor.view(batch_size, seq_len, n_heads, head_dim)
    return tensor.transpose(1, 2)

def merge_heads(tensor):
    """Reshape from [batch, n_heads, seq, head_dim] to [batch, seq, n_embd]"""
    batch_size, _, seq_len, head_dim = tensor.shape
    tensor = tensor.transpose(1, 2).contiguous()
    return tensor.view(batch_size, seq_len, n_heads * head_dim)
```

## Key Learnings

### 1. What Gets Cached
- **K (Keys)** and **V (Values)** from each of the 12 transformer layers
- Shape: `[batch, num_heads, seq_len, head_dim]` during computation
- Stored as: `[batch, seq_len, hidden_dim]` for easier management

### 2. Why It Works
- Keys and Values represent information about already-processed tokens
- Once computed, they don't change (position is baked in)
- Only need to compute K/V for new tokens
- Concatenate new K/V with cached values

### 3. The Caching Workflow
```
Initial Pass:
Input → Embeddings → Layer 0 → ... → Layer 11 → Prediction
         ↓ cache K,V  ↓ cache K,V    ↓ cache K,V

Generation Step N:
New Token → New Embeddings → Layer 0 (concat with cache) → ... → Prediction
                              ↓ update cache
```

### 4. Performance Benefits
- **Without cache**: O(n²) operations for sequence length n
- **With cache**: O(n) operations per new token
- Speedup increases with sequence length
- Critical for real-time applications

### 5. Implementation Insights
- Position embeddings must be correctly tracked
- Multi-head attention requires careful shape management
- Each layer needs independent K/V cache
- Manual attention implementation needed for full control

## Challenges Overcome

1. **Understanding transformer internals** - Navigated through model hierarchy
2. **Shape management** - Handled 3D ↔ 4D transformations for multi-head attention
3. **Cache integration** - Learned when and how to concatenate cached values
4. **Position tracking** - Correctly managed position embeddings for new tokens
5. **Manual attention** - Implemented attention mechanism to use cached K/V

## Practical Applications

### Where KV Caching Shines
- **Chatbots**: Long conversations with extended context
- **Code completion**: Incremental generation with large prompts
- **Document Q&A**: Large document context with short queries
- **Interactive AI**: Real-time response generation

### Trade-offs
- **Memory**: Must store K/V for all past tokens
- **Complexity**: More complex implementation
- **Context limits**: Still bounded by model's max context length
- **Batch processing**: More beneficial for sequential than parallel generation

## Conclusion

Building KV cache from scratch revealed the elegance of transformer optimization. The core insight - that attention to past tokens can be cached and reused - transforms inference from quadratic to linear complexity for autoregressive generation.

This hands-on implementation demonstrated:
- How transformers process sequential data
- Why attention mechanisms are expensive
- How caching enables efficient inference
- The importance of understanding model internals

The journey from "what is KV cache?" to a working implementation provided deep insights into modern LLM optimization techniques.

## Further Exploration

### Next Steps
1. **Quantify speedup**: Benchmark cached vs. non-cached generation
2. **Memory profiling**: Measure memory usage with different sequence lengths
3. **Batch processing**: Extend implementation to handle batched generation
4. **Other optimizations**: Explore Flash Attention, quantization, etc.

### Related Topics
- Flash Attention (memory-efficient attention)
- Continuous batching (dynamic batching for LLM serving)
- PagedAttention (efficient memory management for KV cache)
- Speculative decoding (further inference optimization)

---

*This document captures a learning journey through Socratic dialogue, emphasizing understanding through questioning and discovery rather than direct instruction.*