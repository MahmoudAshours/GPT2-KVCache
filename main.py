import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

model_path = "/Volumes/hard/HF_Models/GPT2" 

tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)
 
text = "Hello, my name is"

encoded_input = tokenizer(text, return_tensors='pt')
input_ids = encoded_input['input_ids']

# Initial forward pass
embeddings = model.transformer.wte(input_ids) + model.transformer.wpe(torch.arange(0, input_ids.size(1)).unsqueeze(0))

cached_k = []
cached_v = []

# Initialize cache with first pass
for layer_idx, layer in enumerate(model.transformer.h):
    # Apply attention
    attn_output = layer.attn(layer.ln_1(embeddings), use_cache=True)
    attn_out, (k, v) = attn_output[0], attn_output[1]
    
    cached_k.append(k)
    cached_v.append(v)
    
    # Complete layer (attn + mlp + residual)
    embeddings = embeddings + attn_out
    embeddings = embeddings + layer.mlp(layer.ln_2(embeddings))

# Apply final layer norm
embeddings = model.transformer.ln_f(embeddings)

logits = model.lm_head(embeddings)
next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

print("Generated text:", end=" ")
print(tokenizer.decode(next_token[0]), end="", flush=True)
 
# Generation loop
for i in range(20):
    # Get embeddings for new token
    new_position = torch.tensor([[input_ids.size(1) + i]])
    embeddings = model.transformer.wte(next_token) + model.transformer.wpe(new_position)
    
    for layer_idx, layer in enumerate(model.transformer.h):
        # Get Q, K, V for new token
        hidden = layer.ln_1(embeddings)
        q_k_v = layer.attn.c_attn(hidden)
        q, k, v = q_k_v.split(model.config.n_embd, dim=-1)
        
        # Reshape for multi-head attention
        def split_heads(tensor):
            batch_size, seq_len, _ = tensor.shape
            return tensor.view(batch_size, seq_len, model.config.n_head, 
                             model.config.n_embd // model.config.n_head).transpose(1, 2)
        
        q = split_heads(q)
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
        attn_weights = attn_weights / torch.sqrt(torch.tensor(q.size(-1), dtype=torch.float32))
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # Merge heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            attn_output.size(0), 1, model.config.n_embd)
        
        # Apply output projection
        attn_output = layer.attn.c_proj(attn_output)
        
        # Residual connection and MLP
        embeddings = embeddings + attn_output
        embeddings = embeddings + layer.mlp(layer.ln_2(embeddings))
    
    # Apply final layer norm
    embeddings = model.transformer.ln_f(embeddings)
    
    # Get next token
    logits = model.lm_head(embeddings)
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    print(tokenizer.decode(next_token[0]), end="", flush=True)
    
print()