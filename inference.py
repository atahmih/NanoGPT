import torch 
from torch.nn import functional as F
from model import GPT
from model_kvcache import GPT_KV_Cache
from transformers import GPT2Tokenizer
import time
from model_griffin import get_nanogpt_griffin

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')

override_args = dict(dropout=0.0)
baseline_model = GPT.from_pretrained('gpt2', override_args)

device = 'mps'
baseline_model.to(device)
baseline_model.eval()

prompt = 'Once upon a time'
idx = tokenizer.encode(prompt, return_tensors='pt').to(device)

max_new_tokens = 128
top_k = 10
temperature = 1


generated = idx.clone()

print('\n######################\n')
print('Default Model')

# Prefill phase
with torch.no_grad():
    t0 = time.time()
    logits, _ = baseline_model(idx)
    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    generated = torch.cat((generated, next_token), dim=1)
    t1 = time.time()
    print(f'Prefill latency: {(t1 - t0)*1000:.2f} ms for {idx.size(1)} tokens')

    # Decoding phase
    decode_times = []
    for _ in range(max_new_tokens - 1): # already generated one token
        t_start = time.time()
        logits, _ = baseline_model(generated)
        t_end = time.time()
        decode_times.append(t_end - t_start)
        
        # greedy sampling
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)


avg_decode = sum(decode_times) / len(decode_times) if decode_times else 0
total_baseline_time = (t1 - t0) + sum(decode_times)
print(f'Average decode latency per token: {avg_decode*1000:.2f} ms')
print(f'Total generation time: {total_baseline_time*1000:.2f} ms')
print(f'Throughput: {1/avg_decode:.2f} tokens/sec')
print('Output:')
print(tokenizer.decode(generated[0].tolist()))

print('\n######################\n')
print('KV Caching')

kv_model = GPT_KV_Cache.from_pretrained('gpt2', override_args).to(device)
kv_model.eval()

kv_generated = idx.clone()

with torch.no_grad():
    # Prefill
    t0 = time.time()
    logits, _, past_kv = kv_model(kv_generated)
    past_length = kv_generated.size(1)
    
    # sample first new token
    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')
    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples=1)
    kv_generated = torch.cat((kv_generated, idx_next), dim=1)
    
    t1 = time.time()
    print(f'Prefill latency: {(t1 - t0)*1000:.2f} ms for {idx.size(1)} tokens')

    # Decode
    decode_times2 = []
    for _ in range(max_new_tokens - 1):
        t_start = time.time()
        logits, _, past_kv = kv_model(kv_generated[:, -1:], past_kv=past_kv, past_length=past_length) # only past last token i.e. generated[:, -1:]
        past_length += 1

        # scale logits by temperature
        logits = logits[:, -1, :] / temperature

        #top-k filtering
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

        probs = F.softmax(logits, dim=-1)

        idx_next = torch.multinomial(probs, num_samples=1)
        kv_generated = torch.cat([kv_generated, idx_next], dim=1)

        t_end = time.time()
        decode_times2.append(t_end - t_start)

    
avg_decode2 = sum(decode_times2) / len(decode_times2) if decode_times2 else 0
total_kv_time = (t1 - t0) + sum(decode_times2)
print(f'Average decode latency per token: {avg_decode2*1000:.2f} ms')
print(f'Total generation time: {total_kv_time*1000:.2f} ms')
print(f'Throughput: {1/avg_decode2:.2f} tokens/sec')
print('Output:')
print(tokenizer.decode(kv_generated[0].tolist())) 

print('\n######################\n')
print('GRIFFIN Pruning')

full_model = GPT_KV_Cache.from_pretrained('gpt2', override_args).to(device)
schedule_k = [1 for _ in range(full_model.config.n_layer)]
pruned_model = get_nanogpt_griffin(full_model, schedule_k, device)

pruned_model.half()
pruned_model.eval()

kv_generated = idx.clone()

with torch.no_grad():
    # Prefill
    t0 = time.time()
    logits, _, past_kv = pruned_model(kv_generated)
    past_length = kv_generated.size(1)
    
    # sample first new token
    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')
    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples=1)
    kv_generated = torch.cat((kv_generated, idx_next), dim=1)
    
    t1 = time.time()
    print(f'Prefill latency: {(t1 - t0)*1000:.2f} ms for {idx.size(1)} tokens')

    # Decode
    decode_times2 = []
    for _ in range(max_new_tokens - 1):
        t_start = time.time()
        logits, _, past_kv = pruned_model(kv_generated[:, -1:], past_kv=past_kv, past_length=past_length) # only past last token i.e. generated[:, -1:]
        past_length += 1

        # scale logits by temperature
        logits = logits[:, -1, :] / temperature

        #top-k filtering
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

        probs = F.softmax(logits, dim=-1)

        idx_next = torch.multinomial(probs, num_samples=1)
        kv_generated = torch.cat([kv_generated, idx_next], dim=1)

        t_end = time.time()
        decode_times2.append(t_end - t_start)

    
avg_decode2 = sum(decode_times2) / len(decode_times2) if decode_times2 else 0
total_kv_time = (t1 - t0) + sum(decode_times2)
print(f'Average decode latency per token: {avg_decode2*1000:.2f} ms')
print(f'Total generation time: {total_kv_time*1000:.2f} ms')
print(f'Throughput: {1/avg_decode2:.2f} tokens/sec')
print('Output:')
print(tokenizer.decode(kv_generated[0].tolist())) 