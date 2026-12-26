# Choose a model that fits

Start with the architecture, then check the weight format. Two files with the same GGUF extension can require different code to run.

## Files we tested

These examples pair each file with a backend where we ran it. Each name links to its page on Hugging Face. Sizes are in decimal GB.

| Model | GGUF weights | File size | Tested on |
| --- | --- | --- | --- |
| [Llama 3.2 1B](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | Q4_0 | 0.77 GB | Metal and CUDA |
| [Llama 3.2 1B](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | Q4_K_M | 0.81 GB | Metal |
| [Llama 3.2 1B](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | Q8_0 | 1.32 GB | Metal |
| [Llama 3.2 1B](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | F16 or BF16 | 2.48 GB each | Metal |
| [Llama 3.2 3B](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) | Q4_0 | 1.92 GB | Metal and CUDA |
| [Llama 3.2 3B](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) | Q4_K_M | 2.02 GB | Metal and CUDA |
| [Llama 3.1 8B](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) | Q4_K_M | 4.92 GB | Metal and CUDA |
| [Qwen3 0.6B](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | Q4_K_M | 0.40 GB | Metal |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | Q8_0 | 0.64 GB | Metal |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | Q4_K_M | 2.50 GB | Metal and CUDA |
| [Qwen3 32B](https://huggingface.co/Qwen/Qwen3-32B-GGUF) | Q4_K_M | 19.76 GB | CUDA |

[Install with a first model](./download.html) or inspect a file you already have.

```sh
./blood_cpp info models/l32-3b-q4_0.gguf
```

## Read the label

Quantization stores weights with fewer bits to save space. A file label such as Q4_K_M describes a mixture of formats. The loader checks the individual arrays of numbers, or tensors, inside the file.

Matrix weights can use Q4_0, Q4_1, Q4_K, Q6_K, Q8_0, F16, or BF16. The token embedding table excludes Q4_1. The loader expects F32 for normalization vectors.

## Estimate server memory

Start with the GGUF size. Add the KV cache, the memory the model keeps for earlier tokens. Leave extra room for working buffers, drivers, and the rest of your system. This estimate covers the weights and cache only.

```text
cache bytes ≈ 4 × layers × KV heads × head width × (context + rows × tail)
```

Use the effective input limit for context and `--tail` for tail. The engine allocates one row for one agent, eight rows for two through eight agents, and sixteen rows beyond that. Each cached value takes two bytes and there are two sets, keys and values.

For Llama 3.2 3B Q4_0 on Metal or CUDA, the default server reserves about 2.63 GiB for the cache alone. With `--agents 1`, that falls to about 0.98 GiB. Both estimates use 8,192 input slots and a 1,024-token tail. The 1.92 GB model file is extra.

## Why a file can fail

The loader accepts the architecture names `llama` and `qwen3`. Qwen2 fails that check. The loader also rejects attention bias in the first query projection, duplicate tensor names, and data that extends past the file. Changing a chat template can’t supply a missing model operation.

If a file fails, check the exact tensor name in the error and compare its format with the table above. For a known starting point, use the [Llama 3.2 example](./docs.html).
