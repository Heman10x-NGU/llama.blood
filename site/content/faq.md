### Can I drop this in for llama-server, Ollama, or Claude Code’s backend?

Yes, if your client uses OpenAI Chat Completions or Anthropic Messages. Change the base URL to `http://127.0.0.1:8080` and add `/v1` for OpenAI clients. Streaming, tool calls, and token counting work. Embeddings, images, and the Responses API don’t. [Server](./server.html)

### How does the speed compare with llama.cpp and vLLM?

On Llama 3.2 3B Q4_K_M, a single request runs at 90 to 95% of llama-server, and 8 or 16 requests on a shared prompt run 1.5 to 3.9 times as fast. Larger models trail further on one request: 81% for Llama 3.1 8B and 68% for Qwen3 32B on an H100. vLLM with AWQ weights is faster than both on NVIDIA at 8 and 16 requests. [All results](./benchmarks.html)

### Why write an inference engine in Blood?

Blood packages declare the system services they use. The CLI leaves out `.Net`, so the compiler rejects network calls in its code. The result is also small: 2.3 MB for both programs, from a code base you can read. The GPU kernels are Metal and CUDA. [What the seal covers](./privacy.html)

### How do I know the GPU math and memory are safe?

All 269 kernel cases match NumPy on Metal and CUDA, all 537 tokenizer texts match llama-tokenize, and compute-sanitizer reports 0 memory errors in 71 kernel cases and with 1, 8, and 16 agents. CUDA activations stay at FP16, where llama.cpp rounds them to 8 bits. [Verification and tolerances](./benchmarks.html#verification-and-numerical-precision)

### Which models and hardware work today?

Llama 3.2 1B and 3B, Llama 3.1 8B, Qwen3 0.6B and 4B, and Mistral Nemo 12B on Apple Silicon and NVIDIA, plus Qwen3 32B on NVIDIA. We tested the M4, L4, and H100. Windows x64 support is experimental and was tested on an RTX 4090. Vulkan, CPU, and Gemma are open for pull requests. [Models](./models.html)

### Can I put it into production?

It’s built for a development machine or a single node. The server binds to `127.0.0.1`, accepts any API key, and has no TLS. To share it on a private network, put a reverse proxy in front that adds authentication and sends a local Host header. Load-test your own prompts first, because requests with different long histories take turns.

### How much memory does it need?

Add the GGUF size and the KV cache. With Llama 3.2 3B Q4_0 and default flags, that’s 1.92 GB plus about 2.63 GiB. For one conversation, `--agents 1` cuts the cache to about 0.98 GiB. [The formula](./models.html#estimate-server-memory)
