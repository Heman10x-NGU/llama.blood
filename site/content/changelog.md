# What changed in llama.blood

Both programs report version 1.0.0. [Install from main](./download.html) to get it.

## v1.0.0, 26 December 2026

On main at commit `bc42e8c`.

### Launch polish

- `blood_cpp` and `llama-blood-server` answer `--help` and `--version`.
- `generate` and `agents` stop with a clear error when the prompt plus `-n` exceeds the `context_length` in the GGUF file. A huge `-n` used to crash on an integer overflow.
- The server caps each reply at the model’s trained context, and returns HTTP 400 when a prompt leaves no room for one.
- The CLI is 685 KB on a Mac.
- The quick start runs `blood pkg fetch` before the first build.

[PR 18](https://github.com/Heman10x-NGU/llama.blood/pull/18)


### Faster CUDA kernels

The NVIDIA backend now uses Tensor Cores and CUDA Graphs. The [benchmarks](./benchmarks.html) separate server throughput from engine timing. [PR 17](https://github.com/Heman10x-NGU/llama.blood/pull/17)

### NVIDIA on Linux

The CLI and server run on x86-64 Linux with CUDA. We tested the L4 and H100. [PR 16](https://github.com/Heman10x-NGU/llama.blood/pull/16) and [PR 15](https://github.com/Heman10x-NGU/llama.blood/pull/15)

### Prompt reuse after restart

Enable the [disk cache](./server.html#save-the-prompt-cache) to restore matching parts of a prompt. [PR 14](https://github.com/Heman10x-NGU/llama.blood/pull/14)

### Local chat server

Connect OpenAI and Anthropic clients, stream text, and receive tool calls. [PR 13](https://github.com/Heman10x-NGU/llama.blood/pull/13)

### More models

Run Llama 3.1 8B and Qwen3. Use `--no-think` with Qwen3 chat. [PR 12](https://github.com/Heman10x-NGU/llama.blood/pull/12)

### More GGUF files

Metal now handles Q4_K, Q8_0, F16, and BF16 weights. [PR 11](https://github.com/Heman10x-NGU/llama.blood/pull/11)

### Terminal chat

Stream a reply, choose a chat template, or set sampling parameters and a seed. [PR 10](https://github.com/Heman10x-NGU/llama.blood/pull/10)


## v0.1.0, 25 December 2026

The first release ran Llama 3.2 on Apple Silicon with Metal. It included a command-line demo for up to 16 agents sharing a prompt. The [release assets](https://github.com/Heman10x-NGU/llama.blood/releases/tag/v0.1.0) show that early version in action.
