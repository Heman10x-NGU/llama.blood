# Benchmarks and verification

With 16 requests on one shared prompt, llama.blood beat the best llama-server b13707 setting we tried on every model and machine here, by up to 3.92×. A single request runs at 68 to 95% of llama-server, depending on the model.

## At a glance

{{summary}}

Each pair gives llama.blood first and llama-server second. Decode counts only the time after the first token. Models are Q4_K_M. The Mac slows down as it heats up, so it has a cool and a hot row, both against the same llama-server run.

After a server restart, the SSD cache cuts the first token from 9.06 s to 0.42 s on a cool M4 (21.6×), and from 12.02 s to 0.64 s on a hot one (18.7×).

Three results go the other way:

- For one request at a time, llama-server is faster in every HTTP test.
- On Qwen3 32B, the llama.cpp engine is faster than ours at every batch size.
- On Llama 3.1 8B with 8 or 16 requests, vLLM is faster than both on NVIDIA.

## Why the gap opens

- One pass over the shared KV cache scores 8 agents. 16 agents take 2 reads per step in place of 16. Qwen3 32B has more query heads per KV head, so it takes twice as many.
- The CUDA kernels use inline PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` on Tensor Cores, with Marlin-style unpacking of 4-bit weights into FP16 registers.
- The CUDA bridge captures repeated kernel launches as a CUDA Graph and replays them with `cuGraphLaunch`.

## How to read the tables

Total tok/s counts output across all streams from the first request to the last piece of generated text. It includes the time to process the questions. Higher is better.

Decode divides the same output by the time after the first token, so it leaves out the wait.

First token measures how long a request waits for its first text. We take the median across requests, then the median across rounds. Lower is better. A batch can finish sooner even if you wait longer for it to start.

Ratio divides llama.blood throughput by llama.cpp throughput. For llama.cpp b13707, best setting we tried means the highest throughput in that row. Its first-token time comes from that same run configuration.

## How we measured HTTP

The client sends simultaneous streaming chat requests with greedy decoding and a limit of 128 new tokens each. Everyone gets the same system prompt and a different question. We warm the server first, then change the questions every round.

We report medians over five rounds on each NVIDIA GPU and three on the Mac. The shared text is roughly 3,072 tokens on NVIDIA and 2,048 on the Mac. We shortened it to fit all 16 llama-server slots in the Mac’s 16 GB.

Read the [HTTP client](https://github.com/Heman10x-NGU/llama.blood/blob/main/bench/http_bench.py), the [NVIDIA runner](https://github.com/Heman10x-NGU/llama.blood/blob/main/bench/modal_bench.py), or the [raw results](https://github.com/Heman10x-NGU/llama.blood/tree/main/bench/results).

## NVIDIA H100

### HTTP server

{{h100-http}}

H100 80 GB HBM3, commit `2f75e98`. We tried llama-server with flash attention on and off, using `-ngl 99 -np 16 -c 65536 --jinja`.

Read the Qwen3 32B row with care. On the H100 with 16 requests, median time to first token reached 19 seconds for llama-server on Qwen3 32B Q4_K_M, even at the best setting we tried. We couldn’t establish why. The engine test below puts llama.cpp ahead at every batch size.

### Engine only

{{h100-engine}}

H100, 3,072 shared tokens. On Llama 3.2 3B Q4_K_M with 16 agents, the reported decode ratio falls to 1.31× from 3.92× over HTTP. The tests use different clocks and inputs.

## NVIDIA L4

### HTTP server

{{l4-http}}

L4, commit `7f23ded`. We tried the H100 flags and also tested a unified key/value cache (`-kvu`) on Llama 3.2 3B Q4_K_M. These runs predate the last CUDA kernel changes.

### Engine only

{{l4-engine}}

L4, 3,072 shared tokens. On Llama 3.1 8B Q4_K_M, llama.cpp leads at every measured batch size, including the ones where llama.blood wins over HTTP.

## What the engine tests measure

Both tools generate against a 3,072-token shared prefix without a server. We derive llama.blood’s rate from median step times in `blood_cpp agents`. The llama.cpp tool, `llama-batched-bench -pps`, reports throughput over its generation interval using random tokens. Use these rows as a rough comparison. The HTTP runs use the same client clock for both servers.

## GPU memory under load

{{vram}}

Peak memory during the HTTP tests, next to the llama-server setting that used the least. The flags differ, and they explain most of the gap. llama.blood ran with `--agents 16 --ctx 4096 --tail 512`: one shared prefix of up to 4,096 tokens and 512 private tokens per agent. llama-server ran with `-np 16 -c 65536`, which gives every slot 4,096 tokens of its own and can hold 16 unrelated conversations.

## Llama 3.1 8B with vLLM

We couldn’t load our Q4_K_M GGUF in vLLM 0.36.0. We used different weights and enabled prefix caching. These rows compare serving speed. They tell us nothing about which answers were better.

### H100

{{h100-vllm}}

Llama 3.1 8B, HTTP. Both vLLM AWQ INT4 and BF16 beat llama.blood Q4_K_M at 8 and 16 requests.

### L4

{{l4-vllm}}

Llama 3.1 8B, HTTP. vLLM AWQ INT4 leads both Q4_K_M servers at 8 and 16 requests.

## MacBook Air M4

{{m4-http}}

M4, 16 GB. The fanless Mac can slow down as it heats up. We ran llama.blood before and after the llama-server trials and show both rates. First-token times for llama.blood come from the first run.

## After a server restart

| Llama 3.2 3B Q4_K_M, MacBook Air M4 | Prompt | Empty cache | Restored | Speedup |
| --- | --- | --- | --- | --- |
| Cool, `tests/check_kvstore.py` ([PR 14](https://github.com/Heman10x-NGU/llama.blood/pull/14)) | 3,106 tokens | 9.06 s | 0.42 s | **21.6×** |
| Hot, at the end of the HTTP benchmark | 3,175 tokens | 12.02 s | 0.64 s | **18.7×** |

Both rows compare llama.blood with itself, in a new process. The files were still in the memory cache of macOS, so a first read after a reboot takes longer. The clock excludes startup and model hashing. The cool row comes from the pull request, and the hot row from the raw results. We haven’t timed the experimental `--cache-disk` option of llama-server.

## Verification and numerical precision

| Check | Metal, M4 | CUDA, L4 and H100 |
| --- | --- | --- |
| Kernels against NumPy | **269 of 269** | **269 of 269**, and 144 of 144 attention shapes |
| Tokenizer against llama-tokenize | **537 of 537** texts | Same code |
| Memory errors in `compute-sanitizer` | Not applicable | **0** in 71 kernel cases, and **0** with 1, 8, and 16 agents |
| CUDA tokens against Metal tokens, 20 prompts | Reference | Llama 3.2 1B: 20 equal. Llama 3.1 8B: 19 equal, 1 tie |
| Greedy tokens against llama-server, 20 prompts of 64 tokens | At most 1 tie per model | At most 2 ties per model |
| Network symbols in the CLI | **0** | **0** |

A tie means the two best tokens are within 0.03 in log-probability.

### FP16 activations

The CUDA kernels of llama.cpp round the input of each quantized product to 8 bits (`Q8_1`). llama.blood keeps those inputs at FP16 and sums in FP32. In [PR 16](https://github.com/Heman10x-NGU/llama.blood/pull/16), the 8-bit rounding moved log-probabilities by up to 0.17 from an FP64 NumPy reference, and llama.blood stayed within 0.005. That test predates the Tensor Core kernels.

FP16 has a limit of its own. On real weights, 86 of 136 Tensor Core cases pass the absolute limit of 0.001, and the other 50 miss it by up to 0.008. Because of the 8-bit rounding, the CUDA token check compares with llama-server running the same weights as F32 or F16.

## Raw data


View the raw files for the [H100](https://github.com/Heman10x-NGU/llama.blood/blob/main/bench/results/modal-H100.json), the [L4](https://github.com/Heman10x-NGU/llama.blood/blob/main/bench/results/modal-L4.json), and the [M4](https://github.com/Heman10x-NGU/llama.blood/blob/main/bench/results/mac-m4-server.json).
