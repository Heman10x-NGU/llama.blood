# One patch. Sixteen different questions.

Give several agents the same source file and a different job each. The long part of the prompt stays useful after the first token.

## Why the GPU keeps reading

A model consults earlier tokens every time it writes another one. It saves information about those tokens in a key/value cache, usually called the KV cache. Even if all agents share a single copy, fetching the same data for each answer can still cost time.

## How agents share a read

The GPU works through the common cache in chunks. Within a group it uses the same chunk to score several agents’ next tokens. Each agent keeps its own question and reply in a private cache.

For 16 agents, the engine dispatches two groups of eight over the same chunks. CUDA can also split the work into several passes. A read can serve several agents without the entire batch fitting in a single pass.

## Run eight agents

[Install llama.blood](./download.html), then run this from the repository root.

```sh
./blood_cpp agents models/l32-3b-q4_k_m.gguf \
  --prefix tests/prompts/shared_3072.txt \
  --suffixes tests/prompts/suffixes.json \
  -n 64 --demo
```

Put the shared text in the prefix file and write a JSON array of private endings in the suffixes file. For example, give two agents the same patch and use these endings.

```json
["Which errors reach the caller?", "Which branch has no test?"]
```

Use `--json` instead of `--demo` for token IDs and timings. The CLI accepts up to 16 endings.

## Get HTTP requests into the same batch

Send the same instructions and source text first. Put each question last. An agent name or timestamp at the top can break the match before the server gets to the code.

An idle server waits 5 ms to collect requests. Each prompt must keep at least one private token. To run together, their private endings must fit in both 256 tokens and the configured tail.

A late request needs a free slot and the entire running prefix. If the first request started alone, that prefix can already include most of its question. A second question may have to wait even when a slot looks free. Check [server limits](./server.html#limits) before raising the agent count.

## What changed in the measurements

On an NVIDIA H100 with Llama 3.2 3B Q4_K_M, 16 concurrent HTTP requests shared about 3,072 tokens. llama.blood delivered 2,533 tok/s across the batch. llama-server b13707 delivered 646.3 tok/s at the best setting we tried, with flash attention on.

That’s 3.92× the total throughput by median over five rounds, and the first token arrived 5.75× sooner, in 275 ms against 1,583 ms. Without HTTP, the engine alone led by 1.31× at 16 agents. A single request ran at 90% of llama-server’s speed.

[Benchmarks](./benchmarks.html) has the HTTP and engine-only results for every model and GPU.
