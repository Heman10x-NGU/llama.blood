<div align="center">

# llama.blood

**`llama.cpp` rewritten from scratch in [Blood `0.0.22`](https://github.com/anomalyco/blood) + Apple Metal**

`491 KB` single binary · Zero C++ · Zero network access (enforced by the Blood compiler) · Up to **16 local agents** reading the shared KV cache **once per step**

<p>
  <a href="https://github.com/Heman10x-NGU/llama.blood/stargazers"><img src="https://img.shields.io/github/stars/Heman10x-NGU/llama.blood?style=flat-square&color=E81728" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/Blood-0.0.22-E81728?style=flat-square" alt="Blood 0.0.22">
  <img src="https://img.shields.io/badge/Apple_Silicon-Metal-111111?style=flat-square" alt="Apple Silicon Metal">
  <img src="https://img.shields.io/badge/binary-491_KB-E81728?style=flat-square" alt="491 KB binary">
  <img src="https://img.shields.io/badge/network-zero_.Net_cap-111111?style=flat-square" alt="Zero network capability">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License"></a>
</p>

<p>
  <a href="https://github.com/Heman10x-NGU/llama.blood/releases/download/v0.1.0/llama_blood_launch_demo_v2_38s.mp4">
    <img src="assets/demo_v2_preview.gif" alt="llama.blood launch demo (v2, 38s)" width="760">
  </a>
</p>

<p>
  <a href="https://github.com/Heman10x-NGU/llama.blood/releases/download/v0.1.0/llama_blood_launch_demo_v2_38s.mp4"><b>Watch with sound (v2, 38s · 1080p60)</b></a> ·
  <a href="https://github.com/Heman10x-NGU/llama.blood/releases/download/v0.1.0/llama_blood_launch_demo_v1_31s.mp4">Alternative cut (v1, 31.5s · 1080p60)</a>
</p>

<p>
  <b>If you like bare-metal local inference, drop a star ⭐</b><br>
  PRs welcome for <b>Windows / Linux (CUDA, Vulkan)</b>, <b>Gemma / Mistral</b>, <b>sampling</b>, and <b>bigger Macs (M1–M5 Pro/Max/Ultra)</b>.
</p>

</div>

---

**`llama.blood`** is a ground-up native LLM inference engine in [Blood `0.0.22`](https://github.com/anomalyco/blood) and Apple Metal for Apple Silicon (tested on M4, 16 GB unified memory). It is built to run up to **16 concurrent local agents sharing one long prompt** by reading the shared KV cache **once per step** instead of once per agent.

- **Single self-contained binary:** **491 KB** (`502,614` bytes) with all Metal shaders embedded, vs **21.3 MB** (`22,345,648` bytes) for `llama-batched-bench` + its linked `@rpath` dylibs (**44.5× smaller**; smaller feature set).
- **Unmodified HuggingFace GGUF:** zero-copy `mmap` straight into unified GPU memory via `newBufferWithBytesNoCopy` (`Q4_0`, `Q4_1`, `Q6_K`, `F32` selected per tensor).
- **Compile-time no-network guarantee:** `src/package.blood` declares `caps: [.Env, .Fs, .Process, .Stdio, .Tty]` — **zero `.Net` capability** enforced by the Blood compiler. The Blood core is zero-unsafe; the thin Apple Metal bridge (`src/metal_bridge.m`, 191 lines, 21 C functions) is Objective-C FFI.
- **Verified parity:** 136/136 Metal kernel checks (`<= 1e-3`, typically `1e-7` to `4e-5`), 220/220 exact token-ID matches vs `llama-tokenize --no-escape`, 20/20 greedy prompts on Llama-3.2-1B and 20/20 on Llama-3.2-3B (`0` ties), 8/8 concurrent agents matching `llama-server b13707` on a 3,072-token shared prompt (1 near-tie within 0.0033 log-prob), and 16-agent bit-exact paired parity.

---

## Why shared-prefix decode matters

Even when an engine shares KV cache *memory cells* across concurrent slots (saving RAM and prompt prefill), a per-sequence Metal attention kernel still reads those shared prefix KV bytes from unified memory **N separate times** on every decode step.

`llama.blood` stores the shared prefix KV cache once (`[L, G, P, D]`) and runs a custom `simdgroup_matrix` Metal kernel (`src/kernels/attn_prefix.metal`) where one threadgroup processes all `8 × (H / G)` query rows for a KV head together (and dispatches two L2-shared 8-agent halves on `grid.x` for 16 agents), reading shared K and V **once per step** while keeping each agent's private reply in a separate tail KV cache (`attn_tail` + `attn_merge`). Quantized weights (`Q4_0`, `Q4_1`, `Q6_K`) are decoded once per step into `simdgroup_matrix` registers and reused across all 8 or 16 rows (`src/kernels/matmul_dec.metal`).

---

## Benchmarks (Apple M4, 16 GB, Llama-3.2-3B-Instruct Q4_0)

All comparisons use the exact same unmodified HuggingFace `Llama-3.2-3B-Instruct Q4_0` GGUF file against `llama.cpp b13707` (`-ngl 99 -fa on -kvu -pps`), showing **both** `llama.cpp` default and `LLAMA_KV_ROWS_DISABLE=1` (a flag that disables `kv_rows` batching).

### 1. Full automated suite (`bench/results/m4_3b_full.json`)

Raw JSON recorded by `bash tests/py.sh bench/run_bench.py --rounds 3 --rest 15 --out bench/results/m4_3b_full.json` (Round 1 kept by the 5% prefill thermal filter on this fanless MacBook Air M4; `llama.blood` also beat both `llama.cpp` modes on every concurrent workload in Round 2 when `llama.blood` ran *last* in reversed order on a hot chassis):

| Workload | `llama.blood` | `llama.cpp` default | `llama.cpp` (`LLAMA_KV_ROWS_DISABLE=1`) | `llama.blood` speedup |
|---|---:|---:|---:|---|
| **16 agents @ 3,072 shared** | **304.8 tok/s** (`52.50 ms/step`) | 112.1 tok/s (`142.8 ms`) | 175.0 tok/s (`91.44 ms`) | **2.72×** vs default · **1.74×** vs no-kv-rows |
| **8 agents @ 4,096 shared** | **236.7 tok/s** (`33.80 ms/step`) | 91.5 tok/s (`87.45 ms`) | 150.9 tok/s (`53.01 ms`) | **2.59×** vs default · **1.57×** vs no-kv-rows |
| **8 agents @ 3,072 shared** | **259.9 tok/s** (`30.79 ms/step`) | 109.9 tok/s (`72.80 ms`) | 159.1 tok/s (`50.29 ms`) | **2.36×** vs default · **1.63×** vs no-kv-rows |
| **8 agents @ 1,024 shared** | **281.1 tok/s** (`28.46 ms/step`) | 189.3 tok/s (`42.27 ms`) | 177.7 tok/s (`45.02 ms`) | **1.48×** vs default · **1.58×** vs no-kv-rows |
| **1 user decode (short ctx)** | **42.22 tok/s** | 40.77 tok/s | 39.95 tok/s | **1.04×** (at/above parity) |
| **Warm startup → 1st token (TTFT)** | **254.1 ms** | 1,429 ms | 1,364 ms | **5.62× faster** |
| **Binary size (`otool -L` linked)** | **491 KB** (`502,614 B`) | 21.3 MB (`22,345,648 B`) | 21.3 MB (`22,345,648 B`) | **44.5× smaller** |

### 2. Peak unlocked cool-chip measurements (no lock-screen wallpaper)

Measured on the same M4 MacBook Air unlocked and cool (AC power):

- **Official `tests/verify.sh g0` PASS (`verify-output/g0-20261225T063436Z.log`):**
  - `attn_prefix` + `attn_merge` (28 layers, 8 agents, 3,072 shared): **`4.706 ms`** median (best `4.659 ms`, `3.8e-07` err; 76% of the 3.6 ms M4 bandwidth floor).
  - `mul_mm_dec_*_r8` (all 197 2-D weights, 8 rows): **`21.920 ms`** median (best `21.715 ms`, `2.86e-05` err; **89.4% of the 19.6 ms M4 bandwidth floor**, faster than `llama.cpp`'s 23.4–24.5 ms).
- **8 agents @ 3,072 shared:** **`279.1 tok/s`** (`28.67 ms/step`, `28.25 ms` GPU — **82% of the 23.2 ms M4 silicon floor**) vs `llama.cpp` default `121.4 tok/s` (**2.30×**) and `no-kv-rows` `201.3 tok/s` (**1.39×**).
- **16 agents @ 3,072 shared:** **`328.2 tok/s`** (`48.75 ms/step`, `48.31 ms` GPU) vs `llama.cpp` default `128.7 tok/s` (**2.55×**) and `no-kv-rows` `215.7 tok/s` (**1.52×**).
- **Single-user decode (short ctx):** **`49.1 tok/s`** (`20.35 ms/step` — **96.3% of the 51 tok/s M4 bandwidth floor**) vs `llama.cpp` `48.1 tok/s`.
- **3,072-token prompt prefill:** **`386.9 tok/s`** (`7.94 s`) vs `llama.cpp` `453.6 tok/s` (`6.77 s`).

### Methodology notes

- **Memory note:** `/usr/bin/time -l` reports 72.7 MB CPU RSS for `blood_cpp` vs 3.06 GB for `llama-batched-bench`, because `blood_cpp` maps the 1.92 GB GGUF directly into Metal GPU buffers (`newBufferWithBytesNoCopy`) outside POSIX `ru_maxrss`. Total Apple Silicon unified memory footprint is comparable (~2.8–3.1 GB).
- **Energy:** Not measured (requires privileged `powermetrics`), so no energy claims are made.

---

## Build & Run

Requires macOS 15+ on Apple Silicon and [Blood `0.0.22`](https://github.com/anomalyco/blood) (`export PATH="$HOME/.blood/bin:$PATH"`).

```sh
# 1. Download the exact unmodified HuggingFace GGUF weights
mkdir -p models
curl -L -o models/l32-3b-q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf
# Optional 1B model (for the full verification suite):
curl -L -o models/l32-1b-q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf
# Optional Qwen3 0.6B, Qwen3 4B, and Llama 3.1 8B files (about 8.5 GB, checksums verified):
bash tests/fetch_models_v2.sh

# 2. Type-check, unit tests, lint, and release build
blood check
blood test src
blood lint
blood build bcpp.main --release -o blood_cpp
./blood_cpp selfcheck
```

### Usage

```sh
# Inspect a GGUF model
./blood_cpp info models/l32-3b-q4_0.gguf

# Tokenize a UTF-8 file (matches llama-tokenize --no-escape)
./blood_cpp tokenize models/l32-3b-q4_0.gguf prompt.txt

# Single-user greedy generation (text streams as it is generated)
./blood_cpp generate models/l32-3b-q4_0.gguf --file prompt.txt -n 64

# Chat: the model's chat template, llama.cpp's default sampling, stops at the end of the turn
./blood_cpp generate models/l32-3b-q4_0.gguf --chat --system "Be brief." --prompt "Name three rivers." -n 200

# Qwen3 thinks before it answers. --no-think turns that off.
./blood_cpp generate models/qwen3-4b-q4_k_m.gguf --chat --no-think --prompt "Name three rivers." -n 200

# Sampling flags (any of them turns sampling on; --chat uses the llama.cpp defaults shown here)
#   --temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05 --repeat-penalty 1.0 --repeat-last-n 64 --seed 42
# --temp 0 is greedy. Without --seed the seed comes from the clock and is printed to stderr.
# --top-k 0 keeps the whole vocabulary and costs about 13 ms per token.
# --chat-template llama3|chatml|gemma overrides the template detected from the GGUF file.
./blood_cpp generate models/l32-3b-q4_0.gguf --prompt "Once upon a time" -n 100 --temp 0.9 --seed 42

# 8 (or up to 16) concurrent agents sharing one prompt (live ANSI terminal demo)
./blood_cpp agents models/l32-3b-q4_0.gguf \
  --prefix tests/prompts/shared_3072.txt \
  --suffixes tests/prompts/suffixes.json \
  -n 64 --demo
# The sampling flags work here too; agent i uses seed + i.

# Run the full verification suite (M1 through M6)
bash tests/verify.sh m6

# v2 checks: the frozen m5 stage, the zero-network seal, then sampling, chat, parity, and CLI checks
bash tests/verify_v2.sh pr1
# Weight formats (pr2), then Qwen3 and Llama 3.1 8B (pr3a, downloads about 8.5 GB on the first run)
bash tests/verify_v2.sh pr2
bash tests/verify_v2.sh pr3a
# The HTTP server (pr4a)
bash tests/verify_v2.sh pr4a

# Reproducible benchmark suite (run on AC power, unlocked, apps closed)
bash tests/py.sh bench/run_bench.py --rounds 5 --rest 15
```

### HTTP server

`llama-blood-server` is a second binary with the OpenAI and Anthropic chat APIs. `blood_cpp` stays without network access.

```sh
blood build llama_blood_server.main --release -o llama-blood-server
./llama-blood-server models/l32-3b-q4_k_m.gguf --port 8080

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Name three rivers."}], "stream": true}'
```

For the official packages, use `base_url="http://127.0.0.1:8080/v1"` with `openai`, and `base_url="http://127.0.0.1:8080"` with `anthropic`. Any API key works.

| Route | What it does |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat, streaming or whole, with tools |
| `POST /v1/messages` | Anthropic messages, streaming or whole, with tools |
| `POST /v1/messages/count_tokens` | Prompt size in tokens |
| `GET /v1/models`, `GET /health` | The loaded model, and the number of running and waiting requests |

Flags: `--ctx 8192` (longest prompt), `--tail 1024` (private tokens per request), `--agents 16` (requests that run at once), `--chat-template`, `--no-think`, `--allow-origin URL`, and `--kv-cache-dir DIR` with `--kv-cache-size GB` (below).

**How requests share the GPU.** Requests that arrive within 5 ms of each other and start with the same tokens run together, and read the shared part once per step. A later request joins them when it starts with the same shared part and has at most 256 tokens after it. Every other request waits for the running group to end. Two cases to know:

- A request that starts alone shares nearly its whole prompt with nobody, so a request with a different question waits for it, even when both have the same system prompt.
- Agents with long private histories take turns.

**Limits**

- The prompt tokens after the shared part and the reply together fit in `--tail`, so a reply has at most 1,024 tokens by default. Longer ones end with `length` or `max_tokens`. A larger `--tail` takes more memory for each agent.
- `tool_choice` `"none"` works. Any other value acts as `"auto"`.
- Text only. A request with an image gets a 400 error.
- A GPU error after the reply has begun arrives as an error in the body, with status 200.
- `/health` can wait for one prefill chunk while a long prompt is read.

**Safety.** The server listens on `127.0.0.1` only and has no option to change that. It refuses a foreign `Host` header, any browser `Origin` that `--allow-origin` does not name, a POST that is not `application/json`, and bodies over 16 MiB. It never logs prompts.

**Prompt cache on the SSD.** With `--kv-cache-dir DIR`, the server writes the K and V of each full 256-token block of a prompt to `DIR`, and reads them back when a later prompt, also after a restart, starts with the same tokens. On the 3B Q4_K_M, a 3,106-token prompt reached its first token in 0.46 s restored against 9.3 s cold (Apple M4, OS file cache warm). `--kv-cache-size 20` caps `DIR` at 20 GB, and the least recently used files go first. A save never leaves less than 10 GB of disk free.

- Each file is tied to the exact bytes of the model file (a BLAKE3 hash of the whole file, made at startup) and to every token before it. A file that is cut short, changed, renamed, or made by another model or version is deleted and its tokens are read again.
- Cached values can reveal the prompts. The server makes `DIR` and its subdirectories with mode `0700` and each file with mode `0600`, and warns when an existing `DIR` is open to other users. Delete `DIR` to forget every cached prompt.

---

## v1 Scope & Contributors Wanted

Today v1 targets **Apple Silicon (Metal)** on Llama 3.2 (`1B` and `3B`), Llama 3.1 (`8B`), and Qwen3 (checked on `0.6B` and `4B`), with `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, and `BF16` weights, an FP16 KV cache, greedy or sampled decode, Llama 3 and Qwen3 chat templates, and up to 16 concurrent agents sharing one prefix.

The codebase is small and self-contained by design so it is easy to fork and extend. PRs and benchmarks on bigger Apple Silicon machines (M1/M2/M3/M4/M5 Pro, Max, Ultra) are very welcome:

- **More models:** Gemma, Mistral.
- **More backends:** Windows and Linux support (CUDA / Vulkan / CPU).
- **Inference features:** INT8/FP8 KV cache and speculative decoding.
- **Hardware testing:** benchmark reports (`bench/run_bench.py`) on 32 GB–128 GB Macs and M5 Metal 4 tensor ops.

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
