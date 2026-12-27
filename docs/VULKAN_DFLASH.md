# Vulkan 1.3 BDA, Muse Glimmer 1.5, and DFlash2

`llama.blood` runs on Linux Vulkan 1.3+ GPUs (tested on Intel Panther Lake Arc B390) with zero descriptor sets, hardware `VK_KHR_cooperative_matrix` (XMX/Tensor) matmuls, Muse Glimmer 1.5 support, and lossless DFlash2 + n-gram speculative decoding.

![Vulkan 1.3 BDA and DFlash2 architecture](assets/vulkan-dflash-arch.svg)

## Build (Linux Vulkan)

Requires **Blood `0.0.25`** and **`glslc`** (`shaderc`). Runtime loads `libvulkan.so.1` via `dlopen` (no Vulkan SDK link dependency).

```sh
bash tools/build_vulkan.sh                      # compiles 48 GLSL compute shaders -> kernels_spv.h
blood pkg fetch                                 # once per clone
blood build bcpp.main --release -o blood_cpp
blood build llama_blood_server.main --release -o llama-blood-server
```

## Running Muse Glimmer 1.5 + DFlash2

```sh
# CLI (greedy with lossless DFlash2 neural drafter)
./blood_cpp generate Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --chat --temp 0 --prompt "Explain Vulkan subgroups." -n 256

# CLI (lossless n-gram self-speculation, no draft model required)
./blood_cpp generate Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft 6 --file prompt.txt -n 128

# OpenAI + Anthropic HTTP server with DFlash2, reasoning_content, and <atem:function_calls> tools
./llama-blood-server Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --alias muse-glimmer-1.5-30b --ctx 65536 --tail 16384 --port 8080
```

| Flag | Default | Purpose |
|---|---:|---|
| `--draft-model PATH` | off | Load a DFlash2 drafter GGUF (greedy requests) |
| `--draft N` | `6` (`15` with `--draft-model`) | Max draft tokens (`0..15`; `0` disables) |
| `--draft-p-min P` | `0.0` | Optional DFlash2 confidence cutoff (`0.0..1.0`) |
| `--alias NAME` | filename | Model ID reported by `/v1/models` and responses |
| `--reasoning-effort LEVEL` | `high` | Muse Glimmer reasoning strength (`none`/`low`/`medium`/`high`) |
| `--allow-host HOST` | localhost | Additional allowed `Host` headers (repeatable) |

## Kernel Dispatch & Tuning

All GPU buffers use 64-bit `VK_KHR_buffer_device_address` pointers passed via scalar push constants, avoiding Vulkan's 4 GiB `maxStorageBufferRange` cap on 15+ GB models.

| Path | Rows (`M`) | Kernel | Tile / Subgroup |
|---|---:|---|---|
| Base decode | `1` | `mul_mm_dec_q4_K_r1` | Zero-barrier SIMD32 GEMV (`uvec4`/`uvec2`, 4 rows/sg) |
| Small batch / verify | `2..8` | `mul_mm_dec_coop_q4_K_r8` | XMX `8×16×64`, 64 thr, packed `uint` SLM (`5.5 KiB`) |
| DFlash2 verify / B=16 | `9..16` | `mul_mm_dec_coop_q4_K_r16` | XMX `16×32×64`, 128 thr, packed `uint` SLM (`10.75 KiB`) |
| Prompt prefill | `17..512` | `mul_mm_pre_coop_*` | XMX `64×64×64`, 256 thr, SIMD16, 13-layer chunks |

Runtime environment overrides:
- `LLAMA_BLOOD_NO_COOPMAT=1` — disable `VK_KHR_cooperative_matrix` kernels and fall back to scalar shaders.
- `LLAMA_BLOOD_VK_MEM=cached` — prefer `HOST_CACHED` over write-combining memory for large buffers.

## Benchmarks (Intel Arc B390 iGPU)

![Intel Arc B390 benchmark comparison](assets/arc-b390-bench.svg)

Measured on `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (2.8B, 5 layers) on Intel Panther Lake Arc B390 (12 Xe3 cores, 62 GiB unified memory):

| Workload | `llama.blood` Vulkan | `llama.cpp` Vulkan |
|---|---:|---:|
| Prefill (`pp161` peak / sustained) | **84.6 / 62.1 tok/s** | 51.6 tok/s (`KHR_coopmat`) |
| Base decode (novel prose) | **3.9–4.3 tok/s** | 2.82 tok/s (no drafter) |
| DFlash2 decode (code refactor, 256 tok) | **10.3 tok/s** (78% accept, 11.6 tok/step) | 11.1 tok/s |
| DFlash2 decode (novel prose / reasoning) | **4.2–5.4 tok/s** (3.3–3.8 tok/step, up to 15/15 block hits) | — |

## Verification & Static Analysis

```sh
blood check
blood test bcpp -k "bridge" -k "pre-tokenizer"
uv run --with numpy --with gguf python3 tests/kernel_cases_v2.py   # 269/269 PASS (worst 1.19e-06)
bandage audit --base origin/main --fail-on warn                     # dead-code, duplication, complexity
```
