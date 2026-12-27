"""The pinned vLLM as the reference for Inkling 2 Mini. Runs in the vLLM image, on the GPU.

  ink_oracle.py oracle   MODEL CASES.json OUT_DIR   eager: hidden states, layer outputs, greedy IDs
  ink_oracle.py again    MODEL CASES.json OUT_DIR   the same tokens in steps of 16, which take the reference's decode kernels
  ink_oracle.py baseline MODEL CASES.json OUT_DIR   with CUDA graphs: speed
  ink_oracle.py dry      MODEL CASES.json OUT_DIR   checks the settings and the hook names, no GPU

The oracle mode records what the model's own methods take and return. It changes no arithmetic.
"""
import json
import os
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the model stays in this process, so it can be hooked
import torch
from safetensors.torch import save_file
from vllm import LLM, SamplingParams

mode, model_dir, cases_path, out = sys.argv[1:5]
cases = json.load(open(cases_path))
T0 = time.monotonic()


def say(*a):
    print(f"[{time.monotonic() - T0:6.1f} s]", *a, flush=True)


def ids(token_lists):
    return [{"prompt_token_ids": list(t)} for t in token_lists]


def settings(max_len, seqs, eager, caching, memory, batch=0):
    return dict(model=model_dir, max_model_len=max_len, max_num_seqs=seqs, enforce_eager=eager, enable_prefix_caching=caching,
                gpu_memory_utilization=memory, limit_mm_per_prompt={"image": 0}, seed=0, max_num_batched_tokens=batch or max(max_len, 8192))


def make(*a):
    llm = LLM(**settings(*a))
    say("engine ready")
    return llm


def dry():
    import inspect
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.inkling2.nvidia import loop, model as im, moe
    for cls, name in ((im.Inkling2DecoderLayer, "attention"), (im.Inkling2ShortConv, "conv_mix"), (moe.Inkling2MoE, "forward"),
                      (loop.Inkling2LoopDecoderLayer, "blend"), (loop.Inkling2LoopModel, "forward")):
        say(cls.__name__, name, inspect.signature(getattr(cls, name)))
    known = inspect.signature(LLM.__init__).parameters
    for a in ((8192, 32, True, False, 0.6), (40960, 16, False, True, 0.85)):
        s = settings(*a)
        say("not named in LLM():", [k for k in s if k not in known])
        m = EngineArgs(**s).create_model_config()
        say(m.architecture, m.dtype, m.max_model_len, m.quantization, m.multimodal_config)
    say("dry: PASS")


def oracle():
    llm = make(8192, 32, True, False, 0.6)
    from vllm.models.inkling2.nvidia import loop, model as im, moe
    from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import use_sm12x_bf16_ll_gemm
    x = torch.zeros(4, 2304, dtype=torch.bfloat16, device="cuda")
    assert use_sm12x_bf16_ll_gemm(x, torch.zeros(64, 2304, dtype=torch.bfloat16, device="cuda")), "not the native SM120 path"
    log = []       # (name, tensor) in call order
    recording = [False]
    hidden = []

    def wrap(cls, name, record):
        inner = getattr(cls, name)

        def outer(self, *a, **k):
            r = inner(self, *a, **k)
            if recording[0]:
                record(self, a, k, r)
            return r
        setattr(cls, name, outer)

    def keep(name, t):
        log.append((name, t.detach().to("cpu", copy=True)))

    def rec_attention(self, a, k, r):
        for n, t in zip("qkv", a[1]):
            keep(f"attn_in_{n}", t)
        keep("attn_wo", r)

    def rec_conv(self, a, k, r):
        keep("conv_x", a[0])
        keep("conv_out", a[2])   # attn_out, or the new partial block
        keep("next_mix", r)

    wrap(im.Inkling2DecoderLayer, "attention", rec_attention)
    wrap(im.Inkling2ShortConv, "conv_mix", rec_conv)
    wrap(moe.Inkling2MoE, "forward", lambda self, a, k, r: (keep("mlp_in", a[0]), keep("mlp_out", r)))
    wrap(loop.Inkling2LoopDecoderLayer, "blend", lambda self, a, k, r: (keep("blend_msg", a[2]), keep("blend_out", r)))
    inner_forward = loop.Inkling2LoopModel.forward

    def forward(self, positions, inputs_embeds):
        r = inner_forward(self, positions, inputs_embeds)
        if recording[0] or capture[0]:
            hidden.append(r.detach().to("cpu", copy=True))
            if recording[0]:
                log.insert(0, ("embed", inputs_embeds.detach().to("cpu", copy=True)))
        return r
    loop.Inkling2LoopModel.forward = forward
    capture = [False]
    one = SamplingParams(temperature=0, max_tokens=1, detokenize=False)

    # Layer outputs for the first 64 tokens of case 0.
    recording[0] = True
    llm.generate(ids([cases["teacher"][0][:64]]), one, use_tqdm=False)
    recording[0] = False
    names = [n for n, _ in log]
    say("recorded", len(log), "tensors", sum(t.nbytes for _, t in log) >> 20, "MiB")
    save_file({f"{i:04d}.{n}": t.contiguous() for i, (n, t) in enumerate(log)}, f"{out}/layers.safetensors")
    hidden.clear()

    # Final hidden states and logits for 8 x 256 teacher-forced positions, one prompt per batch.
    capture[0] = True
    for t in cases["teacher"]:
        llm.generate(ids([t]), one, use_tqdm=False)
    capture[0] = False
    assert [h.shape[0] for h in hidden] == [256] * 8, [h.shape for h in hidden]

    def logits(m):
        return m.compute_logits(hidden[0][:16].cuda()).float().cpu()
    first = llm.apply_model(logits)[0]
    save_file({"hidden": torch.stack(hidden).contiguous(), "logits_0_16": first.contiguous()}, f"{out}/teacher.safetensors")
    say("teacher done", first.shape)

    g = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True, logprobs=2, detokenize=False)

    def greedy(prompts, p):
        rows = []
        for o in llm.generate(ids(prompts), p, use_tqdm=False):
            c = o.outputs[0]
            margin = []
            for lp in c.logprobs:
                v = sorted((x.logprob for x in lp.values()), reverse=True)
                margin.append(round(v[0] - v[1], 4))
            rows.append({"ids": list(c.token_ids), "margin": margin})
        return rows
    result = {"greedy": greedy(cases["greedy"], g)}
    say("greedy done")
    g64 = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, logprobs=2, detokenize=False)
    result["greedy_4k"] = greedy([cases["prefix_4k"] + s for s in cases["suffixes"][:2]], g64)
    result["layer_names"] = names
    result["torch"] = torch.__version__
    result["device"] = torch.cuda.get_device_name(0)
    json.dump(result, open(f"{out}/oracle.json", "w"))
    say("oracle: PASS")


def again():
    """How far the reference is from itself: teacher forcing through its decode kernels, and greedy text in smaller batches."""
    llm = make(8192, 4, True, False, 0.6, 16)
    from vllm.models.inkling2.nvidia import loop
    hidden, inner = [], loop.Inkling2LoopModel.forward

    def forward(self, positions, inputs_embeds):
        r = inner(self, positions, inputs_embeds)
        hidden.append((positions.detach().cpu(), r.detach().to("cpu", copy=True)))
        return r
    loop.Inkling2LoopModel.forward = forward
    rows = []
    for t in cases["teacher"]:
        hidden.clear()
        llm.generate(ids([t]), SamplingParams(temperature=0, max_tokens=1, detokenize=False), use_tqdm=False)
        pos = torch.cat([p.flatten()[:h.shape[0]] for p, h in hidden])
        assert pos.tolist() == list(range(256)) and max(h.shape[0] for _, h in hidden) <= 16, pos
        rows.append(torch.cat([h for _, h in hidden]))
    loop.Inkling2LoopModel.forward = inner
    save_file({"hidden": torch.stack(rows).contiguous()}, f"{out}/again.safetensors")
    say("teacher done")
    p = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True, detokenize=False)
    greedy = []
    for i in range(0, 20, 4):
        greedy += [list(o.outputs[0].token_ids) for o in llm.generate(ids(cases["greedy"][i:i + 4]), p, use_tqdm=False)]
    json.dump(greedy, open(f"{out}/again.json", "w"))
    say("again: PASS")


def baseline():
    llm = make(40960, 16, False, True, 0.85)
    rows = []

    def timed(prompts, n):
        p = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False)
        t = time.perf_counter()
        llm.generate(ids(prompts), p, use_tqdm=False)
        return time.perf_counter() - t

    def measure(name, prompts):
        timed(prompts, 2)                       # fills the prefix cache and the kernel caches
        short = min(timed(prompts, 1) for _ in range(2))
        full = min(timed(prompts, 129) for _ in range(2))
        c = len(prompts)
        rows.append({"case": name, "c": c, "ttft_cached_ms": short * 1e3, "tpot_ms": (full - short) * 1e3 / 128,
                     "decode_tok_s": 128 * c / (full - short)})
        say(rows[-1])
    measure("short", cases["greedy"][:1])
    for key in ("prefix_4k", "prefix_32k"):
        t = time.perf_counter()
        timed([cases[key]], 1)
        say(key, "cold prefill s", time.perf_counter() - t)
        rows.append({"case": key, "cold_prefill_ms": (time.perf_counter() - t) * 1e3})
        for c in (1, 4, 8, 16):
            measure(key, [cases[key] + s for s in cases["suffixes"][:c]])
    free, total = torch.cuda.mem_get_info()
    json.dump({"rows": rows, "vram_used_gib": (total - free) / 2**30}, open(f"{out}/vllm_baseline.json", "w"))
    say("baseline: PASS")


os.makedirs(out, exist_ok=True)
{"oracle": oracle, "again": again, "baseline": baseline, "dry": dry}[mode]()
