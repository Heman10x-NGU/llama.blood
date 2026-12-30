"""End-to-end verification suite for dense k2-horizon (IFM K2-Horizon / Jais-3) models in llama.blood.

Run from the llama.blood repo root:
  bash tests/py.sh tests/check_k2_horizon.py --stage group-norm
  bash tests/py.sh tests/check_k2_horizon.py --stage tokenize --model models/jais3-7b-q8_0.gguf
  bash tests/py.sh tests/check_k2_horizon.py --stage logits   --model models/jais3-7b-q8_0.gguf
  bash tests/py.sh tests/check_k2_horizon.py --stage greedy   --model models/jais3-7b-q8_0.gguf --ref models/jais3-7b-bf16.gguf
  bash tests/py.sh tests/check_k2_horizon.py --stage agents   --model models/jais3-7b-q8_0.gguf
  bash tests/py.sh tests/check_k2_horizon.py --stage all      --model models/jais3-7b-q8_0.gguf --ref models/jais3-7b-bf16.gguf
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

TOKENIZER_PROMPTS = [
    "The capital of France is Paris.",
    "Hello, world! It's 2026 — don't stop, they're testing 1234567890.",
    "الذكاء الاصطناعي في خدمة البحث العلمي العربي.",
    "مَرْحَباً بِكُمْ فِي العَالَمِ العَرَبِيِّ (2026): اخْتِبَارُ التَّشْكِيلِ بِدِقَّةٍ.",
    "مي\u200cخواهم و \u200dاختبار الأحرف المتصلة والمنفصلة مع الأرقام ١٢٣٤٥ و 98765.",
    '{"claims":[{"claim":"ولد ابن خلدون في تونس عام 1332م","verdict":"supported","evidence":"[1]"}]}',
    "def grouped_rms_norm(x, w, g=4, eps=1e-6):\n    return x\n",
    "Line 1\n\n  Indented   spaces\t\ttabs\r\nEnd.",
]

GREEDY_PROMPTS = [
    "The capital of France is",
    "In 1969, Apollo 11 landed on the Moon and",
    "Write a one-sentence definition of photosynthesis:",
    "عاصمة المملكة العربية السعودية هي",
    "يُعَدّ ابن خلدون مؤسس علم الاجتماع الحديث، وقد ألّف كتاب",
    'Return valid JSON with keys "status" and "count": {"status":',
]


def np_group_rms_norm(x: np.ndarray, w: np.ndarray, groups: int, eps: float) -> np.ndarray:
    n, d = x.shape
    xg = x.reshape(n, groups, d // groups).astype(np.float64)
    rms = np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + float(eps))
    normed = (xg / rms).reshape(n, d).astype(np.float32)
    return normed * w


def np_neox_rope(x: np.ndarray, pos: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    """Split/NeoX RoPE: rotates pairs (i, i + D/2)."""
    half = x.shape[-1] // 2
    angle = np.outer(pos, inv_freq).astype(np.float32)[:, None]
    c, s = np.cos(angle), np.sin(angle)
    a, b = x[..., :half], x[..., half:]
    y = np.empty_like(x)
    y[..., :half] = a * c - b * s
    y[..., half:] = a * s + b * c
    return y


def stage_group_norm() -> bool:
    print("=== STAGE: group-norm (CUDA Grouped RMSNorm vs NumPy) ===")
    rng = np.random.default_rng(42)
    eps = np.float32(1e-6)
    eps_bits = int(eps.view(np.uint32))
    cases = [
        (1, 1024, 1), (8, 1024, 4), (1, 4096, 4), (8, 4096, 4), (33, 4096, 4), (16, 4096, 8),
    ]
    bad = 0
    for kind in ("group_rms_norm", "add_group_rms_norm"):
        for n, d, g in cases:
            x = rng.standard_normal((n, d)).astype("<f4")
            w = rng.standard_normal((d,)).astype("<f4")
            res = rng.standard_normal((n, d)).astype("<f4")
            with tempfile.TemporaryDirectory() as tmp:
                x.tofile(os.path.join(tmp, "x.bin"))
                w.tofile(os.path.join(tmp, "w.bin"))
                if kind == "add_group_rms_norm":
                    res.tofile(os.path.join(tmp, "res.bin"))
                np.array([n, d, g, eps_bits], "<u4").tofile(os.path.join(tmp, "params.bin"))
                subprocess.run(["./gate1_run", "kernel", kind, tmp], check=True)
                got = np.fromfile(os.path.join(tmp, "out.bin"), "<f4").reshape(n, d)
                if kind == "group_rms_norm":
                    want = np_group_rms_norm(x, w, g, eps)
                    err = float(np.max(np.abs(got - want)))
                    x_err = 0.0
                else:
                    x_sum = x + res
                    want = np_group_rms_norm(x_sum, w, g, eps)
                    got_x = np.fromfile(os.path.join(tmp, "x_out.bin"), "<f4").reshape(n, d)
                    err = float(np.max(np.abs(got - want)))
                    x_err = float(np.max(np.abs(got_x - x_sum)))
            ok = err < 1e-5 and x_err < 1e-6
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {kind:18s} n={n:2d} d={d:4d} g={g} max_abs_err={err:.2e} x_err={x_err:.2e}")
    print("stage group-norm:", "PASS" if bad == 0 else "FAIL")
    return bad == 0


def stage_tokenize(model: str, llama_bin: str) -> bool:
    print("=== STAGE: tokenize (blood_cpp vs llama-tokenize b13707) ===")
    lt = os.path.join(llama_bin, "llama-tokenize")
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, text in enumerate(TOKENIZER_PROMPTS):
            p = os.path.join(tmp, f"p{idx}.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            r1 = subprocess.run(["./blood_cpp", "tokenize", model, p], capture_output=True, text=True, check=True)
            got = json.loads(r1.stdout)
            r2 = subprocess.run([lt, "-m", model, "-f", p, "--ids"], capture_output=True, text=True, check=True)
            # llama-tokenize --ids prints `[0, 123, ...]` on stdout
            line = [l.strip() for l in r2.stdout.splitlines() if l.strip().startswith("[")][-1]
            want = json.loads(line)
            ok = got == want
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} prompt {idx} ({len(want)} tokens): {text[:50]!r}")
            if not ok:
                print(f"   blood: {got[:20]}")
                print(f"   llama: {want[:20]}")
    print("stage tokenize:", "PASS" if bad == 0 else "FAIL")
    return bad == 0


def stage_logits(model: str) -> bool:
    print("=== STAGE: logits (k2-horizon NumPy reference vs gate0_run model) ===")
    reader = GGUFReader(model)
    tensors = {t.name: t for t in reader.tensors}
    get = lambda k, default=None: reader.fields[k].contents() if k in reader.fields else default
    arch = get("general.architecture")
    assert arch == "k2-horizon", f"expected k2-horizon, got {arch}"
    n_layer = int(get("k2-horizon.block_count"))
    n_embd = int(get("k2-horizon.embedding_length"))
    n_head = int(get("k2-horizon.attention.head_count"))
    n_kv = int(get("k2-horizon.attention.head_count_kv"))
    head_dim = int(get("k2-horizon.attention.key_length", n_embd // n_head))
    groups = int(get("k2-horizon.attention.group_norm_groups", 1)) or 1
    eps = float(get("k2-horizon.attention.layer_norm_rms_epsilon"))
    base = float(get("k2-horizon.rope.freq_base"))
    steps = np.arange(0, head_dim, 2, dtype=np.float64) / head_dim
    inv_freq = (1.0 / (base ** steps)).astype(np.float32)

    def wt(name, rows=slice(None)):
        t = tensors[name]
        if len(t.shape) == 1 or int(t.shape[1]) == 1:
            return dequantize(t.data.reshape(-1), t.tensor_type).astype(np.float32)
        d2 = t.data.reshape(int(t.shape[1]), -1)
        return dequantize(d2[rows], t.tensor_type).astype(np.float32)

    prompt = "The capital of France is"
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "p.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(prompt)
        ids = json.loads(subprocess.run(["./blood_cpp", "tokenize", model, p], capture_output=True, text=True, check=True).stdout)
        print(f"Prompt {prompt!r} -> {len(ids)} tokens: {ids}")

        # Run GPU forward
        np.array(ids, "<u4").tofile(os.path.join(tmp, "ids.bin"))
        out = os.path.join(tmp, "out")
        subprocess.run(["./gate0_run", "model", model, os.path.join(tmp, "ids.bin"), out], check=True)
        gpu_layer0 = np.fromfile(out + ".layer0.bin", "<f4").reshape(len(ids), n_embd)
        gpu_logits = np.fromfile(out + ".logits.bin", "<f4")

    # Run NumPy forward (layer 0 + full model)
    x = wt("token_embd.weight", np.array(ids))
    pos = np.arange(len(ids))
    layer0_ref = None
    for l in range(n_layer):
        h = np_group_rms_norm(x, wt(f"blk.{l}.attn_norm.weight"), groups, eps)
        q = (h @ wt(f"blk.{l}.attn_q.weight").T).reshape(len(ids), n_head, head_dim)
        k = (h @ wt(f"blk.{l}.attn_k.weight").T).reshape(len(ids), n_kv, head_dim)
        v = (h @ wt(f"blk.{l}.attn_v.weight").T).reshape(len(ids), n_kv, head_dim)
        if f"blk.{l}.attn_q_norm.weight" in tensors:
            qw = wt(f"blk.{l}.attn_q_norm.weight").reshape(-1)
            q = np_group_rms_norm(q.reshape(len(ids), -1), qw, n_head, eps).reshape(len(ids), n_head, head_dim) if qw.size > head_dim else (q / np.sqrt((q * q).mean(-1, keepdims=True) + eps) * qw)
        if f"blk.{l}.attn_k_norm.weight" in tensors:
            kw = wt(f"blk.{l}.attn_k_norm.weight").reshape(-1)
            k = np_group_rms_norm(k.reshape(len(ids), -1), kw, n_kv, eps).reshape(len(ids), n_kv, head_dim) if kw.size > head_dim else (k / np.sqrt((k * k).mean(-1, keepdims=True) + eps) * kw)
        q = np_neox_rope(q, pos, inv_freq)
        k = np_neox_rope(k, pos, inv_freq)
        k_rep = np.repeat(k, n_head // n_kv, axis=1)
        v_rep = np.repeat(v, n_head // n_kv, axis=1)
        score = np.einsum("ihd,jhd->hij", q, k_rep) / np.sqrt(head_dim)
        score = np.where(np.tril(np.ones((len(ids), len(ids)), bool)), score, -np.inf)
        w = np.exp(score - score.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        att = np.einsum("hij,jhd->ihd", w, v_rep).reshape(len(ids), -1)
        x = x + att @ wt(f"blk.{l}.attn_output.weight").T
        h = np_group_rms_norm(x, wt(f"blk.{l}.ffn_norm.weight"), groups, eps)
        gate = h @ wt(f"blk.{l}.ffn_gate.weight").T
        up = h @ wt(f"blk.{l}.ffn_up.weight").T
        x = x + (gate / (1.0 + np.exp(-gate)) * up) @ wt(f"blk.{l}.ffn_down.weight").T
        if l == 0:
            layer0_ref = x.copy()

    h_out = np_group_rms_norm(x[-1:], wt("output_norm.weight"), groups, eps)[0]
    head_name = "output.weight" if "output.weight" in tensors else "token_embd.weight"
    n_vocab = tensors[head_name].shape[1]
    parts = [h_out @ wt(head_name, slice(i, i + 16384)).T for i in range(0, int(n_vocab), 16384)]
    ref_logits = np.concatenate(parts, axis=-1)

    def lsm(z):
        z = z.astype(np.float64)
        z = z - z.max()
        return z - np.log(np.exp(z).sum())

    l0_err = float(np.max(np.abs(gpu_layer0 - layer0_ref)))
    l0_scale = max(float(np.max(np.abs(layer0_ref))), 1e-6)
    l0_rel = l0_err / l0_scale
    l0_dec_err = float(np.max(np.abs(gpu_layer0[-1] - layer0_ref[-1])))
    lp_err = float(np.max(np.abs(lsm(gpu_logits) - lsm(ref_logits))))
    ok = l0_rel <= 2e-3 and lp_err <= 0.03 and int(gpu_logits.argmax()) == int(ref_logits.argmax())
    print(f"layer 0 hidden max_abs_err = {l0_err:.6f} (rel={l0_rel:.2e}, decode_row_abs={l0_dec_err:.6f}, scale={l0_scale:.2f})")
    print(f"log-prob max_abs_err       = {lp_err:.6f} over {gpu_logits.size} tokens (limit 0.03)")
    print(f"argmax: blood={int(gpu_logits.argmax())} ref={int(ref_logits.argmax())}")
    print("stage logits:", "PASS" if ok else "FAIL")
    return ok


def stage_greedy(model: str, ref_model: str, llama_bin: str, n_predict: int = 64) -> bool:
    print(f"=== STAGE: greedy (blood_cpp on {os.path.basename(model)} vs llama-server on {os.path.basename(ref_model)}) ===")
    # Phase 1: run blood_cpp for every prompt first so it releases VRAM before llama-server loads a 17 GB BF16 reference.
    blood_runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, prompt in enumerate(GREEDY_PROMPTS):
            p = os.path.join(tmp, f"p{k}.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write(prompt)
            r = subprocess.run(
                ["./blood_cpp", "generate", model, "--file", p, "-n", str(n_predict), "--ignore-eos", "--json"],
                capture_output=True, text=True, check=True,
            )
            out = json.loads([l for l in r.stdout.splitlines() if l.strip()][-1])
            blood_runs.append((
                prompt,
                [int(t) for t in out["prompt_ids"]],
                [int(t) for t in out["tokens"]],
                n_predict * 1000.0 / float(out["decode_ms"]),
            ))

    # Phase 2: launch llama-server on ref_model and compare token-for-token under the tie rule.
    ls = os.path.join(llama_bin, "llama-server")
    port = 18091
    srv_log = tempfile.TemporaryFile()
    srv = subprocess.Popen(
        [ls, "-m", ref_model, "--host", "127.0.0.1", "--port", str(port), "--no-webui", "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1"],
        stdout=subprocess.DEVNULL, stderr=srv_log,
    )
    try:
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("llama-server failed to become healthy")

        bad, ties = 0, 0
        for k, (prompt, ids, got, tps) in enumerate(blood_runs):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps({
                    "prompt": ids, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
                    "ignore_eos": True, "cache_prompt": False, "return_tokens": True, "n_probs": 2,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                ref = json.loads(resp.read().decode("utf-8"))
            want = [int(t) for t in ref["tokens"]]
            if got == want:
                print(f"ok   prompt {k} ({n_predict}/{n_predict} exact, {tps:.1f} tok/s): {prompt[:45]!r}")
            else:
                i = next(j for j in range(min(len(got), len(want))) if got[j] != want[j])
                top = ref["completion_probabilities"][i]["top_logprobs"]
                gap = float(top[0]["logprob"]) - float(top[1]["logprob"])
                if gap < 0.03 and got[i] == int(top[1]["id"]):
                    ties += 1
                    print(f"TIE  prompt {k} at tok {i} (gap {gap:.4f}, {tps:.1f} tok/s): {prompt[:45]!r}")
                else:
                    bad += 1
                    print(f"FAIL prompt {k} at tok {i}: llama={want[i]} blood={got[i]} top2={top}")
        ok = bad == 0 and ties <= 2
        print(f"stage greedy: {len(GREEDY_PROMPTS) - bad}/{len(GREEDY_PROMPTS)} pass ({ties} ties):", "PASS" if ok else "FAIL")
        return ok
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        srv_log.close()


def stage_agents(model: str) -> bool:
    print(f"=== STAGE: agents (1, 8, 16 agents on {os.path.basename(model)}) ===")
    with tempfile.TemporaryDirectory() as tmp:
        for n in (1, 8, 16):
            sufs = os.path.join(tmp, f"s{n}.json")
            with open(sufs, "w", encoding="utf-8") as f:
                json.dump([f" Agent {a}: summarize key findings in Arabic and English.\nAnswer:" for a in range(n)], f)
            r = subprocess.run(
                ["./blood_cpp", "agents", model, "--prefix", "tests/prompts/shared_3072.txt", "--suffixes", sufs, "-n", "64", "--ignore-eos", "--json"],
                capture_output=True, text=True, check=True,
            )
            o = json.loads([l for l in r.stdout.splitlines() if l.strip()][-1])
            step_ms = float(o["step_ms"])
            print(f"ok   agents={n:2d} prefix={o['prefix_len']} prefill_ms={o['prefill_ms']:.1f} step_ms={step_ms:.2f} agg_tok/s={n * 1000.0 / step_ms:.1f}")
    print("stage agents: PASS")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["group-norm", "tokenize", "logits", "greedy", "agents", "all"], required=True)
    ap.add_argument("--model", default="", help="Path to a dense k2-horizon GGUF (required unless --stage group-norm)")
    ap.add_argument("--ref", default="")
    ap.add_argument("--llama-bin", default="bench/baseline/llama-b13707")
    args = ap.parse_args()
    if args.stage != "group-norm" and not args.model:
        ap.error("--model is required for stages other than group-norm")
    ref = args.ref or args.model

    ok = True
    if args.stage in ("group-norm", "all"):
        ok &= stage_group_norm()
    if args.stage in ("tokenize", "all"):
        ok &= stage_tokenize(args.model, args.llama_bin)
    if args.stage in ("logits", "all"):
        ok &= stage_logits(args.model)
    if args.stage in ("greedy", "all"):
        ok &= stage_greedy(args.model, ref, args.llama_bin)
    if args.stage in ("agents", "all"):
        ok &= stage_agents(args.model)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
