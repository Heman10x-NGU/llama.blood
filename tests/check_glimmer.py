"""The whole graph of Muse Glimmer on a small made-up model: python3 tests/check_glimmer.py

Writes a GGUF file of 5 layers (the 4th sees all tokens and has no rotation, the others see 24) with random weights, runs `gate0_run model` on
it, and compares with the NumPy forward pass below, which follows src/models/muse-glimmer.cpp of llama.cpp. 2, 30, and
700 tokens, with F16 and with Q4_0 weights. Limits: layer 0 within 1e-3 of its largest value, as for a kernel, and
log-probabilities within 0.03, as in check_logits.py. Then four changes to the reference (no window, no gate, no post
norms, rotation in every layer) must each be seen. CUDA only, and no download. The last line is PASS or FAIL.
"""
import os
import subprocess
import sys
import tempfile

import gguf
import numpy as np
from gguf.quants import dequantize, quantize

from check_logits import LOGPROB_TOL, log_softmax
from kernel_cases_v2 import TOL
from ref_numpy import rms_norm, rope

E, F, H, G, D, V, LAYERS, WINDOW = 256, 512, 32, 2, 128, 1024, 5, 24
SCALE, CAP, EPS = 0.196, 20.0, 1e-5
GLOBAL = [l % 4 == 3 for l in range(LAYERS)]


def write(path, kind, rng):
    """The weights as the GPU sees them, by name."""
    w, out = gguf.GGUFWriter(path, "muse-glimmer"), {}
    w.add_block_count(LAYERS)
    w.add_context_length(4096)
    w.add_embedding_length(E)
    w.add_feed_forward_length(F)
    w.add_head_count(H)
    w.add_head_count_kv(G)
    w.add_key_length(D)
    w.add_value_length(D)
    w.add_layer_norm_rms_eps(EPS)
    w.add_rope_freq_base(500000.0)
    w.add_sliding_window(WINDOW)
    w.add_array("muse-glimmer.attention.sliding_window_pattern", [not g for g in GLOBAL])
    w.add_float32("muse-glimmer.logit_scale", SCALE)
    w.add_float32("muse-glimmer.final_logit_softcapping", CAP)
    w.add_bos_token_id(0)
    w.add_eos_token_id(1)

    def matrix(name, n_out, n_in, size=1.0):
        x = (rng.standard_normal((n_out, n_in)) * size / np.sqrt(n_in)).astype(np.float32)
        raw = quantize(x, kind)
        out[name] = dequantize(raw, kind).astype(np.float64)
        w.add_tensor(name + ".weight", raw, raw_dtype=kind)

    def vector(name, n):
        out[name] = rng.uniform(0.5, 1.5, n).astype(np.float32)
        w.add_tensor(name + ".weight", out[name])
    matrix("token_embd", V, E)
    matrix("output", V, E, 12.0)
    vector("output_norm", E)
    for l in range(LAYERS):
        p = f"blk.{l}."
        for name, n in (("attn_norm", E), ("attn_q_norm", D), ("attn_k_norm", D), ("post_attention_norm", E), ("ffn_norm", E), ("post_ffw_norm", E)):
            vector(p + name, n)
        for name, n_out, n_in in (("attn_q", H * D, E), ("attn_k", G * D, E), ("attn_v", G * D, E), ("attn_gate", H * D, E),
                                  ("attn_output", E, H * D), ("ffn_gate", F, E), ("ffn_up", F, E), ("ffn_down", E, F)):
            matrix(p + name, n_out, n_in)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward(m, ids, leave_out=""):
    """The state after layer 0 and the logits of the last token."""
    n, pos = len(ids), np.arange(len(ids))
    inv_freq = 1.0 / 500000.0 ** (np.arange(0, D, 2) / D)
    x, first = rms_norm(m["token_embd"][ids], 1.0, EPS), None
    post = (lambda h, w: h) if leave_out == "post norms" else (lambda h, w: rms_norm(h, w, 1e-8))
    for l in range(LAYERS):
        w = lambda s: m[f"blk.{l}.{s}"]
        h = rms_norm(x, w("attn_norm"), EPS)
        freq = inv_freq * (not GLOBAL[l] or leave_out == "layer without rotation")
        q = rope(rms_norm((h @ w("attn_q").T).reshape(n, H, D), w("attn_q_norm"), EPS), pos, freq)
        k = rope(rms_norm((h @ w("attn_k").T).reshape(n, G, D), w("attn_k_norm"), EPS), pos, freq)
        v = (h @ w("attn_v").T).reshape(n, G, D)
        k, v = (np.repeat(t, H // G, axis=1) for t in (k, v))
        ago = pos[:, None] - pos[None]
        seen = (ago >= 0) & (ago < (n if GLOBAL[l] or leave_out == "window" else WINDOW))
        s = np.where(seen, np.einsum("ihd,jhd->hij", q, k) / np.sqrt(D), -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        a = np.einsum("hij,jhd->ihd", s / s.sum(-1, keepdims=True), v).reshape(n, -1)
        if leave_out != "gate":
            a = a * sigmoid(h @ w("attn_gate").T)
        x = x + post(a @ w("attn_output").T, w("post_attention_norm"))
        h = rms_norm(x, w("ffn_norm"), EPS)
        g = h @ w("ffn_gate").T
        x = x + post((g * sigmoid(g) * (h @ w("ffn_up").T)) @ w("ffn_down").T, w("post_ffw_norm"))
        first = x if l == 0 else first
    z = m["output"] @ rms_norm(x[-1], m["output_norm"], EPS) * SCALE
    return first, CAP * np.tanh(z / CAP)


def main():
    rng, bad = np.random.default_rng(7), 0
    with tempfile.TemporaryDirectory() as tmp:
        for kind in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.Q4_0):
            path = os.path.join(tmp, f"{kind.name}.gguf")
            m = write(path, kind, rng)
            for n in (2, 30, 700):
                ids = rng.integers(0, V, n)
                ids.astype("<u4").tofile(os.path.join(tmp, "ids.bin"))
                subprocess.run(["./gate0_run", "model", path, os.path.join(tmp, "ids.bin"), os.path.join(tmp, "out")], check=True, timeout=120)
                h = np.fromfile(os.path.join(tmp, "out.layer0.bin"), "<f4").reshape(n, E)
                z = np.fromfile(os.path.join(tmp, "out.logits.bin"), "<f4")

                def errors(leave_out=""):
                    first, logits = forward(m, ids, leave_out)
                    return np.abs(h - first).max() / np.abs(first).max(), np.abs(log_softmax(z) - log_softmax(logits)).max(), np.abs(z - logits).max()
                e = errors()
                ok = np.isfinite(z).all() and e[0] <= TOL and e[1] <= LOGPROB_TOL
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {kind.name:4} {n:3} tokens: layer 0 {e[0]:.1e}, log-probabilities {e[1]:.1e}, logits {e[2]:.1e}, largest logit {np.abs(z).max():.1f}")
            for what in ("window", "gate", "post norms", "layer without rotation"):
                e = errors(what)
                ok = e[1] > 3 * LOGPROB_TOL
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {kind.name:4} {n:3} tokens: a reference without its {what} differs by {e[1]:.1e}")
    print("check_glimmer:", "PASS" if bad == 0 else "FAIL")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
