"""The attention kernels of Muse Glimmer: python3 tests/kernel_cases_window.py

16 query heads per KV head at head size 128, over all tokens and over sliding windows. Same inputs, reference, and limit
(largest absolute error 1e-3) as kernel_cases_attn.py. A token sees itself and the window - 1 tokens before it. What lies
before the window holds 100 in half of the cases, so reading it shows. CUDA only.

  decode (prefix, tail, and merge) with 1, 8, and 16 rows, prefixes of 0, 1, 257, and 1025 tokens, and tails of 1 to 301
  prefill of 1, 8, 33, and 512 rows after 0 and 512 tokens
  windows: none, 1, 20, 256, 700, and 2048

It also checks that an agent gets the same bits alone, among 8, and among 16. Any failure exits nonzero. The last line is
PASS or FAIL.
"""
import sys

import numpy as np

import kernel_cases_v2 as kc
from kernel_cases_v2 import G, TOL, abs_err, attend, halves_like, rng, run_dir

R, D, H = 16, 128, G * 16
WINDOWS = (0, 1, 20, 256, 700, 2048)


def decode(window, b, prefix):
    cap, tail_cap = 1100, 320
    tails = np.array([[300, 1, 7, 64, 3, 100, 255, 50][a % 8] + a // 8 for a in range(b)], "<u4")
    q = rng.standard_normal((b, H, D)).astype("<f4")
    k, v = halves_like(G, cap, D), halves_like(G, cap, D)
    k[:, prefix:], v[:, prefix:] = 100, 100
    # No row sees the tokens before the window of the shortest tail.
    hidden = max(0, prefix + int(tails.min()) - window) if window else 0
    k[:, :min(hidden, prefix)], v[:, :min(hidden, prefix)] = 100, 100
    tk, tv = (np.full((b, 2, G, tail_cap, D), 100, "<f2") for _ in range(2))
    ref = np.zeros((b, H, D))
    for a, t in enumerate(int(x) for x in tails):
        tk[a, 1, :, :t], tv[a, 1, :, :t] = halves_like(G, t, D), halves_like(G, t, D)
        both = [np.concatenate([p[:, :prefix], x[a, 1, :, :t]], 1) for p, x in ((k, tk), (v, tv))]
        ref[a] = attend(q[a], *(x[:, -window:] if window else x for x in both))

    def run(s):
        n, stride = len(tails[s]), 2 * G * tail_cap * D
        return run_dir(["./gate0_run", "kernel", "attn_tail"], [n, H, G, D, prefix, cap, tail_cap, stride, stride, 0, window],
                       {"q.bin": q[s], "k.bin": k, "v.bin": v, "tk.bin": tk[s], "tv.bin": tv[s], "tail_len.bin": tails[s]},
                       {"out.bin": "<f4"})[0].reshape(n, -1)
    got = run(slice(b))
    if b == 16 and prefix == 1025:
        for s in (slice(0, 8), slice(3, 4), slice(15, 16)):
            if not np.array_equal(run(s).view("<u4"), got[s].view("<u4")):
                raise ValueError(f"other bits for agents {s.start} to {s.stop - 1} than among 16")
    return abs_err(got.ravel(), ref)


def prefill(window, n, pos0):
    cap = 1024
    q, k, v = rng.standard_normal((n, H, D)).astype("<f4"), halves_like(G, cap, D), halves_like(G, cap, D)
    k[:, pos0 + n:], v[:, pos0 + n:] = 100, 100
    hidden = max(0, pos0 + 1 - window) if window else 0
    k[:, :hidden], v[:, :hidden] = 100, 100
    first = [max(0, pos0 + i + 1 - window) if window else 0 for i in range(n)]
    ref = np.stack([attend(q[i], k[:, first[i]:pos0 + i + 1], v[:, first[i]:pos0 + i + 1]) for i in range(n)])
    got, = run_dir(["./gate0_run", "kernel", "attn_prefill"], [1, H, G, D, n, pos0, cap, window],
                   {"q.bin": q, "k.bin": k, "v.bin": v}, {"out.bin": "<f4"})
    return abs_err(got, ref)


def main():
    kc.D = D  # attend reads the head size from its module
    todo = [(f"decode window={w:4} rows={b:2} prefix={p}", decode, (w, b, p)) for w in WINDOWS for b in (1, 8, 16) for p in (0, 1, 257, 1025)]
    todo += [(f"prefill window={w:4} n={n} pos0={p}", prefill, (w, n, p)) for w in WINDOWS for n in (1, 8, 33, 512) for p in (0, 512)]
    bad, top = 0, 0.0
    for label, f, args in todo:
        try:
            err = f(*args)
        except Exception as ex:
            print(f"FAIL {label}: {ex}")
            bad += 1
            continue
        bad += not err <= TOL
        top = max(top, err)
        print(f"{'ok  ' if err <= TOL else 'FAIL'} {label} abs_err={err:.2e}")
    ok = bad == 0 and len(todo) == 120
    print(f"kernel_cases_window: {len(todo) - bad}/{len(todo)} cases, worst {top:.2e}:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
