"""The Q4_0 prefill cases of kernel_cases_v2.py through one pipeline: python3 tests/kernel_cases_cuda.py

Runs `gate1_run kernel mm-pre-q4_0`, which opens only `mul_mm_pre_q4_0`, so it works on CUDA before the
other kernels are ported. It also runs on a Mac, where it checks the Metal kernel. Same inputs, reference,
and 1e-3 limit as kernel_cases_v2.py: rows 1, 65, 512 x output counts 96, 130, 1024, over all 7 widths.
On CUDA it also checks that a decode row gives the same bits alone, among 8 rows, and among 16, so an agent
says the same alone and in company. The 8-row kernels of Q4_0 and Q4_1 add in another order and are left out.
The same goes for attention over a shared prefix and a private tail, for every shape in kernel_cases_attn.py.
Any failure exits nonzero. The last line is PASS or FAIL.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

from kernel_cases_attn import SHAPES
from kernel_cases_v2 import G, HIGH, OFFSET, TOL, TYPES, WIDTHS, halves_like, make_weight, rng, run_case, run_dir, self_test

Q4_0 = 2


def decode(t, weight, x, n_out):
    n, n_in = x.shape
    with tempfile.TemporaryDirectory() as d:
        np.concatenate([np.zeros(OFFSET, np.uint8), weight.ravel()]).tofile(os.path.join(d, "weight.bin"))
        x.tofile(os.path.join(d, "x.bin"))
        np.array([n, 24, 8, 128, OFFSET, t, n_in, n_out, weight.shape[1], n], "<u4").tofile(os.path.join(d, "params.bin"))
        subprocess.run(["./gate1_run", "kernel", "mul_mm_dec", d], check=True, timeout=120)
        return np.fromfile(os.path.join(d, "out.bin"), "<u4").reshape(n, n_out)


def attend(r, d, q, kv, tails, lens):
    b, cap = len(q), kv[0].shape[1]
    stride = 2 * G * tails[0].shape[3] * d  # two layers, the second bound
    return run_dir(["./gate0_run", "kernel", "attn_tail"], [b, G * r, G, d, cap, cap, tails[0].shape[3], stride, stride, 0],
                   {"q.bin": q, "k.bin": kv[0], "v.bin": kv[1], "tk.bin": tails[0], "tv.bin": tails[1], "tail_len.bin": lens},
                   {"out.bin": "<f4"})[0].view("<u4").reshape(b, -1)


def same_bits_attention():
    bad = 0
    for r, d in SHAPES:
        q, kv = rng.standard_normal((16, G * r, d)).astype("<f4"), [halves_like(G, 1025, d) for _ in range(2)]
        tails, lens = [halves_like(16, 2, G, 128, d) for _ in range(2)], np.arange(5, 101, 6, "<u4")
        def rows(s):
            return attend(r, d, q[s], kv, [t[s] for t in tails], lens[s])
        all16 = rows(slice(16))
        ok = np.array_equal(rows(slice(8)), all16[:8]) and all(np.array_equal(rows(slice(i, i + 1))[0], all16[i]) for i in (0, 7, 15))
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} same bits for 1, 8, and 16 agents: attention R={r} D={d}")
    return bad


def same_bits():
    """The number of failures. The outputs are compared as integers."""
    bad = 0
    for t, (name, _, _) in TYPES.items():
        for n_in in (2560, 4096, 9728):
            weight, x = make_weight(t, n_in, 96), rng.standard_normal((16, n_in)).astype("<f4")
            all16 = decode(t, weight, x, 96)
            ok = all(np.array_equal(decode(t, weight, x[i:i + 1], 96)[0], all16[i]) for i in (0, 7, 15))
            if name not in ("Q4_0", "Q4_1"):
                ok = ok and np.array_equal(decode(t, weight, x[:8], 96), all16[:8])
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} same bits for 1, 8, and 16 rows: {name} in={n_in}")
    return bad


def main():
    self_test()
    # kernel_cases_v2.py takes the widths in turn over all types, so each type starts at its own offset.
    k = 9 * list(TYPES).index(Q4_0)
    bad, worst, total = 0, 0.0, 0
    for n in (1, 65, 512):
        for n_out in (96, 130, 1024):
            n_in = WIDTHS[k % len(WIDTHS)]
            k += 1
            total += 1
            label = f"mul_mm_pre Q4_0 in={n_in:5} out={n_out:4} n={n:3}"
            try:
                err = run_case("mm-pre-q4_0", Q4_0, n_in, n_out, n)
            except Exception as ex:
                print(f"FAIL {label}: {ex}")
                bad += 1
                continue
            bad += not err <= TOL
            worst = max(worst, err)
            print(f"{'ok  ' if err <= TOL else 'FAIL'} {label} rel_err={err:.2e}{' HIGH' if err > HIGH else ''}")
    wrong = 0 if sys.platform == "darwin" else same_bits() + same_bits_attention()
    ok = bad == 0 and wrong == 0 and total == 9
    print(f"kernel_cases_cuda: {total - bad}/{total} cases, worst {worst:.2e}:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
