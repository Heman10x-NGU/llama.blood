"""Weight kernel checks for every supported type: bash tests/py.sh tests/kernel_cases_v2.py

Weights are random block bytes, so every bit of every scale and code is used. The reference is the
`gguf` package's dequantization times X in f64. The relative error is the largest absolute error over
the largest absolute reference value. A case fails when gate1_run fails, when the output has the wrong
size, when any input, reference, output, or error is NaN or infinite, or when the relative error is
above 1e-3. Expect about 1e-6; above 1e-5 points to a bug, so those cases are marked with "HIGH".

  decode:  7 types x 6 widths x rows 1, 8, 16
  prefill: 7 types x rows 1, 65, 512 x output counts 96, 130, 1024, with the widths taken in turn
  embed:   6 types, random token IDs plus the first and the last row

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import GGMLQuantizationType, quants

TOL = 1e-3
HIGH = 1e-5
OFFSET = 64  # a nonzero, 32-byte aligned weight offset, like a real file has
WIDTHS = (1024, 2560, 3840, 4096, 5376, 9728)
# ggml type: name, bytes per block, weights per block
TYPES = {1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 8: ("Q8_0", 34, 32),
         12: ("Q4_K", 144, 256), 14: ("Q6_K", 210, 256), 30: ("BF16", 2, 1)}
rng = np.random.default_rng(1)


def halves(n, scale):
    """n random halves with size 0.2 to 1 times scale and a random sign, as bytes [n, 2]."""
    v = rng.uniform(0.2, 1, n) * scale * rng.choice([-1, 1], n)
    return v.astype("<f2").view(np.uint8).reshape(n, 2)


def make_weight(t, n_in, n_out):
    """Random weight bytes [n_out, row_bytes]."""
    _, size, per = TYPES[t]
    n = n_in // per * n_out
    if t == 1:
        b = (rng.standard_normal(n) * 0.05).astype("<f2").view(np.uint8)
    elif t == 30:
        b = ((rng.standard_normal(n) * 0.05).astype("<f4").view("<u4") >> 16).astype("<u2").view(np.uint8)
    else:
        b = rng.integers(0, 256, (n, size), dtype=np.uint8)
        if t in (2, 3, 8):
            b[:, :2] = halves(n, 0.01)
        if t == 3:
            b[:, 2:4] = halves(n, 0.05)
        if t == 12:
            b[:, :2], b[:, 2:4] = halves(n, 3e-4), halves(n, 3e-4)
        if t == 14:
            b[:, 208:] = halves(n, 3e-4)
    return b.reshape(n_out, -1)


def rel_err(got, ref):
    """Largest absolute error over largest absolute reference. Raises on NaN or infinity."""
    if got.shape != ref.shape:
        raise ValueError(f"output shape {got.shape}, want {ref.shape}")
    for name, a in (("reference", ref), ("output", got)):
        bad = int((~np.isfinite(a)).sum())
        if bad:
            raise ValueError(f"{bad} non-finite values in the {name}")
    top = float(np.abs(ref).max())
    err = float(np.abs(got.astype(np.float64) - ref).max()) / top if top > 0 else math.nan
    if not math.isfinite(err):
        raise ValueError(f"relative error is {err}")
    return err


def run_case(kernel, t, n_in, n_out, n):
    weight = make_weight(t, n_in, n_out)
    w = quants.dequantize(weight, GGMLQuantizationType(t)).astype(np.float64).reshape(n_out, n_in)
    if kernel == "embed":
        x = rng.integers(0, n_out, n).astype("<u4")
        x[0], x[-1] = 0, n_out - 1
        ref = w[x]
    else:
        x = rng.standard_normal((n, n_in)).astype("<f4")
        ref = x.astype(np.float64) @ w.T
    rows = n if kernel == "mul_mm_dec" else 1
    with tempfile.TemporaryDirectory() as d:  # a fresh directory, so no old out.bin can be read
        np.concatenate([np.full(OFFSET, 0xFF, np.uint8), weight.ravel()]).tofile(os.path.join(d, "weight.bin"))
        x.tofile(os.path.join(d, "x.bin"))
        np.array([rows, 24, 8, 128, OFFSET, t, n_in, n_out, weight.shape[1], n], "<u4").tofile(os.path.join(d, "params.bin"))
        r = subprocess.run(["./gate1_run", "kernel", kernel, d], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise ValueError(f"gate1_run exited {r.returncode}: {r.stderr.strip()[-300:]}")
        got = np.fromfile(os.path.join(d, "out.bin"), "<f4")
    if got.size != ref.size:
        raise ValueError(f"output has {got.size} values, want {ref.size}")
    return rel_err(got.reshape(ref.shape), ref)


def self_test():
    """The comparison must refuse a NaN, an infinity, and a wrong value."""
    ref = np.ones((2, 2))
    for v in (np.nan, np.inf):
        got = np.ones((2, 2), "<f4")
        got[1, 1] = v
        try:
            rel_err(got, ref)
        except ValueError:
            continue
        sys.exit(f"FAIL: rel_err accepted {v}")
    if not rel_err(np.full((2, 2), 1.01), ref) > TOL:
        sys.exit("FAIL: rel_err missed a wrong value")


def main():
    self_test()
    cases = [("mul_mm_dec", t, w, 512, n) for t in TYPES for w in WIDTHS for n in (1, 8, 16)]
    k = 0
    for t in TYPES:
        for n in (1, 65, 512):
            for n_out in (96, 130, 1024):
                cases.append(("mul_mm_pre", t, WIDTHS[k % len(WIDTHS)], n_out, n))
                k += 1
    cases += [("embed", t, 3072, 1000, 37) for t in TYPES if t != 3]
    bad, worst = 0, {}
    for kernel, t, n_in, n_out, n in cases:
        label = f"{kernel} {TYPES[t][0]:4} in={n_in:4} out={n_out:4} n={n:3}"
        try:
            err = run_case(kernel, t, n_in, n_out, n)
        except Exception as ex:
            print(f"FAIL {label}: {ex}")
            bad += 1
            continue
        ok = err <= TOL
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {label} rel_err={err:.2e}{' HIGH' if err > HIGH else ''}")
        if err >= worst.get(kernel, (-1.0, ""))[0]:
            worst[kernel] = (err, label)
    for kernel, (err, label) in worst.items():
        print(f"worst {kernel}: {err:.2e} ({label})")
    ok = bad == 0 and len(cases) == 195 and len(worst) == 3
    print(f"kernel_cases_v2: {len(cases) - bad}/{len(cases)} cases:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
