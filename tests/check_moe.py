"""MoE router check, without a model or a GPU. Usage (from the repo root): check_moe.py

`gate1_run moe-route K DIR` runs `moe_route` on random and hand-made router logits. The reference is the
definition Mixtral uses: a softmax over all experts, then the K largest shares, scaled to sum to 1. The experts
must be equal, in order, with ties toward the lower ID, and each share must agree within 1e-6.
Then inputs the router must refuse, with exit code 1, the right message, and no output file.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import array
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

TOL = 1e-6
FLT_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
# (experts, experts per token): Mixtral, Qwen3 MoE, both sides of the switch between sort and heap in `top`, and limits.
SHAPES = [(8, 2), (128, 8), (9, 2), (16, 4), (17, 4), (64, 64), (4, 1), (1, 1)]
PER_SHAPE = 24


def ref_route(logits, k):
    best = max(logits)
    e = [math.exp(x - best) for x in logits]
    total = math.fsum(e)
    # By logit, not by share: two shares can both round to 0.
    ids = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:k]
    kept = math.fsum(e[i] / total for i in ids)
    return ids, [e[i] / total / kept for i in ids]


def route(d, logits, k):
    """Runs moe-route in the new directory d; returns (exit code, stderr, experts, shares)."""
    os.makedirs(d)
    with open(os.path.join(d, "logits.bin"), "wb") as f:
        f.write(struct.pack(f"<{len(logits)}f", *logits))
    r = subprocess.run(["./gate1_run", "moe-route", str(k), d], capture_output=True, text=True, timeout=60)
    out = os.path.join(d, "dist.bin")
    raw = open(out, "rb").read() if os.path.exists(out) else b""
    pairs = list(struct.iter_unpack("<If", raw))
    return r.returncode, r.stderr.strip(), [p[0] for p in pairs], [p[1] for p in pairs]


def random_logits(rng, n, i):
    if i % 3 == 0:
        x = [rng.randint(-3, 3) * 0.5 for _ in range(n)]  # many ties
    elif i % 3 == 1:
        x = [rng.gauss(0, 3) for _ in range(n)]
    else:
        x = [rng.uniform(-500, 500) for _ in range(n)]  # shares that round to 0
    return list(array.array("f", x))


def main():
    rng = random.Random(20261228)
    cases = [(random_logits(rng, n, i), k) for n, k in SHAPES for i in range(PER_SHAPE)]
    cases += [([1.25] * 128, 8), ([-0.0, 0.0, -0.0], 2), ([-FLT_MAX, FLT_MAX, 0.0, FLT_MAX], 3)]
    bad, worst, ties = 0, 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for c, (logits, k) in enumerate(cases):
            ties += len(set(logits)) < len(logits)
            rc, err, ids, ps = route(os.path.join(tmp, f"c{c}"), logits, k)
            rids, rps = ref_route(logits, k)
            if rc != 0:
                why = f"exit {rc}: {err}"
            elif ids != rids:
                why = f"experts {ids}, reference {rids}"
            else:
                off = max(abs(a - b) for a, b in zip(ps, rps))
                worst = max(worst, off)
                why = "" if off <= TOL else f"a share differs by {off:.2e}"
            if why:
                print(f"FAIL case {c} ({k} of {len(logits)}): {why}")
                bad += 1
        print(f"{len(cases) - bad}/{len(cases)} cases match the reference ({ties} have equal logits), largest difference {worst:.1e}")
        refuse = [
            ([1.0, 2.0], 0, "cannot pick 0 of 2 experts"),
            ([1.0, 2.0], 3, "cannot pick 3 of 2 experts"),
            ([], 1, "cannot pick 1 of 0 experts"),
            ([1.0, 2.0], 2**32 + 1, "moe-route wants a number of experts"),
            ([1.0, 2.0], -1, "moe-route wants a number of experts"),
            ([1.0, math.nan], 1, "logit of expert 1 is not finite"),
            ([math.inf, 1.0], 1, "logit of expert 0 is not finite"),
            ([1.0, 2.0, -math.inf], 1, "logit of expert 2 is not finite"),
        ]
        refused = 0
        for c, (logits, k, want) in enumerate(refuse):
            d = os.path.join(tmp, f"r{c}")
            rc, err, _, _ = route(d, logits, k)
            if rc == 1 and want in err and not os.path.exists(os.path.join(d, "dist.bin")):
                refused += 1
            else:
                print(f"FAIL refuse case {c} ({k} of {logits}): exit {rc}, '{err}', want '{want}'")
        print(f"{refused}/{len(refuse)} bad inputs are refused")
    ok = bad == 0 and refused == len(refuse)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
