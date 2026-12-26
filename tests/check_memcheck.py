"""One pass of `compute-sanitizer --tool memcheck` over every CUDA kernel: check_memcheck.py cases | agents MODEL

`cases` runs one case of each kernel instance (see `inner`) and checks the results too. `agents` runs
the CLI on MODEL (a Llama file) with 1, 8, and 16 agents, which adds the kernels that have no case of
their own here, with real offsets. Both first plant a read past the end of a buffer, which must be
reported, so a tool that sees nothing cannot pass.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

import kernel_cases_attn as ka
import kernel_cases_v2 as kc

TOOL = ["compute-sanitizer", "--tool", "memcheck", "--target-processes", "all"]


def inner():
    """The kernel cases. Runs as a child of the sanitizer."""
    todo = [(f"mul_mm_dec {t} n={n}", kc.run_case, ("mul_mm_dec", t, 1024, 64, n)) for t in kc.TYPES for n in (1, 8, 16)]
    todo += [(f"mul_mm_pre {t}", kc.run_case, ("mul_mm_pre", t, 1024, 130, 65)) for t in kc.TYPES]
    todo += [(f"embed {t}", kc.run_case, ("embed", t, 3072, 100, 9)) for t in kc.TYPES if t != 3]
    todo += [(f.__name__, f, (9,)) for f in (kc.rope_q_split, kc.kv_store_split, kc.rms_norm_heads)]
    bad = 0
    for r, d in ka.SHAPES:
        todo += [(f"attn_decode {r} {d} {b}", with_dim, (d, kc.attn_decode, r, b, 700)) for b in (1, 8, 16)]
        todo += [(f"attn_prefill {r} {d}", with_dim, (d, kc.attn_prefill, r, 13, 100))]
    for label, f, args in todo:
        try:
            err = f(*args)
        except Exception as ex:
            err, label = float("nan"), f"{label}: {ex}"
        if not err <= kc.TOL:
            print(f"FAIL {label} err={err}")
            bad += 1
    print(f"{len(todo) - bad}/{len(todo)} cases")
    sys.exit(0 if bad == 0 and len(todo) == 69 else 1)


def with_dim(d, f, *args):
    old, kc.D = kc.D, d
    try:
        return f(*args)
    finally:
        kc.D = old


def fault():
    """An embed whose token lies far past the end of the weights."""
    weight = kc.make_weight(1, 256, 4)
    with tempfile.TemporaryDirectory() as d:
        weight.tofile(os.path.join(d, "weight.bin"))
        np.array([1 << 20], "<u4").tofile(os.path.join(d, "x.bin"))
        np.array([1, 24, 8, 128, 0, 1, 256, 4, 512, 1], "<u4").tofile(os.path.join(d, "params.bin"))
        subprocess.run(["./gate1_run", "kernel", "embed", d], timeout=120)


def errors(cmd, logs):
    """Runs CMD under the sanitizer. Returns its exit code, the error counts, and the logs' text."""
    r = subprocess.run(TOOL + ["--log-file", os.path.join(logs, "%p.log")] + cmd, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-1500:].rstrip())
    counts, texts = [], ""
    for path in sorted(glob.glob(os.path.join(logs, "*.log"))):
        text = open(path, encoding="utf-8", errors="replace").read()
        found = [int(n) for n in re.findall(r"ERROR SUMMARY: (\d+) error", text)]
        if any(found):
            print(text[:3000])
        counts += found
        texts += text
        print(f"{os.path.basename(path)}: error counts {found}")
    return r.returncode, counts, texts


def main(part, model):
    bad = 0
    me = [sys.executable, os.path.abspath(__file__)]
    with tempfile.TemporaryDirectory() as d:
        _, counts, text = errors(me + ["--fault"], d)
        seen = "Invalid __global__ read" in text
        print(f"planted fault: {'reported' if seen else 'MISSED'}, error counts {counts}")
        bad += not seen or sum(counts) == 0
    if part == "cases":
        with tempfile.TemporaryDirectory() as d:
            code, counts, _ = errors(me + ["--inner"], d)
            print(f"kernel cases: exit {code}, {sum(counts)} errors")
            bad += code != 0 or sum(counts) != 0 or len(counts) == 0
    else:
        with open("tests/prompts/shared_3072.txt", encoding="utf-8") as f:
            text = f.read()[:2500]
        for n in (1, 8, 16):
            with tempfile.TemporaryDirectory() as d:
                prefix, sufs = os.path.join(d, "p.txt"), os.path.join(d, "s.json")
                with open(prefix, "w", encoding="utf-8") as f:
                    f.write(text)
                with open(sufs, "w", encoding="utf-8") as f:
                    json.dump([f" Agent {a}: write a line." for a in range(n)], f)
                code, counts, _ = errors(["./blood_cpp", "agents", model, "--prefix", prefix, "--suffixes", sufs, "-n", "4", "--ignore-eos", "--json"], d)
                print(f"{n} agents: exit {code}, {sum(counts)} errors")
                bad += code != 0 or sum(counts) != 0 or len(counts) == 0
    print("check_memcheck:", "PASS" if bad == 0 else "FAIL")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--inner"]:
        inner()
    elif sys.argv[1:] == ["--fault"]:
        fault()
    elif sys.argv[1:] == ["cases"]:
        main("cases", None)
    elif len(sys.argv) == 3 and sys.argv[1] == "agents":
        main("agents", sys.argv[2])
    else:
        sys.exit("usage: check_memcheck.py cases | agents MODEL")
