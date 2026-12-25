"""PR 1 sampler check. Usage (from the repo root): check_sampler.py MODEL

Part 1: 200 random logit vectors, a third of them with many equal logits, and random settings
for every filter. `gate1_run sample-dist DIR` runs `Sampler.dist`; a NumPy version of the same
chain (penalties, top-k, top-p, min-p, temperature; float32 like the Blood code) is the
reference. The kept IDs must be equal, in order, and each probability must agree within 1e-5.

Part 2: 20 real prompts (tests/expected/greedy_1b.json) on MODEL. `gate1_run prompt-dist MODEL DIR`
runs the prompt through the real graph and samples the first new token's distribution. That
distribution must match the NumPy chain on the same logits (as in part 1), and must match
llama-server b13707 with `post_sampling_probs: true` and `n_probs: 40` within 0.01 for every ID
either side keeps (an ID the other side drops counts as 0). The settings rotate over four sets,
one with a repeat penalty over the prompt tokens.

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

SERVER = "bench/baseline/llama-b13707/llama-server"
PROMPTS = "tests/expected/greedy_1b.json"
N_RANDOM = 200
PROB_TOL = 1e-5
SERVER_TOL = 0.01
N_PROBS = 40

# (temperature, top_k, top_p, min_p, repeat_penalty, repeat_last_n) for part 2.
REAL_SETTINGS = [
    (0.8, 40, 0.95, 0.05, 1.0, 64),
    (1.0, 10, 0.9, 0.0, 1.0, 64),
    (0.5, 40, 0.8, 0.02, 1.0, 64),
    (1.0, 20, 1.0, 0.0, 1.3, 64),
]

F32 = np.float32


def ref_dist(logits, temp, top_k, top_p, min_p, penalty, last_n, recent):
    """The chain of src/sampler.blood in float32, ties toward the lower ID."""
    l = np.array(logits, dtype=F32)
    if penalty != 1.0:
        window = recent[-last_n:] if last_n > 0 else []
        for t in dict.fromkeys(window):
            v = l[t]
            l[t] = v * F32(penalty) if v <= 0 else v / F32(penalty)
    n = len(l)
    if temp <= 0:
        return [int(np.argmax(l))], [1.0]
    k = n if top_k == 0 or top_k > n else top_k
    order = np.lexsort((np.arange(n), -l))[:k]
    vals = l[order]
    if top_p < 1.0:
        p = softmax32(vals, F32(1.0))
        s, keep = F32(0.0), len(order)
        for i in range(len(order)):
            s = F32(s + p[i])
            if s >= F32(top_p):
                keep = i + 1
                break
        order, vals = order[:keep], vals[:keep]
    if min_p > 0.0:
        floor = F32(vals[0] + F32(np.log(F32(min_p))))
        keep = 1
        while keep < len(vals) and vals[keep] >= floor:
            keep += 1
        order, vals = order[:keep], vals[:keep]
    return [int(x) for x in order], [float(x) for x in softmax32(vals, F32(temp))]


def softmax32(vals, temp):
    e = np.exp((vals - vals[0]) / temp).astype(F32)
    s = F32(0.0)
    for x in e:
        s = F32(s + x)
    return (e / s).astype(F32)


def write_params(d, temp, top_k, top_p, min_p, penalty, last_n, recent):
    w = struct.pack("<f", temp) + struct.pack("<I", top_k) + struct.pack("<ff", top_p, min_p)
    w += struct.pack("<f", penalty) + struct.pack("<II", last_n, len(recent))
    w += struct.pack(f"<{len(recent)}I", *recent)
    with open(os.path.join(d, "params.bin"), "wb") as f:
        f.write(w)


def read_dist(d):
    raw = open(os.path.join(d, "dist.bin"), "rb").read()
    pairs = [struct.unpack_from("<If", raw, i) for i in range(0, len(raw), 8)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {r.returncode}: {r.stderr.strip()[-400:]}")


def same_dist(ids, ps, rids, rps):
    if ids != rids:
        return f"kept IDs differ: ours {ids[:8]}... ({len(ids)}), ref {rids[:8]}... ({len(rids)})"
    worst = max((abs(a - b) for a, b in zip(ps, rps)), default=0.0)
    if worst > PROB_TOL:
        return f"probability differs by {worst:.2e}"
    return None


def random_case(rng, k):
    n = int(rng.choice([1, 2, 3, 7, 50, 1000, 4096, 32000]))
    if k % 3 == 0:
        # Many ties: a few distinct levels.
        logits = rng.integers(-4, 5, n).astype(F32) * F32(0.5)
    elif k % 3 == 1:
        logits = (rng.standard_normal(n) * 3).astype(F32)
    else:
        logits = rng.uniform(-10, 10, n).astype(F32)
    if k % 17 == 0:
        logits[:] = F32(1.25)
    temp = float(rng.choice([0.0, 0.3, 0.8, 1.0, 1.7]))
    top_k = int(rng.choice([0, 1, 5, 40, n + 3]))
    top_p = float(rng.choice([1.0, 0.95, 0.7, 0.5, 0.1, 0.0]))
    min_p = float(rng.choice([0.0, 0.0, 0.05, 0.2, 0.9]))
    penalty = float(rng.choice([1.0, 1.0, 1.1, 0.8, 2.0]))
    last_n = int(rng.choice([0, 4, 64]))
    recent = [int(x) for x in rng.integers(0, n, int(rng.integers(0, 12)))]
    return logits, (temp, top_k, top_p, min_p, penalty, last_n, recent)


def part_random(tmp):
    rng = np.random.default_rng(20261226)
    bad, ties = 0, 0
    for k in range(N_RANDOM):
        logits, prm = random_case(rng, k)
        d = os.path.join(tmp, f"r{k}")
        os.makedirs(d)
        logits.astype("<f4").tofile(os.path.join(d, "logits.bin"))
        write_params(d, *prm)
        run(["./gate1_run", "sample-dist", d])
        ids, ps = read_dist(d)
        rids, rps = ref_dist(logits, *prm)
        if len(set(logits.tolist())) < len(logits):
            ties += 1
        err = same_dist(ids, ps, rids, rps)
        if err:
            print(f"FAIL random case {k} (n {len(logits)}, settings {prm[:6]}): {err}")
            bad += 1
    print(f"part 1: {N_RANDOM - bad}/{N_RANDOM} random vectors match NumPy ({ties} have equal logits)")
    return bad == 0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def start_server(model, port):
    srv = subprocess.Popen([SERVER, "-m", model, "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1", "--port", str(port)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return srv
        except Exception:
            if srv.poll() is not None:
                break
            time.sleep(0.3)
    srv.terminate()
    raise RuntimeError("llama-server did not start")


def part_server(model, tmp):
    entries = json.load(open(PROMPTS))["entries"]
    port = free_port()
    srv = start_server(model, port)
    refs = []
    try:
        for k, e in enumerate(entries):
            temp, top_k, top_p, min_p, pen, last_n = REAL_SETTINGS[k % len(REAL_SETTINGS)]
            r = post(port, "/completion", {
                "prompt": e["prompt_ids"], "n_predict": 1, "temperature": temp, "top_k": top_k, "top_p": top_p,
                "min_p": min_p, "repeat_penalty": pen, "repeat_last_n": last_n, "n_probs": N_PROBS,
                "post_sampling_probs": True, "cache_prompt": False, "seed": 1,
            })
            refs.append({t["id"]: t["prob"] for t in r["completion_probabilities"][0]["top_probs"]})
    finally:
        srv.terminate()
        srv.wait()
    bad, worst_all = 0, 0.0
    for k, (e, ref) in enumerate(zip(entries, refs)):
        temp, top_k, top_p, min_p, pen, last_n = REAL_SETTINGS[k % len(REAL_SETTINGS)]
        ids = [int(x) for x in e["prompt_ids"]]
        d = os.path.join(tmp, f"p{k}")
        os.makedirs(d)
        with open(os.path.join(d, "ids.bin"), "wb") as f:
            f.write(struct.pack(f"<{len(ids)}I", *ids))
        write_params(d, temp, top_k, top_p, min_p, pen, last_n, ids)
        run(["./gate1_run", "prompt-dist", model, d])
        ours_ids, ours_ps = read_dist(d)
        logits = np.fromfile(os.path.join(d, "logits.bin"), "<f4")
        rids, rps = ref_dist(logits, temp, top_k, top_p, min_p, pen, last_n, ids)
        err = same_dist(ours_ids, ours_ps, rids, rps)
        if err:
            print(f"FAIL prompt {k}: Blood and NumPy disagree on our logits: {err}")
            bad += 1
            continue
        ours = dict(zip(ours_ids, ours_ps))
        # The server lists at most N_PROBS IDs; compare everything it lists and everything we keep
        # that ranks within N_PROBS.
        keys = set(ref) | set(ours_ids[:N_PROBS])
        worst = max(abs(ours.get(t, 0.0) - ref.get(t, 0.0)) for t in keys)
        worst_all = max(worst, worst_all)
        dropped = sorted(set(ref) ^ set(ours_ids))
        status = "ok " if worst <= SERVER_TOL else "BAD"
        print(f"{status} prompt {k:2}: kept ours {len(ours_ids):2} server {len(ref):2}, worst prob gap {worst:.4f}"
              + (f", kept by one side only {dropped}" if dropped else ""))
        if worst > SERVER_TOL:
            bad += 1
    print(f"part 2: {len(entries) - bad}/{len(entries)} prompts within {SERVER_TOL} of llama-server, worst gap {worst_all:.4f}")
    return bad == 0 and len(entries) == 20


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check_sampler.py MODEL")
    model = sys.argv[1]
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ok1 = part_random(tmp)
            ok2 = part_server(model, tmp)
            ok = ok1 and ok2
    except Exception as ex:
        print(f"FAIL: {ex}")
        ok = False
    print("check_sampler:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
