"""Draft tokens (`--draft N`) leave the replies as they were. Usage (from the repo root):

    bash tests/py.sh tests/check_spec.py MODEL...

For each model, the same requests run on a server with `--draft 0` and on one with `--draft 7`,
one after the other, never both at once.

 1. Greedy replies are the same text, alone and in a group of three that shares a system prompt and
    has private rests of the prompt, which spare rows now read several tokens per step.
 2. A sampled request, which never drafts but reads its prompt faster, is the same too.
 3. A reply that copies code from its prompt takes fewer steps than tokens: at least 1.5 tokens per
    step, from the server's own `draft:` line.

A difference passes only for `Q4_0` and `Q4_1` files, whose sums run in another order with 2 to 8
rows (README, Verification), and only for at most one reply in each model. Any other failure exits
nonzero. The last line is PASS or FAIL.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

CODE = '''def merge(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out
'''
COPY = f"Here is a function:\n\n{CODE}\nRepeat the function exactly, then add a docstring line to it. Reply with code only."
SYSTEM = "You are a careful assistant for a small team of programmers. Answer in plain words, and keep to the question. " * 4
SOLO = [COPY, "Count from one to twenty in words.", "Why is the sky blue?"]
GROUP = ["Name three rivers and the country of each. Keep it short, one line per river.",
         "List the days of the week, then list them again backwards.",
         f"What does this code do?\n\n{CODE}"]
N = 96

bad = 0


def report(ok, text):
    global bad
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {text}", flush=True)


class Server:
    def __init__(self, model, draft):
        # Qwen3 would think first, and its thoughts copy nothing.
        extra = ["--no-think"] if "qwen3" in os.path.basename(model).lower() else []
        self.proc = subprocess.Popen(["./llama-blood-server", model, "--port", "0", "--draft", str(draft), *extra],
                                     stderr=subprocess.PIPE, text=True)
        self.log = []
        for line in self.proc.stderr:
            self.log.append(line)
            m = re.search(r"listening on http://127\.0\.0\.1:(\d+)", line)
            if m:
                self.port = int(m[1])
                break
        else:
            raise RuntimeError(f"server did not start: {''.join(self.log)}")
        threading.Thread(target=lambda: self.log.extend(self.proc.stderr), daemon=True).start()

    def chat(self, user, system=None, **extra):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"messages": msgs, "max_tokens": N, "temperature": 0, **extra}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    def drafts(self):
        """(tokens, steps) of each finished request, in order."""
        time.sleep(0.2)
        return [(int(m[1]), int(m[2])) for m in (re.search(r"draft: (\d+) tokens in (\d+) steps", s) for s in list(self.log)) if m]

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=30)


def group(srv):
    out = [None] * len(GROUP)

    def one(k):
        out[k] = srv.chat(GROUP[k], system=SYSTEM)
    ts = [threading.Thread(target=one, args=(k,)) for k in range(len(GROUP))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def run(model, draft):
    srv = Server(model, draft)
    try:
        t0 = time.perf_counter()
        solo = [srv.chat(p) for p in SOLO[:1]]
        took = time.perf_counter() - t0
        solo += [srv.chat(p) for p in SOLO[1:]]
        grp = group(srv)
        sampled = srv.chat(GROUP[1], system=SYSTEM, temperature=0.8, seed=7)
        steps = srv.drafts()
        return solo, grp, sampled, steps, took
    finally:
        srv.close()


def check(model):
    name = os.path.basename(model)
    loose = re.search(r"q4_[01]\b", name.lower()) is not None
    base = run(model, 0)
    spec = run(model, 7)
    pairs = [(f"solo {k}", base[0][k], spec[0][k]) for k in range(len(SOLO))]
    pairs += [(f"group {k}", base[1][k], spec[1][k]) for k in range(len(GROUP))]
    pairs += [("sampled", base[2], spec[2])]
    diff = [label for label, a, b in pairs if a != b]
    for label, a, b in pairs:
        if a != b:
            print(f"  {label} differs:\n    draft 0: {a!r}\n    draft 7: {b!r}")
    if loose:
        report(len(diff) <= 1, f"{name}: {len(pairs) - len(diff)} of {len(pairs)} replies the same (Q4_0/Q4_1: 1 may differ)")
    else:
        report(not diff, f"{name}: {len(pairs) - len(diff)} of {len(pairs)} replies the same")
    steps = spec[3]
    report(len(steps) == len(pairs), f"{name}: the server logged {len(steps)} draft lines for {len(pairs)} requests")
    if steps:
        made, n = steps[0]
        rate = made / max(n, 1)
        report(rate >= 1.5, f"{name}: the copying reply made {made} tokens in {n} steps, {rate:.2f} per step")
        print(f"  copying reply: {base[4]:.2f} s with --draft 0, {spec[4]:.2f} s with --draft 7 (not gated)")
        total = sum(m for m, _ in steps)
        print(f"  all requests: {total} tokens in {sum(s for _, s in steps)} steps")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    for model in sys.argv[1:]:
        check(model)
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
