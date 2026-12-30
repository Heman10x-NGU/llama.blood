"""Checks the Inkling 2 Mini forward pass against the reference that tests/ink_oracle.py wrote. No GPU.

  ink_check.py jobs    CASES.json JOBS_DIR            writes the job lists for `blood_cpp jobs --inkling`
  ink_check.py draft_jobs CASES.json OUT_DIR JOBS_DIR   writes those for tests/ink_draft_check.py, from the results of `speed`
                                                      and `parity`
  ink_check.py inject  REF_DIR INJECT_DIR             writes the reference inputs of every visit for the job `sublayers`
  ink_check.py trace   REF_DIR OUT_DIR [NAME]         every visit of 64 tokens: relative error of each sublayer. With NAME
                                                      sublayers, each one got the reference inputs
  ink_check.py teacher REF_DIR OUT_DIR MODEL_DIR CASES.json   2,048 teacher-forced positions: KL divergence, top-1
                                                      agreement, and the loss on the text. With REF_DIR/again.safetensors
                                                      (the reference on its decode path) also for the reference against itself
  ink_check.py greedy  REF_DIR OUT_DIR                20 prompts of 128 greedy tokens
  ink_check.py shared  OUT_DIR                        shared prefix against private copies
  ink_check.py replay  OUT_DIR                        replayed CUDA graphs against single launches
  ink_check.py rollback OUT_DIR                       rounds with wrong guesses against one token at a time
  ink_check.py spec    OUT_DIR [NAME]                 speculation against plain steps: the same tokens, and the speed
  ink_check.py snap    OUT_DIR                        a prefix from a snapshot against one that was just read

OUT_DIR has what the jobs wrote, and NAME.jsonl with their output lines.
"""
import json
import os
import sys

import numpy as np

D, VOCAB = 2304, 200058


def bf16(raw, shape):
    return (np.asarray(raw).reshape(shape).astype(np.uint32) << 16).view(np.float32)


class Tensors:
    """A safetensors file, read one tensor at a time."""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = int.from_bytes(self.f.read(8), "little")
        self.base = 8 + n
        self.head = json.loads(self.f.read(n))
        self.head.pop("__metadata__", None)

    def __getitem__(self, name):
        h = self.head[name]
        a, b = h["data_offsets"]
        self.f.seek(self.base + a)
        raw = self.f.read(b - a)
        if h["dtype"] == "BF16":
            return bf16(np.frombuffer(raw, np.uint16), h["shape"])
        return np.frombuffer(raw, {"F32": np.float32}[h["dtype"]]).reshape(h["shape"])


def lines(path):
    return [json.loads(x) for x in open(path) if x.startswith("{")]


JOB = dict(op="run", name="", inject="", ids=[], prefix=[], suffixes=[], n=0, private_kv=False, logits=False, profile=0, times=False, snaps="", temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, seed=0, spec="", width=0, noise=0.5)


def draft_jobs(cases_path, ours, out):
    """Texts for the tests of the drafter: prompts, and what the model wrote after them in the lists `speed` and `parity`."""
    c, runs = json.load(open(cases_path)), {x["name"]: x for n in ("speed", "parity") for x in lines(f"{ours}/{n}.jsonl") if x["op"] == "run"}
    texts = {f"taps_{k}{i}": (c[f"prefix_{k}"] + c["suffixes"][i], runs[f"{k}_c4"]["tokens"][i]) for k in ("4k", "32k") for i in range(4)}
    texts |= {f"taps_g{i}": (c["greedy"][i], runs[f"greedy{i}"]["tokens"][0]) for i in range(20)}
    whole = {k: p + t for k, (p, t) in texts.items()}
    draft = {**JOB, "op": "draft", "n": 8, "seed": 11}
    after = lambda k: {**draft, "name": f"after_{k}", "prefix": c[f"prefix_{k}"], "suffixes": [whole[f"taps_{k}{i}"][len(c[f"prefix_{k}"]):-cut] for i in range(4) for cut in (1, 30, 64, 100)]}
    short = [whole[f"taps_g{i}"][:-(5 * i + 1)] for i in range(16)]
    json.dump([{**JOB, "op": "hidden", "name": k, "ids": x, "n": 2300} for k, x in whole.items()], open(f"{out}/taps.json", "w"))
    json.dump({k: len(p) for k, (p, _) in texts.items()}, open(f"{out}/taps_meta.json", "w"))
    json.dump([after("4k"), after("32k"), {**draft, "name": "short", "suffixes": short}], open(f"{out}/draft.json", "w"))
    print("taps", len(whole), "jobs, draft 3 jobs")


def jobs(cases_path, out):
    c = json.load(open(cases_path))
    base = JOB
    job = lambda **k: {**base, **k}
    run = lambda name, prefix, suffixes, n, **k: job(name=name, prefix=prefix, suffixes=suffixes, n=n, **k)
    os.makedirs(out, exist_ok=True)

    def write(name, js):
        json.dump(js, open(f"{out}/{name}.json", "w"))
        print(name, len(js), "jobs")
    trace = job(op="trace", name="trace", ids=c["teacher"][0][:64])
    sublayers = {**trace, "name": "sublayers", "inject": "/results/inject"}
    teacher = [job(op="hidden", name=f"teacher{i}", ids=t) for i, t in enumerate(c["teacher"])]
    logits = job(op="hidden", name="logits16", ids=c["teacher"][0][:16], logits=True)
    greedy = [run(f"greedy{i}", g[:-1], [g[-1:]], 128) for i, g in enumerate(c["greedy"])]
    p4, p32, suf = c["prefix_4k"], c["prefix_32k"], c["suffixes"]
    greedy4 = [run(f"greedy_4k{i}", p4, [suf[i]], 64) for i in range(2)]
    write("smoke", [trace, sublayers, logits, teacher[0], run("greedy0", c["greedy"][0][:-1], [c["greedy"][0][-1:]], 16)])
    write("parity", [trace, sublayers, logits, *teacher, *greedy, *greedy4])
    write("speed", [run("short", c["greedy"][0][:-1], [c["greedy"][0][-1:]], 128)]
          + [run(f"{k}_c{n}", p, suf[:n], 128) for k, p in (("4k", p4), ("32k", p32)) for n in (1, 4, 8, 16)])
    # The same steps through replayed CUDA graphs, and launched kernel by kernel (all but the first).
    write("replay", [run("replay", p4[:300], suf[:4], 64), run("direct", p4[:300], suf[:4], 64, profile=63)])
    write("times", [run("times_" + k, p, suf[:n], 16, times=True) for k, p, n in (("short_c1", c["greedy"][0][:-1], 1), ("32k_c1", p32, 1), ("32k_c16", p32, 16))])
    write("vram", [run("32k_c16", p32, suf[:16], 32)])
    # The 32K prompt 4 times over. The last copy must not change what the model can read in the first.
    write("long", [run(f"128k_c{n}", p32 * 4, suf[:n], 32) for n in (1, 16)])
    # A private copy of the prefix goes through the kernel for many rows of one stream, and a shared one through leaves.
    # A prefix that is saved, loaded in the next process, and loaded for a longer prefix. Then its file is damaged.
    more = p32 + p4[:300]
    guess = {"spec": "ze", "width": 8, "noise": 0.5}
    kept = lambda name, prefix, n: run(name, prefix, suf[:n], 32, snaps="/tmp/snaps", **guess)
    write("snap", [kept("cold_c16", p32, 16)])
    write("snap_warm", [kept("warm_c16", p32, 16), kept("warm_c1", p32, 1), run("more_plain", more, suf[:2], 32, **guess), kept("more_kept", more, 2)])
    write("snap_damaged", [kept("damaged_c16", p32, 16)])
    write("shared", [run(f"{m}_c{n}", p4[:3000], suf[:n], 48, private_kv=m == "private") for n in (1, 2, 4, 8, 16) for m in ("private", "shared")]
          + [run("long_private_c1", p32, suf[:1], 32, private_kv=True)] + [run(f"long_c{n}", p32, suf[:n], 32) for n in (1, 6, 16)]
          # The last step of a shared prefix of 4,096 tokens has 86 rows, and a private copy goes in steps of other sizes.
          + [run("4k_private_c1", p4, suf[:1], 32, private_kv=True)] + [run(f"4k_c{n}", p4, suf[:n], 32) for n in (1, 6, 16)])
    # Agents whose own texts differ by more than the window of the SWA layers. Each must get what it gets alone.
    far = {n: [p32[9000 + 40 * i:][:40 + 130 * (i * 16 // n)] for i in range(n)] for n in (2, 16)}
    write("apart", [run(f"apart_c{n}", p4, far[n], 48) for n in far] + [run(f"alone_c{n}_{i}", p4, [far[n][i]], 48) for n, i in ((2, 1), (16, 0), (16, 9), (16, 15))])
    # Guesses that are wrong on purpose. The result must be the one without guesses, bit for bit.
    back = lambda name, prefix, agents, t: job(op="rollback", name=name, prefix=prefix, suffixes=suf[:agents], n=64, temperature=t, seed=7)
    write("rollback", [back(f"{k}_c{n}_t{t}", p, n, t) for k, p, n, t in (("4k", p4, 1, 0.8), ("4k", p4, 4, 0.0), ("4k", p4, 16, 1.0), ("32k", p32, 1, 0.0), ("32k", p32, 16, 0.0), ("32k", p32, 16, 0.8))])
    # Speculation: every mode must give the tokens of the plain run, except mze.
    def spec(name, p, n, t, *modes, **filters):
        go = lambda tag, **k: run(f"{name}_c{n}_t{t}_{tag}", p, suf[:n], 128, temperature=t, seed=11, **filters, **k)
        return [go("plain")] + [go(f"{m}_w{w}_n{noise}", spec=m, width=w, noise=noise) for m, w, noise in modes]
    ze = [("ze", w, 0.5) for w in (2, 4, 8, 0)]
    write("spec", spec("4k", p4, 1, 0.0, *ze) + spec("4k", p4, 4, 0.0, ze[2], ze[3]) + spec("4k", p4, 16, 0.0, *ze) + spec("32k", p32, 1, 0.0, ze[2], ze[3]) + spec("32k", p32, 16, 0.0, *ze))
    drawn = [("ze", 8, 0.0), ("ze", 8, 0.5), ("ze", 8, 1.0), ("ze", 0, 0.5), ("mze", 8, 0.0), ("mze", 8, 0.5), ("mze", 8, 1.0), ("mze", 0, 0.5)]
    few = drawn[1:2] + drawn[3:4]
    # With this min_p the host draws from all tokens, with noise that it computes in 64 bits. It must draw what the GPU does.
    host = run("4k_c1_t0.8_host", p4, suf[:1], 128, temperature=0.8, seed=11, min_p=1e-37)
    if os.path.exists("/results/headline/ids.json"):
        ids = json.load(open("/results/headline/ids.json"))
        n = next(i for i in range(len(ids[0])) if len({x[i] for x in ids}) > 1)
        repo, own = ids[0][:n], [x[n:] for x in ids]
        go = lambda tag, t, **k: run(f"headline_t{t}_{tag}", repo, own, 512, temperature=t, seed=11, **k)
        write("headline_times", [run(f"times_head_w{w}", repo, own, 24, times=True, **({"spec": "ze", "width": w, "noise": 0.5} if w > 1 else {})) for w in (1, 2, 4, 8)])
        write("headline", [go("plain", 0.0)] + [go(f"{m}_w{w}_n0.5", 0.0, spec=m, width=w, noise=0.5) for m, w in (("ze", 2), ("ze", 4), ("ze", 8), ("ze", 0))]
              + [go("plain", 1.0)] + [go(f"{m}_w{w}_n0.5", 1.0, spec=m, width=w, noise=0.5) for m, w in (("ze", 8), ("ze", 0), ("mze", 8), ("mze", 0))])
        # The final matrix, 3 times over: the 4K prompt, a book, and a repository, with 1 and 16 agents. At temperature 0 all modes
        # are ze. The noise of the soft modes is 0, so that their KL divergence is exact.
        crowd = lambda s: s + [s[(i + k) % 16] + x for k in (5, 3, 9) for i, x in enumerate(s)]
        texts = {"4k": (p4, crowd(suf)), "book_32k": (p32, suf), "repo_32k": (repo, crowd(own))}
        auto = lambda m, noise=0.5, width=0: {"spec": m, "width": width, "noise": noise}
        cell = lambda k, name, n, tag, t, **more: run(f"{name}_c{n}_{tag}_{k}", texts[name][0], texts[name][1][:n], 256 if n == 1 else 128, temperature=t, seed=100 * k + 11, snaps="/tmp/snaps", **more)
        modes = [("ze_t1", auto("ze")), ("mze_t1", auto("mze")), ("sb_t1", auto("sb:0.35", 0.0)), ("sb60_t1", auto("sb:0.6", 0.0))]
        write("matrix", [cell(k, name, n, tag, t, **more) for k in range(3) for name in texts for n in (1, 16)
                         for tag, t, more in [("plain", 0.0, {}), ("ze", 0.0, auto("ze"))] + [(tag, 1.0, x) for tag, x in modes] if t == 0 or name != "book_32k"])
        # Which head start and how much noise are worth it, and 32 and 64 agents.
        write("sweep", [cell(0, "repo_32k", 16, f"{m}_n{noise}_t1", 1.0, **auto(m, noise)) for m in ("sb:0.35", "sb:0.6", "sb:0.9") for noise in (0.0, 0.25, 0.5)])
        for n in (32, 64):
            write(f"crowd{n}", [cell(k, name, n, tag, t, **more) for k in range(3) for name in ("4k", "repo_32k")
                                for tag, t, more in [("plain", 0.0, {}), ("ze", 0.0, auto("ze"))] + [(tag, 1.0, x) for tag, x in modes]])
    write("spec_drawn", spec("4k", p4, 1, 0.8, *drawn)[:1] + [host] + spec("4k", p4, 1, 0.8, *drawn) + spec("4k", p4, 16, 0.8, *drawn)
          + spec("usual", p4, 4, 0.7, *few, top_k=40, top_p=0.95, min_p=0.05) + spec("top_p", p4, 4, 1.0, *few, top_p=0.9))
    fill = lambda n: job(op="hidden", name="san_fill", ids=p4[:n], logits=True)
    private = lambda n, agents: run("san_private", p4[:n], suf[:agents], 2, private_kv=True)
    # Rounds of 8 rows per agent with the drafter, and draws with a filter.
    rounds = lambda n, agents, new: run("san_rounds", p4[:n], [x[:20] for x in suf[:agents]], new, **guess, temperature=0.8, top_k=40)
    # Past 128 rows, past 256 keys in the prefix and in a tail, past 8 agents, and a prefix that is long enough for a snapshot.
    # The drafter has kernels for 1 agent, and for more than 16.
    many = run("san_many", p4[:40], [x[i:][:2] for i in (0, 2) for x in suf[:16]][:17], 2, **guess)
    # In two lists, because each run has a time limit. synccheck and initcheck use them too. The last job reads the snapshot of the one
    # before.
    write("memcheck1", [fill(20), run("san_shared", p4[:257], suf[:9], 2), run("san_shared8", p4[:20], suf[:9], 2), private(257, 2), rounds(257, 9, 8)])
    write("memcheck2", [rounds(1300, 3, 2), rounds(40, 1, 2), many, kept("san_snap", p4[:600], 2), kept("san_snap_load", p4[:600], 2)])
    two = [x[:2] for x in suf[:2]]
    # 9 rows reach the kernels for many rows, with blocks of 8 and of 16. 3 rows reach those for few. san_wide reads a leaf of shared
    # keys in ik_attn_shared: with 2 new tokens each agent has at most 2 rows, too few for ik_attn_wide. The harness checks that kernel,
    # and the others that this list does not reach, in the lists of memcheck.
    write("racecheck", [fill(9), run("san_shared16", p4[:9], two, 2), run("san_shared5", p4[:3], two, 1), run("san_rounds", p4[:3], two, 2, **guess, temperature=0.8, top_k=40), run("san_wide", p4[:257], [x[:2] for x in suf[:3]], 2, **guess)])


def nrmse(ours, ref):
    return float(np.sqrt(((ours - ref) ** 2).sum() / max((ref ** 2).sum(), 1e-30)))


def layer_of(v):
    return v if v < 6 else 6 + (v - 6) % 12 if v < 42 else v - 24


def recorded(ref):
    """Yields what the reference saw in each visit: {name: array of 64 rows}."""
    names = [n.split(".") for n in sorted(ref.head)][1:]  # without the embedding
    at = 0
    for v in range(48):
        r, conv = {}, 0
        while conv < 2:
            i, kind = names[at]
            at += 1
            t = ref[f"{i}.{kind}"]
            conv += kind == "conv_out"
            r[kind if kind != "conv_out" else "aout" if conv == 1 else "block"] = t.reshape(-1, 64, D)
        if at < len(names) and names[at][1] == "next_mix":
            at += 1
        yield v, r
    assert at == len(names), (at, len(names))


def inject(ref_dir, out):
    os.makedirs(out, exist_ok=True)
    raw = lambda x: (x.view(np.uint32) >> 16).astype(np.uint16)
    for v, r in recorded(Tensors(f"{ref_dir}/layers.safetensors")):
        q = r["attn_in_q"][0]
        raw(np.stack([r[f"attn_in_{s}"][0] if f"attn_in_{s}" in r else q for s in "qkv"])).tofile(f"{out}/{v}.in")
        raw(r["mlp_in"][0]).tofile(f"{out}/{v}.min")
    print("inject: PASS")


def trace(ref_dir, out, name="trace"):
    load = lambda v, n, parts=1: bf16(np.fromfile(f"{out}/{name}/{v}.{n}", np.uint16), (parts, 64, -1))
    worst = {}
    for v, r in recorded(Tensors(f"{ref_dir}/layers.safetensors")):
        if not os.path.exists(f"{out}/{name}/{v}.o2"):
            print("FAIL: the trace stops before visit", v)
            break
        xin = load(v, "in", 3)
        row = {f"in_{s}": nrmse(xin[i], r[f"attn_in_{s}"][0]) for i, s in enumerate("qkv") if f"attn_in_{s}" in r}
        if name == "sublayers":  # what our kernels made, before the reference inputs replaced it
            made = load(v, "made_in", 3)
            row |= {f"made_{s}": nrmse(made[i], r[f"attn_in_{s}"][0]) for i, s in enumerate("qkv") if f"attn_in_{s}" in r}
            row["made_min"] = nrmse(load(v, "made_min")[0], r["mlp_in"][0])
        row["wo"] = nrmse(load(v, "wo")[0], r["attn_wo"][0])
        row["aout"] = nrmse(load(v, "aout")[0], r["aout"][0])
        row["min"] = nrmse(load(v, "min")[0], r["mlp_in"][0])
        row["mlp"] = nrmse(bf16(np.fromfile(f"{out}/{name}/{v}.o2", np.uint16), (64, 8, D)).sum(1), r["mlp_out"][0])
        if v < 3 or v % 6 in (0, 5) or v > 42:
            print(f"visit {v:2d} layer {layer_of(v):2d}", " ".join(f"{k} {x:.5f}" for k, x in row.items()))
        for k, x in row.items():
            worst[k] = max(worst.get(k, (0, 0)), (x, v))
    print("worst", {k: (round(x, 5), f"visit {v}") for k, (x, v) in worst.items()})
    if name == "sublayers":
        print("sublayers:", "PASS" if max(x for x, _ in worst.values()) <= 0.005 else "FAIL")
    return worst


def teacher(ref_dir, out, model, cases):
    ref = Tensors(f"{ref_dir}/teacher.safetensors")
    ids = np.array(json.load(open(cases))["teacher"])
    runs = {"reference": ref["hidden"], "ours": np.stack([bf16(np.fromfile(f"{out}/teacher{i}.hidden", np.uint16), (256, D)) for i in range(8)])}
    if os.path.exists(f"{ref_dir}/again.safetensors"):
        runs["reference, decode path"] = Tensors(f"{ref_dir}/again.safetensors")["hidden"]
    w = Tensors(f"{model}/model-00001-of-00001.safetensors")["model.llm.unembed.weight"][:VOCAB].T.copy()

    def logp(h):
        z = 30 * np.tanh(h @ w / 30)
        z -= z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    mine = np.fromfile(f"{out}/logits16.logits", np.float32).reshape(16, VOCAB)
    own16 = bf16(np.fromfile(f"{out}/logits16.hidden", np.uint16), (16, D))
    print("head kernel against numpy on our hidden states: max", float(np.abs(mine - 30 * np.tanh(own16 @ w / 30)).max()))
    stats = {(a, b): ([], []) for a, b in (("reference", "ours"), ("reference", "reference, decode path"), ("reference, decode path", "ours")) if a in runs and b in runs}
    loss = {k: [] for k in runs}
    for i in range(8):
        lp = {k: logp(h[i]) for k, h in runs.items()}
        for k, x in lp.items():
            loss[k].append(-x[np.arange(255), ids[i][1:]])
        for (a, b), (kl, same) in stats.items():
            kl.append((np.exp(lp[a]) * (lp[a] - lp[b])).sum(-1))
            same.append(lp[a].argmax(-1) == lp[b].argmax(-1))
    r = {}
    for (a, b), (kl, same) in stats.items():
        kl, same = np.concatenate(kl), np.concatenate(same)
        rel = [round(nrmse(runs[b][i], runs[a][i]), 4) for i in range(8)]
        r[f"{a} -> {b}"] = {"positions": len(kl), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)), "kl_p99": float(np.quantile(kl, 0.99)),
                            "kl_max": float(kl.max()), "top1": float(same.mean()), "hidden_nrmse": rel}
        print(f"{a} -> {b}", json.dumps(r[f"{a} -> {b}"]))
    base = np.concatenate(loss["reference"])
    for k, x in loss.items():
        x = np.concatenate(x)
        d = x - base
        print(f"loss of {k}: {x.mean():.5f}, difference {d.mean():+.5f} +- {d.std() / len(d) ** 0.5:.5f} (standard error)")
    if "reference, decode path" in runs:
        ratio = r["reference -> ours"]["kl_mean"] / r["reference -> reference, decode path"]["kl_mean"]
        worse = float(np.concatenate(loss["ours"]).mean() - base.mean())
        print(f"teacher: mean KL is {ratio:.3f} times that of the reference against itself, loss {worse:+.5f}:", "PASS" if ratio <= 1.15 and worse <= 0.005 else "FAIL")
    return r


def greedy(ref_dir, out, name="parity"):
    ref = json.load(open(f"{ref_dir}/oracle.json"))
    ours = {x["name"]: x for x in lines(f"{out}/{name}.jsonl") if x["op"] == "run"}
    bad, full = 0, 0
    for key, prefix in (("greedy", "greedy"), ("greedy_4k", "greedy_4k")):
        for i, r in enumerate(ref[key]):
            if f"{prefix}{i}" not in ours:
                continue
            mine = ours[f"{prefix}{i}"]
            n = min(len(mine["tokens"][0]), len(r["ids"]))
            at = next((k for k in range(n) if mine["tokens"][0][k] != r["ids"][k]), None)
            if at is None:
                full += 1
                continue
            ok = r["margin"][at] <= 0.10
            bad += not ok
            print(f"{prefix}{i}: differs at {at} of {n}, reference margin {r['margin'][at]}, ours {mine['margins'][0][at]:.4f}{'' if ok else '  FAIL'}")
    r = {"identical": full, "diverged_at_large_margin": bad, "prompts": len(ours)}
    print(json.dumps(r))
    return r


def shared(out, name="shared"):
    ours = {x["name"]: x for x in lines(f"{out}/{name}.jsonl") if x["op"] == "run"}
    bad = 0
    for k, x in ours.items():
        if not k.startswith("shared"):
            continue
        p = ours["private" + k[len("shared"):]]
        same = x["tokens"] == p["tokens"]
        gap = max(abs(a - b) for u, v in zip(x["margins"], p["margins"]) for a, b in zip(u, v))
        solo = ours["private_c1"]["tokens"][0] == x["tokens"][0]
        bad += not same or not solo
        print(f"{k}: tokens equal to private {same}, largest margin gap {gap:.6f}, agent 0 equal to C=1 {solo}")
    for k in ("long_c1", "long_c6", "long_c16", "4k_c1", "4k_c6", "4k_c16"):
        solo = ours[k.split("_")[0] + "_private_c1"]
        same = ours[k]["tokens"][0] == solo["tokens"][0] and ours[k]["margins"][0] == solo["margins"][0]
        bad += not same
        print(f"{k}: tokens and margins of agent 0 equal to a private copy {same}")
    print("shared:", "PASS" if not bad else "FAIL")


def apart(out: str) -> None:
    r = {x["name"]: x for x in lines(f"{out}/apart.jsonl") if x["op"] == "run"}
    bad = 0
    for k, x in r.items():
        if k.startswith("alone"):
            n, i = k.split("_c")[1].split("_")
            y = r[f"apart_c{n}"]
            same = x["tokens"][0] == y["tokens"][int(i)] and x["margins"][0] == y["margins"][int(i)]
            bad += not same
            print(f"agent {i} of {n}: tokens and margins equal to the agent alone {same}")
    print("apart:", "PASS" if r and not bad else "FAIL")


def matrix(out: str, name: str = "matrix") -> None:
    """The median and the range of the repetitions, and whether ze gave the tokens of the plain run at temperature 0."""
    r = {x["name"]: x for x in lines(f"{out}/{name}.jsonl") if x["op"] == "run"}
    cells = {}
    for k, x in r.items():
        cells.setdefault(k.rsplit("_", 1)[0], []).append(x)
    bad = 0
    for k, xs in cells.items():
        rate = sorted(x["agents"] * len(x["tokens"][0]) * 1e3 / x["decode_ms"] for x in xs)
        text, _, rest = k.partition("_c")
        plain = cells.get(f"{text}_c{rest.split('_')[0]}_plain", [])
        base = sorted(x["agents"] * len(x["tokens"][0]) * 1e3 / x["decode_ms"] for x in plain) or rate
        made = sum(x["agents"] * len(x["tokens"][0]) for x in xs)
        text = f"{k:28s} {rate[len(rate) // 2]:6.0f} tok/s ({rate[0]:.0f} to {rate[-1]:.0f}), {rate[len(rate) // 2] / base[len(base) // 2]:.2f} times plain"
        if "spec" in xs[0]:
            text += f", {sum(x['kept'] for x in xs)} of {sum(x['guessed'] for x in xs)} guesses kept, {made / (made - sum(x['kept'] for x in xs)):.2f} tokens per agent and round"
            text += f", {sum(x['nats'] for x in xs) / made:.4f} nats per token" if "nats" in xs[0] else ""
        if k.endswith("_ze"):
            same = bool(plain) and all(x["tokens"] == y["tokens"] for x, y in zip(xs, plain))
            bad += not same
            text += f", tokens of the plain run: {same}"
        print(text)
    print(f"{name}:", "PASS" if cells and not bad else "FAIL")


def snap(out):
    r = {x["name"]: x for n in ("snap", "snap_warm", "snap_damaged") for x in lines(f"{out}/{n}.jsonl") if x["op"] == "run"}
    same = lambda a, b, n: r[a]["tokens"][:n] == r[b]["tokens"][:n] and r[a]["margins"][:n] == r[b]["margins"][:n]
    ok = same("cold_c16", "warm_c16", 16) and same("cold_c16", "warm_c1", 1) and same("cold_c16", "damaged_c16", 16) and same("more_plain", "more_kept", 2)
    got = {k: (r[k]["restored"], r[k]["saved"]) for k in ("cold_c16", "warm_c16", "warm_c1", "more_kept", "damaged_c16")}
    # Rounds of the same width keep the same guesses, so the drafter's part of the snapshot was right too.
    ok = ok and r["cold_c16"]["kept"] == r["warm_c16"]["kept"] > 0 and r["more_plain"]["kept"] == r["more_kept"]["kept"]
    ok = ok and got == {"cold_c16": (0, True), "warm_c16": (32768, False), "warm_c1": (32768, False), "more_kept": (32768, True), "damaged_c16": (0, True)}
    for k, x in r.items():
        print(f"{k}: prefix {x['prefix_ms']:.0f} ms, first token of all agents after {x['prefix_ms'] + x['first_ms']:.0f} ms, save {x.get('save_ms', 0):.0f} ms")
    cold, warm = (r[k]["prefix_ms"] + r[k]["first_ms"] for k in ("cold_c16", "warm_c16"))
    print(f"16 agents after {r['cold_c16']['prefix']} shared tokens: {cold:.0f} ms cold, {warm:.0f} ms from the file ({cold / warm:.1f} times), {r['warm_c16']['first_ms']:.0f} ms from memory ({cold / r['warm_c16']['first_ms']:.1f} times)")
    print("snap:", "PASS" if ok else "FAIL", got)


def rollback(out):
    bad = 0
    for x in lines(f"{out}/rollback.jsonl"):
        if x["op"] != "rollback":
            continue
        bad += not x["same"]
        print(f"{x['name']}: {'same bits' if x['same'] else 'FAIL'}, plain step {x['plain_ms']:.2f} ms")
        for wrong in (0, 30, 100):
            r = [y for y in x["rounds"] if y["wrong"] == wrong]
            print(f"  {wrong:3d}% wrong:", ", ".join(f"width {y['width']}: {y['rounds']} rounds of {y['ms']:.2f} ms{'' if y['same'] else ' DIFFERENT'}" for y in r))
    print("rollback:", "PASS" if not bad else "FAIL")


def spec(out, jobs, name="spec"):
    r = [x for x in lines(f"{out}/{name}.jsonl") if x["op"] == "run"]
    asked = [x["name"] for x in json.load(open(f"{jobs}/{name}.json"))]
    bad = int(asked != [x["name"] for x in r])
    print(f"{len(r)} of {len(asked)} jobs ran")
    for x in r:
        speed = x["agents"] * len(x["tokens"][0]) / x["decode_ms"] * 1e3
        if x["name"].endswith("_host"):
            same = x["tokens"] == plain["tokens"]
            bad += not same
            print(f"  the host draws the same tokens from whole rows: {same}, step {x['step_ms']:.2f} ms")
            continue
        if "spec" not in x:
            plain, base = x, speed
            print(f"{x['name']}: {speed:.0f} tok/s, step {x['step_ms']:.2f} ms")
            continue
        same = x["tokens"] == plain["tokens"] and x["margins"] == plain["margins"]
        bad += x["spec"] == "ze" and not same
        lanes = x["agents"]
        print(f"  {x['spec']} width {x['width'] or 'auto'} {x['name'].split('_')[-1]}: {speed:5.0f} tok/s ({speed / base:.2f} times), {x['steps']} rounds of {x['step_ms']:.2f} ms, draft {x['draft_ms'] / x['steps']:.2f} ms,"
              f" {len(x['tokens'][0]) * lanes / x['steps'] / lanes:.2f} tokens per agent and round, {x['kept']} of {x['guessed']} guesses kept, {'same tokens' if same else 'other tokens' + (' FAIL' if x['spec'] == 'ze' else '')}")
    print(f"{name}:", "PASS" if not bad else "FAIL")


def replay(out):
    a, b = (x for x in lines(f"{out}/replay.jsonl") if x["op"] == "run")
    same = a["tokens"] == b["tokens"] and a["margins"] == b["margins"]
    print(f"{a['steps']} steps of {a['agents']} agents through graphs, {b['steps']} launched directly at first: tokens and margins equal {same}")
    print("replay:", "PASS" if same and a["steps"] == 64 and b["steps"] == 1 else "FAIL")


KERNELS = ("ctrl_down_t1 ctrl_down_t4 ctrl_up_t1 ctrl_up_t8 ctrl_blend mlp_down_t1 mlp_down_t4 mlp_up_t1 mlp_up_t8 mlp_blend proj_t1 proj_t4 proj_t8 pro shared wide own run merge "
           "wo_t1 wo_t4 wo_t8 mid router_t1 router_t4 router_t8 route group_8 group_32 up_t1 up_t4 act down_t1 down_t4 sum post post_summed fetch_next fetch_down proj_qkv_t1 proj_gate_t1 proj_qkv_t4 proj_gate_t4 history "
           "embed head_t1 head_t4 head_t8 argmax d_fc_t1 d_fc_t4 d_fc_t8 d_context d_kv_t1 d_kv_t4 d_kv_t8 d_keep top "
           "D_coef_t1 D_coef_t4 D_coef_t8 D_mix D_qkv_t1 D_qkv_t4 D_qkv_t8 D_keep D_attn D_o_t1 D_o_t4 D_o_t8 D_add D_mcoef_t1 D_mcoef_t4 D_mcoef_t8 D_mmix "
           "D_up_t1 D_up_t4 D_up_t8 D_act D_down_t1 D_down_t4 D_down_t8 D_madd D_open D_hid D_top D_walk D_head_t1 D_head_t4 D_head_t8").split()


def times(out, *names):
    """Where the time of a replayed step goes, from the clock stamps of a build with BC_INK_TIMES=1. Mean microseconds per
    kernel in layers with all keys and with a window, and the time without any kernel before it."""
    for name in names:
        t = np.fromfile(f"{out}/times_{name}.times", np.uint64).reshape(96, 48, 2)
        t[:, :, 0] = np.where(t[:, :, 1] > 0, ~t[:, :, 0], 0)
        ran = sorted((int(t[k, v, 0]), int(t[k, v, 1]), k, v) for k in range(96) for v in range(48) if t[k, v, 1])
        total, end = ran[-1][1] - ran[0][0], ran[0][0]
        rows = {}
        for a, b, k, v in ran:
            side = KERNELS[k].startswith("fetch")
            rows.setdefault(k, []).append((b - a, 0 if side else a - end, layer_of(v) % 6 == 5))
            if not side:
                end = max(end, b)
        print(f"{name}: {total / 1e3:.0f} us from the first start to the last end, {len(ran)} kernels")
        print(f"  {'kernel':13s}   n    full  window    gap   total")
        used = [np.unique(np.fromfile(f"{out}/times_{name}/{v}.ids", np.uint32)).size for v in range(48)] if os.path.exists(f"{out}/times_{name}/47.ids") else [0]
        print(f"  experts per visit: mean {np.mean(used):.1f}, most {max(used)}")
        for k in sorted(rows):
            x = rows[k]
            mean = lambda full: (lambda y: f"{sum(y) / len(y) / 1e3:7.2f}" if y else "      -")([d for d, _, f in x if f == full])
            print(f"  {KERNELS[k]:13s} {len(x):3d} {mean(True)} {mean(False)} {sum(g for _, g, _ in x) / len(x) / 1e3:6.2f} {sum(d for d, _, _ in x) / 1e3:7.0f}")


if __name__ == "__main__":
    {"jobs": jobs, "draft_jobs": draft_jobs, "inject": inject, "trace": trace, "teacher": teacher, "greedy": greedy, "shared": shared, "replay": replay, "rollback": rollback, "spec": spec, "snap": snap, "apart": apart, "matrix": matrix, "times": times}[sys.argv[1]](*sys.argv[2:])
