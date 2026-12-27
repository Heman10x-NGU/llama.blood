"""The DFlash-2 drafter of Inkling 2 Mini in numpy, as a reference for our kernels. No GPU.

  ink_draft_check.py accept DRAFTER_DIR MODEL_DIR OUT_DIR JOBS_DIR   how many guesses in a row match the greedy text (files of
                                                                     the job list `taps`)
  ink_draft_check.py compare DRAFTER_DIR MODEL_DIR OUT_DIR JOBS_DIR  the guesses of our kernels against this file's

Written from the model card and the behavior of vLLM's qwen3_dflash2.py (Apache-2.0, see THIRD_PARTY.md).
"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ink_check import D, VOCAB, Tensors, bf16  # noqa: E402

LAYERS, BLOCK, MASK, WINDOW, GROUPS = 5, 8, 200056, 2048, 144


def rms(x: np.ndarray, weight: np.ndarray | float = 1.0) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * weight


def rope(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """x is [heads, rows, 128], turned by the positions of its rows."""
    angle = pos[:, None].astype(np.float64) * 10000.0 ** (-np.arange(64) / 64)
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    lo, hi = x[..., :64], x[..., 64:]
    return np.concatenate([lo * c - hi * s, hi * c + lo * s], -1)


def narrow(x: np.ndarray) -> np.ndarray:
    """The weights as our kernels keep them: 4 bits of the exponent and 3 of the fraction, from 2^-14 to 3.75 (draft.cuh)."""
    bits = x.astype(np.float32).view(np.uint32) >> 16
    low = 113 << 3
    code = np.clip((((bits & 0x7FFF) + 7 + (bits >> 4 & 1)) >> 4).astype(np.int64) - low, 0, 127).astype(np.uint32)
    return ((bits & 0x8000 | (code + low) << 4) << 16).astype(np.uint32).view(np.float32)


class Drafter:
    def __init__(self, drafter: str, model: str):
        t = Tensors(f"{drafter}/model.safetensors")
        self.w = {k: narrow(t[k]) if k.endswith(("proj.weight", "projection.weight", "fc.weight")) else t[k] for k in t.head}
        m = Tensors(f"{model}/model-00001-of-00001.safetensors")
        self.head = narrow(m["model.llm.unembed.weight"][:VOCAB])
        self.table, self.table_norm = m["model.llm.embed.weight"], m["model.llm.embed_norm.weight"]

    def context(self, taps: np.ndarray, first: int) -> None:
        """Keys and values of the tokens from position `first` on. taps is [tokens, 4 * 2304]."""
        c = rms(taps @ self.w["fc.weight"].T, self.w["hidden_norm.weight"])
        self.first, pos = first, first + np.arange(len(c))
        self.k, self.v = [], []
        for i in range(LAYERS):
            n = f"layers.{i}.self_attn"
            k = (c @ self.w[f"{n}.k_proj.weight"].T).reshape(-1, 8, 128).transpose(1, 0, 2)
            self.k.append(rope(rms(k, self.w[f"{n}.k_norm.weight"]), pos))
            self.v.append((c @ self.w[f"{n}.v_proj.weight"].T).reshape(-1, 8, 128).transpose(1, 0, 2))

    def conv(self, x: np.ndarray, coef: np.ndarray, base: np.ndarray) -> np.ndarray:
        """x [8, 2304], coef [8, 2, 144], base [2, 2304]: this row and the one before it, each with its own weights."""
        c = np.repeat(coef, D // GROUPS, axis=-1) + base[None]
        before = np.concatenate([np.zeros((1, D), np.float32), x[:-1]])
        return c[:, 0] * x + c[:, 1] * before

    def hidden(self, token: int, pos: int) -> np.ndarray:
        """The final states of a block: `token` at `pos` and 7 masks after it. It reads the context before pos."""
        w = self.w
        h = self.table[np.array([token] + [MASK] * (BLOCK - 1))]
        h = rms(h, self.table_norm)
        at = pos + np.arange(BLOCK)
        lo, hi = max(0, pos + BLOCK - WINDOW - self.first), pos - self.first
        for i in range(LAYERS):
            n = f"layers.{i}"
            for part, norm in (("attention_conv", "input_layernorm"), ("mlp_conv", "post_attention_layernorm")):
                x = rms(h, w[f"{n}.{norm}.weight"])
                coef = (x @ w[f"{n}.{part}.kernel_projection.weight"].T).reshape(BLOCK, 2, 2, GROUPS)
                base = w[f"{n}.{part}.base_kernel"]
                x = self.conv(x, coef[:, 0], base[0])
                if part == "attention_conv":
                    a = f"{n}.self_attn"
                    q = (x @ w[f"{a}.q_proj.weight"].T).reshape(BLOCK, 32, 128).transpose(1, 0, 2)
                    k = (x @ w[f"{a}.k_proj.weight"].T).reshape(BLOCK, 8, 128).transpose(1, 0, 2)
                    v = (x @ w[f"{a}.v_proj.weight"].T).reshape(BLOCK, 8, 128).transpose(1, 0, 2)
                    q, k = rope(rms(q, w[f"{a}.q_norm.weight"]), at), rope(rms(k, w[f"{a}.k_norm.weight"]), at)
                    k = np.concatenate([self.k[i][:, lo:hi], k], 1).repeat(4, 0)
                    v = np.concatenate([self.v[i][:, lo:hi], v], 1).repeat(4, 0)
                    s = q @ k.transpose(0, 2, 1) / 128 ** 0.5
                    s = np.exp(s - s.max(-1, keepdims=True))
                    y = (s / s.sum(-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(BLOCK, -1) @ w[f"{a}.o_proj.weight"].T
                else:
                    g = x @ w[f"{n}.mlp.gate_proj.weight"].T
                    y = (g / (1 + np.exp(-g)) * (x @ w[f"{n}.mlp.up_proj.weight"].T)) @ w[f"{n}.mlp.down_proj.weight"].T
                h = h + self.conv(y, coef[:, 1], base[1])
        return rms(h, w["norm.weight"])

    def guess(self, token: int, pos: int) -> tuple[list[int], list[float]]:
        """7 tokens after `token`, and the probability of each among its 16 candidates."""
        h = self.hidden(token, pos)[1:]
        z = h @ self.head.T
        pair = h @ self.w["candidate_selector.hidden_projection.weight"].T
        out, sure = [], []
        for i in range(BLOCK - 1):
            ids = np.argpartition(-z[i], 16)[:16]
            ids = ids[np.lexsort((ids, -z[i][ids]))]
            left = self.w["candidate_selector.predecessor_codebook"][token] * pair[i]
            s = 30 * np.tanh((z[i][ids] + self.w["candidate_selector.successor_codebook"][ids] @ left) / 30)
            token = int(ids[s.argmax()])
            p = np.exp(s - s.max())
            out.append(token)
            sure.append(float(p.max() / p.sum()))
        return out, sure


shared: dict[str, Drafter] = {}  # what the processes of a pool get by fork


def run_length(guess: list[int], truth: list[int]) -> int:
    n = 0
    while n < min(len(guess), len(truth)) and guess[n] == truth[n]:
        n += 1
    return n


def replay(out: str, j: dict, start: int) -> list[tuple[list[float], int, int]]:
    """Decodes the known text of a job as rounds: each starts at the last token, and its kept guesses and one more move it on."""
    ids, d = j["ids"], shared["drafter"]
    taps = bf16(np.fromfile(f"{out}/{j['name']}.taps", np.uint16), (-1, 4 * D))
    d.context(taps, len(ids) - len(taps))
    pos, rows = start - 1, []
    while pos + 1 < len(ids):
        guess, sure = d.guess(ids[pos], pos)
        truth = ids[pos + 1:pos + BLOCK]
        rows.append((sure, run_length(guess, truth), len(truth)))
        pos += rows[-1][1] + 1
    return rows


def accept(drafter: str, model: str, out: str, jobs: str) -> None:
    prompt = json.load(open(f"{jobs}/taps_meta.json"))
    todo = json.load(open(f"{jobs}/taps.json"))
    shared["drafter"] = Drafter(drafter, model)
    with get_context("fork").Pool(min(os.cpu_count() or 1, 16)) as pool:
        runs = pool.starmap(replay, [(out, j, prompt[j["name"]]) for j in todo], chunksize=1)
    for kind in ("4k", "32k", "g"):
        r = [x for j, rows in zip(todo, runs) for x in rows if j["name"].startswith(f"taps_{kind}")]
        print(f"{kind}: {sum(min(n, m) + (n < m or m == 7) for _, n, m in r) / len(r):.3f} tokens per round, {len(r)} rounds", flush=True)
    # Is the drafter right about itself? Guess i counts when all before it were right.
    r = [x for rows in runs for x in rows if x[2] == 7]
    said, real = np.mean([np.cumprod(s) for s, _, _ in r], 0), np.mean([np.arange(7) < n for _, n, _ in r], 0)
    print("kept by place: promised", said.round(3).tolist(), "real", real.round(3).tolist(), flush=True)


def compare(drafter: str, model: str, out: str, jobs: str) -> None:
    """The guesses of our kernels (job list `draft`) against this file's, from the same taps."""
    d = Drafter(drafter, model)
    todo = json.load(open(f"{jobs}/draft.json"))
    ours = {x["name"]: x for x in map(json.loads, (x for x in open(f"{out}/draft.jsonl") if x.startswith("{"))) if x["op"] == "draft"}
    texts = json.load(open(f"{jobs}/taps.json"))
    bad = 0
    for j in todo:
        r, same, gap, lanes = ours[j["name"]], 0, 0.0, len(j["suffixes"])
        for a, own in enumerate(j["suffixes"]):
            ids = j["prefix"] + own
            text = next(x for x in texts if x["ids"][:len(ids)] == ids)
            taps = bf16(np.fromfile(f"{out}/{text['name']}.taps", np.uint16), (-1, 4 * D))
            d.context(taps, len(text["ids"]) - len(taps))
            guess, sure = d.guess(ids[-1], len(ids) - 1)
            mine = r["all"][a]
            n = run_length([x[0] for x in mine], guess)
            same += n == BLOCK - 1
            gap = max([gap] + [abs(mine[i][1] - sure[i]) for i in range(n)])
            if n < BLOCK - 1:
                print(f"  {j['name']} lane {a}: other guess at place {n}, where the drafter is {sure[n]:.3f} sure and we are {mine[n][1]:.3f}")
        alone = r["all"] == r["single"]
        bad += same < lanes - lanes // 8 or not alone or gap > 0.05
        print(f"{j['name']}: {same} of {lanes} blocks equal to numpy, largest gap in confidence {gap:.4f}, one by one the same bits {alone}, {r['all_ms']:.2f} ms for all, {r['one_ms']:.2f} ms for one")
    print("drafter:", "PASS" if not bad else "FAIL")


if __name__ == "__main__":
    {"accept": accept, "compare": compare}[sys.argv[1]](*sys.argv[2:])
