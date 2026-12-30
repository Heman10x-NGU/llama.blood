# INK-M2a: the end-to-end parity gate, and the limits that replaced it

Status on 2026-12-27: resolved. The first version of this gate used fixed limits that the reference itself does not
meet. The plan's owner approved limits that are relative to the noise of the reference. `tests/ink_check.py` checks them and
prints PASS or FAIL.

## Command

```bash
modal run bench/modal_inkling.py::ours --stages parity
modal run bench/modal_inkling.py::check --modes sublayers,teacher,greedy
```

## Limits and results

| Check | Limit | Ours against vLLM | vLLM against itself |
|---|---|---|---|
| Mean KL, 2,048 teacher-forced positions | 1.15 times vLLM against itself | 0.0206 (0.995 times) | 0.0207 |
| Loss on the text | at most 0.005 above vLLM | 1.6829 | 1.6878 (prompt path), 1.6925 (decode path) |
| Each of the 48 visits, given the inputs of the reference | relative error 0.005 | 0.0020 | |
| The inputs that each visit makes for the next one | relative error 0.005 | 0.0022 | |

KL is the KL divergence, which measures how far apart two sets of token probabilities are. "vLLM against itself"
compares its prompt path with its decode path.

These numbers have no limit: p99 KL 0.155 (vLLM against itself 0.186), same top token 94.6% (94.1%), and greedy texts
that differ from vLLM at a margin above 0.10: 16 of 22 (13 of 20 for vLLM alone against vLLM in batches of 4).

## Why the fixed limits (mean KL 0.002, same top token 99%) cannot hold

vLLM rounds each attention weight to 16 bits before it multiplies the values, so its result depends on how it splits the
keys. It splits them in one way for prompts and in another way for decoding. The experts then round their inputs to 4
bits, which turns a tiny difference into a different code. A layer enlarges a small difference about 40 times.

## A bug that the relative limit caught

A faster `ik_post` read the last block of the pass before while the same launch still had to update it. Only the inputs of
visits 18 and 30 were wrong, so the check of the visits with reference inputs passed, and the mean KL rose to 1.47 times
vLLM's noise. The last row of the table was added because of it.
