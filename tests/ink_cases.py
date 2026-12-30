"""Writes the token IDs that every Inkling 2 Mini check uses, so all engines get the same input.

  uv run --no-project --python 3.13 --with tokenizers==0.22.1 --with jinja2 python tests/ink_cases.py MODEL_DIR OUT.json

The text comes from this repo at a fixed commit, so a later edit cannot change a case.
"""
import hashlib
import json
import re
import subprocess
import sys

import jinja2
from tokenizers import Tokenizer

COMMIT = "b725c79"
FILES = ["README.md", "docs/PLAN.md", "src/cuda_bridge.c", "src/tokenizer.blood", "tests/ref_numpy.py", "src/kernels/matmul_dec.metal",
         "src/scheduler.blood", "docs/blood-ref/references/language.md", "src/kernels/cuda/attn.cu", "bench/modal_cuda.py"]
WORLD = """नई दिल्ली भारत की राजधानी है। यमुना नदी शहर के पूर्व में बहती है। 東京は日本の首都であり、世界最大級の都市圏です。隅田川が流れています。
Ciudad de México es una de las ciudades más grandes de América. Привет, мир! Москва стоит на Москве-реке. القاهرة هي عاصمة مصر وتقع على نهر النيل.
서울은 대한민국의 수도이며 한강이 도시를 가로지릅니다. La tour Eiffel a été construite en 1889 pour l'Exposition universelle. 🙂🚀 ½ ⅞ ﬁ Ǆ ʰ
The integral of x^2 from 0 to 3 is 9. If a train leaves at 14:35 and arrives at 17:05, the trip takes 2 hours and 30 minutes. """
PROMPTS = [
    "Name three rivers in India.", "What is 17 * 23? Show the steps.", "Write a Python function that reverses a linked list.",
    "Explain why the sky is blue in two sentences.", "Translate 'good morning, my friend' into French, Hindi, and Japanese.",
    "List the first ten prime numbers.", "What does the CUDA Graph API do?", "Write a haiku about winter rain.",
    "Give me a JSON object with keys name, age, and city for a fictional person.", "Summarize the plot of Romeo and Juliet in one paragraph.",
    "How do I undo the last git commit but keep my changes?", "What is the capital of Australia, and why is it not Sydney?",
    "Convert 98.6 degrees Fahrenheit to Celsius.", "Write a SQL query that finds the second highest salary in a table.",
    "What is the difference between a mutex and a semaphore?", "Tell me a short story about a robot who learns to paint.",
    "Fix this code: for i in range(10) print(i)", "Who wrote The Origin of Species, and when was it published?",
    "Explain grouped-query attention to a new engineer.", "Give three tips for a job interview.",
]
SUFFIX = ["Summarize the main idea.", "List every file name above.", "Find one possible bug.", "Write a unit test.", "Explain the build steps.",
          "What does the scheduler do?", "Describe the memory layout.", "Which part is slowest?", "Rewrite the first paragraph.", "Name the kernels.",
          "How are errors reported?", "What is the license?", "Give a short title.", "Which GPUs are supported?", "What would you test next?", "Say it in Hindi."]


def main():
    d, out = sys.argv[1], sys.argv[2]
    tok = Tokenizer.from_file(f"{d}/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    texts = [subprocess.run(["git", "show", f"{COMMIT}:{f}"], capture_output=True, check=True, text=True).stdout for f in FILES]

    def fail(msg):
        raise jinja2.TemplateError(msg)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False, **k)
    # Transformers adds a generation tag to Jinja. It marks training targets and prints nothing.
    text = open(f"{d}/chat_template.jinja").read()
    text = re.sub(r"(\{%-?)\s*generation\s*(-?%\})", r"\1 if true \2", text)
    chat = env.from_string(re.sub(r"(\{%-?)\s*endgeneration\s*(-?%\})", r"\1 endif \2", text))
    render = lambda t: chat.render(messages=[{"role": "user", "content": t}], add_generation_prompt=True)

    book = enc("\n\n".join(f"=== {f} ===\n{t}" for f, t in zip(FILES, texts)))
    assert len(book) >= 32768, len(book)
    sources = texts[:7] + [WORLD * 4]
    cases = {
        "teacher": [enc(t)[40:296] for t in sources],
        "greedy": [enc(render(p)) for p in PROMPTS],
        "prefix_4k": book[:4096],
        "prefix_32k": book[:32768],
        "suffixes": [enc(f"\n\nTask: {s}\nAnswer:") for s in SUFFIX],
    }
    assert all(len(t) == 256 for t in cases["teacher"])
    body = json.dumps(cases)
    open(out, "w").write(body)
    print("sha256", hashlib.sha256(body.encode()).hexdigest(), {k: len(v) for k, v in cases.items()}, "greedy lengths", [len(g) for g in cases["greedy"]])
    print(repr(render(PROMPTS[0])))


main()
