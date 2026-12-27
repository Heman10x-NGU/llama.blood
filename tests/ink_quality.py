"""Does Inkling 2 Mini answer as well here as in the reference? The same prompts go to both servers (bench/ink_http.py replies).

  ink_quality.py prompts OUT.json                                 downloads the questions and writes the prompts
  ink_quality.py rest OUT.json                                    the same for the other 64 problems of HumanEval alone
  ink_quality.py score PROMPTS.json BLOOD_CPP MODEL REPLIES.json...   scores the replies

math: the first 100 questions of the GSM8K test set, right when the last number of the reply is the answer.
code: the first 100 problems of HumanEval, right when the reply passes the tests of the problem. It runs code that a model wrote.
long: 20 requests for long texts of up to 4,096 tokens. A reply loops when 16 tokens or fewer come 8 times in a row, over 128 tokens or more.
"""
import gzip
import json
import re
import subprocess
import sys
import tempfile
import urllib.request

MATH = "https://cdn.jsdelivr.net/gh/openai/grade-school-math@3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
CODE = "https://cdn.jsdelivr.net/gh/openai/human-eval@b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
LONG = (
    "Write a complete, commented implementation of a red-black tree in C with insert, delete, search, and a test program.",
    "Write a short story of about 2,500 words about a lighthouse keeper who receives letters from the future.",
    "Prove that there are infinitely many primes in four different ways, with every step written out.",
    "Write a full tutorial on how TCP congestion control works, from slow start to BBR, with examples and numbers.",
    "Write a Python program that plays chess with alpha-beta search, including move generation, and explain each part.",
    "Give a detailed history of the printing press and its effects on Europe between 1450 and 1650.",
    "Design a database schema for a hospital with at least 15 tables. Give the SQL and explain each table.",
    "Explain the proof of Gödel's first incompleteness theorem to a student of computer science, in full detail.",
    "Write a dialogue between Newton and Einstein about gravity, at least 2,000 words.",
    "Write a tokenizer, a parser, and an interpreter for a small language with functions and closures in JavaScript.",
    "List 60 different uses of a paper clip, each with one sentence of explanation.",
    "Write a guide to growing tomatoes, from choosing seeds to storing the harvest, month by month.",
    "Compute the first 40 rows of a table with n, n squared, n cubed, and whether n is prime. Show the table, then discuss patterns in it.",
    "Write a business plan for a bakery in a town of 20,000 people, with a budget for three years.",
    "Explain how a modern GPU runs a matrix multiplication, from the source code to the transistors.",
    "Write unit tests in Go for an LRU cache with expiry, then write the cache.",
    "Translate this sentence into 25 languages and comment on the grammar of each: The old bridge was closed because of the storm.",
    "Write an essay of 2,500 words on whether mathematics is discovered or invented.",
    "Derive the quadratic formula, the cubic formula, and explain why there is no such formula for degree five.",
    "Write a role-playing adventure for four players with a map in text, ten rooms, monsters, and treasure.",
)


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def code(first: int, last: int) -> list[dict]:
    items = []
    for i, line in enumerate(gzip.decompress(get(CODE)).decode().splitlines()[first:last], first):
        x = json.loads(line)
        items.append({"id": f"code{i}", "max_tokens": 3072, "start": x["prompt"], "test": x["test"] + f"\ncheck({x['entry_point']})\n",
                      "prompt": f"Complete this Python function. Reply with the whole function, with its imports, in one code block.\n\n```python\n{x['prompt']}```"})
    return items


def prompts(out: str) -> None:
    items = []
    for i, line in enumerate(get(MATH).decode().splitlines()[:100]):
        x = json.loads(line)
        items.append({"id": f"math{i}", "max_tokens": 3072, "answer": x["answer"].split("####")[1].strip().replace(",", ""),
                      "prompt": x["question"] + "\n\nEnd your reply with a line that has only the final number."})
    items += code(0, 100)
    items += [{"id": f"long{i}", "max_tokens": 4096, "prompt": x} for i, x in enumerate(LONG)]
    json.dump(items, open(out, "w"))
    print(f"prompts: PASS, {len(items)}")


def rest(out: str) -> None:
    items = code(100, 164)
    json.dump(items, open(out, "w"))
    print(f"rest: PASS, {len(items)}")


def passes(item: dict, text: str) -> bool:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return False
    # The start of the problem has the imports and helpers that the reply may leave out.
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.py", "w").write("\n".join((item["start"] + "    pass\n", max(blocks, key=len), item["test"])))
        try:
            return subprocess.run([sys.executable, "-I", "t.py"], cwd=d, capture_output=True, timeout=20).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def loops(ids: list[int]) -> bool:
    for period in range(1, 17):
        run = 0
        for i in range(period, len(ids)):
            run = run + 1 if ids[i] == ids[i - period] else 0
            if run + period >= max(128, 8 * period):
                return True
    return False


def score(prompts_path: str, binary: str, model: str, files: list[str]) -> None:
    items = {x["id"]: x for x in json.load(open(prompts_path))}
    for f in files:
        r = json.load(open(f))
        wrong = {"math": [], "code": [], "long": []}
        for x in r["replies"]:
            kind, item = x["id"][:4], items[x["id"]]
            if kind == "math":
                numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", x["text"])
                ok = bool(numbers) and float(numbers[-1].replace(",", "")) == float(item["answer"])
            elif kind == "code":
                ok = passes(item, x["text"])
            else:
                open("/tmp/text", "w").write(x["thinking"] + "\n" + x["text"])
                out = subprocess.run([binary, "tokenize", model, "/tmp/text", "--inkling"], capture_output=True, text=True, check=True).stdout
                ok = not loops([int(v) for v in re.findall(r"\d+", out)])
            if not ok:
                wrong[kind].append(x["id"])
        cut = [x["id"] for x in r["replies"] if x["why"] == "length"]
        n = len(r["replies"])
        right = {k: sum(x["id"].startswith(k) for x in r["replies"]) - len(wrong[k]) for k in wrong}
        print(json.dumps({"file": f.split("/")[-1], "math": right["math"], "code": right["code"], "long without a loop": right["long"],
                          "replies": n, "mean tokens": round(r["tokens"] / n), "cut": cut, "wrong": wrong}))


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        prompts(sys.argv[2])
    elif sys.argv[1] == "rest":
        rest(sys.argv[2])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
