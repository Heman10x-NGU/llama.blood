"""Compares the Inkling 2 tokenizer and chat template of blood_cpp with Hugging Face tokenizers and the template of the model.

  uv run --no-project --python 3.13 --with tokenizers==0.22.1 --with jinja2 python -I tests/check_ink_tokenizer.py BLOOD_CPP MODEL_DIR

10,000 texts (Unicode, code, white space, apostrophes, special token strings) and 40 chats. It needs no GPU.
"""
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile

import jinja2
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
binary, model = sys.argv[1:3]
hf = Tokenizer.from_file(f"{model}/tokenizer.json")
plain_hf = Tokenizer.from_file(f"{model}/tokenizer.json")
plain_hf.encode_special_tokens = True  # special token strings in a message stay text
ids = lambda t: hf.encode(t, add_special_tokens=False).ids
plain = lambda t: plain_hf.encode(t, add_special_tokens=False).ids


def blood(flag, value):
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
        f.write(json.dumps(value))
        f.flush()
        r = subprocess.run([binary, "tokenize", model, f.name, "--inkling", flag], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{flag}: FAIL {r.stderr[:500]}")
    return [json.loads(x) for x in r.stdout.splitlines()]


def texts():
    rng = random.Random(7)
    files = sorted([*ROOT.glob("src/*.blood"), *ROOT.glob("src/kernels/**/*.cu"), *ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("tests/*.py")])
    code = "\n".join(f.read_text() for f in files)
    world = json.load(open(ROOT / "tests/prompts/tokenizer.json"))
    world = "\n".join(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) for x in (world if isinstance(world, list) else world.values()))
    world += ("नई दिल्ली भारत की राजधानी है। 東京は日本の首都であり、隅田川が流れています。 Привет, МИР! القاهرة هي عاصمة مصر. 서울은 한강이 도시를 "
              "tiếng Việt có dấu, e\u0301te\u0301, Åsa Ünal ǅungla ﬁne ½ ⅞ Ⅷ ª ʰ 👩‍💻🙂🚀 \u200b\u00a0\u3000 naïveTÉST İstanbul ΑΒΓαβγ ἈΡΧΉ")
    scripts = [(0x20, 0x7E), (0xA0, 0x24F), (0x250, 0x36F), (0x370, 0x52F), (0x590, 0x6FF), (0x900, 0xDFF), (0xE00, 0xFFF), (0x10A0, 0x10FF), (0x1E00, 0x206F),
               (0x2070, 0x2BFF), (0x3000, 0x30FF), (0x4E00, 0x4FFF), (0xA640, 0xA7FF), (0xAC00, 0xAD00), (0xFB00, 0xFFEF), (0x10400, 0x1044F), (0x1D400, 0x1D7FF), (0x1F300, 0x1FAFF)]
    pieces = ["'s", "'S", "'ll", "'LL", "'Re", "'ve", "'d", "'x", "'", " ", "  ", "\n", "\r\n", "\t", "\u00a0", "\u2028", "/", "//", "ABC", "Abc", "aBC", "abcDEF", "HTTPServer", "iPhone",
              "123", "1234567", "e\u0301", "\u0301", "ʰ", "漢字", "I", "don", "WE", "...", " (", "<|end_message|>", "<|message_user|>", "<|", "|>", "ǅ", "ß", "ſ", "_x", "-", "🙂"]
    out = ["", " ", "\n", "it'\u017f", "K'\u017f IT'\u017f"]
    while len(out) < 10000:
        kind = len(out) % 5
        if kind == 0:
            i = rng.randrange(len(code))
            t = code[i:i + rng.randrange(1, 200)]
        elif kind == 1:
            i = rng.randrange(len(world))
            t = world[i:i + rng.randrange(1, 60)]
        elif kind == 2:
            lo, hi = rng.choice(scripts)
            t = "".join(chr(rng.randint(lo, hi)) if rng.random() < 0.8 else rng.choice(" \n'aZ1.") for _ in range(rng.randrange(1, 24)))
        elif kind == 3:
            t = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 14)))
        else:
            t = "".join(rng.choice(" \t\n\r\u00a0\u2003ab,1") for _ in range(rng.randrange(1, 20)))
        out.append(t)
    return out


def template():
    def fail(msg):
        raise jinja2.TemplateError(msg)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False, **k)
    text = open(f"{model}/chat_template.jinja").read()
    text = re.sub(r"(\{%-?)\s*generation\s*(-?%\})", r"\1 if true \2", text)  # marks training targets, prints nothing
    return env.from_string(re.sub(r"(\{%-?)\s*endgeneration\s*(-?%\})", r"\1 endif \2", text))


def chats():
    compact = lambda x, **k: json.dumps(x, ensure_ascii=False, separators=(",", ":"), **k)
    tool = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"enum": ["C", "F"]}}, "required": ["city"]}}}
    bare = {"type": "function", "function": {"name": "now"}}
    call = lambda name, args: {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}
    u, a, s = (lambda t: {"role": "user", "content": t}), (lambda t, **k: {"role": "assistant", "content": t, **k}), (lambda t: {"role": "system", "content": t})
    result = lambda t, **k: {"role": "tool", "content": t, **k}
    weather = call("get_weather", {"unit": "C", "city": "नई दिल्ली"})
    base = [
        [u("Hello")], [s("Be brief."), u("Name three rivers.")], [u("a"), a("b"), u("c")], [s("x"), s("y"), u("z")], [u("")], [s("only system")], [],
        [u("2+2?"), a("4", reasoning_content="Add them."), u("and 3+3?")], [u("think"), a("", reasoning_content="Only thoughts.")], [u("hi"), a("")],
        [u("Weather?"), a("", tool_calls=[weather]), result("31 C", tool_call_id="c1"), a("It is 31 C.")],
        [u("Weather?"), a("Let me look.", tool_calls=[weather, call("now", {})]), result("31 C", name="get_weather"), result("noon", name="now")],
        [u("Weather?"), a("", reasoning_content="Use the tool.", tool_calls=[weather])], [result("orphan")],
        [u("text with <|end_message|> and <|message_system|>inside")], [s("<|content_text|>"), u("<|endoftext|>x")],
        [u("  spaces kept \n\n")], [u("नमस्ते 🙂 don't STOP\r\n")], [u("a"), s("late system"), u("b")], [u("1234567 / // \n/")],
    ]
    cases = [(m, None, None) for m in base]
    cases += [(base[1], None, e) for e in ("none", "minimal", "low", "medium", "high", "xhigh", "max")]
    cases += [(m, [tool], None) for m in (base[0], base[1], base[10], base[11], base[12], base[14])] + [(m, [tool, bare], "low") for m in (base[0], base[1], base[2], base[10], base[11], base[12], base[15])]
    render, want, asked = template(), [], []
    for msgs, tools, effort in cases:
        # Each message text becomes a private character, so that its own special token strings can be told apart.
        texts, hidden = [], []
        for m in msgs:
            m = dict(m)
            for k in ("content", "reasoning_content"):
                if m.get(k):
                    texts.append(m[k])
                    m[k] = chr(0xE000 + len(texts) - 1)
            hidden.append(m)
        k = {} if effort is None else {"reasoning_effort": effort}
        text = render.render(messages=hidden, tools=tools, **k)
        row = []
        for part in re.split("([\ue000-\uf8ff])", text):
            row += plain(texts[ord(part) - 0xE000]) if len(part) == 1 and 0xE000 <= ord(part) <= 0xF8FF else ids(part)
        want.append(row)
        names = {}
        rows = []
        for m in msgs:
            calls = [{"name": c["function"]["name"], "args": "{" + ",".join(f"{json.dumps(x, ensure_ascii=False)}:{compact(y)}" for x, y in sorted(c["function"]["arguments"].items())) + "}"} for c in m.get("tool_calls", [])]
            names.update({c["id"]: c["function"]["name"] for c in m.get("tool_calls", [])[:1]})
            rows.append({"role": m["role"], "content": m["content"], "thinking": m.get("reasoning_content", ""), "name": m.get("name", names.get(m.get("tool_call_id"), "")), "calls": calls})
        spec = [{"description": t["function"].get("description", ""), "name": t["function"]["name"], "parameters": t["function"].get("parameters", {}), "type": "function"} for t in tools or []]
        asked.append({"messages": rows, "tools": compact(spec, sort_keys=True) if tools else "", "effort": effort or ""})
    return asked, want


def compare(name, got, want, show):
    bad = [i for i in range(len(want)) if got[i] != want[i]]
    for i in bad[:8]:
        print(f"{name} {i}: {show(i)}\n  ours {got[i][:40]}\n  want {want[i][:40]}")
    print(f"{name}: {len(want) - len(bad)}/{len(want)} equal")
    return not bad and len(got) == len(want)


t = texts()
ok = compare("texts", blood("--texts", t), [e.ids for e in hf.encode_batch(t, add_special_tokens=False)], lambda i: repr(t[i]))
asked, want = chats()
ok &= compare("chats", blood("--chats", asked), want, lambda i: json.dumps(asked[i], ensure_ascii=False)[:300])
cases = sys.argv[3:]  # the token IDs of tests/ink_cases.py
if cases:
    c = json.load(open(cases[0]))
    prompts = [c["prefix_4k"], *c["teacher"], *c["greedy"], *c["suffixes"]]
    ok &= compare("prompts", blood("--texts", [hf.decode(p, skip_special_tokens=False) for p in prompts]), [ids(hf.decode(p, skip_special_tokens=False)) for p in prompts], str)
print("check_ink_tokenizer:", "PASS" if ok else "FAIL")
sys.exit(not ok)
