"""Inkling 2 Mini over HTTP, on one machine.

  ink_http.py check BINARY MODEL_DIR OUT.json            both APIs of llama-blood-server, and that no way to reuse a prompt changes a token
  ink_http.py agents OUT.json MODEL_NAME PROMPT.txt AGENTS TEMPERATURES ROUNDS RESTARTS CMD...   coding agents on one repository, for any OpenAI-style server
  ink_http.py replies OUT.json MODEL_NAME PROMPTS.json AGENTS CMD...   replies for tests/ink_quality.py, from any such server
  ink_http.py needles OUT.json DATA_DIR PORT             the speed of one stream after the prompts of the retrieval test, one of each length

`agents` sends AGENTS requests at the same time. All have PROMPT.txt as the system message and a question of their own, and get 512
tokens, also when the model would end its reply before. First all rounds run once with another document and short
replies, so that no server compiles while the clock runs. The first round is cold: the server has not seen the prompt. Then
come ROUNDS rounds for each temperature, with the same system message in the server's memory. RESTARTS starts the server again that
many times for one more round, which finds the prompt on the disk when the server keeps it there.
"""
import concurrent.futures
import dataclasses
import http.client
import json
import statistics
import subprocess
import sys
import threading
import time

from http_bench import Server

NEW = 512
REPO = "/results/headline/repo_32k.txt"
QUESTIONS = (
    "Explain how the tokenizer turns text into token IDs, step by step, and name the functions that do each step.",
    "Review the error handling in this code. List every place where an error could be lost, and how you would fix it.",
    "Write unit tests for the chat template code. Cover system messages, empty messages, and text that looks like a marker.",
    "Describe the data structures in these files in a table, with their fields and what each field is for.",
    "Which functions here read untrusted input? For each one, explain what it checks and what it does not check.",
    "Write developer documentation for the command line: every command, its flags, its defaults, and an example.",
    "Find the hot loops in this code and suggest how to make each one faster. Show the changed code.",
    "Explain how memory for the GPU is laid out and who frees each buffer.",
    "Port the smallest complete function you can find to Python, with type hints and a docstring, and explain the differences.",
    "What would have to change to support another model family? Go through the files one by one.",
    "Write a design note about how several agents share one prompt in this code, for a new member of the team.",
    "List all constants in these files, what they mean, and what would break if each one were twice as large.",
    "Suggest better names for ten functions or variables, and explain each choice.",
    "Explain the terminal drawing code. How does it avoid flicker, and what happens in a very small window?",
    "Write a changelog entry and a migration guide for a change that makes the context size a required flag.",
    "Look for off-by-one errors. Go through the loops with indexes and prove for each one that its bounds are right.",
)


@dataclasses.dataclass
class Reply:
    """What a client saw of one streamed reply. Times are in seconds of the monotonic clock."""
    start: float
    first: float
    last: float
    tokens: int
    prompt_tokens: int
    thinking: str
    text: str
    calls: list[dict]
    why: str


def post(port: int, path: str, body: dict) -> tuple[int, dict]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    out = r.status, json.loads(r.read())
    c.close()
    return out


def stream(port: int, body: dict, gate: threading.Barrier | None = None, give_up: int = 0) -> Reply:
    """One streamed chat. With `give_up` the client hangs up after that many chunks with text."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.connect()
    if gate:
        gate.wait()
    start = time.monotonic()
    c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:400]}")
    chunks: list[tuple[float, bytes]] = []
    while b := r.read1(65536):
        chunks.append((time.monotonic(), b))
        if give_up and len(chunks) >= give_up:
            break
    c.close()
    out, usage, buf = Reply(start, 0, 0, 0, 0, "", "", [], ""), None, b""
    for t, b in chunks:
        buf += b
        *found, buf = buf.split(b"\n")
        for line in found:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise RuntimeError(str(d))
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                text = delta.get("content") or ""
                out.thinking, out.text, out.why = out.thinking + think, out.text + text, ch.get("finish_reason") or out.why
                out.calls += delta.get("tool_calls") or []
                if think or text or delta.get("tool_calls"):
                    out.first, out.last = out.first or t, t
    if not give_up:
        if not usage or not out.first:
            raise RuntimeError(f"incomplete stream: {chunks[-3:]}")
        out.tokens, out.prompt_tokens = usage["completion_tokens"], usage["prompt_tokens"]
    return out


def together(port: int, bodies: list[dict]) -> list[Reply]:
    out: list[Reply | None] = [None] * len(bodies)
    gate = threading.Barrier(len(bodies))

    def go(i: int) -> None:
        out[i] = stream(port, bodies[i], gate)
    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if None in out:
        raise RuntimeError("a request failed")
    return out


def ask(system: str, question: str, new: int, model: str = "m", **more) -> dict:
    return {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}], "max_tokens": new, "temperature": 0, **more}


class Peak:
    """The most GPU memory in use while it runs, as the driver reports it."""

    def __enter__(self) -> "Peak":
        self.mib, self.on = 0, True
        self.t = threading.Thread(target=self.watch)
        self.t.start()
        return self

    def watch(self) -> None:
        while self.on:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            self.mib = max(self.mib, int(r.stdout.split()[0]))
            time.sleep(0.25)

    def __exit__(self, *_) -> None:
        self.on = False
        self.t.join()


def agents(out: str, model: str, prompt: str, count: int, temps: list[float], rounds: int, restarts: int, cmd: list[str]) -> None:
    system = open(prompt, encoding="utf-8").read()
    res = {"cmd": cmd, "agents": count, "prompt": prompt, "rounds": []}

    def send(srv: Server, text: str, new: int, temp: float, k: int) -> list[Reply]:
        # Later rounds shift the questions, so that no agent finds its own question in the server's memory. Nor do agents share one.
        return together(srv.port, [ask(text, QUESTIONS[(i + k) % 16] + (f" This is part {k + 1 + i // 16 * 8} of the job." if k or i >= 16 else ""), new, model, ignore_eos=True, temperature=temp, seed=16 * k + i) for i in range(count)])

    def one(srv: Server, kind: str, temp: float, k: int) -> None:
        s = send(srv, system, NEW, temp, k)
        t0, end = min(x.start for x in s), max(x.last for x in s)
        tokens = sum(x.tokens for x in s)
        row = {"kind": kind, "temperature": temp, "job_s": end - t0, "tokens": tokens, "tok_s": tokens / (end - t0), "ttft_ms": [round((x.first - x.start) * 1e3, 1) for x in s],
               "agent_tok_s": [round((x.tokens - 1) / (x.last - x.first), 1) for x in s], "decode_tok_s": tokens / (end - min(x.first for x in s)),
               "agent_tokens": [x.tokens for x in s], "prompt_tokens": s[0].prompt_tokens, "texts": [x.thinking + "\n----\n" + x.text for x in s]}
        res["rounds"].append(row)
        print(f"{kind} T={temp}: job {row['job_s']:.2f} s, {tokens} tokens, {row['tok_s']:.0f} tok/s, first token {statistics.median(row['ttft_ms']):.0f} ms (last agent {max(row['ttft_ms']):.0f}),"
              f" slowest agent {min(row['agent_tok_s']):.0f} tok/s, prompt {row['prompt_tokens']}", flush=True)

    with Peak() as peak:
        for start in range(1 + restarts):
            srv = Server(cmd, wait=420)
            try:
                res.setdefault("start_s", []).append(srv.start_s)
                if not start:
                    # A rehearsal of every round with another document, so that no round has to compile or capture anything.
                    for k in range(1 + rounds * len(temps)):
                        send(srv, "\n".join(reversed(system.split("\n"))), 24, temps[max(k - 1, 0) // rounds], k)
                    time.sleep(0.5)
                one(srv, "restarted" if start else "cold", temps[0], 0)
                for k in range(0 if start else rounds * len(temps)):
                    time.sleep(0.5)  # llama-blood-server writes a new prompt to the disk once nobody waits, which takes 0.2 s
                    one(srv, "warm", temps[k // rounds], k + 1)
                res["log"] = srv.tail(3000)
                time.sleep(1.0 if restarts else 0)  # a snapshot is written once nobody waits
            except Exception:
                print(srv.tail(4000), flush=True)
                raise
            finally:
                srv.close()
    res["peak_mib"] = peak.mib
    for t in temps:
        r = [x for x in res["rounds"] if x["kind"] == "warm" and x["temperature"] == t]
        mid = lambda f: (lambda v: f"{statistics.median(v):.0f} ({min(v):.0f} to {max(v):.0f})")([f(x) for x in r])
        print(f"warm T={t}, median and range: {mid(lambda x: x['tok_s'])} tok/s, first token {mid(lambda x: statistics.median(x['ttft_ms']))} ms, slowest agent {mid(lambda x: min(x['agent_tok_s']))} tok/s", flush=True)
    print(f"peak {peak.mib} MiB, start {res['start_s'][0]:.1f} s", flush=True)
    json.dump(res, open(out, "w"))


def replies(out: str, model: str, prompts: str, count: int, cmd: list[str]) -> None:
    """Greedy replies to [{"id", "prompt", "max_tokens"}], `count` at a time."""
    items = json.load(open(prompts))
    srv = Server(cmd, wait=420)
    try:
        body = lambda x: {"model": model, "messages": [{"role": "user", "content": x["prompt"]}], "max_tokens": x["max_tokens"], "temperature": 0}
        # A rehearsal with the words in reverse. vLLM still gets faster for minutes after it, so its tok/s here is no steady speed.
        back = [body({"prompt": " ".join(reversed(x["prompt"].split())), "max_tokens": 64}) for x in items[:2 * count]]
        for i in (0, count):
            together(srv.port, back[i:i + count])
        t = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(count) as pool:
            got = list(pool.map(lambda x: stream(srv.port, body(x)), items))
        took = time.monotonic() - t
    except Exception:
        print(srv.tail(4000), flush=True)
        raise
    finally:
        srv.close()
    tokens = sum(x.tokens for x in got)
    json.dump({"cmd": cmd, "start_s": srv.start_s, "seconds": took, "tokens": tokens, "replies": [{"id": x["id"], "thinking": r.thinking, "text": r.text, "tokens": r.tokens, "why": r.why, "prompt_tokens": r.prompt_tokens,
                                                                         "first_s": r.first - r.start, "last_s": r.last - r.start} for x, r in zip(items, got)]}, open(out, "w"))
    print(f"replies: PASS, {len(got)} replies, {tokens} tokens in {took:.1f} s, {tokens / took:.0f} tok/s, {sum(r.why == 'length' for r in got)} cut", flush=True)


def needles(out: str, data: str, port: int) -> None:
    seen: dict[int, dict] = {}
    for line in open(f"{data}/examples.jsonl"):
        x = json.loads(line)
        if x["context_length"] not in seen:
            r = stream(port, ask("", "", 1024) | {"messages": [{"role": "user", "content": open(f"{data}/prompts/{x['prompt_sha256']}.txt").read()}], "reasoning_effort": "none"})
            seen[x["context_length"]] = {"id": x["id"], "prompt_tokens": r.prompt_tokens, "tokens": r.tokens, "first_s": r.first - r.start, "decode_tok_s": (r.tokens - 1) / (r.last - r.first), "hit": x["expected"] in r.text}
            print(seen[x["context_length"]], flush=True)
    json.dump(seen, open(out, "w"))


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def check(binary: str, model: str, out: str) -> None:
    repo = open(REPO, encoding="utf-8").read()
    results: dict[str, object] = {}
    bad: list[str] = []

    def want(name: str, ok: bool, more: object = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name} {more}", flush=True)
        results[name] = [bool(ok), str(more)]
        if not ok:
            bad.append(name)

    subprocess.run("rm -rf /tmp/kv", shell=True, check=True)
    cmd = [binary, model, "--port", "{port}", "--ctx", "40000", "--kv-cache-dir", "/tmp/kv"]
    srv = Server([*cmd, "--spec", "dflash2"])
    p = srv.port
    try:
        # The two APIs, with and without streaming.
        q = {"model": "m", "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}], "max_tokens": 300, "temperature": 0}
        s = stream(p, q)
        code, j = post(p, "/v1/chat/completions", q)
        m = j["choices"][0]["message"]
        want("openai answer", "Paris" in s.text and s.thinking and s.why == "stop", (s.thinking[:60], s.text))
        want("openai without streaming is the same", code == 200 and (m["content"], m["reasoning_content"]) == (s.text, s.thinking) and j["usage"]["completion_tokens"] == s.tokens)
        quick = stream(p, {**q, "reasoning_effort": "none"})
        want("effort none", "Paris" in quick.text and len(quick.thinking) < len(s.thinking), (quick.thinking, quick.text, quick.tokens))
        a = {k: v for k, v in q.items()}
        code, j = post(p, "/v1/messages", {**a, "thinking": {"type": "adaptive"}})
        want("anthropic answer", code == 200 and [b["type"] for b in j["content"]] == ["thinking", "text"] and j["content"][1]["text"] == s.text and j["stop_reason"] == "end_turn", j["content"][-1])
        code, j = post(p, "/v1/messages", a)
        want("anthropic answer without thinking", code == 200 and [b["type"] for b in j["content"]] == ["text"] and "Paris" in j["content"][0]["text"])
        stop = stream(p, {**q, "reasoning_effort": "none", "stop": ["Paris"]})
        want("a stop string", "Paris" not in stop.text and stop.why == "stop", repr(stop.text))
        want("bad requests", post(p, "/v1/chat/completions", {**q, "reasoning_effort": "huge"})[0] == 400 and post(p, "/v1/chat/completions", {**q, "temperature": -1})[0] == 400)

        # A tool call and the answer after its result.
        msgs = [{"role": "user", "content": "What is the weather in Oslo? Use the tool."}]
        t = stream(p, {**q, "messages": msgs, "tools": [TOOL]})
        call = t.calls[0]["function"] if t.calls else {}
        want("openai tool call", t.why == "tool_calls" and call.get("name") == "get_weather" and json.loads(call["arguments"]) == {"city": "Oslo"}, call)
        if t.calls:
            msgs += [{"role": "assistant", "content": t.text or None, "reasoning_content": t.thinking, "tool_calls": [{k: v for k, v in t.calls[0].items() if k != "index"}]},
                     {"role": "tool", "tool_call_id": t.calls[0]["id"], "content": "14 degrees and rain"}]
            t2 = stream(p, {**q, "messages": msgs, "tools": [TOOL]})
            want("the answer uses the result", "14" in t2.text and "rain" in t2.text.lower(), t2.text)
        tool = {"name": "get_weather", "description": "The weather in a city now.", "input_schema": TOOL["function"]["parameters"]}
        code, j = post(p, "/v1/messages", {**a, "messages": [{"role": "user", "content": "What is the weather in Oslo? Use the tool."}], "tools": [tool]})
        use = [b for b in j.get("content", []) if b["type"] == "tool_use"]
        want("anthropic tool call", code == 200 and j["stop_reason"] == "tool_use" and use and use[0]["input"] == {"city": "Oslo"}, use)

        # Every way to reuse a prompt gives the tokens of a new one. Greedy tokens do not depend on the other requests.
        qs = [ask(repo, x, 96) for x in QUESTIONS[:4]]
        both = lambda s: [x.thinking + "|" + x.text for x in s]
        ms = lambda s: [round((x.first - x.start) * 1e3) for x in s]
        cold = together(p, qs)
        want("cold", all(x.tokens == 96 or x.why == "stop" for x in cold), f"first tokens after {ms(cold)} ms, prompt {cold[0].prompt_tokens}, tokens {[x.tokens for x in cold]}")
        time.sleep(0.5)  # the server writes the prompt to the disk once nobody waits
        warm = together(p, qs)
        want("the same prompts again", both(warm) == both(cold), f"{ms(warm)} ms")
        alone = [stream(p, x) for x in qs[:3]]
        want("one after another, each goes back in the prompt", both(alone) == both(cold)[:3], f"{ms(alone)} ms")
        talk = {**qs[0], "messages": qs[0]["messages"] + [{"role": "assistant", "content": "The tokenizer splits words first."}, {"role": "user", "content": "And then?"}]}
        turn = stream(p, talk)

        # A request that joins others, one whose client hangs up, and seeds.
        got: list[Reply] = []
        slow = threading.Thread(target=lambda: got.append(stream(p, {**qs[1], "max_tokens": 400})))
        slow.start()
        time.sleep(0.8)
        late = stream(p, qs[1])
        slow.join()
        want("a request that comes later", both([late]) == both(cold)[1:2] and both(got)[0].replace("|", "").startswith(both(cold)[1].replace("|", "")), f"{ms([late])} ms")
        stream(p, {**qs[2], "max_tokens": 2000}, give_up=5)
        time.sleep(0.5)
        c = http.client.HTTPConnection("127.0.0.1", p)
        c.request("GET", "/health")
        h = json.loads(c.getresponse().read())
        want("a client that hangs up frees its row", h["active"] == 0 and h["queued"] == 0, h)
        hot = {**qs[3], "temperature": 0.8, "seed": 5}
        hot2 = {**hot, "top_k": 40, "top_p": 0.95, "min_p": 0.05}
        drawn = [stream(p, hot), stream(p, hot2)]
        want("draws depend on the seed only", both(together(p, [hot, qs[0], hot2])) == [both(drawn)[0], both(cold)[0], both(drawn)[1]] and both(drawn)[0] != both(cold)[3])
        time.sleep(1.0)
        print(srv.tail(1500), flush=True)
    except Exception:
        print(srv.tail(3000), flush=True)
        raise
    finally:
        srv.close()

    # A new process without speculation.
    srv = Server(cmd)
    try:
        again = together(srv.port, qs)
        want("a new process without guesses", both(again) == both(cold), f"{ms(again)} ms")
        turn2 = stream(srv.port, talk)
        want("the next turn of a chat", both([turn2]) == both([turn]), f"{ms([turn])} ms with the turn before in memory, {ms([turn2])} ms")
        drawn2 = [stream(srv.port, hot), stream(srv.port, hot2)]
        want("draws without guesses", both(drawn2) == both(drawn))
    finally:
        srv.close()

    # With guesses again. The files of a model with a drafter are its own, so this is the first process that can use one.
    srv = Server([*cmd, "--spec", "dflash2"])
    try:
        disk = together(srv.port, qs)
        want("after a restart, from the disk", both(disk) == both(cold) and max(ms(disk)) < min(ms(cold)) / 5, f"{ms(disk)} ms")
        print(srv.tail(1500), flush=True)
    finally:
        srv.close()
    json.dump(results, open(out, "w"))
    print("server:", "PASS" if not bad else f"FAIL {bad}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(*sys.argv[2:5])
    elif sys.argv[1] == "needles":
        needles(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        o, name, file, n, *command = sys.argv[2:]
        if sys.argv[1] == "replies":
            replies(o, name, file, int(n), command)
        else:
            t, r, again, *command = command
            agents(o, name, file, int(n), [float(x) for x in t.split(",")], int(r), int(again), command)
