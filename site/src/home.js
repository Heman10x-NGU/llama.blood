// The home page: the terminal, the speed test, the restart timer, and the two veins.
import { vein, stream } from './flow.js';
import { $, $$, num, group } from './ui.js';
import './cache.js';
/* global __RACE__ */

vein($('[data-vein=""]'), { cell: '#09080a', pulse: '#fff' });
vein($('[data-vein=back]'), { back: true, cell: '#09080a', pulse: '#fff' });

/* The terminal. Every line of output is an excerpt of a real session on a MacBook Air M4 with version 1.0.0. */
const SHELL = {
  serve: ['$ ./llama-blood-server models/l32-3b-q4_k_m.gguf --kv-cache-dir ~/.cache/llama-blood-kv', 'llama-blood-server: l32-3b-q4_k_m, context 8192, 16 requests at once\nlistening on http://127.0.0.1:8080',
    `$ curl -N http://127.0.0.1:8080/v1/messages -H 'Content-Type: application/json' \\\n    -d '{"model": "local", "max_tokens": 80, "stream": true, "messages": [{"role": "user", "content": "In one sentence, what does mmap do?"}]}'`,
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"map"}}'],
  claude: ['$ ./llama-blood-server models/qwen3-4b-q4_k_m.gguf --ctx 40960 --tail 4096 --agents 1 --no-think', '# In a second terminal', '$ ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude --model local'],
  openai: [`from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
stream = client.chat.completions.create(
    model="local", stream=True,
    messages=[{"role": "user", "content": "In one sentence, what does mmap do?"}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`],
  anthropic: [`from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8080", api_key="local")
stream = client.messages.create(
    model="local", max_tokens=256, stream=True,
    messages=[{"role": "user", "content": "In one sentence, what does mmap do?"}],
)
for event in stream:
    if event.type == "content_block_delta":
        print(event.delta.text, end="", flush=True)`],
  cli: ['$ bash tests/check_seal.sh', 'seal ok: 0 network symbols in blood_cpp, 6 in llama-blood-server', '$ ./blood_cpp generate models/l32-3b-q4_k_m.gguf --chat --temp 0 -n 80 --prompt "In one sentence, what does mmap do?"',
    'mmap (Memory Map) is a system call that allows a program to map a file or a region of memory into its virtual address space, enabling direct access and manipulation of the mapped data.\nprompt 44 tokens, prefill 185.890 ms, decode 39 tokens in 888.571 ms, 45.0 tok/s'],
  agents: ['$ ./blood_cpp agents models/l32-3b-q4_k_m.gguf --prefix tests/prompts/shared_3072.txt --suffixes tests/prompts/suffixes.json -n 48',
    '--- agent 0 ---\n `is_eog`', '--- agent 1 ---\n The shared prefix is used to prefill the shared KV cache with the shared text, which is exactly 3,072 tokens with BOS.', '--- agent 2 ---\n 128001, 128008, 128009'],
};
const TELL = {
  serve: 'Start it on your GGUF and change one base URL. The SSD cache keeps long prompts across restarts.',
  claude: 'Claude Code opens with about 12,000 tokens, so raise --ctx. We checked that it connects and answers with Qwen3 4B.',
  openai: 'The official Python package, with streaming and tool calls, on /v1/chat/completions.',
  anthropic: 'The official Python package, with streaming, tool calls, and token counting, on /v1/messages.',
  cli: 'A separate program, compiled without Blood’s .Net capability. The seal check scans the finished binary.',
  agents: 'Up to 16 agents on one prompt. This sample file asks eight questions, and these are the first lines of three answers.',
};
const screen = $('[data-screen]');
const print = (k) => {
  $('[data-tell]').textContent = TELL[k];
  screen.replaceChildren(...SHELL[k].map((t, i) => { const s = document.createElement('span'); s.textContent = t; s.style.setProperty('--i', i); s.className = t[0] === '$' || t.startsWith('from') ? 'typed' : ''; return s; }));
};
group('shell', print);
print('serve');

/* Speed: both streams move in proportion to their measured rates */
let hw = 'h100', req = '16', model = '3b';
const now = () => __RACE__[hw][model][req], sides = () => [now().a, now().b];
const rate = (v) => `${v >= 1000 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1)} tok/s`, wait = (v) => `${Math.round(v).toLocaleString('en-US')} ms`;
$$('.race canvas').forEach((c, i) => stream(c, ['#e81728', '#5c0a14'][i], () => (sides()[i][0] / __RACE__[hw][model][16].a[0]) * 420, ['', '#b5404f'][i]));
const big = $('[data-model="8b"]'), small = $('[data-model="3b"]');
const show = () => {
  const { a, b, hot } = now(), x = a[0] / b[0], sooner = b[1] / a[1];
  num($('[data-ratio]'), `${x.toFixed(2)}x`);
  num($('[data-first]'), `${(sooner >= 1 ? sooner : 1 / sooner).toFixed(2)}x`);
  $('[data-way]').textContent = sooner >= 1 ? 'sooner' : 'later';
  $$('[data-tps]').forEach((el, i) => { num(el, rate(sides()[i][0])); });
  $$('[data-ttft]').forEach((el, i) => { num(el, wait(sides()[i][1])); });
  const share = `${rate(a[0]).replace(' tok/s', '')} vs ${rate(b[0])}`;
  $('[data-verdict]').textContent = (req === '1' ? `Single request: ${share}, ${Math.round(x * 100)}% of llama-server. The lead comes when requests share a prompt.` : `${req} requests on one shared prompt: ${share}.`)
    + (hot ? ` This is the run on a cool Mac. Hot and throttled, the same test gave ${rate(hot[0])}.` : '');
};
group('req', (v) => { req = v; show(); });
group('model', (v) => { model = v; show(); });
group('hw', (v) => { hw = v; big.disabled = !__RACE__[hw]['8b']; if (big.disabled && model === '8b') small.click(); else show(); });
show();
