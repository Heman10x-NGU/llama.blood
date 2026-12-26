// Turns ../bench/results/*.json into the tables and the home page figures. No number is typed by hand.
import { readFileSync } from 'node:fs';
const load = (f) => JSON.parse(readFileSync(new URL(`../../bench/results/${f}.json`, import.meta.url)));
const h100 = load('modal-H100'), l4 = load('modal-L4'), m4 = load('mac-m4-server');
const NAMES = {
  'l32-3b-q4_k_m.gguf': 'Llama 3.2 3B Q4_K_M', 'l32-3b-q4_0.gguf': 'Llama 3.2 3B Q4_0', 'l31-8b-q4_k_m.gguf': 'Llama 3.1 8B Q4_K_M',
  'qwen3-4b-q4_k_m.gguf': 'Qwen3 4B Q4_K_M', 'qwen3-32b-q4_k_m.gguf': 'Qwen3 32B Q4_K_M',
};
const OURS = 'llama.blood', LAST = 'llama.blood, run last';
const rate = (v) => (v >= 1000 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1));
const ms = (v) => `${Math.round(v).toLocaleString('en-US')} ms`;
/** The llama.cpp setting with the most tokens per second at n requests. */
const best = (runs, n) => Object.entries(runs).filter(([k]) => k !== OURS && k !== LAST).map(([, r]) => r.agents[n]).reduce((a, b) => (b.tok_s > a.tok_s ? b : a));
const mark = (won, text) => (won ? `<b>${text}</b>` : text);

const table = (heads, groups, name) => `<div class="table" tabindex="0" role="region" aria-label="${name}"><table><thead><tr>${heads.map((h, i) => `<th scope="col"${i ? ' class="num"' : ''}>${h}</th>`).join('')}</tr></thead>${groups.map(([model, rows]) => `<tbody>${rows.map((r, i) => `<tr>${i ? '' : `<th scope="rowgroup" rowspan="${rows.length}">${model}</th>`}${r.map((c) => `<td class="num">${c}</td>`).join('')}</tr>`).join('')}</tbody>`).join('')}</table></div>`;

const http = (d, name) => table(['Model', 'Requests', 'llama.blood tok/s', 'llama.cpp tok/s', 'Ratio', 'llama.blood decode', 'llama.cpp decode', 'llama.blood first token', 'llama.cpp first token'],
  Object.entries(d.models).map(([m, { http: runs }]) => [NAMES[m], Object.keys(runs[OURS].agents).map((n) => {
    const a = runs[OURS].agents[n], b = best(runs, n), won = a.tok_s > b.tok_s, quick = a.decode_tok_s > b.decode_tok_s;
    return [n, mark(won, rate(a.tok_s)), mark(!won, rate(b.tok_s)), `${(a.tok_s / b.tok_s).toFixed(2)}x`, mark(quick, rate(a.decode_tok_s)), mark(!quick, rate(b.decode_tok_s)), mark(a.ttft_ms < b.ttft_ms, ms(a.ttft_ms)), mark(b.ttft_ms < a.ttft_ms, ms(b.ttft_ms))];
  })]), name);

/** GPU memory of each server, next to the llama-server setting that used the least. */
const gib = (mib) => `${(mib / 1024).toFixed(1)} GiB`;
const least = (runs) => Math.min(...Object.entries(runs).filter(([k]) => k !== OURS).map(([, r]) => r.gpu_mib));
const vram = () => table(['GPU', 'Model', 'llama.blood', 'llama.cpp, lowest', 'Ratio'],
  [['H100', h100], ['L4', l4]].map(([gpu, d]) => [gpu, Object.entries(d.models).map(([m, { http: runs }]) => [NAMES[m], mark(true, gib(runs[OURS].gpu_mib)), gib(least(runs)), `${(least(runs) / runs[OURS].gpu_mib).toFixed(1)}x less`])]), 'GPU memory');

const engine = (d, name) => table(['Model', 'Agents', 'llama.blood tok/s', 'llama.cpp tok/s', 'Ratio'],
  Object.entries(d.models).map(([m, { agents, synthetic }]) => [NAMES[m], Object.keys(agents).map((n) => {
    const a = agents[n].tok_s, b = best(synthetic, n).tok_s;
    return [n, mark(a > b, rate(a)), mark(b > a, rate(b)), `${(a / b).toFixed(2)}x`];
  })]), name);

const vllm = (d, name) => {
  const { http: runs, http_vllm: other } = d.models['l31-8b-q4_k_m.gguf'];
  const all = [['llama.blood, Q4_K_M', runs[OURS]], ...Object.entries(other).filter(([, r]) => r.agents).map(([k, r]) => [k.replace('vLLM AWQ INT4 (other weights)', 'vLLM, AWQ INT4').replace('vLLM BF16 (unquantized)', 'vLLM, BF16'), r])];
  const top = (n) => Math.max(...all.map(([, r]) => r.agents[n].tok_s));
  return table(['Server and weights', 'Requests', 'tok/s', 'First token'], all.map(([k, r]) => [k, ['1', '8', '16'].map((n) => [n, mark(r.agents[n].tok_s === top(n), rate(r.agents[n].tok_s)), ms(r.agents[n].ttft_ms)])]), name);
};

const mac = () => table(['Model', 'Requests', 'llama.blood, run first', 'llama.blood, run last', 'llama.cpp tok/s', 'llama.blood first token', 'llama.cpp first token'],
  Object.entries(m4.http).map(([m, runs]) => [NAMES[m], Object.keys(runs[OURS].agents).map((n) => {
    const a = runs[OURS].agents[n], z = runs[LAST].agents[n], b = best(runs, n);
    return [n, mark(a.tok_s > b.tok_s, rate(a.tok_s)), mark(z.tok_s > b.tok_s, rate(z.tok_s)), mark(b.tok_s > a.tok_s, rate(b.tok_s)), mark(a.ttft_ms < b.ttft_ms, ms(a.ttft_ms)), mark(b.ttft_ms < a.ttft_ms, ms(b.ttft_ms))];
  })]), 'MacBook Air M4, HTTP');

const A = 'l32-3b-q4_k_m.gguf', B = 'l31-8b-q4_k_m.gguf', Q = 'qwen3-4b-q4_k_m.gguf';
const kv = m4.kv_cache;
/** The table at the top of the benchmarks page: 16 requests, then the restart. */
const summary = () => {
  const line = (d, m, key = OURS) => {
    const runs = d.models?.[m].http ?? d.http[m], a = runs[key].agents[16], b = best(runs, 16), x = (p, q) => `${(p / q).toFixed(2)}x`;
    return [`${rate(a.tok_s)} vs ${rate(b.tok_s)}`, mark(a.tok_s > b.tok_s, x(a.tok_s, b.tok_s)), mark(a.decode_tok_s > b.decode_tok_s, x(a.decode_tok_s, b.decode_tok_s)), mark(a.ttft_ms < b.ttft_ms, x(b.ttft_ms, a.ttft_ms)),
      runs[OURS].gpu_mib ? `${gib(runs[OURS].gpu_mib)} vs ${gib(least(runs))}` : 'Not recorded'];
  };
  return table(['16 requests, one shared prompt', 'Output tok/s', 'Throughput', 'Decode', 'First token', 'GPU memory'], [
    ['H100, Llama 3.2 3B', [line(h100, A)]], ['H100, Llama 3.1 8B', [line(h100, B)]],
    ['L4, Llama 3.2 3B', [line(l4, A)]], ['L4, Qwen3 4B', [line(l4, Q)]],
    ['MacBook Air M4, Llama 3.2 3B, cool', [line(m4, A)]], ['MacBook Air M4, Llama 3.2 3B, hot', [line(m4, A, LAST)]],
  ], 'Summary at 16 requests');
};

export const tables = {
  'h100-http': http(h100, 'NVIDIA H100, HTTP'), 'h100-engine': engine(h100, 'NVIDIA H100, engine only'),
  'l4-http': http(l4, 'NVIDIA L4, HTTP'), 'l4-engine': engine(l4, 'NVIDIA L4, engine only'),
  'h100-vllm': vllm(h100, 'vLLM on H100'), 'l4-vllm': vllm(l4, 'vLLM on L4'), 'm4-http': mac(), vram: vram(), summary: summary(),
};

// Home page: [tok/s, first token in ms] for llama.blood and for the best llama-server setting. The Mac also has our hot run.
const pick = (r) => [r.tok_s, r.ttft_ms];
const row = (runs) => Object.fromEntries(['1', '8', '16'].map((n) => [n, { a: pick(runs[OURS].agents[n]), b: pick(best(runs, n)), ...(runs[LAST] && { hot: pick(runs[LAST].agents[n]) }) }]));
export const race = { h100: { '3b': row(h100.models[A].http), '8b': row(h100.models[B].http) }, l4: { '3b': row(l4.models[A].http), '8b': row(l4.models[B].http) }, m4: { '3b': row(m4.http[A]) } };
export const cache = { cold: kv.cold_ttft_ms, warm: kv.restored_ttft_ms, tokens: kv.prompt_tokens };
