// Builds every page from one shell: head, header, footer, and the Markdown in content/.
import { readFileSync } from 'node:fs';
import { Marked } from 'marked';
import { tables, race, cache } from './bench.mjs';

const REPO = 'https://github.com/Heman10x-NGU/llama.blood', SITE = 'https://heman10x-ngu.github.io/llama.blood/';
const META = JSON.parse(readFileSync(new URL('../content/meta.json', import.meta.url), 'utf8'));
export const names = Object.keys(META);
const COMPARE = [['vs-llama-cpp', 'llama.cpp'], ['vs-ollama', 'Ollama'], ['vs-lm-studio', 'LM Studio']];
const DOCS = [['docs', 'Get started'], ['cli', 'Command line'], ['server', 'Server']];
const NAV = [['download', 'Install'], ['models', 'Models'], ['agents', 'Agents'], ['benchmarks', 'Benchmarks'], ['vs-llama-cpp', 'Compare', COMPARE], ['docs', 'Docs', DOCS]];
const FOOT = [
  ['Product', [['download', 'Install'], ['models', 'Models'], ['agents', 'Agents'], ['benchmarks', 'Benchmarks'], ['changelog', 'Changelog']]],
  ['Docs', DOCS],
  ['Compare', COMPARE],
  ['Project', [[REPO, 'GitHub'], [`${REPO}/issues`, 'Issues'], ['license', 'License'], ['privacy', 'Privacy']]],
];
const to = (id) => (id.startsWith('http') ? id : `./${id}.html`);
const slug = (t) => t.toLowerCase().replace(/<[^>]+>|&[^;]+;/g, '').replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-');

const head = (page) => {
  const { title, description: about } = META[page], url = SITE + (page === 'index' ? '' : `${page}.html`);
  return `<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<meta name="description" content="${about}">
<meta name="theme-color" content="#e81728">
<meta name="page-type" content="software">
<meta name="site-kind" content="software">
<link rel="icon" href="./favicon.svg" type="image/svg+xml">
<link rel="canonical" href="${url}">
<meta property="og:type" content="website">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${about}">
<meta property="og:url" content="${url}">
<meta property="og:image" content="${SITE}share.jpg">
<meta name="twitter:card" content="summary_large_image">
<link rel="stylesheet" href="/src/style.css">`;
};
const link = (page) => ([id, t, group]) => `<a href="${to(id)}"${id === page ? ' aria-current="page"' : group?.some(([g]) => g === page) ? ' aria-current="true"' : ''}>${t}</a>`;
/** The row of sibling pages at the top of a comparison or a docs page. */
const tabs = (page) => { const g = [COMPARE, DOCS].find((x) => x.some(([id]) => id === page)); return g ? `<nav class="tabs" aria-label="${g === DOCS ? 'Docs' : 'Compare with'}">${g.map(link(page)).join('')}</nav>` : ''; };
const header = (page) => `<a class="skip" href="#main">Skip to content</a>
<header class="top"><div class="wrap">
  <a class="name" href="./index.html">llama.blood</a>
  <button class="menu" type="button" aria-expanded="false" aria-controls="nav" data-menu>Menu</button>
  <nav id="nav" aria-label="Main">${NAV.map(link(page)).join('')}<a class="gh" href="${REPO}"><svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>GitHub</a></nav>
</div></header>`;
const footer = (page) => `<div class="wrap foot">
  <nav class="cols" aria-label="Footer">${FOOT.map(([h, list]) => `<div><h2>${h}</h2><ul>${list.map((l) => `<li>${link(page)(l)}</li>`).join('')}</ul></div>`).join('')}</nav>
  ${page === 'index' ? '' : '<canvas class="word" data-word="foot" role="img" aria-label="llama.blood"></canvas>'}
  <p class="note">MIT licensed. Built in the open by Hemant Kumar. llama.cpp, Ollama, LM Studio, and vLLM are separate projects and don’t endorse this one. <a href="./site-licenses.txt">Website credits</a></p>
</div>`;

/** Renders content/<page>.md: the part before the first h2, the rest, and the list of h2s. */
const render = (page) => {
  const list = [], seen = {};
  const md = new Marked({ renderer: {
    heading({ tokens, depth }) {
      const text = this.parser.parseInline(tokens);
      let id = slug(text);
      seen[id] = (seen[id] || 0) + 1;
      if (seen[id] > 1) id += `-${seen[id]}`;
      if (depth === 2) list.push([id, text]);
      return `<h${depth} id="${id}">${text}</h${depth}>\n`;
    },
    table(t) {
      const cell = (c, tag) => `<${tag}>${this.parser.parseInline(c.tokens)}</${tag}>`;
      return `<div class="table" tabindex="0" role="region" aria-label="${t.header.filter((h) => h.text).map((h) => h.text.replace(/\[(.*?)\]\(.*?\)/, '$1')).join(', ')}"><table><thead><tr>${t.header.map((c) => cell(c, c.text ? 'th' : 'td')).join('')}</tr></thead><tbody>${t.rows.map((r) => `<tr>${r.map((c) => cell(c, 'td')).join('')}</tr>`).join('')}</tbody></table></div>`;
    },
    codespan({ text }) { return `<code${text.length > 28 ? ' class="long"' : ''}>${text.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`; },
    code({ text }) { return `<div class="cmd"><pre tabindex="0"><code>${text.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code></pre></div>\n`; },
  } });
  const html = md.parse(readFileSync(new URL(`../content/${page}.md`, import.meta.url), 'utf8')).replace(/(?:<p>)?\{\{([\w-]+)\}\}(?:<\/p>)?/g, (_, k) => { if (!tables[k]) throw new Error(`No table ${k}`); return tables[k]; });
  const cut = html.indexOf('<h2');
  return { top: html.slice(0, cut), rest: html.slice(cut), list, html };
};
const lede = (page) => `<div class="lede"><div class="wrap">${tabs(page)}${render(page).top}</div></div>`;
const read = (page) => {
  const { rest, list } = render(page);
  return `<div class="dark"><div class="wrap read">
    <nav class="toc" aria-label="On this page">${list.map(([id, t]) => `<a href="#${id}">${t}</a>`).join('')}</nav>
    <article>${rest}</article>
  </div></div>`;
};
const article = (page) => `${header(page)}
<main id="main">${lede(page)}${read(page)}</main>
<footer>${footer(page)}</footer>
<script type="module" src="/src/page.js"></script>`;
const faq = () => render('faq').html.split(/(?=<h3)/).filter((x) => x.startsWith('<h3')).map((x) => x.replace(/<h3 id="[^"]*">(.*?)<\/h3>/, '<details><summary>$1</summary>') + '</details>').join('');

export const pages = () => ({
  name: 'pages',
  config: () => ({ define: { __RACE__: JSON.stringify(race), __CACHE__: JSON.stringify(cache) } }),
  transformIndexHtml: { order: 'pre', handler: (html, { filename }) => {
    const page = filename.match(/([\w-]+)\.html$/)[1];
    const parts = { head, header, footer, article, lede, read, faq };
    return html.replace(/<!--(\w+)-->/g, (all, k) => (parts[k] ? parts[k](page) : all));
  } },
});
