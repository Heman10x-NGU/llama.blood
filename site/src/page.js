// Shared by every page: the phone menu, copy buttons, and the "on this page" marker.
import { word } from './flow.js';
const menu = document.querySelector('[data-menu]'), nav = document.querySelector('#nav');
const open = (on) => { menu.setAttribute('aria-expanded', on); menu.textContent = on ? 'Close' : 'Menu'; nav.classList.toggle('open', on); };
menu.addEventListener('click', () => open(menu.getAttribute('aria-expanded') !== 'true'));
addEventListener('keydown', (e) => { if (e.key === 'Escape' && nav.classList.contains('open')) { open(false); menu.focus(); } });

document.querySelectorAll('.cmd').forEach((box) => {
  const b = Object.assign(document.createElement('button'), { type: 'button', className: 'copy', textContent: 'Copy' }), code = box.querySelector('code');
  b.setAttribute('aria-live', 'polite');
  b.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(code.textContent.trim()); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren(code); b.textContent = 'Selected'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 1800);
  });
  box.append(b);
});

const toc = [...document.querySelectorAll('.toc a')];
if (toc.length) {
  const heads = toc.map((a) => document.getElementById(a.hash.slice(1)));
  const mark = () => {
    const at = Math.max(0, heads.findLastIndex((h) => h.getBoundingClientRect().top < innerHeight * 0.3));
    toc.forEach((a, i) => (i === at ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')));
  };
  addEventListener('scroll', mark, { passive: true });
  mark();
}

document.querySelectorAll('[data-word]').forEach((c) => word(c, { wall: '#09080a', cell: '#e81728', pulse: '#fff' }));
