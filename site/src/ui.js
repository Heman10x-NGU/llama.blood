// Controls shared by the home page and the Agents page.
import { motion } from './flow.js';
export const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];

/* The highlight behind a group of choices slides to the pressed one */
const slide = (box) => {
  const on = box.querySelector('[aria-pressed=true]'), pill = box.querySelector('.pill');
  Object.assign(pill.style, { width: `${on.offsetWidth}px`, height: `${on.offsetHeight}px`, transform: `translate(${on.offsetLeft}px, ${on.offsetTop}px)` });
};
$$('.pick').forEach((box) => {
  box.insertAdjacentHTML('afterbegin', '<i class="pill" aria-hidden="true"></i>');
  new ResizeObserver(() => { const p = box.firstChild; p.style.transition = 'none'; slide(box); p.offsetWidth; p.style.transition = ''; }).observe(box);
});
/** Swaps a number, moving only the characters that changed. */
export const num = (el, text) => {
  const old = el.dataset.v || '', same = old.length === text.length;
  if (old === text) return;
  el.dataset.v = text;
  el.style.setProperty('--dir', parseFloat(text.replace(',', '')) >= parseFloat(old.replace(',', '')) ? 1 : -1);
  el.innerHTML = old ? [...text].map((c, i) => (same && old[i] === c ? c : c === ' ' ? ' ' : `<span class="slot">${same ? `<i aria-hidden="true">${old[i]}</i>` : ''}<em>${c}</em></span>`)).join('') : text;
};
/** Buttons with data-key: calls pick(value) when one is pressed. */
export const group = (key, pick) => $$(`[data-${key}]`).forEach((b, i, all) => b.addEventListener('click', () => { all.forEach((x) => x.setAttribute('aria-pressed', x === b)); slide(b.parentElement); pick(b.dataset[key]); }));
/** Calls go() the first time el is well in view, unless motion is reduced. */
export const once = (el, go) => { if (motion.paused) return; const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); go(); } }, { threshold: 0.35 }); io.observe(el); };
