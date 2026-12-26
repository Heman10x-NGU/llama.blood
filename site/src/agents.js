// The Agents page: the vein, and the recorded run.
import { vein, motion, wake } from './flow.js';
import { $, $$, group, once } from './ui.js';
import SAVED from './run.json';
import './cache.js';

/* The vein */
const split = vein($('[data-vein=""]'), { cell: '#09080a', pulse: '#fff' });
group('n', (n) => split(+n));
const pause = $('[data-pause]');
pause.hidden = motion.paused;
pause.addEventListener('click', () => { motion.paused = !motion.paused; pause.textContent = motion.paused ? 'Play animation' : 'Pause animation'; wake(); });

/* The recorded run. Each piece of text appears at the millisecond it arrived. */
const RUN = SAVED.map(({ q, a }) => ({ q, a: a.map(([ms, t]) => [ms, t.replace(/`/g, '')]) })); // code marks are hidden, the words are unchanged
const code = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
$('[data-panes]').innerHTML = RUN.map(({ q, a }) => `<li><h3>${q}</h3><p><span>${code(a.map((x) => x[1]).join(''))}</span><span class="rest"></span></p></li>`).join('');
const panes = $$('.panes p').map((p, i) => ({ a: RUN[i].a, on: p.children[0], off: p.children[1], all: p.textContent }));
let runs = 0;
const replay = () => {
  const id = ++runs, t0 = performance.now();
  const step = (now) => {
    if (id !== runs) return;
    let busy = false;
    panes.forEach(({ a, on, off, all }) => {
      const n = a.reduce((sum, [ms, text]) => sum + (ms <= now - t0 ? text.length : 0), 0);
      if (on.textContent.length !== n) { on.textContent = all.slice(0, n); off.textContent = all.slice(n); }
      on.classList.toggle('live', n < all.length);
      busy ||= n < all.length;
    });
    if (busy) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
};
$('[data-replay]').addEventListener('click', replay);
once($('.panes'), replay);
