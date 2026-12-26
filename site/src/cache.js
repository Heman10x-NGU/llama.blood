// The restart timer on the home page and the Agents page: two measured waits, replayed in real time.
import { $, $$, once } from './ui.js';
/* global __CACHE__ */

const waits = [__CACHE__.warm, __CACHE__.cold], fills = $$('[data-fill]'), clocks = $$('[data-clock]');
let trial = 0;
const paint = (t) => waits.forEach((w, i) => { fills[i].style.setProperty('--p', Math.min(1, t / w)); clocks[i].textContent = `${(Math.min(t, w) / 1000).toFixed(2)} s`; });
const restart = () => {
  const id = ++trial, t0 = performance.now();
  const step = (now) => { if (id !== trial) return; paint(Math.max(0, now - t0)); if (now - t0 < waits[1]) requestAnimationFrame(step); };
  requestAnimationFrame(step);
};
paint(Infinity);
$('[data-restart]').addEventListener('click', restart);
once($('.wait'), restart);
