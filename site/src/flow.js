// Blood cells on lanes. Everything on the page that moves is drawn here.
const LANES = 16, STEP = 6;
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const jitter = (i) => (Math.sin(i * 127.1) * 43758.5453) % 1;

export const motion = { paused: matchMedia('(prefers-reduced-motion: reduce)').matches };
const running = new Set();
let raf = 0, last = 0;
const tick = (now) => {
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  running.forEach((f) => f(motion.paused ? 0 : dt));
  raf = running.size && !motion.paused && !document.hidden ? requestAnimationFrame(tick) : 0;
};
export const wake = () => { if (!raf) { last = performance.now(); raf = requestAnimationFrame(tick); } };
document.addEventListener('visibilitychange', wake);

/** Sizes a canvas and calls draw(ctx, w, h, dt) for each frame while it is on screen. */
function stage(canvas, draw, measure = () => {}) {
  const x = canvas.getContext('2d');
  let w = 0, h = 0;
  const frame = (dt) => { x.clearRect(0, 0, w, h); draw(x, w, h, dt); };
  new ResizeObserver(() => {
    const k = Math.min(devicePixelRatio || 1, 2);
    w = canvas.clientWidth; h = canvas.clientHeight;
    canvas.width = w * k; canvas.height = h * k;
    x.setTransform(k, 0, 0, k, 0, 0);
    x.lineCap = 'round';
    measure(w, h);
    frame(0);
  }).observe(canvas);
  new IntersectionObserver(([e]) => { if (e.isIntersecting) { running.add(frame); wake(); } else running.delete(frame); }, { rootMargin: '80px' }).observe(canvas);
}

/** One vein that splits in two, up to four times. `back` runs it in reverse: sixteen streams join into one. */
export function vein(canvas, { back = false, cell, pulse }) {
  const open = [1, 1, 1, 1];
  let goal = [1, 1, 1, 1], rows = [], r = 4, t = 40;
  const lay = (w, h) => {
    r = Math.max(2.3, Math.min(5.2, w / 290));
    const spread = h - r * LANES * 1.25 - r * 4;
    rows = Array.from({ length: LANES }, (_, i) => {
      const row = new Float32Array(Math.ceil(w / STEP) + 12);
      for (let k = 0; k < row.length; k++) {
        const u = back ? 1 - (k * STEP) / w : (k * STEP) / w;
        let y = h / 2 + (i - 7.5) * r * 1.25 + Math.sin(u * 5) * h * 0.035 * (1 - smooth(0.2, 0.7, u));
        for (let l = 0; l < 4; l++) y += ((i >> (3 - l)) & 1 ? 1 : -1) * (spread / 2 ** (l + 2)) * open[l] * smooth(0.16 + l * 0.12, 0.42 + l * 0.12, u);
        row[k] = y;
      }
      return row;
    });
  };
  const at = (row, x) => { const k = Math.max(0, x / STEP), i = k | 0; return row[i] + (row[i + 1] - row[i]) * (k - i); };
  stage(canvas, (x, w, h, dt) => {
    t += dt;
    if (open.some((v, l) => Math.abs(v - goal[l]) > 0.001)) {
      open.forEach((v, l) => { open[l] = motion.paused ? goal[l] : v + (goal[l] - v) * Math.min(1, dt * 5); });
      lay(w, h);
    }
    const gap = r * 4.6, long = r * 1.9, beat = pulse ? ((t * 0.27) % 1.25) * w : -1e4, wide = w * 0.055;
    const plain = new Path2D(), lit = new Path2D();
    rows.forEach((row, i) => {
      const shift = (t * r * (11 + 5 * Math.abs(jitter(i + 1))) + i * gap * 0.618) % gap; // uneven speeds, so no pattern sets in
      for (let c = shift - gap; c < w + gap; c += gap) {
        const path = Math.abs(c - beat) < wide ? lit : plain;
        path.moveTo(c, at(row, c));
        path.lineTo(c + long, at(row, c + long));
      }
    });
    x.lineWidth = r * 1.75; x.strokeStyle = cell; x.stroke(plain);
    if (pulse) { x.lineWidth = r * 2.1; x.strokeStyle = pulse; x.stroke(lit); }
  }, lay);
  return (n) => { goal = [2, 4, 8, 16].map((v) => +(n >= v)); if (motion.paused) { goal.forEach((v, l) => { open[l] = v; }); lay(canvas.clientWidth, canvas.clientHeight); } running.size && wake(); };
}

/** A straight stream. speed() returns pixels per second. `rim` outlines cells too dark to see on their own. */
export function stream(canvas, color, speed, rim) {
  let far = 0;
  stage(canvas, (x, w, h, dt) => {
    far += dt * speed();
    const r = h / 11, gap = r * 5.2, path = new Path2D();
    for (let i = 0; i < 4; i++) for (let c = ((far + Math.abs(jitter(i + 3)) * gap) % gap) - gap; c < w + gap; c += gap) {
      const y = h / 2 + (i - 1.5) * r * 2.5;
      path.moveTo(c, y); path.lineTo(c + r * 2.1, y);
    }
    if (rim) { x.lineWidth = r * 1.8; x.strokeStyle = rim; x.stroke(path); }
    x.lineWidth = r * 1.8 - (rim ? 3 : 0); x.strokeStyle = color; x.stroke(path);
  });
}

/** The name drawn as vessels: every letter is a tube, and cells move through it in single file. */
export function word(canvas, { wall, cell, pulse }) {
  const O = 'M2 -1A1 1 0 1 1 0 -1A1 1 0 1 1 2 -1', TALL = 'V0', H = 3.1, TUBE = 0.66, SPACE = 1.02;
  const l = [0, [`M0 ${-H}${TALL}`]], a = [2, [O, 'M2 -2V0']], o = [2, [O]];
  const m = [3.4, ['M0 -2V0', 'M0 0V-1.15A.85 .85 0 0 1 1.7 -1.15V0', 'M1.7 0V-1.15A.85 .85 0 0 1 3.4 -1.15V0']];
  const letters = [l, l, a, m, a, [0, ['M0 0h.001']], [2, [`M0 ${-H}V0`, 'M0 -1A1 1 0 1 1 2 -1A1 1 0 1 1 0 -1']], l, o, o, [2, [O, `M2 ${-H}V0`]]];
  const tubes = [];
  let end = TUBE / 2, t = 0;
  letters.forEach(([wide, strokes]) => { strokes.forEach((d) => { const p = new Path2D(); p.addPath(new Path2D(d), new DOMMatrix([1, 0, 0, 1, end, H + TUBE / 2])); tubes.push(p); }); end += wide + SPACE; });
  const W = end - SPACE + TUBE / 2, T = H + TUBE;
  canvas.style.aspectRatio = `${W} / ${T}`;
  stage(canvas, (x, w, h, dt) => {
    t += dt;
    const cells = (color) => { x.lineWidth = 0.2; x.strokeStyle = color; x.setLineDash([0.2, 0.42]); tubes.forEach((p, i) => { x.lineDashOffset = -t * (0.55 + 0.25 * Math.abs(jitter(i + 2))) - i * 0.37; x.stroke(p); }); x.setLineDash([]); };
    x.save();
    x.scale(w / W, h / T);
    x.lineJoin = 'round';
    x.lineWidth = TUBE; x.strokeStyle = wall;
    tubes.forEach((p) => x.stroke(p));
    cells(cell);
    x.beginPath();
    x.rect(((t * 0.17 + 0.3) % 1.4) * W - 1.6, 0, 1.6, T);
    x.clip();
    cells(pulse);
    x.restore();
  });
}
