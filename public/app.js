const $ = s => document.querySelector(s), KEYS = ['native', 'resized'], N = 2048;
let data, cur = 0, target = 0, size = 256, centre = [N / 2, N / 2], compare = false, layers;
const cache = {};

const load = src => new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => fail(src); i.src = src; });
const canvas = () => Object.assign(document.createElement('canvas'), { width: N, height: N });
function pixels(img) { const c = canvas().getContext('2d', { willReadFrequently: true }); c.drawImage(img, 0, 0); return c.getImageData(0, 0, N, N); }

// full-resolution rendering of one image with either mask outlines or the ground-truth comparison
function render(base, pred, gt, asCompare) {
  const out = new ImageData(new Uint8ClampedArray(base.data), N, N), d = out.data;
  const paint = (i, c, a) => { for (let k = 0; k < 3; k++) d[i + k] = d[i + k] * (1 - a) + c[k] * a; };
  for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
    const i = (y * N + x) * 4, p = pred.data[i] > 127;
    if (asCompare) {
      const g = gt.data[i] > 127;
      if (p && g) paint(i, [0, 220, 0], .65); else if (p) paint(i, [255, 40, 40], .65); else if (g) paint(i, [40, 120, 255], .65);
    } else if (p && !(pred.data[i - 4] > 127 && pred.data[i + 4] > 127 && pred.data[i - N * 4] > 127 && pred.data[i + N * 4] > 127)) {
      for (const j of [i, i + 4, i + N * 4]) paint(j, [0, 230, 255], 1);
    }
  }
  const c = canvas(); c.getContext('2d').putImageData(out, 0, 0); return c;
}

async function assets(id) {
  return cache[id] ??= (async () => {
    const [img, gt, native, resized] = await Promise.all([`.jpg`, `_gt.png`, `_native.png`, `_resized.png`].map(s => load(`img/${id}${s}`)));
    return { base: pixels(img), gt: pixels(gt), native: pixels(native), resized: pixels(resized) };
  })();
}

function draw() {
  if (!layers) return;
  const x0 = Math.max(0, Math.min(N - size, centre[0] - size / 2)), y0 = Math.max(0, Math.min(N - size, centre[1] - size / 2));
  for (const k of KEYS) {
    const full = $(`#full-${k}`).getContext('2d'), s = 1024 / N;
    full.drawImage(layers[k], 0, 0, 1024, 1024);
    full.strokeStyle = '#f97316'; full.lineWidth = 4; full.strokeRect(x0 * s, y0 * s, size * s, size * s);
    const z = $(`#zoom-${k}`).getContext('2d');
    z.imageSmoothingEnabled = false; z.drawImage(layers[k], x0, y0, size, size, 0, 0, 640, 640);
  }
}

async function show(i, keepView) {
  cur = i;
  const m = data.images[i];
  document.querySelectorAll('#gallery button').forEach((b, j) => b.setAttribute('aria-pressed', j === i));
  $('#note').textContent = 'Loading…';
  const a = await assets(m.id);
  if (cur !== i) return;                       // a newer click won
  layers = Object.fromEntries(KEYS.map(k => [k, render(a.base, a[k], a.gt, compare)]));
  if (!keepView) { target = 0; centre = m.targets[0] ?? [N / 2, N / 2]; }
  $('#note').textContent = `Image ${i + 1} of ${data.images.length}: test split, not used in training. ${m.source}`;
  numbers(m); draw();
}

function numbers(m) {
  const t = (head, rows) => `<div class=scroll><table><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</table></div>`;
  const label = { native: 'Native 2048 px', resized: '512 px' };
  $('#numbers').innerHTML = (compare ? '<h3>This image only</h3><p>One image can differ from the test-set average.</p>' +
      t(['Model', 'IoU', 'Precision', 'Recall'], KEYS.map(k => [label[k], ...m.scores[k].map(v => v.toFixed(3))])) : '') +
    '<h3>Detected filaments</h3>' + t(['Model', 'Filament', 'Area (px)', 'Max width (px)'],
      KEYS.flatMap(k => m.filaments[k].map((r, j) => [label[k], j + 1, ...r])));
}

function step(d) {
  const t = data.images[cur].targets; if (!t.length) return;
  target = (target + d + t.length) % t.length; centre = t[target]; draw();
}

document.querySelectorAll('[role=tab]').forEach(b => b.onclick = () => {
  document.querySelectorAll('[role=tab]').forEach(o => {
    o.setAttribute('aria-selected', o === b); $('#' + o.dataset.tab).hidden = o !== b;
  });
});
document.querySelectorAll('.full').forEach(c => c.onclick = e => {
  const r = c.getBoundingClientRect();
  centre = [(e.clientX - r.left) / r.width * N, (e.clientY - r.top) / r.height * N]; draw();
});
document.querySelectorAll('[data-size]').forEach(b => b.onclick = () => {
  size = +b.dataset.size;
  document.querySelectorAll('[data-size]').forEach(o => o.setAttribute('aria-pressed', o === b)); draw();
});
$('#prev').onclick = () => step(-1);
$('#next').onclick = () => step(1);
$('#random').onclick = () => { let i; do i = Math.floor(Math.random() * data.images.length); while (i === cur); show(i); };
$('#compare').onclick = () => {
  compare = !compare; $('#compare').setAttribute('aria-pressed', compare); $('#legend').hidden = !compare; show(cur, true);
};

fetch('data.json').then(r => r.json()).then(d => {
  data = d;
  for (const k of ['about', 'results', 'models']) $('#' + k).innerHTML = d[k];
  d.images.forEach((m, i) => {
    const b = document.createElement('button'); b.title = `Image ${i + 1}`;
    b.innerHTML = `<img src="img/${m.id}_thumb.jpg" alt="Image ${i + 1}">`; b.onclick = () => show(i);
    $('#gallery').append(b);
  });
  show(0);
});
