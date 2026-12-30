'use strict';
const $ = (id) => document.getElementById(id);
const icons = {
  hex: '<path d="M12 2 21 7v10l-9 5-9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/>',
  chart: '<path d="M3 3v18h18M7 14l4-5 4 3 6-7M17 5h4v4"/>',
  help: '<circle cx="12" cy="12" r="9.4"/><path d="M9 9a3.1 3.1 0 1 1 4.6 2.7c-1.2.65-1.6 1.1-1.6 2.1M12 17h.01"/>',
  git: '<path d="M9 22v-3.6c-3.8.9-4.9-1.4-4.9-1.4-.6-1-1.3-1.5-1.3-1.5M15.5 22v-3.9c0-1-.5-1.8-1-2 3.4-.4 6.9-1.6 6.9-7.2 0-1.5-.5-2.6-1.5-3.6.2-.5.7-1.9 0-3.6 0 0-1.1-.4-3.8 1.3a13 13 0 0 0-8.2 0C5.2 1.3 4.1 1.7 4.1 1.7c-.7 1.7-.2 3.1 0 3.6-1 1-1.5 2.1-1.5 3.6 0 5.6 3.5 6.8 6.9 7.2-.4.3-.6 1-.6 2.3"/>',
  split: '<rect x="2.5" y="4" width="19" height="16" rx="2"/><path d="M12 4v16M6 12h2m8 0h2"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  flower:
    '<path d="M12 5C7-2 0 6 6 11c-8 3-2 12 4 7 1 8 12 4 8-3 9-1 5-12-2-8 0-5-3-5-4-2Z"/><circle cx="12" cy="12" r="3"/>',
  bars: '<path d="M4 4v16h17M8 7h10M8 12h6M8 17h12"/>',
  star: '<path fill="currentColor" d="m12 2 2.95 6.05 6.7.98-4.86 4.7 1.14 6.72L12 17.28l-5.93 3.17 1.14-6.72-4.86-4.7 6.7-.98Z"/>',
  expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
  play: '<path fill="currentColor" d="M6.5 4.8Q6.5 3.2 8 4l12 7q1.5 1 0 2L8 20q-1.5.8-1.5-.8Z"/>',
  pause: '<path stroke-width="4" d="M8 5v14m8-14v14"/>',
  prev: '<path d="M5 5v14M19 5 9 12l10 7z" fill="currentColor"/>',
  next: '<path d="M19 5v14M5 5l10 7-10 7z" fill="currentColor"/>',
  reset: '<path d="M3 4v6h6M4 10a8.5 8.5 0 1 1 1 7"/>',
  tune: '<path d="M3 6h7m4 0h7M3 12h2m4 0h12M3 18h12m4 0h2"/><circle cx="12" cy="6" r="2"/><circle cx="7" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  run: '<path d="M20 10a8 8 0 0 0-14-4L3 9m0-5v5h5M4 14a8 8 0 0 0 14 4l3-3m0 5v-5h-5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9h.01"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
};
const icon = (id) =>
  '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
  icons[id] +
  '</svg>';
document.querySelectorAll('i[data-icon]').forEach((i) => (i.innerHTML = icon(i.dataset.icon)));
const vn = (v, d = 2) => Number(v).toLocaleString('vi-VN', { maximumFractionDigits: d });
const pct = (v, d = 1) => vn(100 * v, d) + '%';
const methods = {
  baseline: 'CL lai',
  cl_only: 'CL thuần',
  ac1: 'Fermi + EMA',
  ac2: 'Maynard-CL',
  neutral: 'Trung hòa',
  hu1: 'Giảm dần β',
  hu2: 'Sàn xác suất',
};
const descriptions = {
  baseline: 'CL lai · Bắt chước theo phần thưởng',
  cl_only: 'CL thuần · Chỉ tự học',
  ac1: 'Fermi + EMA (Ac1)',
  ac2: 'Maynard-CL (Ac2)',
  neutral: 'Bắt chước trung hòa',
  hu1: 'Giảm dần mức bắt chước (Hu1)',
  hu2: 'Sàn xác suất (Hu2)',
};
const specs = {
  ac1: [
    ['eta', 'Trọng số EMA η', 0.2, 0.01, 1, 0.01],
    ['s', 'Độ chọn lọc s', 30, 0, 100, 1],
  ],
  ac2: [
    ['eta_b', 'Trọng số EMA ηᵦ', 0.003, 0.001, 1, 0.001],
    ['cap', 'Cận trên c', 3, 1, 10, 0.5],
  ],
  hu1: [['tau', 'Thời gian suy giảm τ', 750, 10, 20000, 10]],
  hu2: [['eps', 'Sàn xác suất ε', 0.0001, 0.000001, 0.05, 0.000001]],
};
const sliderSpecs = [
  ['alpha', 'Tốc độ học', 'α', 0.1, 0, 1, 0.001],
  ['beta', 'Mức bắt chước', 'β', 0.05, 0, 1, 0.0005],
  ['gap', 'Biên độ nhiễu', 'g', 0.1, 0, 0.1, 0.005],
];
const keys = ['n_bees', 'n_nests', 'max_steps', 'seed', 'theta', 'alpha', 'beta', 'gap'];
const defaults = {
  n_bees: 60,
  n_nests: 10,
  seed: 0,
  max_steps: 1500,
  theta: 0.98,
  alpha: 0.1,
  beta: 0.05,
  gap: 0.1,
};
const hues = ['#227553', '#5f61aa'];
const dot = (color) => '<i class="dot" style="--dot:' + color + '"></i>';
const safe = (s) => String(s).replace(/[<>&"']/g, (m) => '&#' + m.charCodeAt(0) + ';');
const offline = !!window.embedded;
const hosted = document.documentElement.dataset.simulator === 'browser';
let compare = false,
  playing = false,
  view = 'garden',
  step = 0,
  max = 1500,
  runs = [],
  scenes = [],
  requests = [],
  busy = false,
  saved = [],
  raf = 0,
  dirty = false;
let lastAt = 0,
  carry = 0,
  toastTimer,
  observer,
  cursor = null;
const toast = (s) => {
  clearTimeout(toastTimer);
  $('toast').textContent = s;
  $('toast').hidden = false;
  toastTimer = setTimeout(() => ($('toast').hidden = true), 3100);
};
function dialog(title, body) {
  pause();
  $('dialogTitle').textContent = title;
  $('contents').innerHTML = body;
  $('dialog').showModal();
}
$('close').onclick = () => $('dialog').close();
$('dialog').onclick = (e) => {
  if (
    e.target === $('dialog') &&
    (e.clientX < $('dialog').getBoundingClientRect().left ||
      e.clientX > $('dialog').getBoundingClientRect().right)
  )
    $('dialog').close();
};
const explain =
  '<h3>Chọn đúng, khóa sai và chưa quyết định</h3><p>Mỗi con ong có một bảng xác suất ghé các khóm hoa. Khi xác suất lớn nhất vượt ngưỡng θ, ong được xem là đã quyết định. Nếu nó nghiêng về khóm có lượng mật trung bình cao nhất thì được tính là chọn đúng. Nếu nghiêng về khóm khác thì được tính là khóa sai. Những con còn lại vẫn chưa quyết định.</p><h3>Ngưỡng 90% của cả đàn</h3><p>Đường trên biểu đồ là trung bình xác suất mỗi con sẽ chọn khóm tốt nhất ở lượt tới. Mốc 90% xét cả đàn. Ngưỡng θ xét riêng từng con. Hai chỉ số này có thể cho kết quả khác nhau.</p>';
$('explain').onclick = () => dialog('Đọc kết quả', explain);
$('help').onclick = () =>
  dialog(
    'Hướng dẫn mô phỏng',
    '<h3>1. Quan sát một đàn ong</h3><p>Khi mở trang, mô phỏng dừng ở lượt 180. Bấm nút mũi tên vòng để trở về lượt 0. Mỗi khóm hoa là một lựa chọn. Khóm có dấu sao mang lại lượng mật trung bình cao nhất. Số cạnh khóm cho biết bao nhiêu ong vừa ghé. Rê chuột hoặc chạm vào khóm để xem phần thưởng kỳ vọng và xác suất ở lượt tới. Đường bay chỉ minh họa chuyển động giữa các lượt.</p>' +
      '<h3>2. Thử các cách học</h3><p>Chọn thuật toán, điều chỉnh tham số rồi bấm Áp dụng cấu hình. α càng lớn, ong càng dễ quay lại nơi vừa nhận nhiều mật. β là phần cách chọn mà ong học từ bạn khi bắt chước. g quyết định mức dao động của phần thưởng. Với CL thuần, β luôn bằng 0.</p>' +
      '<p>Bấm So sánh để quan sát hai đàn với cùng hạt giống. Nút Phân bố cho biết khóm nào có khả năng được ghé ở lượt tới. Phím cách phát hoặc dừng, hai phím mũi tên chuyển từng lượt. Tốc độ 1× tương ứng 10 lượt mỗi giây.</p>' +
      '<h3>3. So với báo cáo</h3><p>Trang này thể hiện một lần chạy riêng. Báo cáo tổng hợp 200 lần chạy cho mỗi cấu hình chính và 50 lần cho mỗi cấu hình minh họa. Mở Đối chiếu kết quả để xem số gốc và số tính lại.</p>' +
      explain,
  );
function track(input) {
  input.style.setProperty(
    '--v',
    (100 * (Number(input.value) - Number(input.min))) / (Number(input.max) - Number(input.min)) +
      '%',
  );
}
for (const [id, label, symbol, value, lo, hi, inc] of sliderSpecs) {
  $('sliders').insertAdjacentHTML(
    'beforeend',
    '<div id="block-' +
      id +
      '"><label class="rangehead" for="' +
      id +
      '"><span>' +
      label +
      ' <em>(' +
      symbol +
      ')</em></span><input id="' +
      id +
      '" type="number" min="' +
      lo +
      '" max="' +
      hi +
      '" required step="any" value="' +
      value +
      '"></label><input aria-label="' +
      label +
      '" id="slide-' +
      id +
      '" type="range" min="' +
      lo +
      '" max="' +
      hi +
      '" step="' +
      inc +
      '" value="' +
      value +
      '"></div>',
  );
  const s = $('slide-' + id);
  s.oninput = () => {
    $(id).value = s.value;
    track(s);
  };
  $(id).oninput = () => {
    s.value = $(id).value;
    track(s);
  };
  track(s);
}
function algorithms(left, right) {
  const choices = Object.keys(methods)
    .map((k) => '<option value="' + k + '">' + descriptions[k] + '</option>')
    .join('');
  $('algos').innerHTML = (compare ? [0, 1] : [0])
    .map(
      (i) =>
        '<label>' +
        (compare ? 'Đàn ' + (i ? 'B' : 'A') : 'Thuật toán') +
        '<select id="method' +
        i +
        '">' +
        choices +
        '</select></label>',
    )
    .join('');
  $('method0').value = left;
  if (compare) $('method1').value = right;
  for (const el of $('algos').querySelectorAll('select')) el.onchange = () => parameters();
  parameters();
}
function parameters() {
  const values = Object.fromEntries(
    [...$('parameters').querySelectorAll('input')].map((e) => [e.id, e.value]),
  );
  const groups = [...$('algos').querySelectorAll('select')].map((s) => s.value);
  $('block-beta').hidden = groups.every((k) => k === 'cl_only');
  $('parameters').innerHTML = groups
    .map((name, i) =>
      (specs[name] || [])
        .map(([id, label, def, min, max, inc]) => {
          const tag = 'opt' + i + id;
          return (
            '<label>' +
            (compare ? methods[name] + ' · ' : '') +
            label +
            '<input id="' +
            tag +
            '" type="number" required value="' +
            (values[tag] ?? def) +
            '" min="' +
            min +
            '" max="' +
            max +
            '" step="any"></label>'
          );
        })
        .join(''),
    )
    .join('');
  if (offline) for (const input of $('parameters').querySelectorAll('input')) input.disabled = true;
}
function getPayload(i) {
  const common = Object.fromEntries(keys.map((k) => [k, Number($(k).value)]));
  const algorithm = $('method' + i).value;
  const params = Object.fromEntries(
    (specs[algorithm] || []).map(([id]) => [id, Number($('opt' + i + id).value)]),
  );
  if (algorithm !== 'cl_only' && (params.cap ?? 1) * common.alpha + common.beta > 1.0000001)
    throw Error(
      params.cap
        ? 'Maynard-CL cần α × c + β ≤ 1. Hãy giảm tốc độ học hoặc cận trên.'
        : 'Tổng α và β phải nhỏ hơn hoặc bằng 1.',
    );
  return { algorithm, common, preset: $('preset').value, params };
}
function loadDefaults() {
  for (const id of keys) $(id).value = defaults[id];
  for (const [id] of sliderSpecs) {
    $('slide-' + id).value = defaults[id];
    track($('slide-' + id));
  }
  $('preset').value = 'evenly spaced';
  $('advanced').open = false;
  $('parameters').innerHTML = '';
  algorithms('baseline', 'cl_only');
}
function setCompareUI() {
  $('compare').setAttribute('aria-pressed', String(compare));
  $('compare').querySelector('span').textContent = compare ? 'Một đàn' : 'So sánh';
}
$('reset').onclick = () => {
  loadDefaults();
  setDirty();
};
$('compare').onclick = () => {
  if (busy) return;
  compare = !compare;
  const left = $('method0').value;
  algorithms(left, left === 'cl_only' ? 'baseline' : 'cl_only');
  setCompareUI();
  if ($('controls').reportValidity()) simulate(false, true);
  else setDirty();
};
function setDirty() {
  dirty = true;
  pause();
  $('apply').querySelector('span').textContent = offline ? 'Xem mô phỏng' : 'Áp dụng thay đổi';
  $('formError').hidden = true;
}
$('controls').oninput = setDirty;
$('controls').addEventListener(
  'invalid',
  (e) => {
    if (e.target.closest('details')) $('advanced').open = true;
  },
  true,
);
$('controls').onsubmit = (e) => {
  e.preventDefault();
  simulate(false, false);
};
async function ask(config) {
  if (offline) return window.embedded.runs[config.algorithm];
  if (hosted) {
    return new Promise((resolve, reject) => {
      const worker = new Worker('browser-worker.js');
      const fail = () => {
        worker.terminate();
        reject(Error('Không thể chạy mô phỏng. Hãy tải lại trang.'));
      };
      const timeout = setTimeout(fail, 30000);
      worker.onerror = () => {
        clearTimeout(timeout);
        fail();
      };
      worker.onmessage = ({ data }) => {
        clearTimeout(timeout);
        worker.terminate();
        if (data.error) reject(Error(data.error));
        else resolve(data.result);
      };
      worker.postMessage(config);
    });
  }
  const response = await fetch('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || 'Không thể tính lần chạy này.');
  return data;
}
async function simulate(initial = false, keep = false) {
  if (busy) return;
  pause();
  busy = true;
  $('formError').hidden = true;
  const old = step;
  try {
    const payloads = (compare ? [0, 1] : [0]).map(getPayload);
    if (compare && JSON.stringify(payloads[0]) === JSON.stringify(payloads[1]))
      throw Error('Hãy chọn hai cách học hoặc hai bộ tham số khác nhau.');
    $('apply').querySelector('span').textContent = 'Đang tính…';
    $('controls').inert = true;
    for (const id of ['reset', 'compare', 'play', 'next', 'prev', 'restart', 'seek', 'csv'])
      $(id).disabled = true;
    const data = await Promise.all(payloads.map(ask));
    requests = payloads;
    runs = data;
    dirty = false;
    max = runs[0].frames.length - 1;
    $('seek').max = max;
    $('duration').textContent = ' / ' + vn(max);
    $('nrun').textContent = runs.length > 1 ? 'Cùng hạt giống' : 'Một lần chạy';
    makeScenes();
    go(initial ? Math.min(180, max) : keep ? Math.min(old, max) : 0, true);
    if (!initial && !keep && !$('simulation').hidden && !$('dialog').open) start();
  } catch (e) {
    $('formError').textContent =
      e.message === 'Failed to fetch' ? 'Máy chủ chưa sẵn sàng. Hãy mở lại ứng dụng.' : e.message;
    $('formError').hidden = false;
    if (!runs.length) $('plots').innerHTML = '<div class="loading">Chưa có dữ liệu mô phỏng</div>';
  } finally {
    $('controls').inert = false;
    busy = false;
    $('apply').querySelector('span').textContent = offline
      ? 'Xem mô phỏng'
      : dirty
        ? 'Áp dụng thay đổi'
        : 'Áp dụng cấu hình';
    for (const id of ['reset', 'compare', 'play', 'next', 'prev', 'restart', 'seek', 'csv'])
      $(id).disabled = !runs.length && !['reset', 'compare'].includes(id);
    limits();
  }
}
function makeScenes() {
  for (const s of scenes) s.hide();
  const dual = runs.length > 1;
  $('plots').classList.toggle('dual', dual);
  $('plots').innerHTML = runs
    .map(
      (r, i) =>
        '<div class="scene" id="scene' +
        i +
        '"><div class="algorithm">' +
        dot(hues[i]) +
        (dual ? (i ? 'B' : 'A') + ' · ' : '') +
        methods[r.algorithm] +
        '</div></div>',
    )
    .join('');
  scenes = runs.map((r, i) => new Meadow($('scene' + i), r, dual, view));

  $('states').innerHTML = runs
    .map((r, i) => '<div class="state" id="states' + i + '"></div>')
    .join('');
  drawNow();
}
function limits() {
  $('prev').disabled = !step;
  $('next').disabled = step >= max;
  $('restart').disabled = !step;
}
function go(n, fast = false) {
  if (!runs.length) return;
  step = Math.max(0, Math.min(max, Math.round(n)));
  $('time').textContent = vn(step);
  $('seek').value = step;
  track($('seek'));
  limits();
  for (const s of scenes) s.update(step, fast);
  stats();
  drawNow();
  if (step === max) pause();
  else if (!playing) playIcon();
}
function drawNow() {
  if (!raf && $('simulation').hidden === false) raf = requestAnimationFrame(tick);
}
function tick(t) {
  raf = 0;
  if ($('simulation').hidden || document.hidden) return;
  if (playing) {
    const delta = Math.max(0, Math.min(130, t - lastAt));
    carry += (delta / 100) * Number($('speed').value);
    if (carry >= 1) {
      go(step + Math.floor(carry));
      carry %= 1;
    }
  }
  lastAt = t;
  if (view !== 'garden' || t - (tick.last || 0) > 30 || playing) {
    for (const s of scenes) s.draw(t, playing);
    tick.last = t;
  }
  if (playing || view === 'garden') drawNow();
}
function playIcon() {
  const title = playing ? 'Tạm dừng' : step === max ? 'Phát lại' : 'Phát';
  $('play').setAttribute('aria-label', title);
  $('play').title = title + ' (phím cách)';
  $('play').innerHTML = icon(playing ? 'pause' : 'play');
}
function pause() {
  playing = false;
  playIcon();
}
function start() {
  if (!runs.length) return;
  if (step >= max) go(0, true);
  playing = true;
  carry = 0;
  lastAt = performance.now();
  playIcon();
  drawNow();
}
$('play').onclick = () => (playing ? pause() : start());
$('prev').onclick = () => {
  pause();
  go(step - 1);
};
$('next').onclick = () => {
  pause();
  go(step + 1);
};
$('restart').onclick = () => {
  pause();
  go(0, true);
};
$('seek').oninput = () => {
  pause();
  go(+$('seek').value, true);
};
for (const key of ['garden', 'distribution'])
  $(key).onclick = () => {
    if (key === view) return;
    view = key;
    for (const k of ['garden', 'distribution'])
      $(k).setAttribute('aria-pressed', String(k === view));
    if (runs.length) {
      makeScenes();
      go(step, true);
    }
  };
$('expand').onclick = async () => {
  const el = $('board');
  if (document.fullscreenElement) return document.exitFullscreen();
  if (el.classList.contains('full')) return el.classList.remove('full');
  try {
    await el.requestFullscreen();
  } catch {
    el.classList.add('full');
  }
};
function resize() {
  if ($('simulation').hidden) return;
  for (const s of scenes) {
    s.resize();
    s.update(step, true);
  }
  if (runs.length) {
    drawChart();
    drawNow();
  }
}
observer = new ResizeObserver(resize);
observer.observe($('plots'));
observer.observe($('chart'));
document.addEventListener('visibilitychange', () => (document.hidden ? pause() : drawNow()));
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') $('board').classList.remove('full');
  if (
    $('dialog').open ||
    $('simulation').hidden ||
    busy ||
    /INPUT|SELECT|TEXTAREA|BUTTON|SUMMARY/.test(e.target.tagName)
  )
    return;
  if ([' ', 'ArrowRight', 'ArrowLeft'].includes(e.key)) {
    e.preventDefault();
    $(e.key === ' ' ? 'play' : e.key === 'ArrowRight' ? 'next' : 'prev').click();
  }
});
function states(r, i) {
  const n = r.config.population.size,
    f = r.frames[step],
    vals = [f[1], f[2], n - f[1] - f[2]];
  const pal = ['#34825f', '#cc6c48', '#dce3d9'],
    titles = ['Chọn đúng', 'Khóa sai', 'Chưa quyết định'];
  return (
    (runs.length > 1 ? '<h3>' + dot(hues[i]) + ' ' + methods[r.algorithm] + '</h3>' : '') +
    '<div class="stateStrip">' +
    vals
      .map((v, k) => '<span style="background:' + pal[k] + ';width:' + (v / n) * 100 + '%"></span>')
      .join('') +
    '</div>' +
    vals
      .map(
        (v, k) =>
          '<div class="metric">' +
          dot(pal[k]) +
          titles[k] +
          '<b>' +
          v +
          ' ong</b><small>' +
          pct(v / n) +
          '</small></div>',
      )
      .join('') +
    '<div class="metric reward">Thưởng trung bình lượt này<b>' +
    (step ? vn(f[3], 3) : '—') +
    '</b></div>'
  );
}
function stats() {
  runs.forEach((r, i) => ($('states' + i).innerHTML = states(r, i)));
  $('chartLegend').innerHTML = runs
    .map(
      (r, i) =>
        '<span>' +
        dot(hues[i]) +
        methods[r.algorithm] +
        '<strong>' +
        pct(r.frames[step][0]) +
        '</strong></span>',
    )
    .join('');
  $('first').innerHTML = runs
    .map(
      (r, i) =>
        (runs.length > 1 ? methods[r.algorithm] + ' · ' : '') +
        (r.t90 !== null && step >= r.t90
          ? 'Vượt ngưỡng 90% lần đầu ở lượt ' + vn(r.t90) + '.'
          : 'Chưa vượt ngưỡng 90%.'),
    )
    .join('<br>');
  drawChart();
}
function drawChart() {
  const w = $('chart').clientWidth,
    h = $('chart').clientHeight;
  if (!w || !runs.length) return;
  const x = (n) => 39 + ((w - 59) * n) / max,
    y = (v) => 9 + (h - 32) * (1 - v);
  let svg =
    '<svg width="100%" height="100%" role="img" aria-label="Diễn biến xác suất chọn đúng" font-size="10.5" fill="#59665e">';
  for (const v of [0, 0.25, 0.5, 0.75, 0.9, 1]) {
    svg +=
      '<path d="M39 ' +
      y(v) +
      'H' +
      (w - 16) +
      '" stroke="' +
      (v === 0.9 ? '#b9943c' : '#e8ece6') +
      '" ' +
      (v === 0.9 ? 'stroke-dasharray="4 4"' : '') +
      '/>';
    svg += '<text x="32" y="' + (y(v) + 3) + '" text-anchor="end">' + pct(v, 0) + '</text>';
  }
  const tickCount = w > 410 ? 5 : 3;
  for (let i = 0; i <= tickCount; i++) {
    const n = Math.round((i * max) / tickCount);
    svg += '<text x="' + x(n) + '" y="' + (h - 4) + '" text-anchor="middle">' + vn(n) + '</text>';
  }
  for (const [i, r] of runs.entries()) {
    let d = '';
    for (let k = 0; k <= step; k++)
      d += (k ? 'L' : 'M') + x(k).toFixed(1) + ',' + y(r.frames[k][0]).toFixed(1);
    svg +=
      '<path fill="none" stroke="' +
      hues[i] +
      '" stroke-width="2.2" d="' +
      d +
      '"/><circle cx="' +
      x(step) +
      '" cy="' +
      y(r.frames[step][0]) +
      '" r="3.5" fill="' +
      hues[i] +
      '"/>';
  }
  if (cursor !== null)
    svg +=
      '<path d="M' + x(cursor) + ' 0V' + (h - 20) + '" stroke="#849187" stroke-dasharray="3 3"/>';
  $('chart').innerHTML = svg + '</svg>';
}
function point(e) {
  const b = $('chart').getBoundingClientRect();
  return Math.max(0, Math.min(max, Math.round(((e.clientX - b.left - 39) / (b.width - 59)) * max)));
}
$('chart').onmousemove = (e) => {
  if (playing || !runs.length) return;
  cursor = point(e);
  drawChart();
  $('chart').title =
    'Lượt ' +
    cursor +
    (cursor <= step
      ? ' · ' + runs.map((r) => methods[r.algorithm] + ' ' + pct(r.frames[cursor][0])).join(' / ')
      : ' · Nhấn để đến đây');
};
$('chart').onmouseleave = () => {
  cursor = null;
  drawChart();
};
$('chart').onclick = (e) => {
  pause();
  go(point(e), true);
};
function download(name, rows) {
  const text = rows
    .map((row) => row.map((v) => '"' + String(v ?? '').replaceAll('"', '""') + '"').join(','))
    .join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(['\ufeff' + text], { type: 'text/csv;charset=utf-8' }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}
$('csv').onclick = () => {
  if (!runs.length) return;
  const rows = [
    [
      'algorithm',
      'seed',
      'alpha',
      'beta',
      'gap',
      'theta',
      'preset',
      'N',
      'A',
      'params',
      'step',
      'p_opt',
      'ok',
      'lock',
      'undecided',
      'reward_mean',
      'first_update_above_90',
      ...runs[0].q.map((q, i) => 'visits_' + (i + 1)),
      ...runs[0].q.map((q, i) => 'policy_' + (i + 1)),
    ],
  ];
  runs.forEach((r, i) => {
    const cfg = r.config,
      N = cfg.population.size;
    r.frames.forEach(([p, ok, lock, reward, counts, policy], t) =>
      rows.push([
        r.algorithm,
        cfg.seed,
        cfg.rl.alpha,
        cfg.coupling.beta,
        cfg.env.gap,
        cfg.theta,
        cfg.env.preset,
        N,
        r.q.length,
        JSON.stringify(requests[i].params),
        t,
        p,
        ok,
        lock,
        N - ok - lock,
        t ? reward : '',
        t >= r.t90 ? r.t90 : '',
        ...counts,
        ...policy,
      ]),
    );
  });
  download('HiveMind-mo-phong.csv', rows);
  toast('Đã xuất toàn bộ ' + vn(max) + ' lượt.');
};

let page = 0,
  visible = [];
const nper = 12;
const group = (r) => (r.exp === 'demo' ? 'Demo' : r.exp.slice(0, 2).toUpperCase());
const formatMetric = (key, v) => (['regret_auc', 't90'].includes(key) ? vn(v, 3) : pct(v, 3));
const presetNames = { 'near one': 'Cao', 'near zero': 'Thấp', 'evenly spaced': 'Trung bình' };
const keysReport = {
  f_ok: 'Chọn đúng',
  f_lock: 'Khóa sai',
  f_undecided: 'Chưa quyết định',
  t90: 'Chỉ số t₉₀',
  t90_censored: 'Chưa vượt ngưỡng',
  regret_auc: 'Tổn thất tích lũy',
  p_opt_final: 'Xác suất chọn đúng cuối kỳ',
  f_lock_ci_low: 'Khóa sai · cận dưới 95%',
  f_lock_ci_high: 'Khóa sai · cận trên 95%',
};
function labelCase(r) {
  const key = r.name;
  if (r.exp === 'demo') return r.beta ? 'CL lai' : 'CL thuần';
  if (key.match(/_B\d+$/)) return 'P-CL · ' + key.match(/_B(\d+)$/)[1] + ' mẫu';
  if (key.includes('hu1')) return methods.hu1;
  if (key.includes('hu2')) return methods.hu2;
  if (key.includes('ac1')) return methods.ac1;
  if (key.includes('ac2')) return methods.ac2;
  if (key.includes('anti')) return 'Đảo chiều';
  if (key.includes('neutral')) return 'Trung hòa';
  if (key.includes('ratematched')) return 'Xác suất cố định';
  return !r.alpha ? 'Chỉ bắt chước' : r.beta ? 'CL lai' : 'CL thuần';
}
function detail(r) {
  const table = Object.entries(keysReport)
    .map(
      ([key, label]) =>
        '<tr><td>' +
        label +
        '</td><td>' +
        formatMetric(key, r.original[key]) +
        '</td><td>' +
        (r.replay ? formatMetric(key, r.replay[key]) : '—') +
        '</td></tr>',
    )
    .join('');
  dialog(
    group(r) + ' · ' + labelCase(r),
    '<p style="overflow-wrap:anywhere">' +
      safe(r.name) +
      ' · ' +
      r.hash +
      '</p><p>Miền ' +
      presetNames[r.preset].toLowerCase() +
      ', ' +
      r.n +
      ' tác tử, ' +
      r.runs +
      ' lần chạy, ' +
      vn(r.steps) +
      ' lượt. α = ' +
      vn(r.alpha, 5) +
      ', β = ' +
      vn(r.beta, 5) +
      ', g = ' +
      vn(r.gap, 5) +
      ', θ = ' +
      vn(r.theta, 5) +
      '.</p><div class="scroll"><table><thead><tr><th>Chỉ số</th><th>Gốc</th><th>Chạy lại</th></tr></thead>' +
      table +
      '</table></div><p>' +
      (r.replay
        ? '<b>Đợt ' +
          r.wave +
          ' · ' +
          (r.match ? 'Khớp hoàn toàn' : 'Có sai lệch') +
          '</b></p><p>Sai lệch tuyệt đối lớn nhất so với bảng báo cáo là <b>' +
          r.replay_report_delta +
          '</b>. Khi so sánh từng lần chạy với dữ liệu gốc, sai lệch lớn nhất là <b>' +
          r.delta +
          '</b>. ' +
          (r.curve_delta === 0 ? 'Các đường diễn biến đã lưu cũng trùng khớp.' : '') +
          (r.match
            ? ''
            : '</p><p class="bad">Các trường khác nhau gồm ' +
              safe(
                [
                  ...new Set([
                    ...Object.keys(r.errors),
                    ...Object.keys(r.summary_errors),
                    ...Object.keys(r.report_errors),
                    ...(r.curve_delta ? ['curves'] : []),
                  ]),
                ].join(', '),
              ) +
              '.')
        : 'Đã tính lại các chỉ số từ dữ liệu lưu. Đợt mô phỏng thứ hai chưa hoàn tất dòng này.') +
      '</p><p>t₉₀ là chỉ số tính từ 0. Lần chạy chưa vượt ngưỡng được ghi bằng số lượt tối đa. Biểu đồ mô phỏng đếm số lượt từ 1.</p>',
  );
}
function paintResults() {
  const q = $('search').value.trim().toLowerCase(),
    g = $('exp').value;
  const status = $('runfilter').value;
  const inScope = (r) =>
    ({
      all: true,
      new: !!r.replay,
      first: r.wave === 1,
      recent: r.wave === 2,
      pending: !r.replay,
      mismatch: !!r.replay && !r.match,
    })[status];
  visible = saved.filter(
    (r) =>
      (!g || group(r) === g) &&
      inScope(r) &&
      [r.name, r.hash, r.exp, labelCase(r), presetNames[r.preset]]
        .join(' ')
        .toLowerCase()
        .includes(q),
  );
  page = Math.min(page, Math.max(0, Math.ceil(visible.length / nper) - 1));
  const start = page * nper;
  $('tr').innerHTML =
    visible
      .slice(start, start + nper)
      .map((r, i) => {
        const d = r.original;
        return (
          '<tr><td><button class="link" data-i="' +
          (start + i) +
          '">' +
          group(r) +
          ' · ' +
          labelCase(r) +
          '</button><small>' +
          presetNames[r.preset] +
          ' · g = ' +
          vn(r.gap) +
          ' · ' +
          r.hash +
          '</small></td><td>' +
          vn(r.alpha, 5) +
          '</td><td>' +
          vn(r.beta, 5) +
          '</td><td>' +
          pct(d.f_ok, 2) +
          '</td><td>' +
          pct(d.f_lock, 2) +
          '</td><td>' +
          pct(d.f_undecided, 2) +
          '</td><td>' +
          vn(d.t90) +
          (d.t90_censored ? ' *' : '') +
          '</td><td class="' +
          (r.replay ? (r.match ? 'good' : 'bad') : 'muted') +
          '">' +
          (r.replay ? (r.match ? 'Khớp' : 'Có sai lệch') : 'Chờ kết quả') +
          '</td></tr>'
        );
      })
      .join('') || '<tr><td colspan="8">Không có kết quả phù hợp.</td></tr>';
  $('tr')
    .querySelectorAll('tr')
    .forEach((row, i) => {
      if (visible[start + i]) row.onclick = () => detail(visible[start + i]);
    });
  $('pages').innerHTML =
    '<span>' +
    (visible.length ? start + 1 : 0) +
    '–' +
    Math.min(start + nper, visible.length) +
    ' / ' +
    visible.length +
    '</span><button class="outline" id="earlier">Trước</button><button class="outline" id="later">Tiếp</button>';
  $('earlier').disabled = !page;
  $('later').disabled = start + nper >= visible.length;
  $('earlier').onclick = () => {
    page--;
    paintResults();
  };
  $('later').onclick = () => {
    page++;
    paintResults();
  };
}
function plotStudy() {
  const rows = saved
    .filter((r) => r.trend && r.exp.startsWith('e2'))
    .sort((a, b) => b.beta - a.beta);
  if (rows.length !== 3) return;
  const labels = ['Học theo bạn 5%', 'Học theo bạn 0,1%', 'Chỉ tự học'];
  const colors = ['#227553', '#5f61aa', '#b45d32'];
  const ticks = rows[0].trend.steps;
  const field = $('means'),
    slider = $('inspect'),
    end = rows[0].steps;
  $('study').hidden = false;
  slider.max = ticks.length - 1;
  slider.value = slider.max;
  function render() {
    const w = field.clientWidth,
      h = field.clientHeight;
    if (!w) return;
    const i = +slider.value,
      step = ticks[i],
      n = w < 520 ? 3 : 5;
    const x = (t) => 39 + ((w - 60) * t) / end,
      y = (p) => 10 + (h - 34) * (1 - p);
    let out =
      '<svg width="100%" height="100%" role="img" aria-label="Ba đường trung bình của 200 lần chạy" font-size="11" fill="#59665e">';
    for (const v of [0, 0.25, 0.5, 0.75, 0.9, 1]) {
      out +=
        '<path d="M39 ' +
        y(v) +
        'H' +
        (w - 21) +
        '" stroke="' +
        (v === 0.9 ? '#b9943c' : '#e5eae4') +
        '" ' +
        (v === 0.9 ? 'stroke-dasharray="4 4"' : '') +
        '/>';
      out += '<text x="32" y="' + (y(v) + 3) + '" text-anchor="end">' + pct(v, 0) + '</text>';
    }
    for (let j = 0; j <= n; j++)
      out +=
        '<text x="' +
        x((j * end) / n) +
        '" y="' +
        (h - 4) +
        '" text-anchor="middle">' +
        vn((j * end) / n) +
        '</text>';
    out += '<path d="M' + x(step) + ' 0 V' + (h - 21) + '" stroke="#86938b"/>';
    rows.forEach((r, k) => {
      const d = ticks
        .map((t, j) => (j ? 'L' : 'M') + x(t).toFixed(1) + ' ' + y(r.trend.p[j]).toFixed(2))
        .join('');
      out +=
        '<path d="' +
        d +
        '" fill="none" stroke-width="2.4" stroke="' +
        colors[k] +
        '" stroke-dasharray="' +
        ['none', '7 3', '2 3'][k] +
        '"/>';
    });
    rows.forEach(
      (r, k) =>
        (out +=
          '<circle cx="' +
          x(step) +
          '" cy="' +
          y(r.trend.p[i]) +
          '" r="4.6" stroke="white" stroke-width="1.5" fill="' +
          colors[k] +
          '"/>'),
    );
    field.innerHTML = out + '</svg>';
    $('snap').innerHTML =
      '<h3>Lượt ' +
      vn(step) +
      ' / ' +
      vn(end) +
      '</h3>' +
      rows
        .map(
          (r, k) =>
            '<div>' +
            dot(colors[k]) +
            '<button title="Xem số liệu cuối kỳ">' +
            labels[k] +
            '</button><b style="color:' +
            colors[k] +
            '">' +
            pct(r.trend.p[i]) +
            '</b></div>',
        )
        .join('');
    $('snap')
      .querySelectorAll('button')
      .forEach((b, k) => (b.onclick = () => detail(rows[k])));
    slider.setAttribute('aria-valuetext', 'Lượt ' + vn(step));
    track(slider);
  }
  function pointTo(e) {
    const b = field.getBoundingClientRect();
    const t = ((e.clientX - b.left - 39) / (b.width - 60)) * end;
    let i = ticks.findIndex((v) => v >= t);
    if (i < 0) i = ticks.length - 1;
    if (i > 0 && ticks[i] - t > t - ticks[i - 1]) i--;
    if (+slider.value !== i) {
      slider.value = i;
      render();
    }
  }
  field.onpointerdown = pointTo;
  field.onpointermove = (e) => {
    if (e.buttons === 1) pointTo(e);
  };
  slider.oninput = render;
  new ResizeObserver(render).observe(field);
  render();
}

// Display a separate verdict for rounded report tables and full precision analyses.
let loadingReportAudit = false;
async function loadReportAudit() {
  const panel = $('comparisonDetails');
  if (!panel || loadingReportAudit || panel.dataset.ready) return;
  loadingReportAudit = true;
  try {
    let proof;
    if (offline) {
      proof = window.embedded.audit;
    } else {
      const r = await fetch('report-audit.json', { cache: 'no-store' });
      if (r.ok) proof = await r.json();
    }
    if (!proof) {
      if (!offline) setTimeout(loadReportAudit, 30000);
      return;
    }
    const tables = Object.entries(proof.tables);
    const match = tables.filter(([, t]) => t.differences === 0).length;
    const good = proof.printed_values - proof.printed_differences.length;
    const label = {
      e1_alpha: 'Tốc độ học và tỷ lệ khóa sai',
      e2a_calib: 'Hiệu chỉnh P-CL',
      beff: 'Kích thước lô hiệu dụng',
      e2d_beff: 'Các điểm nội suy',
      e2d_a005: 'Nội suy với α = 0,05',
      e2d_a01: 'Nội suy với α = 0,1',
      e2d_a02: 'Nội suy với α = 0,2',
      e3_t90: 'Tín hiệu bắt chước và t₉₀',
      e4_t90: 'So sánh CL, Fermi và Maynard-CL',
      demo_curve: 'Hai đường minh họa',
      crossings: 'Mốc vượt ngưỡng của từng lần chạy',
      paired: 'So sánh theo cặp',
      controls: 'Đối chứng bổ sung',
    };
    const changes = proof.analysis_differences;
    const numeric = changes.every((x) => typeof x.delta === 'number');
    const worst = Math.max(0, ...changes.map((x) => x.delta));
    const analysisNote =
      changes.length === 0
        ? 'Các tệp phân tích khớp hoàn toàn.'
        : numeric
          ? 'Có ' +
            changes.length +
            ' giá trị trung gian khác nhau ở độ chính xác đầy đủ. Sai lệch tuyệt đối lớn nhất là ' +
            worst.toExponential(3).replace('.', ',') +
            '.'
          : 'Có ' + changes.length + ' chi tiết khác nhau trong các tệp phân tích.';
    const render = tables
      .map(
        ([key, t]) =>
          '<tr><td>' +
          safe(label[key] || key) +
          '</td><td>' +
          vn(t.rows) +
          '</td><td class="' +
          (t.differences ? 'bad' : 'good') +
          '">' +
          (t.differences ? t.differences + ' sai lệch' : 'Khớp') +
          '</td></tr>',
      )
      .join('');
    panel.innerHTML =
      '<summary>Kiểm tra bảng và biểu đồ · ' +
      match +
      '/' +
      tables.length +
      ' bảng dữ liệu · ' +
      good +
      '/' +
      proof.printed_values +
      ' giá trị in trong báo cáo</summary>' +
      '<p>Đã tính lại ' +
      vn(proof.csv_rows) +
      ' dòng từ dữ liệu mô phỏng và đối chiếu với các tệp CSV của báo cáo. Các ô in trong chương thực nghiệm được so theo số chữ số thập phân hiển thị.</p>' +
      '<div class="scroll"><table><thead><tr><th>Nội dung</th><th>Số dòng</th><th>Kết quả</th></tr></thead><tbody>' +
      render +
      '</tbody></table></div>' +
      '<p>Đối chiếu ' +
      proof.analysis_count +
      ' tệp phân tích. ' +
      analysisNote +
      '</p>';
    panel.dataset.ready = '1';
    panel.hidden = false;
  } catch {
    if (!offline) setTimeout(loadReportAudit, 30000);
  } finally {
    loadingReportAudit = false;
  }
}

function auditSummary() {
  const active = saved.filter((r) => r.replay);
  $('summary').innerHTML = [
    ['Dòng đã tính lại', saved.length],
    ['Dòng đã mô phỏng lại', active.length],
    ['Lần chạy đã thực hiện', vn(active.reduce((s, r) => s + r.runs, 0))],
    ['Khớp từng lần chạy', active.filter((r) => r.match).length + ' / ' + active.length],
  ]
    .map(([label, value]) => '<div>' + label + '<b>' + value + '</b></div>')
    .join('');
  const done = active.length === saved.length;
  const differences = active.filter((r) => !r.match).length;
  const round2 = active.filter((r) => r.wave === 2);
  const largest = Math.max(...active.map((r) => r.replay_report_delta));
  const count = new Set(active.map((r) => r.hash)).size;
  const head = differences
    ? differences + ' dòng có sai lệch'
    : done
      ? active.length + '/' + saved.length + ' dòng mô phỏng khớp với báo cáo'
      : 'Đang mô phỏng lại các cấu hình còn lại';
  $('audit').innerHTML =
    '<div class="audit-line"><h2 class="' +
    (differences ? 'bad' : 'good') +
    '">' +
    head +
    '</h2><button id="recentCases" title="Lọc các dòng của đợt 2">Đợt 2 · ' +
    round2.length +
    ' / 287 dòng</button></div>' +
    (done ? '' : '<progress max="287" value="' + round2.length + '"></progress>') +
    '<p>Đã đối chiếu ' +
    count +
    ' cấu hình khác nhau. Sai lệch tuyệt đối lớn nhất so với bảng báo cáo là <b>' +
    largest +
    '</b>. ' +
    (done
      ? ''
      : offline
        ? 'Đây là dữ liệu tại thời điểm xuất tệp.'
        : 'Trang tự cập nhật khi có kết quả mới.') +
    '</p>' +
    (done ? '<details id="comparisonDetails" hidden></details>' : '');
  if (done) loadReportAudit();
  $('recentCases').onclick = () => {
    $('runfilter').value = 'recent';
    page = 0;
    paintResults();
    $('runfilter').scrollIntoView({ block: 'center' });
  };
  $('note').textContent =
    'Bảng có 356 dòng thí nghiệm và 2 dòng minh họa. Nhấn một dòng để xem 7 chỉ số cùng khoảng tin cậy 95% của tỷ lệ khóa sai. Dấu * ở t₉₀ cho biết có lần chạy chưa vượt ngưỡng.';
}
async function refreshAudit() {
  if (
    offline ||
    document.hidden ||
    $('report').hidden ||
    saved.length === 0 ||
    saved.every((r) => r.replay)
  )
    return;
  try {
    const resp = await fetch('results.json', { cache: 'no-store' });
    if (!resp.ok) return;
    const next = await resp.json();
    if (
      next.length !== saved.length ||
      next.filter((r) => r.replay).length <= saved.filter((r) => r.replay).length
    )
      return;
    saved = next;
    auditSummary();
    paintResults();
  } catch {
    /* Retry automatically while a new snapshot is being published. */
  }
}
function showResults() {
  auditSummary();
  $('exp').innerHTML =
    '<option value="">Tất cả nhóm</option>' +
    ['E0', 'E1', 'E2', 'E3', 'E4', 'Demo'].map((k) => '<option>' + k + '</option>').join('');
  for (const id of ['exp', 'runfilter', 'search'])
    $(id).oninput = () => {
      page = 0;
      paintResults();
    };
  $('exportReports').onclick = () => {
    const k = Object.keys(keysReport);
    download('HiveMind-doi-chieu.csv', [
      [
        'exp',
        'name',
        'hash',
        'alpha',
        'beta',
        'gap',
        'theta',
        'size',
        'runs',
        'steps',
        'rerun',
        'max_error',
        'wave',
        'max_error_report',
        'max_error_summary',
        'max_error_curves',
        'exact_match',
        ...k.flatMap((x) => [x, x + '_rerun']),
      ],
      ...visible.map((r) => [
        r.exp,
        r.name,
        r.hash,
        r.alpha,
        r.beta,
        r.gap,
        r.theta,
        r.n,
        r.runs,
        r.steps,
        !!r.replay,
        r.delta,
        r.wave,
        r.replay_report_delta,
        r.summary_delta,
        r.curve_delta,
        r.match,
        ...k.flatMap((x) => [r.original[x], r.replay?.[x]]),
      ]),
    ]);
  };
  paintResults();
  plotStudy();
}
function route() {
  const report = location.hash === '#ket-qua';
  $('toast').hidden = true;
  pause();
  $('report').hidden = !report;
  $('simulation').hidden = report;
  $('navSim').classList.toggle('current', !report);
  $('navReport').classList.toggle('current', report);
  if (report) refreshAudit();
  if (!report) {
    resize();
    drawNow();
  }
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);
async function init() {
  loadDefaults();
  setCompareUI();
  if (hosted) {
    $('mode').textContent = 'Mô phỏng trên trình duyệt · Dữ liệu đối chiếu từ PyTorch';
    $('mode').title =
      'Mô phỏng một đàn ong được tính ngay trên thiết bị này. Các thí nghiệm trong báo cáo đã được chạy riêng trên CPU bằng PyTorch.';
  }
  if (offline) {
    $('mode').textContent = 'Phát lại dữ liệu PyTorch';
    $('description').textContent =
      'Bản xem nhanh với 7 thuật toán. Mở Mo-HiveMind.cmd nếu bạn muốn đổi tham số.';
    $('controls')
      .querySelectorAll('input,#preset')
      .forEach((el) => (el.disabled = true));
    $('mode').title = 'Chạy web.py để tùy chỉnh toàn bộ tham số.';
    $('apply').querySelector('span').textContent = 'Xem mô phỏng';
  }
  route();
  document.fonts.ready.then(resize);
  simulate(true);
  try {
    saved = offline ? window.embedded.results : await (await fetch('results.json')).json();
    showResults();
    if (!offline && saved.some((r) => !r.replay)) setInterval(refreshAudit, 20000);
  } catch {
    $('note').textContent = 'Không tải được bảng số liệu. Hãy thử tải lại trang.';
  }
}
init();
