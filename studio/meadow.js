/* Each letter in frame[6] is the actual action of one agent. Positions inside
   the patches and the flight paths are illustrative, never used by the model. */
(() => {
  'use strict';
  const TAU = Math.PI * 2;
  const colors = [
    ['#ad5380', '#f091ae', '#ffe0df'],
    ['#8071c2', '#b9a1ec', '#f3ddff'],
    ['#c07c12', '#f9bf3e', '#ffec87'],
    ['#b75339', '#f28c6b', '#ffddae'],
    ['#5769b4', '#87a7ed', '#e0eaff'],
    ['#c07486', '#f5acbf', '#fffaf7'],
    ['#9071ba', '#c399e5', '#f9e4ff'],
    ['#ab603b', '#fd9964', '#ffe3b0'],
    ['#bda88c', '#faf8eb', '#ffffff'],
    ['#c97808', '#ffb419', '#ffe373'],
  ];
  const hash = (n) => {
    let h = Math.sin(n * 78.233 + 17.39) * 43758.5453;
    return h - Math.floor(h);
  };
  const disk = (c, x, y, r, col, ry = r, angle = 0) => {
    c.beginPath();
    c.ellipse(x, y, r, ry, angle, 0, TAU);
    c.fillStyle = col;
    c.fill();
  };
  function path(c, d, fill, edge, width = 1) {
    const p = new Path2D(d);
    if (fill) {
      c.fillStyle = fill;
      c.fill(p);
    }
    if (edge) {
      c.lineWidth = width;
      c.strokeStyle = edge;
      c.stroke(p);
    }
  }
  function leaf(c, x, y, r, angle, col, vein) {
    c.save();
    c.translate(x, y);
    c.rotate(angle);
    c.scale(r / 30, r / 30);
    path(c, 'M0 0 Q9 -13 31 -4 Q17 10 0 0Z', col);
    if (vein) path(c, 'M0 0 Q16 -2 26 -3 M11 -1 l4 -4 M16 -2 l4 2', null, vein, 0.7);
    c.restore();
  }
  function sprig(c, x, y, size, angle, dark) {
    const tones = dark
      ? ['#699967', '#8aaa68', '#528468', '#90b374']
      : ['#aacb89', '#bed69b', '#a6c694', '#ccddab'];
    c.save();
    c.translate(x, y);
    c.rotate(angle);
    c.scale(size, size);
    path(c, 'M0 0 Q30 -20 84 -5', null, tones[0], 1.45);
    for (let i = 0; i < 5; i++) {
      const u = i / 5,
        x = 60 * u + 24 * u * u,
        y = -40 * u + 35 * u * u;
      for (const side of [-1, 1])
        leaf(
          c,
          x,
          y,
          33 - i * 2,
          side * (0.93 - i * 0.096) + 0.4 * u - 0.17,
          tones[(i + (side === 1 ? 2 : 0)) % 4],
          '#f9ffcd75',
        );
    }
    leaf(c, 71, -8, 23, 0.25, tones[1], '#fff8');
    c.restore();
  }
  function star(c, x, y, r, color) {
    c.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = (TAU * i) / 10 - Math.PI / 2,
        len = r * (i % 2 ? 0.5 : 1);
      c.lineTo(x + len * Math.cos(a), y + len * Math.sin(a));
    }
    c.closePath();
    c.fillStyle = color;
    c.fill();
  }
  function daisy(c, x, y, r, pal, petals = 11, turn = 0) {
    c.save();
    c.translate(x, y);
    c.rotate(turn);
    disk(c, 0, (2 * r) / 30, r * 0.94, '#34441816', r * 0.88);
    for (let layer = 0; layer < 2; layer++) {
      c.rotate(Math.PI / petals);
      for (let j = 0; j < petals; j++) {
        c.rotate(TAU / petals);
        let len = r * (1 - 0.055 * hash(j * 3 + r) - 0.12 * layer);
        let dark = layer === 0 ? pal[0] : pal[1];
        disk(c, 0, -len * 0.57, len * 0.205, dark, len * 0.47);
        disk(c, -len * 0.015, -len * 0.6, len * 0.172, layer === 0 ? pal[1] : pal[2], len * 0.39);
        disk(c, 0, -len * 0.49, len * 0.063, pal[1], len * 0.31);
      }
    }
    disk(c, 0, 0, r * 0.445, '#9e6421');
    disk(c, 0, -0.2, r * 0.39, '#f3ae2d');
    if (r > 11)
      for (let j = 0; j < 17; j++)
        disk(
          c,
          Math.cos((TAU * j) / 17) * r * 0.35,
          Math.sin((TAU * j) / 17) * r * 0.35,
          r * 0.032,
          '#ffe269',
        );
    c.restore();
  }
  function background(c, w, h, s) {
    let g = c.createRadialGradient(w * 0.5, h * 0.48, 5, w * 0.5, h * 0.5, Math.hypot(w, h) * 0.55);
    g.addColorStop(0, '#fffce7');
    g.addColorStop(0.63, '#f5f7de');
    g.addColorStop(1, '#d8ebc2');
    c.fillStyle = g;
    c.fillRect(0, 0, w, h);
    for (let j = 0; j < (w * h) / 1800; j++) {
      const x = hash(j * 3) * w,
        y = hash(j * 3 + 1) * h;
      disk(c, x, y, (0.5 + hash(j * 3 + 2) * 1.4) * s, j % 4 ? '#95b47244' : '#fffeec', 1.2 * s, j);
      if (j % 5 === 0) {
        c.save();
        c.translate(x, y);
        c.rotate((hash(j) - 0.5) * 0.7);
        c.scale(s, s);
        path(c, 'M-4 -2L0 3L1 -5M3 2L6 -2', null, '#9cb96950', 1.05);
        c.restore();
      }
    }
    for (let i = 0; i < 4; i++) {
      c.save();
      c.translate(i % 2 ? w : 0, i > 1 ? h : 0);
      const m = s * (w < 510 ? 0.74 : 1);
      c.scale((i % 2 ? -1 : 1) * m, (i > 1 ? -1 : 1) * m);
      for (let j = 0; j < 10; j++)
        disk(
          c,
          hash(i + j * 5) * 100 - 35,
          hash(17 + j + i) * 105 - 45,
          42 + hash(i + j) * 30,
          '#c1dca74c',
        );
      sprig(c, -11, 20, 1.12, 0.73 + i * 0.13, false);
      sprig(c, 70, -9, 0.94, 0.47, false);
      sprig(c, -10, 85, 0.83, 1.2, false);
      sprig(c, 14, -7, 1, 0.39 + i * 0.06, true);
      sprig(c, -17, 2, 1.08, 1.19, true);
      sprig(c, 115, -21, 0.84, 0.23, false);
      for (let j = 0; j < 9; j++) {
        const x = hash(i * 97 + j) * 111,
          y = hash(i * 8 + j * 8) * 85 * (1 - x / 129);
        daisy(c, x, y, 3.5 + hash(j + i * 9) * 5, j % 4 ? colors[8] : colors[2], 7, j);
      }
      c.restore();
    }
  }
  function hive(c, x, y, scale) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    disk(c, 0, 31, 57, '#7b823324', 13);
    disk(c, 0, 30, 43, '#68581c31', 8);
    for (let i = 0; i < 11; i++)
      leaf(
        c,
        0,
        29,
        33 + hash(i) * 22,
        Math.PI + 0.42 + i * 0.205,
        i % 2 ? '#95af5b' : '#6b9149',
        '#d2df99',
      );
    path(c, 'M-36 18h72v12q-36 6 -72 0Z', '#94622b', '#75431a', 1.4);
    path(c, 'M-42 18Q-42 15 -37 14H38 Q43 14 43 19V24Q0 30 -42 24Z', '#d78b3e', '#7e481a', 1.8);
    path(c, 'M-40 19Q0 24 42 19', null, '#ffcf72', 2.5);
    c.save();
    c.translate(0, -30);
    path(c, 'M-6 0 Q-8 -15 5 -10 Q10 -5 3 3', null, '#885024', 3.3);
    c.restore();
    for (let i = 0; i < 5; i++) {
      const width = [15, 25, 31, 35, 37][i],
        y = -33 + 11 * i;
      let g = c.createLinearGradient(-width, y, width, y + 2);
      g.addColorStop(0, '#df8e14');
      g.addColorStop(0.22, '#ffd15c');
      g.addColorStop(0.62, '#ffc743');
      g.addColorStop(1, '#e99810');
      c.beginPath();
      c.roundRect(-width, y, width * 2, 15, 8);
      c.fillStyle = g;
      c.fill();
      c.strokeStyle = '#985317';
      c.lineWidth = 1.55;
      c.stroke();
      c.beginPath();
      c.moveTo(-width + 5, y + 5);
      c.quadraticCurveTo(-width + 8, y + 2, -width * 0.22, y + 2.5);
      c.strokeStyle = '#ffe895';
      c.lineWidth = 2.2;
      c.stroke();
    }
    path(c, 'M-11 20 L-11 8 A11 11 0 0 1 11 8V20Z', '#713d1a', '#ab611a', 2);
    path(c, 'M-8 20 L-8 10 A8 8 0 0 1 8 10V20Z', '#382813');
    daisy(c, 30, 21, 8, colors[8], 8);
    daisy(c, 38, 26, 5, colors[2], 7);
    daisy(c, -30, 24, 5, colors[8], 7);
    c.restore();
  }
  function bee(c, x, y, rotation, s, phase) {
    c.save();
    c.translate(x, y);
    c.rotate(rotation);
    c.scale(s, s);
    disk(c, 1.5, 2.5, 7, '#63420c20', 3.8);
    disk(c, -1, 0, 5.9, '#312716', 4.3);
    disk(c, -1, 0, 5.15, '#ffbf22', 3.62);
    c.beginPath();
    c.ellipse(-1, 0, 5.2, 3.7, 0, 0, TAU);
    c.save();
    c.clip();
    c.fillStyle = '#342815';
    c.fillRect(-4, -5, 1.8, 10);
    c.fillRect(-0.1, -5, 1.7, 10);
    c.restore();
    disk(c, 4.8, 0, 3.05, '#2a2517', 3.3);
    for (let k of [-1, 1]) {
      const q = k * (1 + 0.22 * Math.sin(phase));
      c.beginPath();
      c.ellipse(0.35, q * 4.3, 3.85, 2.2, q * 0.87, 0, TAU);
      c.fillStyle = '#f9fffcf0';
      c.fill();
      c.lineWidth = 0.68;
      c.strokeStyle = '#635b40';
      c.stroke();
      c.beginPath();
      c.moveTo(6, k);
      c.lineTo(8, k * 3);
      c.stroke();
    }
    c.restore();
  }
  function gardenLayout(w, h, n, dual) {
    const size = Math.max(0.62, Math.min(w / 800, h / 395, 1.25)) * (n > 10 ? 0.88 : 1);
    const cx = w * 0.5,
      cy = h * 0.5 + (dual ? 9 : 0);
    const compact = w < 590;
    let S = compact ? Math.min(0.82, Math.max(0.6, w / 565)) : size;
    if (n > 10 && compact) S *= 0.9;
    const rx = w / 2 - 62 * S,
      ry = h / 2 - 61 * S - (dual ? 13 : 0);
    const positions = Array.from({ length: n }, (_, i) => {
      const a =
        ((i + 1) * TAU) / n - Math.PI * 0.5 + (n === 2 ? Math.PI / 2 : n === 4 ? Math.PI / 4 : 0);
      return { x: cx + Math.cos(a) * rx, y: cy + Math.sin(a) * ry, theta: a };
    });
    return { cx, cy, S, positions };
  }
  class Meadow {
    constructor(box, run, dual, mode) {
      this.box = box;
      this.run = run;
      this.mode = mode;
      this.dual = dual;
      this.canvas = document.createElement('canvas');
      this.canvas.setAttribute('aria-hidden', 'true');
      box.prepend(this.canvas);
      this.tip = document.createElement('div');
      this.tip.className = 'tooltip';
      this.tip.hidden = true;
      box.append(this.tip);
      this.tipIndex = -1;
      this.step = -1;
      this.targets = [];
      this.bugs = [];
      this.resize();
    }
    resize() {
      const w = this.box.clientWidth,
        h = this.box.clientHeight;
      if (!w || !h) return;
      this.w = w;
      this.h = h;
      const ratio = Math.min(devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(w * ratio);
      this.canvas.height = Math.round(h * ratio);
      this.c = this.canvas.getContext('2d');
      this.c.scale(ratio, ratio);
      this.back = document.createElement('canvas');
      this.back.width = this.canvas.width;
      this.back.height = this.canvas.height;
      const c = this.back.getContext('2d');
      c.scale(ratio, ratio);
      const { positions, cx, cy, S } = (this.layout = gardenLayout(
        w,
        h,
        this.run.q.length,
        this.dual,
      ));
      this.box.querySelectorAll('.flower-hit').forEach((node) => node.remove());
      this.hide();
      this.bugs = [];
      this.step = -1;
      if (this.mode !== 'garden') return;
      background(c, w, h, S);
      c.lineCap = 'round';
      c.lineJoin = 'round';
      positions.forEach(({ x, y }, i) => {
        const dx = x - cx,
          dy = y - cy,
          len = Math.hypot(dx, dy),
          bend = (i % 2 ? 0.12 : -0.12) * len;
        c.save();
        c.setLineDash([2.6, 5.4]);
        c.lineWidth = 1.32;
        c.strokeStyle = i === positions.length - 1 ? '#be842885' : '#697e585b';
        c.beginPath();
        c.moveTo(cx, cy);
        c.quadraticCurveTo(
          cx + dx * 0.5 - (dy / len) * bend,
          cy + dy * 0.5 + (dx / len) * bend,
          x,
          y,
        );
        c.stroke();
        c.restore();
      });
      hive(c, cx, cy, S * (w < 510 ? 0.87 : 1));
      positions.forEach(({ x, y }, i) => {
        let top = i === positions.length - 1;
        c.save();
        c.translate(x, y);
        c.scale(S, S);
        if (top) {
          disk(c, 0, 0, 41, '#ffdb6680');
          c.beginPath();
          c.arc(0, 0, 40, 0, TAU);
          c.strokeStyle = '#e7ac2b';
          c.lineWidth = 1.7;
          c.stroke();
        }
        for (let j = 0; j < 6; j++)
          leaf(
            c,
            0,
            1,
            28 + 7 * hash(i * 4 + j),
            (TAU * (j + hash(i))) / 6,
            j % 2 ? '#5d955f' : '#89ac61',
            '#d8eeb8',
          );
        const pal = colors[top ? 9 : i % 9];
        daisy(c, 0, 0, 27, pal, 9 + (i % 4), hash(i) * 4);
        daisy(c, -22, 12, 9, pal, 8);
        daisy(c, 23, -11, 8.5, pal, 8, 1.7);
        disk(c, 0, 0, 11.8, '#fff7d3');
        c.font = '600 13.5px Be';
        c.fillStyle = '#473820';
        c.textBaseline = 'middle';
        c.textAlign = 'center';
        c.fillText(i + 1, 0, 0.7);
        if (top) {
          disk(c, 20, -24, 11, '#fffdf0');
          star(c, 20, -24, 9, '#d89205');
        }
        c.restore();
        const hit = document.createElement('button');
        hit.className = 'flower-hit';
        Object.assign(hit.style, {
          width: 65 * S + 'px',
          height: 84 * S + 'px',
          left: x + 'px',
          top: y + 5 * S + 'px',
        });
        hit.onmouseenter = hit.onfocus = () => {
          this.tipIndex = i;
          this.tooltip();
        };
        hit.onmouseleave = hit.onblur = () => this.hide();
        hit.onclick = () => {
          this.tipIndex = i;
          this.tooltip();
        };
        hit.onkeydown = (e) => {
          if (e.key === 'Escape') this.hide();
        };
        this.box.append(hit);
      });
      this.hits = this.box.querySelectorAll('.flower-hit');
    }
    hide() {
      this.tip.hidden = true;
      this.tipIndex = -1;
    }
    tooltip() {
      const i = this.tipIndex,
        f = this.run.frames[this.step];
      if (i < 0 || !f) return;
      const { x, y } = this.layout.positions[i];
      const num = (n) => n.toLocaleString('vi-VN', { maximumFractionDigits: 2 });
      this.tip.innerHTML =
        '<b>Khóm ' +
        (i + 1) +
        (i === this.run.q.length - 1 ? ' · Tốt nhất' : '') +
        '</b><span>Số ong ghé <b>' +
        f[4][i] +
        '</b></span><span>Thưởng kỳ vọng <b>' +
        num(this.run.q[i]) +
        '</b></span><span>Lượt tới <b>' +
        num(f[5][i] * 100) +
        '%</b></span>';
      this.tip.style.left =
        Math.min(this.w - 201, Math.max(7, x + 40 > this.w - 188 ? x - 220 : x + 35)) + 'px';
      this.tip.style.top = Math.min(this.h - 123, Math.max(4, y - 60)) + 'px';
      this.tip.hidden = false;
    }
    update(step, fast = false) {
      if (!this.layout || step === this.step) return;
      this.step = step;
      const c = this.c,
        f = this.run.frames[step],
        n = this.run.q.length;
      const { positions, S, cx, cy } = this.layout;
      if (this.mode !== 'garden') {
        this.barChart(f);
        return;
      }
      this.tooltip();
      for (let j = 0; j < n; j++)
        this.hits[j].setAttribute(
          'aria-label',
          'Khóm ' +
            (j + 1) +
            ', ' +
            f[4][j] +
            ' ong, xác suất lượt sau ' +
            (100 * f[5][j]).toFixed(1) +
            '%',
        );
      const ranks = new Array(n + 1).fill(0);
      this.targets = Array.from(f[6], (arm, id) => {
        const idx = arm.charCodeAt(0) - 65,
          idle = idx < 0;
        const { x, y, theta } = idle ? { x: cx, y: cy, theta: 0 } : positions[idx];
        const rank = ranks[idx + 1]++,
          count = idle ? f[6].length : f[4][idx];
        const ring = Math.floor(rank / 12),
          start = ring * 12;
        let a =
          theta +
          Math.PI +
          ((rank - start + 0.25) * TAU) / Math.min(12, count - start) +
          ring * 0.79;
        let dist = (idle ? 56 : 39) + ring * 10 + hash(id * 7 + rank) * 7;
        // Space a crowd in a fan facing the hive. A low-discrepancy
        // sequence leaves each bee visible even at a popular flower.
        if (idle) {
          dist = Math.sqrt(55 * 55 + 42 * rank);
          a = rank * 2.39996;
        } else if (count > 18) {
          dist = Math.sqrt(45 * 45 + (count > 75 ? 62 : 94) * rank);
          const fraction = (rank * 0.618034 + hash(id + 11) * 0.026) % 1;
          a = theta + Math.PI + (fraction - 0.5) * 2.32;
        }
        let fx = x + Math.cos(a) * dist * S,
          fy = y + Math.sin(a) * dist * S;
        if (!idle && Math.abs(fx - x) < 26 * S && fy > y + 19 * S && fy < y + 51 * S) {
          fx = x + Math.sign(fx - x || 1) * 32 * S;
        }
        return {
          x: Math.min(this.w - 9, Math.max(9, fx)),
          y: Math.min(this.h - 9, Math.max(9, fy)),
          r: a + Math.PI,
          s: (count > 100 ? 0.53 : count > 30 ? 0.68 : 0.92) * Math.max(0.78, S),
        };
      });
      if (!this.bugs.length || fast) this.bugs = this.targets.map((t) => ({ ...t }));
    }
    draw(t, active) {
      if (!this.c || this.step < 0 || this.mode !== 'garden') return;
      const { w, h, c, bugs, targets } = this,
        { S, positions } = this.layout;
      c.drawImage(this.back, 0, 0, w, h);
      const f = this.run.frames[this.step];
      for (let i = 0; i < targets.length; i++) {
        const b = bugs[i],
          end = targets[i],
          u = end.x - b.x,
          v = end.y - b.y;
        if (Math.abs(u) + Math.abs(v) > 0.5) {
          b.x += u * 0.17 - v * 0.015;
          b.y += v * 0.17 + u * 0.015;
          b.r = Math.atan2(v, u);
        } else b.r = end.r;
        const phase = t * 0.004 + i * 3.72;
        bee(
          c,
          b.x + Math.sin(phase) * 1.1,
          b.y + Math.cos(phase * 0.75) * 1.4,
          b.r + 0.15 * Math.cos(phase),
          end.s,
          t * 0.04 + i,
        );
      }
      const s = Math.max(S, 0.82);
      for (let i = 0; i < positions.length; i++) {
        const { x, y } = positions[i],
          top = i === positions.length - 1;
        c.save();
        c.translate(x, y + 36 * S);
        c.scale(s, s);
        c.beginPath();
        c.roundRect(-22, -9, 44, 18, 8);
        c.fillStyle = top ? '#ffe49b' : '#fffef7';
        c.fill();
        c.lineWidth = 0.9;
        c.strokeStyle = top ? '#d89e29' : '#c2cfa9';
        c.stroke();
        c.font = '600 10.6px Be';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.fillStyle = '#2b3826';
        c.fillText(f[4][i] + ' ong', 0, 0.5);
        c.restore();
      }
    }
    barChart(f) {
      const { w, h, c } = this,
        q = this.run.q;
      c.fillStyle = '#fff';
      c.fillRect(0, 0, w, h);
      const x0 = 82,
        scale = w - x0 - 67,
        top = w > 340 ? 53 : 68,
        dy = (h - top - 20) / q.length;
      c.fillStyle = '#58675c';
      c.font = '12px Be';
      c.textBaseline = 'middle';
      c.textAlign = w > 340 ? 'right' : 'left';
      c.fillText('Xác suất ở lượt kế tiếp', w > 340 ? w - 18 : 16, w > 340 ? 28 : 54);
      c.textAlign = 'left';
      c.textBaseline = 'middle';
      q.forEach((_, i) => {
        const y = top + (i + 0.5) * dy,
          H = Math.min(16, dy * 0.51),
          val = f[5][i];
        c.fillStyle = '#333f32';
        c.fillText('Khóm ' + (i + 1), 16, y);
        if (i === q.length - 1) star(c, 72, y, 7, '#dd9606');
        c.fillStyle = '#f2f4ee';
        c.fillRect(x0, y - H / 2, scale, H);
        c.fillStyle = i === q.length - 1 ? '#edae22' : '#509477';
        c.fillRect(x0, y - H / 2, val * scale, H);
        c.fillStyle = '#253428';
        c.fillText(
          (val * 100).toLocaleString('vi-VN', { maximumFractionDigits: 1 }) + '%',
          w - 57,
          y,
        );
      });
    }
  }
  window.Meadow = Meadow;
})();
