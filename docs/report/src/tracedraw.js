// Drawing helpers of the "How a touch becomes a confidence" block (trace.js): decoding of the int8 arrays written by
// tacfind/viz/trace_export.py, colour scales from the page's theme tokens, and canvas painters (heat grids, the
// target point cloud as a rotatable 2-D projection, the confidence curve). The pure helpers need no DOM (Node tests).
(function (root) {
  'use strict';

  /** int8 code {shape, scale, data (base64)} -> {shape, scale, v: Float32Array}. */
  function decode(code) {
    const bin = typeof atob === 'function' ? atob(code.data) : Buffer.from(code.data, 'base64').toString('binary');
    const v = new Float32Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) v[i] = ((bin.charCodeAt(i) << 24) >> 24) * code.scale;  // signed byte
    return { shape: code.shape, scale: code.scale, v };
  }

  /** Step k of a decoded per-step array: a Float32Array view of shape shape.slice(1). */
  function at(arr, k) {
    const n = arr.shape.slice(1).reduce((a, b) => a * b, 1);
    return arr.v.subarray(k * n, (k + 1) * n);
  }

  /** Largest |value| a decoded array can hold (its colour range: fixed over the whole episode). */
  const range = (arr) => arr.scale * 127;

  /** Step shown at video time t (s): frame k covers [k / fps, (k + 1) / fps). */
  const stepAt = (t, fps, n) => Math.max(0, Math.min(n - 1, Math.floor(t * fps + 1e-6)));

  function hex(c) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(c).trim());
    return m ? [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)) : [128, 128, 128];
  }
  /** sRGB mix of two #rrggbb colours, t in [0, 1] -> "rgb(...)". */
  function mix(a, b, t) {
    const [x, y] = [hex(a), hex(b)], u = Math.max(0, Math.min(1, t));
    return `rgb(${x.map((c, i) => Math.round(c + (y[i] - c) * u)).join(',')})`;
  }
  /** Diverging colour of v in [-lim, lim]: negative -> theme.neg, 0 -> theme.mid, positive -> theme.pos. */
  const diverging = (theme, v, lim) => (v < 0 ? mix(theme.mid, theme.neg, -v / (lim || 1)) : mix(theme.mid, theme.pos, v / (lim || 1)));
  /** Sequential colour of v in [0, lim]. */
  const sequential = (theme, v, lim) => mix(theme.mid, theme.seq, v / (lim || 1));

  /** Points (n, 3) mm rotated by azimuth az about z, then tilted by elevation el (rad): [{x, y, depth, i}] far first. */
  function project(xyz, az, el) {
    const [ca, sa, ce, se] = [Math.cos(az), Math.sin(az), Math.cos(el), Math.sin(el)];
    return xyz.map(([x, y, z], i) => {
      const xr = x * ca - y * sa, yr = x * sa + y * ca;
      return { x: xr, y: -(z * ce - yr * se), depth: yr * ce + z * se, i };
    }).sort((a, b) => b.depth - a.depth);
  }

  /** Theme colours of the block, read from the page's CSS tokens (redrawn on a theme change). */
  function theme(el) {
    const s = root.getComputedStyle(el), v = (k) => s.getPropertyValue(k).trim();
    return { mid: v('--panel'), neg: v('--s1'), pos: v('--s2'), seq: v('--accent'), fg: v('--fg'), muted: v('--muted'),
      line: v('--line'), label: v('--s8'), pred: v('--s1') };
  }

  /** A canvas sized for the device pixel ratio; returns its 2-D context in CSS pixels. */
  function ctx2d(canvas, w, h) {
    const r = root.devicePixelRatio || 1;
    canvas.width = Math.round(w * r);
    canvas.height = Math.round(h * r);
    canvas.style.aspectRatio = `${w} / ${h}`;
    const c = canvas.getContext('2d');
    c.setTransform(r, 0, 0, r, 0, 0);
    c.clearRect(0, 0, w, h);
    return c;
  }

  /** Heat grid of rows x cols cells; color(r, c) -> CSS colour or null (blank cell). */
  function grid(canvas, rows, cols, color, w, h) {
    const c = ctx2d(canvas, w, h), cw = w / cols, ch = h / rows;
    for (let r = 0; r < rows; r += 1) {
      for (let k = 0; k < cols; k += 1) {
        const col = color(r, k);
        if (col) { c.fillStyle = col; c.fillRect(k * cw, r * ch, Math.ceil(cw), Math.ceil(ch)); }
      }
    }
    return c;
  }

  /** The cloud projected into a w x h canvas: points coloured by fill(i), optional token centres marked. */
  function cloud(canvas, pts, az, el, fill, w, h, centres, th) {
    const c = ctx2d(canvas, w, h), all = project(pts, az, el);
    const ext = Math.max(...pts.map((p) => Math.hypot(...p))) || 1, s = (0.46 * Math.min(w, h)) / ext;
    for (const p of all) {
      c.fillStyle = fill(p.i);
      c.beginPath();
      c.arc(w / 2 + p.x * s, h / 2 + p.y * s, 2.2, 0, 2 * Math.PI);
      c.fill();
    }
    for (const p of centres ? project(centres, az, el) : []) {
      c.strokeStyle = th.fg;
      c.lineWidth = 1.2;
      c.beginPath();
      c.arc(w / 2 + p.x * s, h / 2 + p.y * s, 3.2, 0, 2 * Math.PI);
      c.stroke();
    }
  }

  /** b_hat (line) and the label b (dashed) over the episode, the current step k marked. */
  function curve(canvas, bHat, b, k, th, w, h) {
    const c = ctx2d(canvas, w, h), m = { l: 28, r: 6, t: 6, b: 16 }, n = bHat.length;
    const X = (i) => m.l + (i / Math.max(n - 1, 1)) * (w - m.l - m.r), Y = (v) => h - m.b - v * (h - m.t - m.b);
    c.font = '10px ui-sans-serif, system-ui, sans-serif';
    c.fillStyle = th.muted;
    c.strokeStyle = th.line;
    c.lineWidth = 1;
    for (const v of [0, 0.5, 1]) {
      c.beginPath(); c.moveTo(m.l, Y(v)); c.lineTo(w - m.r, Y(v)); c.stroke();
      c.fillText(v.toFixed(1), 4, Y(v) + 3);
    }
    const line = (ys, color, dash) => {
      c.strokeStyle = color; c.lineWidth = 2; c.setLineDash(dash); c.beginPath();
      ys.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
      c.stroke(); c.setLineDash([]);
    };
    line(b, th.label, [5, 3]);
    line(bHat, th.pred, []);
    c.strokeStyle = th.fg; c.lineWidth = 1; c.beginPath(); c.moveTo(X(k), m.t); c.lineTo(X(k), h - m.b); c.stroke();
    c.fillStyle = th.muted;
    c.fillText('time →', w - m.r - 40, h - 3);
  }

  root.TF = root.TF || {};
  root.TF.tracedraw = { decode, at, range, stepAt, mix, diverging, sequential, project, theme, grid, cloud, curve };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.tracedraw;
})(typeof window !== 'undefined' ? window : globalThis);
