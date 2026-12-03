// "How a touch becomes a confidence" block: int8 decoding, step timing, colours, projection and episode preparation
// (no DOM needed). The int8 code is the one written by tacfind/viz/trace_export.py.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const draw = require(path.join(SRC, 'tracedraw.js'));
const trace = require(path.join(SRC, 'trace.js'));

const code = (values, shape, scale) => ({ shape, scale,
  data: Buffer.from(Int8Array.from(values).buffer).toString('base64') });

test('int8 arrays decode to signed values times the scale, one step at a time', () => {
  const arr = draw.decode(code([-127, 0, 64, 127, -1, 2], [2, 3], 0.5));
  assert.deepStrictEqual(Array.from(arr.v), [-63.5, 0, 32, 63.5, -0.5, 1]);
  assert.deepStrictEqual(Array.from(draw.at(arr, 1)), [63.5, -0.5, 1]);
  assert.equal(draw.range(arr), 63.5);
});

test('video time maps to the step whose frame is shown, clamped to the episode', () => {
  assert.equal(draw.stepAt(0, 20, 10), 0);
  assert.equal(draw.stepAt(0.0749, 20, 10), 1);
  assert.equal(draw.stepAt(0.1, 20, 10), 2);
  assert.equal(draw.stepAt(5, 20, 10), 9);
});

test('colours mix the theme tokens and the projection keeps distances, far points first', () => {
  const th = { mid: '#ffffff', neg: '#0000ff', pos: '#ff0000', seq: '#000000' };
  assert.equal(draw.diverging(th, -2, 2), 'rgb(0,0,255)');
  assert.equal(draw.diverging(th, 1, 2), 'rgb(255,128,128)');
  assert.equal(draw.sequential(th, 5, 1), 'rgb(0,0,0)');
  const p = draw.project([[10, 0, 0], [0, 10, 0], [0, 0, 10]], 0.3, 0.4);
  for (const q of p) assert.ok(Math.abs(Math.hypot(q.x, q.y, q.depth) - 10) < 1e-9);
  assert.ok(p[0].depth >= p[1].depth && p[1].depth >= p[2].depth);
});

test('an episode is prepared with per-token deviations, z_diff changes and the pad window', () => {
  const S = 3, M = 2, C = 2;
  const per = (vals, shape) => code(vals, shape, 0.01);
  const json = { steps: S, history: 2, pads: ['thumb', 'index', 'middle', 'ring', 'pinky'],
    pad_valid: [[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0]],
    pad_force: [[2, 0, 0, 0, 0], [0, 0, 0, 0, 0], [3, 1, 0, 0, 0]],
    q: { contrib: per([10, 30, 0, 0, 5, -5], [S, M]), explained: per([1, 1, 1, 1, 1, 1], [S, M]),
      residual: per([1, 2, 3, 4, 5, 6], [S, M]), z_diff: per([0, 0, 10, 0, 10, 20], [S, C]) } };
  const ep = trace.prepare(json);
  assert.deepStrictEqual(Array.from(ep.dev.contrib.v).map((v) => +v.toFixed(3)), [-0.1, 0.1, 0, 0, 0.05, -0.05]);
  assert.ok(Math.abs(ep.dev.contrib.lim - 0.1) < 1e-6 && ep.dev.explained.lim === 1);  // flat: range falls back to 1
  assert.deepStrictEqual(Array.from(ep.delta.v).map((v) => +v.toFixed(3)), [0, 0, 0.1, 0, 0, 0.2]);
  assert.equal(ep.forceMax, 3);
  assert.deepStrictEqual(trace.padWindow(ep, 0)[0], [null, 2]);
  assert.deepStrictEqual(trace.padWindow(ep, 2).slice(0, 2), [[null, 3], [null, 1]]);
});
