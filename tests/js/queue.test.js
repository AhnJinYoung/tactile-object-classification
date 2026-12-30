// Running tab, the run queue (queue.js): progress estimated between measurements, stale data, measurements from the
// page's database (newer ones win, malformed ones are ignored), and the drawn board (DOM stub).
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

globalThis.document = makeRoot().document;
const Q = require(path.join(SRC, 'queue.js'));

const T = 1_800_000_000, M = 1e6;
const run = (extra = {}) => ({ version: 'v9', title: 'v9 - matcher ★', what: 'Learns.', machine: 'one GPU', measured_at: T,
  started: T - 3600, steps: 240 * M, planned: 600 * M, iter_s: 10, steps_per_iter: M, eta: T + 3600, near: 0.5, search: 0.05,
  goal: 0.95, series: { steps: [100 * M, 240 * M], near: [0.3, 0.5], search: [0, 0.05] },
  health: { score: 0.667, word: 'Mixed', checks: [{ key: 'running', level: 1, text: 'no errors' },
    { key: 'learning', level: 0.5, text: 'almost flat' }, { key: 'compare', level: null, text: 'no reference' },
    { key: 'goal', level: 0, text: 'at this pace about 22 %' }] }, ...extra });
const board = (queue, claude, now = T) => Q.render({ next: [], recent: [], next_note: '', ...queue }, claude, () => now);
const claudeWith = (data) => ({ use: async () => ({ doc: () => ({ onSnapshot: (next) => next({ exists: true, data: () => data }) }) }) });

test('progress grows with the measured speed and stops at 100 %', () => {
  assert.equal(Q.estimate(run(), T).percent, 40);
  const e = Q.estimate(run(), T + 600);  // 60 iterations of 1 M steps later
  assert.deepEqual([e.measured, e.percent, e.left, e.stale], [40, 50, 3000, false]);
  assert.equal(Q.estimate(run(), T + 5 * 3600).percent, 100);
  assert.equal(Q.estimate(run(), T + 5 * 3600).left, 0);
  assert.equal(Q.estimate(run(), T - 60).percent, 40);  // a viewer's clock that runs behind
});

test('after 12 h without a measurement nothing is estimated', () => {
  assert.equal(Q.estimate(run({ iter_s: 1000 }), T + 12 * 3600).stale, false);
  const e = Q.estimate(run({ iter_s: 1000 }), T + 12 * 3600 + 1);
  assert.deepEqual([e.stale, e.percent], [true, 40]);
  const text = board({ running: [run()] }, undefined, T + 13 * 3600).textContent;
  assert.match(text, /no news since/);
  assert.doesNotMatch(text, /estimate|by now/);
});

test('a newer database entry wins, an older one does not; names stay the page\'s own', () => {
  const newer = run({ measured_at: T + 60, steps: 300 * M, title: 'other', what: 'other' });
  const [r] = Q.merge([run()], { running: [newer] }, T + 90);
  assert.deepEqual([r.steps, r.title, r.what], [300 * M, 'v9 - matcher ★', 'Learns.']);
  assert.equal(Q.merge([run()], { running: [{ ...newer, measured_at: T - 1 }] }, T)[0].steps, 240 * M);
  assert.equal(Q.merge([run()], { running: [{ ...newer, version: 'v8' }] }, T + 90)[0].steps, 240 * M);
  assert.equal(Q.merge([{ version: 'v9' }], { running: [newer] }, T + 90)[0].steps, 300 * M);  // not measured at build time
});

test('malformed database entries are ignored', () => {
  const at = { measured_at: T + 60 }, health = run().health;
  const bad = [null, 7, {}, { version: 'v9' }, run({ ...at, steps: '300' }), run({ ...at, iter_s: 0 }), run({ ...at, near: 2 }),
    run({ measured_at: T + 1e6 }), run({ ...at, series: { steps: [1], near: [], search: [] } }), run({ ...at, series: null }),
    run({ ...at, health: { ...health, word: 'constructor' } }), run({ ...at, health: { ...health, checks: [] } }),
    run({ ...at, health: { ...health, checks: health.checks.map((c) => ({ ...c, level: 0.7 })) } })];
  for (const entry of bad) assert.equal(Q.merge([run()], { running: [entry] }, T + 90)[0].measured_at, T, JSON.stringify(entry));
  for (const status of [null, 'x', {}, { running: 'x' }]) assert.equal(Q.merge([run()], status, T)[0].measured_at, T);
});

test('the board shows the run, its checks with text, the queue and the finished runs', () => {
  const el = board({ running: [run(), { version: 'v10', title: 'v10', what: 'New.', machine: 'a GPU' }], next_note: 'Open.',
    next: [{ version: 'v11', title: 'v11 - actor', what: 'Searches.', waits_for: 'v10' }],
    recent: [{ version: 'v8', title: 'v8 - matcher', status: 'done', date: '2026-12-25', outcome: 'It works.' }] }, undefined, T + 600);
  for (const t of ['40 %', '240 of 600 M steps', 'about 50 % by now', 'lighter part estimated', 'Mixed', 'no errors', '5.0 %', '50 min left',
    'first numbers have not arrived', 'waits for v10', 'Open.', 'finished, 25 Dec 2026']) assert.ok(el.textContent.includes(t), t);
  assert.deepEqual(el.querySelectorAll('.q-light').map((n) => n.attrs['aria-label']), ['good', 'mixed', 'not known yet', 'bad']);
  assert.deepEqual(el.querySelectorAll('a').map((a) => a.attrs.href), ['#reports/v9', '#reports/v10', '#reports/v8']);
});

test('the board follows the database; without one, or without an answer, it keeps its numbers', async () => {
  const el = board({ running: [run()] }, claudeWith({ running: [run({ measured_at: T + 60, steps: 300 * M })] }), T + 90);
  assert.equal(await el.ready, true);
  assert.match(el.textContent, /300 of 600 M steps/);
  for (const claude of [undefined, { use: async () => null }, { use: async () => { throw new Error('x'); } }]) {
    const kept = board({ running: [run()] }, claude);
    assert.equal(await kept.ready, false);
    assert.match(kept.textContent, /240 of 600 M steps/);
  }
  assert.equal(await Q.follow({ use: () => new Promise(() => {}) }, () => {}, 5), false);
});
