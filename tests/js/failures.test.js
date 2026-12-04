// Failure-cases block (failures.js): funnel segments per class, stacked and grouped charts, cards with clips.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
globalThis.TF = { evaluation: require(path.join(SRC, 'evaluation.js')) };
const failures = require(path.join(SRC, 'failures.js'));

function h(tag, attrs, ...kids) {
  return { tag, attrs: { ...(attrs || {}) }, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined) };
}
const find = (n, pred, out = []) => {
  if (n && typeof n === 'object') {
    if (pred(n)) out.push(n);
    for (const k of n.kids || []) find(k, pred, out);
  }
  return out;
};
const text = (n) => (typeof n === 'string' ? n : n && n.kids ? n.kids.map(text).join('') : '');

const FUNNEL = { split: 'training objects', n: 100, stages: [
  { label: 'Target on table', k: 100, share: 1 }, { label: 'Target touched', k: 80, share: 0.8 },
  { label: 'Target lifted', k: 70, share: 0.7 }, { label: 'Target kept', k: 60, share: 0.6 }],
drops: [[], [{ cls: 'A', name: 'Never reached', k: 18, share: 0.18 }, { cls: 'D', name: 'Wrong pick', k: 2, share: 0.02 }],
  [{ cls: 'B', name: 'Touched', k: 10, share: 0.1 }], [{ cls: 'C', name: 'Let go', k: 10, share: 0.1 }]] };
const CHART = { title: 'Confidence', x_label: 'confidence', labels: ['0', '0.5'],
  groups: [{ name: 'class C', cls: 'C', share: [0.7, 0.3], n: 10, median: '0.20' },
    { name: 'success', cls: null, share: [0.2, 0.8], n: 60, median: '0.60' }] };
const BLOCK = {
  note: 'v15; 4,096 episodes.', funnel: [FUNNEL], legend: [{ cls: 'A', name: 'Never reached' }],
  table: { title: '', caption: 'Classes', head: ['Training', 'Cause'], rows: [{ head: 'A', cells: [{ v: '0.18', b: true }, 'never'] }] },
  scene_title: 'By scene', scene: [{ title: 'Objects in scene', x_label: 'objects', labels: ['3', '4'], n: [50, 50],
    series: [{ cls: 'A', values: [0.1, 0.2] }, { cls: 'B', values: [0.05, 0] }] }],
  classes: [{ id: 'C', name: 'Let go', sentence: 'Lifted, then released.', numbers: [{ v: '0.10', label: 'of episodes' }],
    chart: CHART, objects_title: 'Most affected', objects: [{ split: 'training', rows: [{ object: 'mug', rate: '0.30', k: 3, n: 10 }] }],
    facts: ['set down 40 %'], clips: [{ src: 'reports/v15/failures/clips/C_1.mp4', label: 'C', why: 'closest to the median',
      badges: [{ k: 'Class', v: 'C', tone: 'bad' }], facts: [['Length', '20.0 s']] }] }],
  suggests: ['A memory would help (interpretation).'], definitions: [['Classes', 'A ...']],
};

test('funnel: one bar per stage and one segment per class drop, letters only on wide segments', () => {
  const f = failures.funnel(FUNNEL, h);
  const rects = find(f, (n) => n.tag === 'rect');
  assert.equal(rects.length, 4 + 4);
  const letters = find(f, (n) => n.tag === 'text' && n.attrs.class === 'fc-in').map(text);
  assert.deepEqual(letters, ['A', 'B', 'C']);  // D (2 %) is too narrow for its letter; the tooltip still names it
  assert.ok(rects.some((r) => /^D Wrong pick: 2 episodes/.test(text(r))));
});

test('grouped chart: bars per group and a legend with n and median', () => {
  const c = failures.grouped(CHART, h);
  assert.equal(find(c, (n) => n.tag === 'rect').length, 4);
  assert.match(text(find(c, (n) => n.tag === 'ul')[0]), /class C \(n 10, median 0.20\)success \(n 60, median 0.60\)/);
});

test('block: overview, scene charts, a card with its clip and settings strip, interpretations last', () => {
  const b = failures.render(BLOCK, h);
  assert.equal(b.attrs['aria-label'], 'Failure cases');
  const card = find(b, (n) => n.tag === 'article')[0];
  assert.equal(card.attrs.id, 'failure-C');
  assert.equal(find(card, (n) => n.tag === 'video')[0].attrs.src, 'reports/v15/failures/clips/C_1.mp4');
  assert.equal(find(card, (n) => n.attrs && n.attrs.class === 'ev-badge ev-bad').length, 1);
  const heads = find(b, (n) => n.tag === 'h5').map(text);
  assert.equal(heads[heads.length - 1], 'What this suggests (interpretation, not measured)');
  assert.match(text(b), /mug 0.30/);
});
