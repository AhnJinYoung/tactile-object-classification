// Evaluation block (evaluation.js): generic tables with caption and header scopes, and the clip player.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const evaluation = require(path.join(SRC, 'evaluation.js'));

function h(tag, attrs, ...kids) {  // a DOM-free element: attributes, children, the setters the block uses
  const e = { tag, attrs: { ...(attrs || {}) }, kids: kids.flat().filter((k) => k !== null && k !== undefined) };
  e.setAttribute = (k, v) => { e.attrs[k] = v; };
  e.getAttribute = (k) => e.attrs[k];
  return e;
}
const text = (n) => (typeof n === 'string' ? n : n && n.kids ? n.kids.map(text).join(' ') : '');
const find = (n, pred, out = []) => {
  if (n && typeof n === 'object') {
    if (pred(n)) out.push(n);
    for (const k of n.kids || []) find(k, pred, out);
  }
  return out;
};

const EV = {
  intro: ['v15, training objects: picks the target in 70.0 % (2,867).'],
  tables: [{ title: 'Episode-level detection', caption: 'Positive = the target is on the table.',
    head: ['TP', 'FP', 'F1'], rows: [{ head: 'training objects, mean action', cells: ['2,867', '512', '0.81'] }] }],
  clips: [{ src: 'reports/v15/eval/clips/a.mp4', label: 'v15, target NOT on the table: false pick', caption: 'mug.' },
    { src: 'reports/v15/eval/clips/b.mp4', label: 'v15, target on the table: success', caption: 'can.' }],
};

test('evaluation block: captioned tables with column and row headers, intro, clips', () => {
  const out = evaluation.render(EV, h);
  const s = text(out);
  for (const want of ['Evaluation (measured)', 'picks the target in 70.0 %', 'Episode-level detection',
    'Positive = the target is on the table.', 'training objects, mean action', '2,867', '0.81', 'false pick']) {
    assert.ok(s.includes(want), want);
  }
  const ths = find(out, (n) => n.tag === 'th');
  assert.deepEqual(ths.map((t) => t.attrs.scope), ['col', 'col', 'col', 'col', 'row']);
  assert.equal(find(out, (n) => n.tag === 'caption').length, 1);
  const video = find(out, (n) => n.tag === 'video')[0];
  assert.equal(video.attrs.src, EV.clips[0].src);  // the first clip is loaded (preload none), not played
  assert.equal(video.attrs.preload, 'none');
  const buttons = find(out, (n) => n.tag === 'button');
  assert.deepEqual(buttons.map((b) => b.attrs['aria-pressed']), ['true', 'false']);
});

test('evaluation block without clips has no player', () => {
  const out = evaluation.render({ ...EV, clips: [] }, h);
  assert.equal(find(out, (n) => n.tag === 'video').length, 0);
});
