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
  e.replaceChildren = (...k) => { e.kids = k.flat(); };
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

const BADGES = (outcome, tone) => [{ k: 'Version', v: 'v15 perception', tone: 'version' },
  { k: 'Objects', v: 'training', tone: 'train' }, { k: 'Target', v: 'NOT on the table: box', tone: 'absent' },
  { k: 'Outcome', v: outcome, tone }];
const EV = {
  headline: { title: '', caption: 'Mean action. Smaller number: v16.', head: ['Success', 'F1'],
    rows: [{ head: 'training objects', cells: [{ v: '0.67', b: true, sub: 'vs 0.33', title: '2,749 of 4,096' }, '0.69'] }] },
  note: 'v15 last; 4,096 episodes.',
  sections: [{ title: 'Confusion counts: per episode', note: '', tables: [{ title: '', caption: 'Positive = target.',
    head: ['TP', 'F1'], rows: [{ head: 'training', cells: ['2,749', { v: '0.69', b: true }] }] }] }],
  definitions: [['Setup', 'Frozen weights.']],
  clips: [{ src: 'reports/v15/eval/clips/a.mp4', label: 'v15, training, target absent', title: 'why',
    badges: BADGES('false pick', 'bad'), facts: [['Picked', 'mug'], ['Length', '7.5 s']] },
  { src: 'reports/v15/eval/clips/b.mp4', label: 'v15, training, target on table', title: 'why',
    badges: BADGES('success', 'good'), facts: [['Picked', 'can'], ['Length', '5.0 s']] }],
};

test('evaluation block: bold headline first, collapsed sections, definitions, clips with settings', () => {
  const out = evaluation.render(EV, h);
  const s = text(out);
  for (const want of ['Evaluation (measured)', 'Smaller number: v16.', 'vs 0.33', 'Confusion counts: per episode',
    'Frozen weights.', 'false pick', 'NOT on the table: box', '7.5 s']) {
    assert.ok(s.includes(want), want);
  }
  const head = find(out, (n) => (n.attrs.class || '').includes('ev-headline'))[0];
  const bold = find(head, (n) => n.tag === 'strong').map(text);
  assert.deepEqual(bold, ['0.67']);  // ours bold, the control value small and regular
  assert.equal(find(head, (n) => n.tag === 'td' && n.attrs.title === '2,749 of 4,096').length, 1);
  const details = find(out, (n) => n.tag === 'details');
  assert.deepEqual(details.map((d) => text(d.kids[0])), ['Confusion counts: per episode', 'Definitions']);
  assert.ok(details.every((d) => !('open' in d.attrs)));  // collapsed by default
  assert.ok(find(out, (n) => n.tag === 'th').every((t) => ['col', 'row'].includes(t.attrs.scope)));
  const video = find(out, (n) => n.tag === 'video')[0];
  assert.equal(video.attrs.src, EV.clips[0].src);  // the first clip is loaded (preload none), not played
  assert.equal(video.attrs.preload, 'none');
  const fig = find(out, (n) => n.tag === 'figcaption')[0];
  const badges = find(fig, (n) => (n.attrs.class || '').startsWith('ev-badge ev-'));
  assert.deepEqual(badges.map((b) => b.attrs.class.split(' ')[1]), ['ev-version', 'ev-train', 'ev-absent', 'ev-bad']);
  assert.ok(text(fig).includes('mug'));
  const buttons = find(out, (n) => n.tag === 'button');
  assert.deepEqual(buttons.map((b) => b.attrs['aria-pressed']), ['true', 'false']);
  buttons[1].attrs.onclick();
  assert.ok(text(fig).includes('success') && !text(fig).includes('false pick'));
});

test('evaluation block without headline or clips: open ready-made section, no player', () => {
  const out = evaluation.render({ ...EV, headline: null, definitions: [], clips: [],
    sections: [{ ...EV.sections[0], open: true }] }, h);
  assert.equal(find(out, (n) => n.tag === 'video').length, 0);
  assert.ok('open' in find(out, (n) => n.tag === 'details')[0].attrs);
});
