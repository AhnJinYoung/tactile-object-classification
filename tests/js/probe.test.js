// Probe block (probe.js): renders from the page data without a DOM, both splits side by side, reference rows in T2.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const probe = require(path.join(SRC, 'probe.js'));

const h = (tag, attrs, ...kids) => ({ tag, attrs, kids: kids.flat() });
const text = (n) => (typeof n === 'string' ? n : n && n.kids ? n.kids.map(text).join(' ') : '');

function split(classes, top) {
  const lin = { top1: 0.5, balanced: 0.4 };
  lin[top] = 0.8;
  const knn = { k1: 0.3, k5: 0.35, k20: 0.4, balanced: 0.3 };
  knn[top] = 0.7;
  return { classes, top, n: 1000, n_test: 200, worlds: 50, test_worlds: 10, episodes: 120, target_share: 0.2,
    chance: { uniform: 1 / classes, majority: 0.1 }, best: 'e_touch v14', conf_head: { v13: 0.9, v14: 0.91 },
    sanity_shuffled: { linear_top1: 0.03, knn_top1: 0.02 },
    t1: [{ feature: 'z_touch', key: 'z_touch', linear: lin, knn, wd: 1e-4 },
      { feature: 'e_touch v14', key: 'e_touch:v14', linear: lin, knn, wd: 1e-4 }],
    t2: [{ feature: 'z_diff v14', key: 'z_diff:v14', linear: 0.88, knn: 0.85, wd: 1e-4 }],
    worst: [['mug', 0.1]], bestObjects: [['banana', 0.9]], confusions: [['mug', 'bowl', 0.3]] };
}

test('probe block: T1 rows pair the splits, T2 lists the trained confidence heads', () => {
  const p = { label: 'fake', settings: { stride: 4, cap: 12000, test_frac: 0.2 }, train: split(40, 'top5'),
    heldout: split(16, 'top3'), figures: { objects: 'a.webp', ctime: 'b.webp' } };
  const rows = probe.t1Rows(p);
  assert.equal(rows.length, 2);
  assert.equal(rows[1].heldout.key, 'e_touch:v14');
  const out = probe.render(p, h, (src, title) => h('figure', { src }, title)).map(text).join(' ');
  for (const s of ['40-way', '16-way', 'chance 0.03', 'trained confidence head v13', '0.90 / 0.90', 'mug as bowl 0.30',
    '0.30 / 0.35 / 0.40', 'Probe top-1 by contact time']) {
    assert.ok(out.includes(s), s);
  }
});
