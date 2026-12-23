// Order of a version's report (reports.js): from v29 on its videos open the report, older reports keep their order.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const root = makeRoot();
globalThis.document = root.document;  // reports.js takes the document when it loads
for (const f of ['story.js', 'evaluation.js', 'showcase.js', 'reports.js']) require(path.join(SRC, f));

const version = (v) => ({ version: v, title: v, status: 'done', steps: 1e6, date: '', warnings: ['careful'], fetched: true,
  defines: [['a', 'b']], lines: [], links: [], figures: {}, video: 'latest.mp4',
  story: { sections: [{ id: 't', heading: 'Numbers', table: { head: ['a'], rows: [['1']] } },
    { id: 'new', heading: 'New', video: 'new.mp4' }, { id: 'old', heading: 'Old', video: 'old.mp4' }], decisions: ['decide'] },
  evaluation: { headline: null, note: '', sections: [], definitions: [],
    clips: [{ src: 'clip.mp4', label: 'c', badges: [{ k: 'Outcome', v: 'ok', tone: 'good' }], facts: [['x', 'y']] }] } });

/** Tags of interest in document order: a video as its source, a table / list as its tag, a warning as 'callout'. */
function order(v) {
  const out = [];
  const walk = (n) => {
    if (!n.children) return;
    if (n.tagName === 'VIDEO') out.push(n.attrs.src);
    else if (['TABLE', 'OL'].includes(n.tagName)) out.push(n.tagName);
    else if (n.className === 'callout') out.push('callout');
    n.children.forEach(walk);
  };
  walk(globalThis.TF.reports.detail(version(v)));
  return out;
}

test('from v29 on every video comes before warnings, tables and decisions, each video once', () => {
  for (const v of ['v29', 'v35', 'v100']) {
    const got = order(v);
    assert.deepEqual(got.filter((x) => x.endsWith('.mp4')), ['new.mp4', 'old.mp4', 'clip.mp4', 'latest.mp4'], v);
    assert.deepEqual(got.slice(0, 3), ['new.mp4', 'old.mp4', 'clip.mp4'], v);
    // the clip's own settings table belongs to the player; the report's first block follows the latest video
    assert.deepEqual(got.slice(got.indexOf('latest.mp4') + 1), ['callout', 'TABLE', 'OL', 'TABLE'], v);
  }
});

test('reports before v29 keep their order', () => {
  for (const v of ['v9', 'v24e', 'v28']) {
    assert.deepEqual(order(v), ['callout', 'TABLE', 'OL', 'new.mp4', 'old.mp4', 'TABLE', 'clip.mp4', 'TABLE', 'latest.mp4'], v);
  }
});
