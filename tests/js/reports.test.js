// Order of a version's report (reports.js): the final video, the final success rates, the other videos, then the rest.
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
    { id: 'video/600', heading: 'New', video: 'new.mp4' }, { id: 'video/100', heading: 'Old', video: 'old.mp4' }], decisions: ['decide'] },
  final: { heading: 'Final evaluation', note: 'n', table: { head: ['', v], rows: [['Success rate', '40 %']] } },
  evaluation: { headline: null, note: '', sections: [], definitions: [],
    clips: [{ src: 'clip.mp4', label: 'c', badges: [{ k: 'Outcome', v: 'ok', tone: 'good' }], facts: [['x', 'y']] }] } });

/** Tags of interest in document order: a video as its source, a table / list as its tag, a warning as 'callout'. */
function order(v, change = {}) {
  const out = [];
  const walk = (n) => {
    if (!n.children) return;
    if (n.tagName === 'VIDEO') out.push(n.attrs.src);
    else if (['TABLE', 'OL'].includes(n.tagName)) out.push(n.tagName);
    else if (n.className === 'callout') out.push('callout');
    n.children.forEach(walk);
  };
  walk(globalThis.TF.reports.detail({ ...version(v), ...change }));
  return out;
}

test('every report opens with its final video, then the final success rates, then the other videos', () => {
  for (const v of ['v5', 'v24e', 'v29', 'v100']) {
    const got = order(v);
    assert.deepEqual(got.slice(0, 4), ['new.mp4', 'TABLE', 'old.mp4', 'clip.mp4'], v);
    assert.deepEqual(got.filter((x) => x.endsWith('.mp4')), ['new.mp4', 'old.mp4', 'clip.mp4', 'latest.mp4'], v);
    assert.deepEqual(got.slice(got.indexOf('latest.mp4') + 1), ['callout', 'TABLE', 'OL', 'TABLE'], v);
  }
});

test('without a milestone video the evaluation clips come first; without any video the success rates do', () => {
  assert.deepEqual(order('v15', { story: null }).slice(0, 4), ['clip.mp4', 'TABLE', 'TABLE', 'latest.mp4']);
  assert.equal(order('v36a', { story: null, evaluation: null, video: null })[0], 'TABLE');
});
