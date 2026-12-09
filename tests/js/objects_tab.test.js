// Objects tab layout (objects_tab.js): overview lines from the data, the order of the sets, the working material
// collapsed under "How the 67 were chosen" and opened by its jump link; the types section still points to the dataset.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const tab = require(path.join(SRC, 'objects_tab.js'));
const DATA = {
  gallery: { objects: [{ split: 'train' }, { split: 'train' }, { split: 'heldout' }, { split: null }] },
  gso: { objects: new Array(1033).fill({}), dataset: { rows: [{ origin: 'type pick: mug' }, { origin: 'added by hand' }, { origin: 'type pick: pan' }] } },
};

test('overview in plain words from the data', () => {
  const o = Object.fromEntries(tab.overview(DATA));
  assert.equal(o['YCB objects'], '3 objects in the simulation now (2 for training, 1 held out for zero-shot tests), chosen from the 4 objects of the YCB scans.');
  assert.match(o['GSO dataset'], /^3 Google Scanned Objects chosen by the user on 2026-12-08 as the next set; not in the simulation yet\./);
  assert.match(o['How they were chosen'], /^from the full list of 1,033 Google Scanned Objects: .* the user kept these 2 and added 1 by hand\.$/);
  assert.deepEqual(tab.overview({ gallery: null, gso: null }), []);
});

test('render: YCB, then the dataset, then the collapsed working material; the jump link opens it', () => {
  const win = makeRoot(), calls = [];
  globalThis.document = { ...win.document, getElementById: () => null };
  const record = (name) => ({ render: (el) => calls.push([name, el.id || el.parentNode.id]) });
  globalThis.TF = { gallery: record('ycb'), gsoSetView: record('set'), gso: record('all'), gsoGroups: record('types') };
  const view = win.document.createElement('section');
  tab.render(view, DATA);
  assert.deepEqual(calls, [['ycb', 'objects-ycb'], ['set', 'objects-gso67'], ['all', 'objects-chosen'], ['types', 'objects-chosen']]);
  assert.deepEqual(view.children.map((c) => c.id || c.tagName), ['H2', 'DIV', 'NAV', 'objects-ycb', 'objects-gso67', 'objects-chosen']);
  const chosen = view.children[5];
  assert.equal(chosen.tagName, 'DETAILS');
  assert.ok(!chosen.open);
  const nav = view.querySelector('nav.objnav');
  assert.match(nav.textContent, /^Jump to: YCB objects · GSO dataset \(3\) \( summary · table · cards \) · How the 67 were chosen/);
  nav.querySelectorAll('button').find((b) => b.textContent === 'How the 67 were chosen').click();
  assert.ok(chosen.open);
});

test('the types section points to the dataset section', () => {
  const win = makeRoot();
  for (const k of ['document', 'Option', 'localStorage']) globalThis[k] = win[k];
  globalThis.TF = { showcase: { thumbStyle: () => '' } };
  for (const f of ['gso_edits.js', 'gso_edit_ui.js', 'gso_groups.js']) require(path.join(SRC, f));
  const obj = (name) => ({ name, size_mm: [50, 40, 30], image: 0, type: 'mug', family: 'kitchen', soft_real: null, fits_size: true });
  const types = { limits: { longest_m: 0.11, shortest_m: 0.02, mass_kg: 0.2 }, chunk: 200, objects: [obj('A'), obj('B')],
    sprites: { threequarter: [{ src: 'x', cols: 1, rows: 1, w: 1, h: 1 }] }, dataset: { rows: [{}, {}] },
    groups: { levels: [4], default: 4, gap_ratio: 3, floor_mm: 0.8, groups: { 4: [] } },
    types: { source: 'AI', rule: 'rule.', families: { kitchen: ['mug'] }, soft: [], picks: { mug: 1 } } };
  const box = win.document.createElement('div'), target = win.document.createElement('section');
  target.className = 'gso gss';
  box.append(target);
  globalThis.TF.gsoGroups.render(box, { gso: types });
  const pointer = box.querySelectorAll('p.gsg-pointer')[0];
  assert.equal(pointer.textContent, 'The dataset chosen from this: 2 objects');
  let scrolled = false;
  target.scrollIntoView = () => { scrolled = true; };
  pointer.firstChild.click();
  assert.ok(scrolled);
});
