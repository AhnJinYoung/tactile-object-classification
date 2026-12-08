// Objects tab, GSO dataset section: items with look-alikes, reasons that need attention, the plain summary (counts,
// size spread, YCB comparison), sorting and the attention filter, and the rendered section (DOM stub).
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const set = require(path.join(SRC, 'gso_set.js'));
const obj = (name, size_mm, extra = {}) => ({ name, size_mm, volume_cm3: 50, watertight: true, collision_pieces: 32,
  fits_size: size_mm[0] <= 110 && size_mm[2] >= 20, image: 0, ...extra });
const row = (name, index, label, origin, flags = [], note = '') => ({ name, index, label, origin, flags, note });
const GSO = {
  limits: { longest_m: 0.11, shortest_m: 0.02, mass_kg: 0.2 }, chunk: 200,
  sprites: Object.fromEntries(['threequarter', 'side', 'hand'].map((v) => [v, [{ src: `gso/${v}_0.webp`, cols: 10, rows: 1, w: 280, h: 210 }]])),
  objects: [obj('Other', [50, 50, 50]), obj('Mug_A', [100, 80, 80]), obj('Big_Shoe', [300, 110, 100], { watertight: false }),
    obj('Pot_B', [98, 90, 85]), obj('Flat_Case', [190, 130, 15])],
  dataset: {
    source: 'tacfind/envs/gso67.yaml: chosen by the user on 2026-12-08',
    flags: { soft: 'soft in reality', pieces: 'several loose pieces scanned together', package: 'a retail box or pack, not the item',
      mismatch: 'the scan is not what the name says', cord: 'has a cable, cord or string', moving: 'has moving parts' },
    near: { chamfer_mm: 4, gap_mm: 12 },
    rows: [row('Mug_A', 1, 'Mug', 'type pick: mug'), row('Big_Shoe', 2, 'Shoe', 'type pick: shoe', ['soft']),
      row('Pot_B', 3, 'Plant pot', 'added by hand'), row('Flat_Case', 4, 'Game case', 'added by hand', ['package'], 'Flat.')],
    pairs: [{ a: 0, b: 2, chamfer_mm: 2.8, gap_mm: 9.3 }],
  },
};
const YCB = { objects: [{ split: 'train', box_cm: [5, 6, 7] }, { split: 'heldout', box_cm: [2, 3, 33.6] }, { split: null, box_cm: [50, 50, 50] }] };

test('items and reasons that need attention', () => {
  const its = set.items(GSO);
  assert.deepEqual(its.map((it) => [it.o.name, it.soft, it.twins]), [['Mug_A', false, ['Plant pot']], ['Big_Shoe', true, []],
    ['Pot_B', false, ['Mug']], ['Flat_Case', false, []]]);
  assert.deepEqual(set.attention(GSO, its[1]), ['too long for our hand (300 mm)', 'open mesh', 'soft in reality']);
  assert.deepEqual(set.attention(GSO, its[3]), ['too long for our hand (190 mm)', 'too thin (15 mm)', 'a retail box or pack, not the item']);
  assert.deepEqual(set.attention(GSO, its[0]), ['feels almost like Plant pot']);
});

test('summary in plain words with honest counts and the YCB comparison', () => {
  const s = Object.fromEntries(set.summary(GSO, YCB));
  assert.match(s['What it is'], /^4 objects chosen by the user on 2026-12-08: 2 from the one-object-per-type proposal and 2 added by hand\./);
  assert.match(s['Fits our hand by size'], /^2 of 4 \(longest side at most 110 mm, shortest at least 20 mm\)\. 2 are too long, 1 too thin\./);
  assert.equal(s['Longest side'], 'shortest 98 mm, middle 145 mm, longest 300 mm. over 110 mm: 2 · over 150 mm: 2 · over 200 mm: 1 · over 300 mm: 0.');
  assert.equal(s['Soft in reality'], '1: Shoe. The simulation keeps them rigid.');
  assert.equal(s['Open meshes'], '1: Shoe.');
  assert.match(s['Not one solid item'], /several loose pieces scanned together: 0\. A retail box or pack, not the item: 1: Game case\./);
  assert.match(s['Look-alikes in the set'], /^1 pairs feel almost the same by touch: Mug and Plant pot \(2\.8 mm apart, sides within 9 mm\)\.$/);
  assert.equal(s['Compared with our YCB set'], 'YCB: 2 objects, longest side 70–336 mm (middle 203 mm), 1 fit by size. '
    + 'This set: 4 objects, longest side 98–300 mm (middle 145 mm), 2 fit by size.');
});

test('sorting and the attention filter', () => {
  const names = (state, sort) => set.visible(GSO, state, sort).map((it) => it.label);
  assert.deepEqual(names({}, { key: 'name', dir: 1 }), ['Game case', 'Mug', 'Plant pot', 'Shoe']);
  assert.deepEqual(names({}, { key: 'size', dir: -1 }), ['Shoe', 'Game case', 'Mug', 'Plant pot']);
  assert.deepEqual(names({ attentionOnly: true }, { key: 'name', dir: 1 }), ['Game case', 'Mug', 'Plant pot', 'Shoe']);
  assert.deepEqual(names({ text: 'flat' }, { key: 'name', dir: 1 }), ['Game case']);
  const noTwins = { ...GSO, dataset: { ...GSO.dataset, pairs: [] } };
  assert.deepEqual(set.visible(noTwins, { attentionOnly: true }, { key: 'name', dir: 1 }).map((it) => it.label), ['Game case', 'Shoe']);
});

test('render: the section with one row per object, n/a physics and the larger views', () => {
  const win = makeRoot(), opened = [];
  globalThis.document = { ...win.document, createElement: (tag) => {
    const e = win.document.createElement(tag);
    if (tag === 'dialog') Object.assign(e, { showModal: () => opened.push(e), close() {} });
    return e;
  } };
  globalThis.TF = { showcase: require(path.join(SRC, 'showcase.js')) };
  require(path.join(SRC, 'gso.js'));
  const container = globalThis.document.createElement('div');
  set.render(container, { gso: GSO, gallery: YCB });
  const sec = container.querySelector('section.gss');
  assert.ok(sec);
  assert.equal(sec.querySelector('h2').textContent, 'GSO dataset: 4 objects');
  assert.equal(sec.querySelector('tbody').querySelectorAll('tr').length, 4);
  assert.match(sec.textContent, /Mass, friction and material: n\/a for every object here\./);
  assert.deepEqual(sec.querySelectorAll('td.c-physics').map((td) => td.textContent), ['n/a', 'n/a', 'n/a', 'n/a']);
  sec.querySelector('button.gso-img').click();
  assert.equal(opened.length, 1);
  assert.equal(opened[0].querySelectorAll('span.gso-big').length, 3);
});

test('the types section points to the dataset section', () => {
  const win = makeRoot();
  for (const k of ['document', 'Option', 'localStorage']) globalThis[k] = win[k];
  globalThis.TF = { showcase: { thumbStyle: () => '' } };
  for (const f of ['gso_edits.js', 'gso_edit_ui.js', 'gso_groups.js']) require(path.join(SRC, f));
  const types = { ...GSO, objects: GSO.objects.map((o) => ({ ...o, type: 'mug', family: 'kitchen', soft_real: null })),
    groups: { levels: [4], default: 4, gap_ratio: 3, floor_mm: 0.8, groups: { 4: [] } },
    types: { source: 'AI', rule: 'rule.', families: { kitchen: ['mug'] }, soft: [], picks: { mug: 1 } } };
  const box = win.document.createElement('div'), target = win.document.createElement('section');
  target.className = 'gso gss';
  box.append(target);
  globalThis.TF.gsoGroups.render(box, { gso: types });
  const pointer = box.querySelectorAll('p.gsg-pointer')[0];
  assert.equal(pointer.textContent, 'The dataset chosen from this: 4 objects');
  let scrolled = false;
  target.scrollIntoView = () => { scrolled = true; };
  pointer.firstChild.click();
  assert.ok(scrolled);
});
