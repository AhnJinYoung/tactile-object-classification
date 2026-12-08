// Objects tab, GSO objects by type and shape: totals (all and fit by size), mixed-type shape groups, type rows,
// picks, shape groups inside a type, filters, summary.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { totals, mixedGroups, typeRows, picks, typeShapes, visibleTypes, summary } = require(path.join(SRC, 'gso_groups.js'));

const obj = (name, type, family, extra = {}) => ({ name, type, family, brand: null, description: null, size_mm: [100, 60, 40],
  fits_size: false, soft_real: null, image: 0, ...extra });
const group = (members, rep = members[0]) => ({ members, rep, spread_mm: 3.2, gap_mm: 9, size_mm: [[100, 100], [60, 60], [40, 40]] });
const GSO = {
  limits: { longest_m: 0.11, shortest_m: 0.02, mass_kg: 0.2 },
  objects: [obj('Asus_Z87PRO', 'box', 'boxes'), obj('Asus_X99Deluxe', 'box', 'boxes', { brand: 'Asus' }), obj('Pill', 'bottle', 'containers', { fits_size: true }),
    obj('Shoe_A', 'shoe', 'footwear', { soft_real: 'shoe', size_mm: [290, 110, 100] }), obj('Shoe_B', 'shoe', 'footwear', { soft_real: 'shoe', size_mm: [250, 90, 80] }),
    obj('No_Mesh', 'shoe', 'footwear', { soft_real: 'shoe', size_mm: null, image: null })],
  groups: { levels: [2, 4], default: 4, gap_ratio: 3, max_gap_mm: 50, floor_mm: 0.8,
    groups: { 2: [group([0, 1]), group([2]), group([3]), group([4])], 4: [group([0, 1, 2], 1), group([3, 4])] } },
  types: { source: 'AI-labelled', rule: 'rule.', families: { footwear: ['shoe'], boxes: ['box'], containers: ['bottle'] },
    soft: ['shoe'], picks: { box: 1, bottle: 2, shoe: 3 } },
};

test('totals: objects -> types -> shape groups, all and fit by size', () => {
  assert.deepEqual(totals(GSO, 4), { objects: 6, types: 3, groups: 3 });  // the object without a mesh is its own group
  assert.deepEqual(totals(GSO, 2), { objects: 6, types: 3, groups: 5 });
  assert.deepEqual(totals(GSO, 4, true), { objects: 1, types: 1, groups: 1 });
});

test('mixed-type shape groups per level', () => {
  assert.deepEqual(mixedGroups(GSO, 4).map((m) => m.types), [{ box: 2, bottle: 1 }]);
  assert.equal(mixedGroups(GSO, 2).length, 0);
});

test('type rows: biggest first, distinct shapes, sizes, fit and soft counts', () => {
  const rows = typeRows(GSO, 4);
  assert.deepEqual(rows.map((r) => r.type), ['shoe', 'box', 'bottle']);
  const [shoe, box] = rows;
  assert.deepEqual([shoe.shapes, shoe.longest, shoe.fit, shoe.soft, shoe.anyFit, shoe.pick], [2, [250, 290], 0, 3, false, 3]);
  assert.deepEqual([box.shapes, box.members], [1, [0, 1]]);
  assert.equal(typeRows(GSO, 2)[1].shapes, 1);
});

test('picks: one per type with totals', () => {
  const p = picks(GSO);
  assert.deepEqual([p.types, p.pickFits, p.soft, p.noFit], [3, 1, 1, 2]);
});

test('shape groups inside a type flag the other types they hold', () => {
  const box = typeShapes(GSO, 4, 'box');
  assert.deepEqual(box.map((s) => [s.rep, s.shown, s.others]), [[1, [0, 1], { bottle: 1 }]]);
  assert.deepEqual(typeShapes(GSO, 4, 'shoe').map((s) => s.shown), [[3, 4], [5]]);
  assert.deepEqual(typeShapes(GSO, 4, 'shoe', { multiOnly: true }).map((s) => s.shown), [[3, 4]]);
});

test('filters: family, type, fit, look-alikes, search', () => {
  const types = (state) => visibleTypes(GSO, 4, state).map((r) => r.type);
  assert.deepEqual(types({}), ['shoe', 'box', 'bottle']);
  assert.deepEqual(types({ family: 'footwear' }), ['shoe']);
  assert.deepEqual(types({ type: 'box' }), ['box']);
  assert.deepEqual(types({ fitOnly: true }), ['bottle']);
  assert.deepEqual(types({ multiOnly: true }), ['shoe', 'box']);
  assert.deepEqual(types({ text: 'x99' }), ['box']);
  assert.deepEqual(types({ text: 'shoe' }), ['shoe']);
});

test('summary in plain words', () => {
  const s = Object.fromEntries(summary(GSO, 4));
  assert.equal(s['All objects'], '6 objects → 3 types → 3 shape groups (at 4 mm).');
  assert.match(s['Fit our hand by size'], /^1 object → 1 type → 1 shape group: longest side at most 110 mm/);
  assert.match(s['Shape groups that mix types'], /^2 mm: 0 · 4 mm: 1\./);
  assert.match(s.Types, /not the dataset's: AI-labelled\. 3 families; soft in reality: shoe\./);
});
