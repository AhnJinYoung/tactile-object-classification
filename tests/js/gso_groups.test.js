// Objects tab, GSO shape groups: counts per level (all objects and those that fit our hand), filters, summary.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { counts, summary, visibleGroups } = require(path.join(SRC, 'gso_groups.js'));

const obj = (name, extra = {}) => ({ name, category: 'Consumer Goods', brand: null, description: null, fits: 'no', image: 0, ...extra });
const group = (members, rep = members[0]) => ({ members, rep, spread_mm: 3.2, gap_mm: 9, size_mm: [[330, 350], [267, 277], [66, 89]] });
const GSO = {
  objects: [obj('Asus_Z87PRO'), obj('Asus_X99Deluxe', { brand: 'Asus' }), obj('Asus_Z97AR'), obj('Ring', { category: 'Toys', fits: 'size only' }),
    obj('Cup', { category: null, fits: 'yes' }), obj('Cup_Blue', { category: null, fits: 'yes' })],
  groups: { levels: [2, 4], default: 4, gap_ratio: 3, max_gap_mm: 50, floor_mm: 0.8,
    groups: { 2: [group([0, 1]), group([2]), group([3]), group([4]), group([5])], 4: [group([0, 1, 2], 1), group([4, 5]), group([3])] } },
};

test('counts per level, for all objects and for those that fit our hand', () => {
  const c = counts(GSO, 4);
  assert.deepEqual([c.objects, c.groups, c.multi, c.inMulti, c.alone], [6, 3, 2, 5, 1]);
  assert.deepEqual(counts(GSO, 4).biggest.map((g) => g.members.length), [3, 2]);
  const f = counts(GSO, 4, true);
  assert.deepEqual([f.objects, f.groups, f.multi, f.inMulti, f.alone], [3, 2, 1, 2, 1]);
  assert.deepEqual([counts(GSO, 2).groups, counts(GSO, 2).alone], [5, 4]);
});

test('filters: category, look-alikes only, fit, search', () => {
  const reps = (gs) => gs.map((g) => g.shown);
  assert.deepEqual(reps(visibleGroups(GSO, 4, { multiOnly: true })), [[0, 1, 2], [4, 5]]);
  assert.deepEqual(reps(visibleGroups(GSO, 4, { category: 'Toys' })), [[3]]);
  assert.deepEqual(reps(visibleGroups(GSO, 4, { category: '(none)' })), [[4, 5]]);
  assert.deepEqual(reps(visibleGroups(GSO, 4, { fitOnly: true })), [[4, 5], [3]]);
  assert.deepEqual(reps(visibleGroups(GSO, 4, { text: 'x99' })), [[0, 1, 2]]);
  assert.deepEqual(reps(visibleGroups(GSO, 2, { text: 'asus', multiOnly: true })), [[0, 1]]);
});

test('summary in plain words', () => {
  const s = Object.fromEntries(summary(GSO, 4));
  assert.equal(s['All objects'], '6 objects form 3 shape groups: 2 groups hold more than one object (5 objects in all), 1 object has no look-alike.');
  assert.equal(s['Biggest groups'], 'Asus X99Deluxe and 2 more · Cup and 1 more');
  assert.match(s['Fit our hand by size'], /^3 objects form 2 shape groups: 1 group holds/);
  assert.equal(s['Biggest groups that fit'], 'Cup and 1 more');
  assert.match(s['How it is measured'], /more than 3 times the level .* more than 50 mm .* about 0.8 mm/);
});
