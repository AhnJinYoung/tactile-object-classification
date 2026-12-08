// Objects tab, GSO table: cells (n/a where the dataset gives nothing), filters, sorting (n/a last) and the summary.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { COLUMNS, visible, summary } = require(path.join(SRC, 'gso.js'));

const obj = (name, extra = {}) => ({ name, description: null, category: 'Toys', brand: null, mass_g: null, in_port: true,
  size_mm: [90, 50, 30], volume_cm3: 50.25, faces: 12000, watertight: true, collision_pieces: 32, density_g_cm3: null,
  soft: null, fits: 'size only', fit_reasons: [], sdf_inertial: null, image: 0, ...extra });
const GSO = {
  limits: { longest_m: 0.11, mass_kg: 0.2, shortest_m: 0.02 }, soft_categories: { Shoe: 'shoe' }, chunk: 200,
  objects: [
    obj('Ring_Stack', { brand: 'Vtech', description: 'Vtech Stack & Sing Rings', type: 'baby toy', family: 'toys' }),
    obj('Big_Shoe', { category: 'Shoe', size_mm: [300, 110, 90], soft: 'shoe', fits: 'no', fit_reasons: ['soft (shoe)', 'too long'], watertight: false, type: 'shoe', family: 'footwear' }),
    obj('Mystery', { category: null, size_mm: null, volume_cm3: null, fits: null, in_port: false, image: null }),
  ],
};
const cell = (key, o) => COLUMNS.find((c) => c[0] === key)[3](o);

test('cells: dataset values, n/a where missing, our measures marked', () => {
  const [ring, shoe, mystery] = GSO.objects;
  assert.equal(cell('name', ring).text, 'Ring Stack');
  assert.equal(cell('size', ring).text, '90 × 50 × 30');
  assert.equal(cell('volume', ring).text, '50');
  assert.equal(cell('volume', shoe).text, '~50');  // open mesh: approximate
  for (const k of ['mass', 'mass_src', 'density', 'com', 'inertia', 'friction', 'material']) assert.equal(cell(k, ring), null);
  assert.equal(cell('rigidity', shoe).text, 'rigid model; soft in reality (shoe)');
  assert.equal(cell('fits', shoe).text, 'no: soft (shoe), too long');
  assert.equal(cell('fits', ring).text, 'by size (mass n/a)');
  assert.equal(cell('size', mystery), null);
  assert.equal(cell('type', shoe).text, 'shoe');
  assert.equal(cell('family', mystery), null);
  assert.equal(cell('mass', obj('x', { mass_g: 120 })).text, '120.0');
});

test('filters and sorting keep n/a last', () => {
  const names = (rows) => rows.map((o) => o.name);
  assert.deepEqual(names(visible(GSO, { text: 'vtech' })), ['Ring_Stack']);
  assert.deepEqual(names(visible(GSO, { category: '(none)' })), ['Mystery']);
  assert.deepEqual(names(visible(GSO, { fitOnly: true })), ['Ring_Stack']);
  assert.deepEqual(names(visible(GSO, { family: 'footwear' })), ['Big_Shoe']);
  assert.deepEqual(names(visible(GSO, { type: 'baby toy' })), ['Ring_Stack']);
  assert.deepEqual(names(visible(GSO, {}, { key: 'type', dir: 1 })), ['Ring_Stack', 'Big_Shoe', 'Mystery']);
  assert.deepEqual(names(visible(GSO, {}, { key: 'size', dir: 1 })), ['Ring_Stack', 'Big_Shoe', 'Mystery']);
  assert.deepEqual(names(visible(GSO, {}, { key: 'size', dir: -1 })), ['Big_Shoe', 'Ring_Stack', 'Mystery']);
});

test('summary counts objects, fields and fits', () => {
  const s = Object.fromEntries(summary(GSO));
  assert.match(s.Objects, /^3 in the official release .* 2 in the MuJoCo port .* 2 rendered here/);
  assert.equal(s.Categories, 'Toys 1 · Shoe 1 · (none) 1');
  assert.match(s['Given by the dataset'], /brand 1 of 3, description 1 of 3; mass 0 of 3/);
  assert.match(s['Fits our hand'], /Yes: 0; by size, mass unknown: 1; no: 1 \(soft \(shoe\) 1, too long 1;/);
});
