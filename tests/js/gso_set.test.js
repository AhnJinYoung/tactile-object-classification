// Objects tab, GSO dataset section: the data model (gso_set.js: groups by precedence, tags, plain summary, columns,
// sorting and filters), the cards (gso_phys.js: facts with n/a, colouring switch) and the rendered section
// (gso_set_view.js, DOM stub: every object once in the table and once in the cards, filters act on both).
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const set = require(path.join(SRC, 'gso_set.js'));
const phys = require(path.join(SRC, 'gso_phys.js'));
const obj = (name, size_mm, extra = {}) => ({ name, size_mm, volume_cm3: 50, watertight: true, image: 0, ...extra });
const row = (name, index, label, origin, flags = [], note = '') => ({ name, index, label, origin, flags, note });
const part = (name, material, rigidity, friction, mass_g) => ({ name, material, hollow: false, rigidity, friction, density: 1150, mass_g });
const check = (pass, tilt = 0.4) => ({ pass, tilt_deg: tilt, penetration_mm: 0.08, mass_err: 0, inertia_err: 0 });
const MUG = { name: 'Mug_A', parts: [part('body', 'ceramic', 0.9, 0.6, 300), part('handle', 'hard plastic', 0.7, 0.5, 100)],
  composite: true, mass_g: 400, mass_range_g: [300, 500], mass_how: 'name: 12 fl oz mug', com_offset_mm: [5.2, 0, -1.5],
  com_vs_uniform_mm: 3.4, inertia: [3.5e-4, 4.35e-3, 4.53e-3], inertia_uniform: [4e-4, 3.5e-3, 3.7e-3], pieces: 12,
  felt_mm: 1.2, felt_p95_mm: 2.3, doubt: 'handle placed by position', rest: { material: check(true), rigid: check(true) }, cell: 0 };
const SHOE = { ...MUG, name: 'Big_Shoe', parts: [part('upper', 'fabric / textile', 0.2, 0.9, 300)], mass_g: 300,
  mass_how: 'material x volume (hollow parts: surface x wall)', doubt: null, rest: { material: check(true, 26), rigid: check(true) }, cell: 1 };
const sprites = (cols) => Object.fromEntries(['colour', 'part', 'rigidity'].map((c) => [c, { src: `gso67/cloud_${c}.webp`, cols, rows: 1, w: 720, h: 200 }]));
const GSO = {
  limits: { longest_m: 0.11, shortest_m: 0.02, mass_kg: 0.2 }, chunk: 200,
  sprites: Object.fromEntries(['threequarter', 'side', 'hand'].map((v) => [v, [{ src: `gso/${v}_0.webp`, cols: 10, rows: 1, w: 280, h: 210 }]])),
  objects: [obj('Other', [50, 50, 50]), obj('Mug_A', [100, 80, 80]), obj('Big_Shoe', [300, 110, 100], { watertight: false }),
    obj('Pot_B', [98, 90, 85]), obj('Flat_Case', [190, 130, 15]), obj('Long_Pan', [356, 200, 60])],
  dataset: {
    source: 'tacfind/envs/gso67.yaml: chosen by the user on 2026-12-08',
    flags: { soft: 'soft in reality', pieces: 'several loose pieces scanned together', package: 'a retail box or pack, not the item',
      mismatch: 'the scan is not what the name says', cord: 'has a cable, cord or string', moving: 'has moving parts' },
    near: { chamfer_mm: 4, gap_mm: 12 },
    rows: [row('Mug_A', 1, 'Mug', 'type pick: mug'), row('Big_Shoe', 2, 'Shoe', 'type pick: shoe', ['soft']),
      row('Pot_B', 3, 'Plant pot', 'added by hand'), row('Flat_Case', 4, 'Game case', 'added by hand', ['package', 'soft'], 'Flat.'),
      row('Long_Pan', 5, 'Frying pan', 'type pick: pan', ['cord'])],
    pairs: [{ a: 0, b: 2, chamfer_mm: 2.8, gap_mm: 9.3 }],
  },
  physics: { materials: [{ name: 'steel', density: [7850, 7750, 8050], friction: [0.6, 0.4, 0.8], stiffness: [2e11, 1.9e11, 2.1e11], rigidity: [1, 1, 1], source: 'D E F' }],
    palette: ['#e65933', '#3380d9'], scale: Array.from({ length: 11 }, (_, k) => `#00000${k % 10}`),
    views: ['Three-quarter', 'Side', 'From above'], objects: [MUG, SHOE], sprites: sprites(4) },
};
const YCB = { objects: [{ split: 'train', box_cm: [5, 6, 7] }, { split: 'heldout', box_cm: [2, 3, 33.6] }, { split: null, box_cm: [50, 50, 50] }] };

test('groups follow the precedence; tags hold the other points', () => {
  const its = set.items(GSO);
  assert.deepEqual(its.map((it) => [it.label, it.group]), [['Mug', 'fit'], ['Shoe', 'soft'], ['Plant pot', 'fit'],
    ['Game case', 'loose'], ['Frying pan', 'size']]);
  assert.deepEqual(set.attention(its[1]), ['too long for our hand (300 mm)', 'soft in reality', 'open mesh']);
  assert.deepEqual(set.extraTags(its[1]).map((t) => t.text), ['too long for our hand (300 mm)', 'open mesh']);
  assert.deepEqual(set.extraTags(its[3]).map((t) => t.key), ['long', 'thin', 'soft']);
  assert.deepEqual(set.extraTags(its[4]).map((t) => t.key), ['cord']);
  assert.deepEqual(set.attention(its[0]), ['feels almost like Plant pot']);
  assert.equal(its[0].p, MUG);
  assert.equal(its[2].p, null);
});

test('summary in plain words with honest counts and the YCB comparison', () => {
  const s = Object.fromEntries(set.summary(GSO, YCB));
  assert.match(s['What it is'], /^5 objects chosen by the user on 2026-12-08: 3 from the one-object-per-type proposal and 2 added by hand\. Not in the simulation yet\.$/);
  assert.match(s['Fits our hand by size'], /^2 of 5 \(longest side at most 110 mm, shortest at least 20 mm\)\. 3 are too long, 1 too thin\./);
  assert.equal(s['Soft in reality'], '2: Shoe, Game case. The simulation keeps them rigid.');
  assert.equal(s['Not one solid item'], 'several loose pieces: 0. A retail box or pack: 1: Game case.');
  assert.match(s['Look-alike pairs'], /^1 pairs feel almost the same by touch: Mug and Plant pot\.$/);
  assert.match(s['Physical values'], /^estimated for 2 of 5 from the material of each part, not measured\. The dataset itself gives no mass/);
  assert.match(s['Compared with YCB'], /^YCB: 2 objects, longest side 70–336 mm/);
});

test('columns: estimated mass and how, rigidity span with its bar, n/a without physics; sorting puts n/a last', () => {
  const its = set.items(GSO), col = (k) => set.COLUMNS.find((c) => c[0] === k)[2];
  assert.deepEqual(col('mass')(its[0]), { text: '~400', sort: 400, small: 'from the label' });
  assert.equal(col('mass')(its[1]).small, 'material × volume');
  assert.deepEqual(col('rigidity')(its[0]), { text: '0.70–0.90', sort: 0.7, bar: [0.7, 0.9] });
  assert.equal(col('friction')(its[0]).text, '0.5–0.6');
  assert.equal(col('rest')(its[1]).text, 'tips over 26°');
  assert.equal(col('origin')(its[0]).text, 'type pick (mug)');
  assert.equal(col('mass')(its[2]), null);
  const names = (state, sort) => set.visible(GSO, state, sort).map((it) => it.label);
  assert.deepEqual(names({}, { key: 'mass', dir: -1 }), ['Mug', 'Shoe', 'Plant pot', 'Game case', 'Frying pan']);
  assert.deepEqual(names({}, { key: 'mass', dir: 1 }), ['Shoe', 'Mug', 'Plant pot', 'Game case', 'Frying pan']);
  assert.deepEqual(names({ group: 'fit' }, { key: 'name', dir: 1 }), ['Mug', 'Plant pot']);
  assert.deepEqual(names({ text: 'flat' }, { key: 'name', dir: 1 }), ['Game case']);
  const noTwins = { ...GSO, dataset: { ...GSO.dataset, pairs: [] } };
  assert.deepEqual(set.visible(noTwins, { attentionOnly: true }, { key: 'name', dir: 1 }).map((it) => it.label), ['Frying pan', 'Game case', 'Shoe']);
});

test('facts in plain words with units, n/a without physics', () => {
  const its = set.items(GSO), f = Object.fromEntries(phys.facts(its[0]));
  assert.equal(f.Mass, '~400 g (300–500 g), estimated: name: 12 fl oz mug.');
  assert.match(f['Centre of mass'], /^3\.4 mm from where a uniform solid would put it; \+5\.2, \+0\.0, −1\.5 mm/);
  assert.match(f['Spin resistance'], /^3\.50 \/ 43\.50 \/ 45\.30 kg·cm²/);
  assert.match(f['Contact shape'], /^12 convex pieces; felt surface 1\.2 mm from the scan/);
  assert.equal(f['Fits our hand'], 'yes, by size');
  const g = Object.fromEntries(phys.facts(its[2]));
  assert.equal(g.Mass, 'n/a');
  assert.equal(g.Size, '98 × 90 × 85 mm');
});

function setup() {
  const win = makeRoot(), opened = [];
  globalThis.document = { ...win.document, createElement: (tag) => {
    const e = win.document.createElement(tag);
    if (tag === 'dialog') Object.assign(e, { showModal: () => opened.push(e), close() {} });
    return e;
  } };
  globalThis.Option = win.Option;
  globalThis.TF = { showcase: require(path.join(SRC, 'showcase.js')), gsoSet: set, gsoPhys: phys };
  require(path.join(SRC, 'gso.js'));
  globalThis.TF.gso = require(path.join(SRC, 'gso.js'));
  const view = require(path.join(SRC, 'gso_set_view.js'));
  const box = globalThis.document.createElement('div');
  return { box, opened, out: view.render(box, { gso: GSO, gallery: YCB }) };
}

test('render: every object once in the table and once in the cards, under four headings', () => {
  const { box, opened, out } = setup();
  const sec = box.querySelector('section.gss');
  assert.equal(sec.querySelector('h2').textContent, 'GSO dataset: 5 objects');
  assert.deepEqual(out.groups.map((g) => [g[0], g[2]]), [['fit', 2], ['size', 1], ['soft', 1], ['loose', 1]]);
  const rows = sec.querySelector('table.gss-table').querySelector('tbody').querySelectorAll('tr').map((tr) => tr.dataset.name);
  const cards = sec.querySelectorAll('article.gph-card').map((c) => c.dataset.name);
  assert.deepEqual([...rows].sort(), GSO.dataset.rows.map((r) => r.name).sort());
  assert.deepEqual([...cards].sort(), [...rows].sort());
  assert.deepEqual(sec.querySelectorAll('section.gss-group').map((g) => g.querySelector('h3').textContent),
    ['Fit our hand (2)', 'Too large or too thin for our hand (1)', 'Soft in reality (simulated as rigid) (1)', 'Several loose pieces or a retail pack (1)']);
  assert.deepEqual(sec.querySelectorAll('td.c-mass').map((td) => td.textContent),
    ['n/a', 'n/a', '~400from the label', 'n/a', '~300material × volume']);  // sorted by name: Frying pan, Game case, Mug, Plant pot, Shoe
  assert.match(sec.textContent, /Every physical value here is an estimate from material, not a measurement\./);
  assert.match(sec.textContent, /Rigidity scale: 0 soft \(plush toy, 1 kPa\)/);
  sec.querySelector('button.gso-img').click();
  assert.equal(opened.length, 1);
  assert.equal(opened[0].querySelectorAll('span.gso-big').length, 3);
});

test('render: the section switch and a card switch change the point-cloud pictures; filters act on table and cards', () => {
  const { box } = setup();
  const sec = box.querySelector('section.gss'), card = (n) => sec.querySelector(`article[data-name="${n}"]`);
  const bg = (n) => card(n).querySelector('span.gph-cloud').style.cssText;
  assert.match(bg('Mug_A'), /cloud_colour\.webp/);
  const all = sec.querySelectorAll('div.gph-switch').find((d) => !d.classList.contains('gph-mini'));
  all.querySelectorAll('button').find((b) => b.textContent === 'Rigidity').click();
  assert.match(bg('Mug_A'), /cloud_rigidity\.webp/);
  assert.match(bg('Big_Shoe'), /cloud_rigidity\.webp/);
  card('Mug_A').querySelectorAll('button').find((b) => b.textContent === 'Parts').click();
  assert.match(bg('Mug_A'), /cloud_part\.webp/);
  assert.match(bg('Big_Shoe'), /cloud_rigidity\.webp/);
  assert.equal(card('Pot_B').querySelector('span.gph-cloud'), null);  // no physics: n/a, no cloud
  const sel = sec.querySelector('select');
  sel.value = 'soft';
  sel.dispatch('change');
  assert.deepEqual(sec.querySelector('table.gss-table').querySelector('tbody').querySelectorAll('tr').map((tr) => tr.dataset.name), ['Big_Shoe']);
  assert.deepEqual(sec.querySelectorAll('article.gph-card').filter((c) => !c.hidden).map((c) => c.dataset.name), ['Big_Shoe']);
  assert.equal(sec.querySelectorAll('section.gss-group')[0].querySelector('h3').textContent, 'Fit our hand (0 of 2 shown)');
});
