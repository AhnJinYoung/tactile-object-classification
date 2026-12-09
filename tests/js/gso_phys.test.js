// Objects tab, estimated physics of the GSO dataset (gso_phys.js): facts in plain words with units, and the rendered
// block (note, colouring switch that changes every card's sprite, one card per object, the estimated-mass column).
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const phys = require(path.join(SRC, 'gso_phys.js'));
const part = (name, material, extra = {}) => ({ name, material, hollow: false, share: 0.5, mass_g: 300, rigidity: 0.45,
  friction: 0.9, density: 1150, ...extra });
const rest = (pass, tilt = 0.4) => ({ pass, tilt_deg: tilt, penetration_mm: 0.08, mass_err: 0, inertia_err: 0 });
const MALLET = { name: 'Cole_Hammer', parts: [part('handle', 'fibreglass'), part('head', 'soft plastic / rubber')],
  composite: true, mass_g: 600, mass_range_g: [450, 750], mass_how: 'rubber mallet (product class)',
  com_offset_mm: [59.6, 0.2, -6.9], com_vs_uniform_mm: 16.2, inertia: [3.5e-4, 4.35e-3, 4.53e-3],
  inertia_uniform: [4e-4, 3.5e-3, 3.7e-3], pieces: 8, felt_mm: 1.2, felt_p95_mm: 2.3, soft: false,
  doubt: 'head placed by position', rest: { material: rest(true), rigid: rest(true) }, cell: 0 };
const PHYS = { materials: [{ name: 'steel', density: [7850, 7750, 8050], friction: [0.6, 0.4, 0.8], stiffness: [2e11, 1.9e11, 2.1e11],
  rigidity: [1, 1, 1], source: 'D E F' }], palette: ['#e65933', '#3380d9'], scale: ['#440154', '#fde725'],
  views: ['Three-quarter', 'Side', 'From above'], objects: [MALLET, { name: 'Broken', error: 'ValueError: x' }],
  sprites: Object.fromEntries(['colour', 'part', 'rigidity'].map((c) => [c, { src: `gso67/cloud_${c}.webp`, cols: 4, rows: 1, w: 720, h: 200 }])) };

test('facts in plain words with units', () => {
  const f = Object.fromEntries(phys.facts(MALLET));
  assert.equal(f.Mass, '600 g (450–750 g). rubber mallet (product class).');
  assert.match(f['Centre of mass'], /^\+59\.6, \+0\.2, −6\.9 mm from the middle of its box \(x, y, z\); 16\.2 mm from where a uniform solid/);
  assert.match(f['Spin resistance'], /^3\.50 \/ 43\.50 \/ 45\.30 kg·cm²/);
  assert.match(f['Contact shape'], /^8 convex pieces; felt surface 1\.2 mm from the scan/);
  assert.match(f['Dropped on a floor, 2 s'], /material softness: stays put, sinks 0\.1 mm; rigid: stays put\./);
  assert.deepEqual(phys.facts({ error: 'E' }), [['Build', 'failed: E']]);
});

test('render: note, switch, one card per object', () => {
  const win = makeRoot();
  globalThis.document = win.document;
  globalThis.TF = { showcase: require(path.join(SRC, 'showcase.js')) };
  const sec = win.document.createElement('section');
  phys.render(sec, { gso: { physics: PHYS, dataset: { rows: [{ name: 'Cole_Hammer', label: 'Rubber mallet' }] } } });
  assert.match(sec.textContent, /Every physical value here is an estimate from material, not a measurement\./);
  assert.match(sec.textContent, /1 objects built; 1 stay put/);
  const cards = sec.querySelectorAll('article.gph-card');
  assert.equal(cards.length, 2);
  assert.match(cards[0].textContent, /^Rubber mallet/);
  assert.match(cards[0].textContent, /Unsure: head placed by position\./);
  const bg = () => sec.querySelectorAll('span.gph-cloud')[0].style.cssText;
  assert.match(bg(), /cloud_colour\.webp/);
  sec.querySelectorAll('button').find((b) => b.textContent === 'Rigidity').click();
  assert.match(bg(), /cloud_rigidity\.webp/);
});
