// Objects tab, GSO types: the hand-correction controls drawn by gso_edit_ui.js inside gso_groups.js's section, driven
// through a tiny DOM stub (no browser): labels present, take out to the tray, select several and move, new type, dataset
// pick, drop a type, undo, reset, load pasted changes; counts and the pick list follow.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const win = makeRoot();
for (const k of ['document', 'Option', 'localStorage']) globalThis[k] = win[k];
globalThis.TF = { showcase: { thumbStyle: () => '' } };
for (const f of ['gso_edits.js', 'gso_edit_ui.js', 'gso_groups.js']) require(path.join(SRC, f));

const obj = (name, type, family, extra = {}) => ({ name, type, family, size_mm: [100, 60, 40], fits_size: false,
  soft_real: null, soft: null, watertight: true, image: null, description: null, brand: null, ...extra });
const GSO = {
  limits: { longest_m: 0.11, shortest_m: 0.02 },
  objects: [obj('Pot_A', 'plant pot', 'containers'), obj('Pot_B', 'plant pot', 'containers'),
    obj('Saucer_A', 'plate', 'tableware'), obj('Saucer_B', 'plate', 'tableware'), obj('Saucer_C', 'plate', 'tableware'),
    obj('Plate_A', 'plate', 'tableware', { fits_size: true })],
  groups: { levels: [4], default: 4, gap_ratio: 3, floor_mm: 0.8, groups: { 4: [{ members: [0, 1], rep: 0 }, { members: [2, 3, 4], rep: 2 }] } },
  types: { source: 'AI', rule: 'rule.', families: { containers: ['plant pot'], tableware: ['plate'] }, soft: [],
    picks: { 'plant pot': 0, plate: 2 } },
};

function page() {
  const box = win.document.createElement('div');
  globalThis.TF.gsoGroups.render(box, { gso: GSO });
  const sec = box.querySelector('section');
  const buttons = (label, within = sec) => within.querySelectorAll('button').filter((b) => b.textContent === label);
  const card = (type) => {
    const d = sec.querySelectorAll('details').find((x) => x.dataset.type === type);
    if (!d.open) { d.open = true; d.dispatch('toggle'); }
    return d;
  };
  const tileOf = (name, within = sec) => within.querySelectorAll('figure').find((f) => f.querySelector('span')?.attrs['aria-label'] === name.replace(/_/g, ' ') && f.querySelector('div'));
  const checks = (label, within) => within.querySelectorAll('label').filter((l) => l.textContent.trim() === label).map((l) => l.firstChild);
  return { sec, buttons, card, tileOf, checks, text: () => sec.textContent };
}

test('every object in a type card has the controls, in plain words', () => {
  localStorage.store.clear();
  const p = page(), plate = p.card('plate');
  const tile = p.tileOf('Saucer_B', plate);
  assert.equal(p.checks('In this type', tile)[0].checked, true);
  assert.equal(p.buttons('Move to...', tile).length, 1);
  assert.equal(p.buttons('Use this one', tile).length, 1);
  assert.match(p.tileOf('Saucer_A', plate).textContent, /Dataset pick/);
  for (const label of ['Select several', 'Show my changes', 'Copy my changes', 'Download my changes', 'Load changes', 'Reset all my changes']) {
    assert.equal(p.buttons(label).length, 1, label);
  }
  assert.equal(p.checks('No object from this type in the dataset', plate).length, 1);
  assert.match(p.text(), /No changes by you yet\./);
});

test('take out: the object goes to the tray, marked; Put back undoes it', () => {
  localStorage.store.clear();
  const p = page();
  p.checks('In this type', p.tileOf('Saucer_C', p.card('plate')))[0].click();
  const tray = p.sec.querySelector('.gse-tray');
  assert.equal(tray.hidden, false);
  assert.match(tray.textContent, /Taken out, not placed yet \(1\)/);
  assert.match(tray.textContent, /Taken out of plate/);
  assert.match(p.text(), /1 change by you\./);
  p.buttons('Put back', tray)[0].click();
  assert.equal(p.sec.querySelector('.gse-tray').hidden, true);
});

test('select several, move to a type; new type; pick; drop; reset', () => {
  localStorage.store.clear();
  const p = page();
  p.buttons('Select several')[0].click();
  const plate = p.card('plate');
  for (const n of ['Saucer_A', 'Saucer_B', 'Saucer_C']) p.checks('Select', p.tileOf(n, plate))[0].click();
  const bar = p.sec.querySelector('.gse-selbar');
  assert.match(bar.textContent, /^3 selected/);
  p.buttons('Move to...', bar)[0].click();
  const panel = p.sec.querySelector('.gse-overlay');
  assert.equal(panel.hidden, false);
  p.buttons('plant pot (2)', panel)[0].click();
  assert.equal(panel.hidden, true);
  assert.match(p.text(), /3 changes by you\./);
  const pots = p.card('plant pot');
  assert.match(pots.textContent, /changed by you/);
  assert.match(p.tileOf('Saucer_B', pots).textContent, /Changed by you \(was plate\)/);
  assert.match(p.sec.querySelector('table').textContent, /plant pot changed by you.*5/);
  // the pick list follows: plate's proposed pick left, the simple rule takes Plate_A
  assert.match(p.sec.querySelector('.gsg-picks').textContent, /plate changed by you.*Plate A/);
  // new type from the chooser of one object
  p.buttons('Move to...', p.tileOf('Saucer_C', pots))[0].click();
  const dlg = p.sec.querySelector('.gse-overlay');
  const [name, fam] = [dlg.querySelectorAll('input').find((i) => i.type === 'text'), dlg.querySelector('select')];
  name.value = 'plant saucer';
  fam.value = 'containers';
  p.buttons('Create and move', dlg)[0].click();
  assert.ok(p.sec.querySelectorAll('details').some((d) => d.dataset.type === 'plant saucer'));
  // pick and drop
  p.buttons('Use this one', p.tileOf('Pot_B', p.card('plant pot')))[0].click();
  assert.match(p.card('plant pot').textContent, /Pick chosen by you/);
  p.checks('No object from this type in the dataset', p.card('plate'))[0].click();
  assert.match(p.text(), /No object in the dataset from: plate\./);
  // list with undo, then reset all
  p.buttons('Show my changes')[0].click();
  assert.equal(p.sec.querySelector('.gse-list').children.length, 5);
  p.buttons('Reset all my changes')[0].click();
  p.buttons('Yes, reset all')[0].click();
  assert.match(p.text(), /No changes by you yet\./);
});

test('changes survive a reload (this browser) and load from pasted text', () => {
  localStorage.store.clear();
  let p = page();
  p.buttons('Use this one', p.tileOf('Plate_A', p.card('plate')))[0].click();
  const saved = globalThis.TF.gsoEdits.serialize(JSON.parse(localStorage.getItem(globalThis.TF.gsoEdits.LOCAL)));
  p = page();
  assert.match(p.text(), /1 change by you\./);
  p.buttons('Reset all my changes')[0].click();
  p.buttons('Yes, reset all')[0].click();
  p.buttons('Load changes')[0].click();
  p.sec.querySelector('textarea').value = saved;
  p.buttons('Load these changes')[0].click();
  assert.match(p.text(), /Loaded 1 changes/);
  assert.match(p.card('plate').textContent, /Pick chosen by you/);
});
