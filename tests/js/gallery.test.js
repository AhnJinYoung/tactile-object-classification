// Objects tab: card order, status, lift result, facts, filters and notes from a small objects.json-like gallery.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { objectCards, galleryNotes, summaryLine, FILTERS } = require(path.join(SRC, 'gallery.js'));

const grasp = (status, extra = {}) => ({ status, variant: status === 'not lifted' ? null : 'pinch', successes: { grabbable: 3, sometimes: 1 }[status] || 0,
  trials: 3, pad_depth_mm: 4.4, link_depth_mm: 1.8, nonphysical: false, ...extra });
const obj = (name, split, extra = {}) => ({ name, split, material: 'plastic', kind: 'rigid', mass_g: 37.2, mass_estimate: false,
  dims_cm: [2.04, 3.1, 6.25], box_cm: [2, 3, 6], rest_height_cm: 3.14, sink_mm: 0, rest_speed: 1e-6, unused_reasons: [],
  grasp: grasp('grabbable'), images: { top: 0, hand: 1 }, ...extra });
const GALLERY = {
  scale: { grid_cm: 1, major_cm: 5, sheet_cm: 40 }, rest: { drop_mm: 5, settle_s: 5, speed: 0.001 }, hand_gap_cm: 2, n_points: 512,
  hand: { thumb_index_cm: 12.425, length_cm: 23.4, width_cm: 17.76 }, views: ['threequarter', 'side', 'top', 'hand'],
  limits: { longest_m: 0.11, mass_kg: 0.2, shortest_m: 0.02 },
  sprites: Object.fromEntries(['top', 'hand', 'grasp_side'].map((v) => [v, { src: `objects/${v}.webp`, cols: 8, rows: 1, w: 320, h: 240 }])),
  grasp_views: { grasp_side: 'Held: close-up from the side', grasp_wide: 'Held: the arm and the table' },
  lift: { variants: { pinch: {}, wide: { pre: 'open' } }, trials: 3, max_penetration_m: 0.003, finger_gains: 'mjcf', lift_height_m: 0.1, hold_time_s: 1 },
  objects: [
    obj('hammer', null, { kind: 'rigid', unused_reasons: ['too heavy', 'too long'], grasp: grasp('not lifted') }),
    obj('plum', 'heldout', { rest_speed: 0.5, grasp: grasp('sometimes') }),
    obj('b_cups', null, { grasp: grasp('grabbable', { nonphysical: true, link_depth_mm: 4.1, images: { grasp_side: 0 } }) }),
    obj('a_lego_duplo', 'train', { mass_estimate: true, sink_mm: 4.86 }),
    obj('lemon', 'train', { unused_reasons: ['too long'] }),
  ],
};

test('training objects first, then rule-passing candidates, then the rest', () => {
  assert.deepEqual(objectCards(GALLERY).map((c) => [c.name, c.splitLabel]), [
    ['a_lego_duplo', 'in training set (train)'], ['lemon', 'in training set (train)'], ['plum', 'in training set (zero-shot)'],
    ['b_cups', 'not used: passes the selection rule, not selected'], ['hammer', 'not used: too heavy, too long']]);
});

test('card facts and warnings are formatted from the data', () => {
  const [lego, lemon, plum, cups, hammer] = objectCards(GALLERY);
  const facts = Object.fromEntries(lego.facts);
  assert.equal(lego.title, 'a lego duplo');
  assert.equal(facts.Mass, '37.2 g (estimate)');
  assert.equal(facts['Size (PCA)'], '2.0 × 3.1 × 6.3 cm');
  assert.equal(facts['Size (scan axes)'], '2.0 × 3.0 × 6.0 cm');
  assert.equal(facts['Height at rest'], '3.1 cm');
  assert.equal(facts['Scripted lift'], 'grabbable (scripted): held in 3/3 trials with variant pinch');
  assert.match(lego.warn[0], /dips 4\.9 mm into the table/);
  assert.match(lemon.warn[0], /^Outside the selection rule \(too long\)/);
  assert.match(plum.warn[0], /^Still moving/);
  assert.match(Object.fromEntries(plum.facts)['Scripted lift'], /^sometimes \(scripted\): held in 1\/3/);
  assert.match(Object.fromEntries(hammer.facts)['Scripted lift'], /^not lifted by the script .* 2 variants\)\. This does not prove/);
  assert.match(cups.warn[0], /rigid finger link goes 4\.1 mm .* \(limit 3 mm\)/);
  assert.deepEqual(lego.images.map((i) => i.view), ['top', 'hand']);
  assert.deepEqual(lego.images.map((i) => i.cell), [0, 1]);  // cell 0 counts as an image
  assert.deepEqual(cups.images.map((i) => [i.view, i.sprite.src, i.cell]).slice(2), [['grasp_side', 'objects/grasp_side.webp', 0]]);
  const { thumbStyle } = require(path.join(SRC, 'showcase.js'));
  assert.match(thumbStyle(lego.images[1].sprite, lego.images[1].cell), /url\("objects\/hand\.webp"\);background-size:800% 100%;background-position:14\.\d+% 0%;aspect-ratio:320 \/ 240/);
});

test('filters and the summary line count the cards', () => {
  const cards = objectCards(GALLERY);
  const count = Object.fromEntries(FILTERS.map(([key, , f]) => [key, cards.filter(f).length]));
  assert.deepEqual(count, { all: 5, inuse: 3, notused: 2, grabbable: 3, sometimes: 1, notgrabbable: 1 });
  assert.equal(summaryLine(GALLERY), '5 objects: 3 in the training set, 1 more pass the selection rule, 1 fail it. ' +
    'Scripted lift: 3 grabbable (1 of them flagged), 1 sometimes, 1 not lifted.');
});

test('notes carry the hand reference, the scale, the rule and the lift variants', () => {
  const notes = Object.fromEntries(galleryNotes(GALLERY));
  assert.match(notes.Hand, /thumb-to-index fingertip pad distance 12\.4 cm/);
  assert.match(notes.Scale, /lines 1 cm apart \(bold every 5 cm\)/);
  assert.match(notes['Selection rule'], /at most 11 cm, mass at most 200 g, shortest extent at least 2 cm/);
  assert.match(notes.Objects, /^5 YCB objects .*: 2 in training worlds, 1 zero-shot, 2 not used/);
  assert.match(notes['Scripted lift'], /pinch \(as committed\); wide \(pre open\)/);
  assert.match(notes['Scripted lift'], /lifted 10 cm above the table and held there for 1 s/);
});

test('the use control cycles training, evaluation, not used; the filters and the copied YAML follow the choice', () => {
  const { repoState, next, selectionYaml } = require(path.join(SRC, 'selection.js'));
  const cards = objectCards(GALLERY);
  assert.deepEqual(cards.map((c) => c.choice), ['train', 'train', 'eval', 'unused', 'unused']);
  assert.deepEqual([repoState('train'), repoState('heldout'), repoState(null)], ['train', 'eval', 'unused']);
  assert.deepEqual([next('train'), next('eval'), next('unused')], ['eval', 'unused', 'train']);
  cards[0].choice = 'unused';  // a_lego_duplo out, b_cups to evaluation
  cards[3].choice = 'eval';
  const inuse = FILTERS.find(([k]) => k === 'inuse')[2];
  assert.deepEqual(cards.filter(inuse).map((c) => c.name), ['lemon', 'plum', 'b_cups']);
  assert.equal(selectionYaml(cards), '# Objects tab selection: 5 objects, 2 changed from the repository assignment\n' +
    'train: [lemon]  # 1\neval: [plum, b_cups]  # 2\nunused: [a_lego_duplo, hammer]  # 2\n');
});
