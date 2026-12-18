// Objects tab, YCB split: card facts, the three groups, pending choices that move only on Refresh, the stored split.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const { makeRoot } = require('./dom_stub.js');

const obj = (name, split, extra = {}) => ({ name, split, material: 'plastic', kind: 'rigid', mass_g: 37.24, mass_estimate: false,
  images: { threequarter: 0, top: 1 }, ...extra });
const GALLERY = {
  sprites: { threequarter: { src: 'objects/threequarter.webp', cols: 4, rows: 1, w: 320, h: 240 } },
  objects: [obj('hammer', null, { material: 'metal' }), obj('plum', 'heldout', { kind: 'soft', mass_estimate: true }),
    obj('a_lego_duplo', 'train'), obj('lemon', 'train', { images: {} })],
};

function setup() {
  const win = makeRoot();
  for (const k of ['document', 'navigator']) globalThis[k] = win[k];
  delete globalThis.claude;  // no db: the split stays in memory
  const { objectCards, render } = require(path.join(SRC, 'gallery.js'));
  return { win, objectCards, render, S: require(path.join(SRC, 'selection.js')) };
}

test('cards carry one picture, name, material and mass, and start from the repository split', () => {
  const { objectCards } = setup();
  const cards = objectCards(GALLERY);
  assert.deepEqual(cards.map((c) => [c.title, c.material, c.mass, c.group]), [
    ['hammer', 'metal', '37.2 g', 'out'], ['plum', 'plastic, soft', '37.2 g (estimate)', 'eval'],
    ['a lego duplo', 'plastic', '37.2 g', 'train'], ['lemon', 'plastic', '37.2 g', 'train']]);
  assert.deepEqual(cards[0].image, { sprite: GALLERY.sprites.threequarter, cell: 0 });
  assert.equal(cards[3].image, null);
});

test('a choice only marks its box; Refresh moves the marked boxes and the split follows', async () => {
  const { win, render, S } = setup();
  const box = win.document.createElement('div');
  render(box, { gallery: GALLERY });
  const heads = () => box.querySelectorAll('h3').map((x) => x.textContent);
  const names = (st) => box.querySelector(`section.ycb-${st}`).querySelectorAll('article').map((a) => a.id);
  assert.deepEqual(heads(), ['Training (2)', 'Eval (1)', 'Out (1)']);
  assert.deepEqual(names('train'), ['obj-a_lego_duplo', 'obj-lemon']);
  const refresh = box.querySelector('button.ycbrefresh');
  assert.ok(refresh.disabled);

  const hammer = box.querySelectorAll('article').find((a) => a.id === 'obj-hammer');
  hammer.querySelector('button[data-state="train"]').click();
  assert.ok(hammer.classList.contains('pending'));
  assert.equal(hammer.querySelector('p.ycbpending').textContent, 'Moves to Training on Refresh');
  assert.deepEqual(hammer.querySelectorAll('button[aria-checked="true"]').map((b) => b.dataset.state), ['train']);
  assert.deepEqual(heads(), ['Training (2)', 'Eval (1)', 'Out (1)']);  // nothing moved yet
  assert.equal(refresh.textContent, 'Refresh (1 to move)');

  refresh.click();
  assert.deepEqual(names('train'), ['obj-hammer', 'obj-a_lego_duplo', 'obj-lemon']);  // catalogue order kept
  assert.deepEqual(heads(), ['Training (3)', 'Eval (1)', 'Out (0)']);
  assert.ok(!hammer.classList.contains('pending') && refresh.disabled);
  await new Promise((r) => setTimeout(r, 0));
  assert.match(box.querySelector('span.ycbstatus').textContent, /^1 moved\. Not saved here/);
  assert.equal(S.repoState('heldout'), 'eval');
});

test('a stored split is restored; unknown names and states are ignored', () => {
  const { objectCards, S } = setup();
  const cards = objectCards(GALLERY);
  S.restore(cards, { hammer: 'eval', plum: 'bogus', ghost: 'train' });
  assert.deepEqual(S.splitOf(cards), { hammer: 'eval', plum: 'eval', a_lego_duplo: 'train', lemon: 'train' });
  assert.equal(S.pending(cards).length, 0);
});
