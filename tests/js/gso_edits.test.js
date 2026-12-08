// Objects tab, GSO types: the user's hand corrections (gso_edits.js) as an overlay on the generated labels: take out,
// move, move several, new type, dataset pick, drop a type, undo, reset, export / import, counts of the edited view,
// and where the edits are kept (the owner's account, else this browser).
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const ED = require(path.join(SRC, 'gso_edits.js'));
const { totals, typeRows, picks } = require(path.join(SRC, 'gso_groups.js'));

const obj = (name, type, family, extra = {}) => ({ name, type, family, size_mm: [100, 60, 40], fits_size: false,
  soft_real: null, soft: null, watertight: true, image: 0, ...extra });
const GSO = {
  objects: [obj('Pot_A', 'plant pot', 'containers'), obj('Pot_B', 'plant pot', 'containers'),
    obj('Saucer_A', 'plate', 'tableware'), obj('Saucer_B', 'plate', 'tableware'), obj('Saucer_C', 'plate', 'tableware'),
    obj('Plate_A', 'plate', 'tableware', { fits_size: true }), obj('Shoe_A', 'shoe', 'footwear', { soft_real: 'shoe' })],
  groups: { levels: [4], default: 4, groups: { 4: [{ members: [0, 1], rep: 0 }, { members: [2, 3, 4], rep: 2 }] } },
  types: { families: { containers: ['plant pot'], tableware: ['plate'], footwear: ['shoe'] }, soft: ['shoe'],
    picks: { 'plant pot': 0, plate: 2, shoe: 6 } },
};
const typesOf = (view) => view.objects.map((o) => o.type);

test('take out, put back: the object waits in no type; undo restores', () => {
  let e = ED.move(GSO, ED.empty(), ['Pot_B'], null);
  assert.deepEqual(e.moves, { Pot_B: null });
  const view = ED.apply(GSO, e);
  assert.equal(view.objects[1].type, null);
  assert.equal(view.objects[1].origType, 'plant pot');
  assert.deepEqual(totals(view, 4), { objects: 6, types: 3, groups: 4 });  // Pot_A keeps its shape group
  e = ED.undo(GSO, e, 'move', 'Pot_B');
  assert.equal(ED.count(e), 0);
});

test('move several at once; the counts, the table rows and the picks follow', () => {
  const e = ED.move(GSO, ED.empty(), ['Saucer_A', 'Saucer_B', 'Saucer_C'], 'plant pot');
  const view = ED.apply(GSO, e);
  assert.deepEqual(typesOf(view).slice(0, 5), Array(5).fill('plant pot'));
  const rows = Object.fromEntries(typeRows(view, 4).map((r) => [r.type, r]));
  assert.equal(rows['plant pot'].members.length, 5);
  assert.equal(rows.plate.members.length, 1);
  assert.equal(view.types.picks.plate, 5);  // the proposed pick (Saucer_A) left: the simple rule picks again
  assert.equal(view.types.pickBy.plate, 'auto');
  assert.equal(view.objects[2].family, 'containers');
  assert.deepEqual(new Set(view.types.touched), new Set(['plate', 'plant pot']));
  assert.equal(ED.move(GSO, e, ['Saucer_A'], 'plate').moves.Saucer_A, undefined);  // back home: no change left
});

test('new type: needs a name and an existing family; dropped again once empty', () => {
  assert.throws(() => ED.move(GSO, ED.empty(), ['Saucer_A'], '  ', 'containers'), /name/);
  assert.throws(() => ED.move(GSO, ED.empty(), ['Saucer_A'], 'saucer', '?'), /family/);
  assert.throws(() => ED.move(GSO, ED.empty(), ['Saucer_A'], 'plate', 'tableware'), /already exists/);
  assert.throws(() => ED.move(GSO, ED.empty(), ['Saucer_A'], 'saucer'), /no type/);
  let e = ED.move(GSO, ED.empty(), ['Saucer_A', 'Saucer_B'], 'plant  saucer', 'containers');
  assert.deepEqual(e.new_types, { 'plant saucer': 'containers' });
  const view = ED.apply(GSO, e);
  assert.ok(view.types.families.containers.includes('plant saucer'));
  assert.equal(view.types.picks['plant saucer'], 2);
  e = ED.move(GSO, e, ['Saucer_A', 'Saucer_B'], 'plate');
  assert.deepEqual([e.new_types, e.moves], [{}, {}]);
});

test('dataset pick overrides the proposal, one per type; undo and moving the object out clear it', () => {
  let e = ED.setPick(GSO, ED.empty(), 'Saucer_B');
  assert.deepEqual(e.picks, { plate: 'Saucer_B' });
  e = ED.setPick(GSO, e, 'Plate_A');
  assert.deepEqual(e.picks, { plate: 'Plate_A' });
  const view = ED.apply(GSO, e);
  assert.equal(view.types.picks.plate, 5);
  assert.equal(view.types.pickBy.plate, 'you');
  assert.deepEqual(ED.setPick(GSO, e, 'Saucer_A').picks, {});  // the proposal itself: no override needed
  assert.deepEqual(ED.move(GSO, e, ['Plate_A'], 'shoe').picks, {});
  assert.deepEqual(ED.undo(GSO, e, 'pick', 'plate').picks, {});
});

test('drop a type from the dataset and bring it back', () => {
  let e = ED.setDropped(GSO, ED.empty(), 'shoe', true);
  const P = picks(ED.apply(GSO, e));
  assert.deepEqual([P.types, P.dropped], [2, ['shoe']]);
  assert.equal(typeRows(ED.apply(GSO, e), 4).find((r) => r.type === 'shoe').dropped, true);
  e = ED.setDropped(GSO, e, 'shoe', false);
  assert.equal(ED.count(e), 0);
  assert.deepEqual(ED.setDropped(GSO, ED.empty(), 'kite', true).dropped, []);
});

test('list of changes, reset, export / import round trip, bad input', () => {
  let e = ED.move(GSO, ED.empty(), ['Saucer_A', 'Saucer_B'], 'saucer', 'tableware');
  e = ED.setPick(GSO, ED.setDropped(GSO, ED.move(GSO, e, ['Shoe_A'], null), 'plant pot', true), 'Pot_B');
  assert.deepEqual(ED.changes(GSO, e).map((c) => c.kind), ['move', 'move', 'move', 'pick', 'drop']);
  assert.match(ED.changes(GSO, e)[0].text, /^Saucer A: plate → saucer \(new type in tableware\)$/);
  const text = ED.serialize(e), back = ED.parse(GSO, text);
  assert.deepEqual(back.edits, e);
  assert.equal(back.ignored, 0);
  assert.equal(JSON.parse(text).kind, ED.KIND);
  const foreign = JSON.parse(text);
  foreign.moves.Not_On_Page = 'plate';
  foreign.picks.kite = 'Kite_A';
  assert.equal(ED.parse(GSO, JSON.stringify(foreign)).ignored, 2);
  assert.throws(() => ED.parse(GSO, '{"moves": {}}'), /not a file of type changes/);
  assert.throws(() => ED.parse(GSO, '{"kind'), SyntaxError);
  assert.equal(ED.count(ED.empty()), 0);
});

// A stand-in for the artifact runtime: user.isOwner() and one db document.
function runtime(owner, doc = null) {
  const db = { doc: (p) => ({ path: p, get: async () => ({ exists: !!doc.body, data: () => doc.body }), set: async (b) => { doc.body = b; doc.writes += 1; } }) };
  return { use: async (name) => (name === 'db' ? db : name === 'user' ? { isOwner: async () => owner } : null) };
}
const memory = () => { const m = new Map(); return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, v) }; };

test('session: the owner keeps edits in the account document, others in this browser only', async () => {
  const doc = { body: null, writes: 0 }, ls = memory(), seen = [];
  const s = ED.session(GSO, runtime(true, doc), ls, () => {}, (st) => seen.push(st));
  assert.equal(s.status, 'loading');
  await s.ready;
  s.commit(ED.move(GSO, s.edits, ['Saucer_A'], 'plant pot'));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(doc.body.moves, { Saucer_A: 'plant pot' });
  assert.equal(seen.at(-1), 'account');
  // another device of the owner: empty browser, the account copy wins
  let painted = 0;
  const other = ED.session(GSO, runtime(true, doc), memory(), () => { painted += 1; }, () => {});
  await other.ready;
  assert.deepEqual([other.edits.moves, painted], [{ Saucer_A: 'plant pot' }, 1]);
  // a viewer who is not the owner: never writes the document, keeps their own edits in their browser
  const writes = doc.writes, mine = memory();
  const guest = ED.session(GSO, runtime(false, doc), mine, () => {}, () => {});
  await guest.ready;
  guest.commit(ED.move(GSO, guest.edits, ['Pot_A'], null));
  assert.equal(doc.writes, writes);
  assert.deepEqual([guest.status, JSON.parse(mine.getItem(ED.LOCAL)).moves], ['browser', { Pot_A: null }]);
  const again = ED.session(GSO, undefined, mine, () => {}, () => {});
  assert.deepEqual([again.status, again.edits.moves], ['browser', { Pot_A: null }]);
});
