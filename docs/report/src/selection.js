// Objects tab, the user's YCB split (training / eval / out): the pending choice per card, Refresh that applies it, the
// JSON copy and the per-viewer storage of the applied split in the artifact's db. The page only records the split: the
// real object set stays in tacfind/envs/ycb.py. Used by gallery.js.
(function (root) {
  'use strict';
  const STATES = ['train', 'eval', 'out'];  // group order on the page
  const LABEL = { train: 'Training', eval: 'Eval', out: 'Out' };
  // data/users/<viewer id>/ycb_split = {split: {name: state}, saved: ISO time} (db capability, private per viewer)
  const DOC = 'ycb_split';

  /** Repository assignment of one object: split train / heldout / null -> train / eval / out. */
  const repoState = (split) => (split === 'train' ? 'train' : split === 'heldout' ? 'eval' : 'out');

  /** Cards whose choice differs from their applied group (they move on Refresh). */
  const pending = (cards) => cards.filter((c) => c.choice !== c.group);

  /** Applies every pending choice; returns the number of cards that moved. */
  function refresh(cards) {
    const moved = pending(cards).length;
    for (const c of cards) c.group = c.choice;
    return moved;
  }

  /** The applied split as {name: state}, in card order. */
  const splitOf = (cards) => Object.fromEntries(cards.map((c) => [c.name, c.group]));

  /** Restores a stored split onto the cards (unknown names and states ignored). */
  function restore(cards, split) {
    for (const c of cards) if (split && STATES.includes(split[c.name])) c.group = c.choice = split[c.name];
  }

  /** Per-viewer storage of the applied split in the artifact's db; null store (in memory only) when absent. */
  function viewerStore() {
    const c = root.claude;
    const ref = (async () => {
      if (!c || typeof c.use !== 'function') return null;
      const [db, user] = await Promise.all([c.use('db'), c.use('user')]);
      const id = db && user ? await user.id() : null;
      return id ? db.collection(`data/users/${id}`).doc(DOC) : null;
    })().catch(() => null);
    let want = null, busy = false;
    const flush = async () => {  // one write at a time; the newest split wins
      if (busy || !want) return;
      busy = true;
      const { body, done } = want;
      want = null;
      let ok = true;
      try { await (await ref).set(body); } catch (e) { ok = false; }  // e.g. a viewer without write access
      busy = false;
      if (done) done(ok);
      flush();
    };
    return {
      ready: ref.then(Boolean),
      load: async () => { const r = await ref; const s = r ? await r.get() : null; return s && s.exists ? s.data().split : null; },
      save: (split, done) => {
        want = { body: { split, saved: new Date().toISOString() }, done };
        ref.then((r) => (r ? flush() : done && done(false)));
      },
    };
  }

  const api = { STATES, LABEL, DOC, repoState, pending, refresh, splitOf, restore, viewerStore };
  root.TF = root.TF || {};
  root.TF.selection = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
