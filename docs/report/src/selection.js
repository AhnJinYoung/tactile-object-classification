// Objects tab, the user's object choice: each card's three-state control (training -> evaluation -> not used), the
// summary bar (counts, reset, copy as YAML) and its per-viewer storage. The page only records the choice: the real
// training set stays in tacfind/envs/ycb.py. Used by gallery.js.
(function (root) {
  'use strict';
  const STATES = ['train', 'eval', 'unused'];  // click order, cyclic
  const LABEL = { train: 'Training', eval: 'Evaluation', unused: 'Not used' };
  const ARIA = { train: 'true', eval: 'mixed', unused: 'false' };
  const DOC = 'objects_selection';  // data/users/<viewer id>/objects_selection (db capability, private per viewer)

  /** Repository assignment of one object: split train / heldout / null -> train / eval / unused. */
  const repoState = (split) => (split === 'train' ? 'train' : split === 'heldout' ? 'eval' : 'unused');
  const next = (state) => STATES[(STATES.indexOf(state) + 1) % STATES.length];

  /** Plain-text YAML of the choice: three flow lists of object names in card order. */
  function selectionYaml(cards) {
    const names = (s) => cards.filter((c) => c.choice === s).map((c) => c.name);
    const changed = cards.filter((c) => c.choice !== c.repo).length;
    return [`# Objects tab selection: ${cards.length} objects, ${changed} changed from the repository assignment`,
      ...STATES.map((s) => `${s}: [${names(s).join(', ')}]  # ${names(s).length}`)].join('\n') + '\n';
  }

  /** Per-viewer storage of the changed objects ({name: state}) in the artifact's db; in memory when absent. */
  function viewerStore() {
    const c = root.claude;
    const ref = (async () => {
      if (!c || typeof c.use !== 'function') return null;
      const [db, user] = await Promise.all([c.use('db'), c.use('user')]);
      const id = db && user ? await user.id() : null;
      return id ? db.collection(`data/users/${id}`).doc(DOC) : null;
    })().catch(() => null);
    let want = null, busy = false;
    const flush = async () => {  // one write at a time; the newest choice wins
      if (busy || !want) return;
      busy = true;
      const body = want;
      want = null;
      try { await (await ref).set(body); } catch (e) { /* read-only viewer: the choice stays in memory */ }
      busy = false;
      flush();
    };
    return {
      ready: ref.then(Boolean),
      load: async () => { const r = await ref; const s = r ? await r.get() : null; return s && s.exists ? s.data().changes : null; },
      save: (changes) => { want = { changes }; ref.then((r) => r && flush()); },
    };
  }

  function control(h, c, onChange) {
    const b = h('button', 'tri', h('span', 'tribox'), h('span', 'trilabel', ''));
    b.type = 'button';
    b.setAttribute('role', 'checkbox');
    b.addEventListener('click', () => onChange(c, next(c.choice)));
    return b;
  }

  function paintControl(b, c) {
    b.setAttribute('aria-checked', ARIA[c.choice]);
    b.dataset.state = c.choice;
    b.setAttribute('aria-label', `${c.title}: ${LABEL[c.choice]}. Click for ${LABEL[next(c.choice)]}.`);
    b.lastChild.textContent = LABEL[c.choice];
  }

  /** Summary bar: counts, reset, copy. Returns {el, paint()}; `onReset` restores the repository assignment. */
  function summaryBar(h, cards, onReset) {
    const counts = h('span', 'selcounts'), status = h('span', 'muted', ''), store = h('span', 'muted', '');
    status.setAttribute('role', 'status');
    const ta = h('textarea', 'code');
    Object.assign(ta, { readOnly: true, spellcheck: false, hidden: true, rows: 5 });
    ta.setAttribute('aria-label', 'Selection as YAML');
    const reset = h('button', '', 'Reset to repository assignment'), copy = h('button', 'primary', 'Copy selection');
    reset.type = copy.type = 'button';
    reset.addEventListener('click', onReset);
    copy.addEventListener('click', () => {
      const text = selectionYaml(cards);
      const fallback = () => {
        ta.value = text; ta.hidden = false; ta.focus(); ta.select();
        status.textContent = 'Clipboard refused: the selection is selected below, press Ctrl+C or Cmd+C.';
      };
      try { root.navigator.clipboard.writeText(text).then(() => { ta.hidden = true; status.textContent = 'Copied.'; }, fallback); } catch (e) { fallback(); }
    });
    const el = h('div', 'panel selbar', h('div', 'row', h('strong', '', 'Your selection'), counts, reset, copy, status), store, ta);
    return {
      el,
      storeNote: (saved) => { store.textContent = saved ? 'Saved for you on this page (only you see it).' : 'Kept until the page reloads (no per-viewer storage here). Copy the selection to keep it.'; },
      paint: () => {
        const n = (s) => cards.filter((c) => c.choice === s).length, changed = cards.filter((c) => c.choice !== c.repo).length;
        counts.textContent = `${STATES.map((s) => `${LABEL[s]} ${n(s)}`).join(' · ')} · ${changed} changed`;
        reset.disabled = changed === 0;
      },
    };
  }

  const api = { STATES, LABEL, repoState, next, selectionYaml, viewerStore, control, paintControl, summaryBar };
  root.TF = root.TF || {};
  root.TF.selection = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
