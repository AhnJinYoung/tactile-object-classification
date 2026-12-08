// Objects tab, GSO types: the user's own corrections of our type labels, kept as an overlay on the generated page data
// (docs/report/gso_types.yaml is not touched; tacfind/report/gso_type_edits.py writes saved edits back into it).
// Pure edit logic (take out, move, new type, dataset pick, drop a type, undo, export / import) and where the edits are
// kept: the artifact's database when the page's owner views it (doc gso_edits/current, only the owner reads or writes
// it), else this browser. gso_edit_ui.js draws the controls; gso_groups.js shows the edited view.
(function (root) {
  'use strict';
  const KIND = 'tacseek-gso-type-edits', VERSION = 1, LOCAL = 'tacseek.gsoTypeEdits.v1', DOC = 'gso_edits/current';
  const empty = () => ({ kind: KIND, version: VERSION, moves: {}, new_types: {}, picks: {}, dropped: [] });
  const memo = new WeakMap();

  // The generated labels: {typeOf {name: type}, familyOf {type: family}, index {name: page index}}.
  function base(gso) {
    if (!memo.has(gso)) {
      const familyOf = {};
      for (const [f, types] of Object.entries(gso.types.families)) for (const t of types) familyOf[t] = f;
      memo.set(gso, { familyOf, typeOf: Object.fromEntries(gso.objects.map((o) => [o.name, o.type])),
        index: Object.fromEntries(gso.objects.map((o, k) => [o.name, k])) });
    }
    return memo.get(gso);
  }
  const familyOf = (gso, e) => ({ ...base(gso).familyOf, ...e.new_types });
  const typeNow = (gso, e, name) => (name in e.moves ? e.moves[name] : base(gso).typeOf[name]);
  const clone = (e) => ({ ...empty(), moves: { ...e.moves }, new_types: { ...e.new_types }, picks: { ...e.picks }, dropped: [...e.dropped] });

  // Drops what no longer changes anything: moves back to the generated type, new types left empty, picks of objects
  // that left the type, unknown names and types.
  function normalize(gso, e) {
    const B = base(gso), out = clone(e);
    for (const [name, t] of Object.entries(out.moves)) {
      if (!(name in B.index) || t === B.typeOf[name] || (t !== null && !(t in familyOf(gso, out)))) delete out.moves[name];
    }
    const used = new Set(Object.values(out.moves));
    for (const t of Object.keys(out.new_types)) if (!used.has(t) || t in B.familyOf) delete out.new_types[t];
    for (const [t, name] of Object.entries(out.picks)) if (typeNow(gso, out, name) !== t) delete out.picks[t];
    out.dropped = [...new Set(out.dropped)].filter((t) => t in familyOf(gso, out));
    return out;
  }

  // Moves objects (names) to a type; null takes them out (they wait in the tray). family: create the type first.
  function move(gso, e, names, type, family = null) {
    const out = clone(e);
    if (type !== null) {
      type = String(type).trim().replace(/\s+/g, ' ');
      if (!type) throw new Error('Give the new type a name.');
      if (family !== null) {
        if (type in familyOf(gso, e)) throw new Error(`A type called "${type}" already exists: choose it from the list.`);
        if (!Object.keys(gso.types.families).includes(family)) throw new Error('Choose a family for the new type.');
        out.new_types[type] = family;
      } else if (!(type in familyOf(gso, e))) throw new Error(`There is no type called "${type}".`);
    }
    for (const name of names) out.moves[name] = type;
    return normalize(gso, out);
  }

  // The object (name) becomes the dataset pick of its current type.
  function setPick(gso, e, name) {
    const out = clone(e), t = typeNow(gso, e, name);
    if (!t) return e;
    out.picks[t] = name;
    if (gso.objects[gso.types.picks[t]]?.name === name && t === base(gso).typeOf[name]) delete out.picks[t];
    return normalize(gso, out);
  }

  // Drops a type from the dataset (on) or brings it back.
  function setDropped(gso, e, type, on) {
    const out = clone(e);
    out.dropped = on ? [...out.dropped, type] : out.dropped.filter((t) => t !== type);
    return normalize(gso, out);
  }

  // One change ({kind: 'move' | 'pick' | 'drop', key: object name or type}) undone.
  function undo(gso, e, kind, key) {
    const out = clone(e);
    if (kind === 'move') delete out.moves[key];
    if (kind === 'pick') delete out.picks[key];
    if (kind === 'drop') out.dropped = out.dropped.filter((t) => t !== key);
    return normalize(gso, out);
  }

  // Every change, for the list with undo: [{kind, key, text}].
  function changes(gso, e) {
    const B = base(gso), title = (s) => s.replace(/_/g, ' ');
    return [
      ...Object.entries(e.moves).map(([name, t]) => ({ kind: 'move', key: name,
        text: `${title(name)}: ${B.typeOf[name]} → ${t === null ? 'taken out, not placed yet' : t}${t in e.new_types ? ` (new type in ${e.new_types[t]})` : ''}` })),
      ...Object.entries(e.picks).map(([t, name]) => ({ kind: 'pick', key: t, text: `${t}: use ${title(name)} for the dataset` })),
      ...e.dropped.map((t) => ({ kind: 'drop', key: t, text: `${t}: no object from this type in the dataset` })),
    ];
  }
  const count = (e) => Object.keys(e.moves).length + Object.keys(e.picks).length + e.dropped.length;

  // Types a change touches (moved from or to, pick, dropped, new).
  function touched(gso, e) {
    const B = base(gso), s = new Set([...Object.keys(e.picks), ...e.dropped, ...Object.keys(e.new_types)]);
    for (const [name, t] of Object.entries(e.moves)) { s.add(B.typeOf[name]); if (t) s.add(t); }
    return s;
  }

  // A type's pick without the shape distances of the page build: fits our hand, then not soft, then closed mesh.
  function fallbackPick(gso, members) {
    let pool = members;
    for (const keep of [(o) => o.fits_size, (o) => !o.soft_real, (o) => o.watertight]) {
      const p = pool.filter((k) => keep(gso.objects[k]));
      if (p.length) pool = p;
    }
    return pool[0];
  }

  // The page data as edited: objects with type / family / changed / origType; types with the edited families,
  // picks (pickBy {type: 'you' | 'file' (chosen in the types file) | 'rule' | 'auto'}), dropped and touched types.
  function apply(gso, e) {
    const B = base(gso), fam = familyOf(gso, e), soft = new Set(gso.types.soft);
    const objects = gso.objects.map((o) => {
      if (!(o.name in e.moves)) return o;
      const t = e.moves[o.name];
      return { ...o, type: t, family: t ? fam[t] : null, changed: true, origType: o.type,
        soft_real: o.soft || (t && soft.has(t) ? t : null) };
    });
    const members = {}, families = {};
    objects.forEach((o, k) => { if (o.type) (members[o.type] = members[o.type] || []).push(k); });
    for (const [t, f] of Object.entries(fam)) (families[f] = families[f] || []).push(t);
    const picks = {}, pickBy = {};
    for (const [t, ks] of Object.entries(members)) {
      const rule = gso.types.picks[t], mine = e.picks[t];
      if (mine && B.index[mine] != null) [picks[t], pickBy[t]] = [B.index[mine], 'you'];
      else if (rule != null && objects[rule].type === t) [picks[t], pickBy[t]] = [rule, (gso.types.chosen || []).includes(t) ? 'file' : 'rule'];
      else [picks[t], pickBy[t]] = [fallbackPick({ objects }, ks), 'auto'];
    }
    const dropped = [...new Set([...(gso.types.dropped || []), ...e.dropped])];
    return { ...gso, objects, types: { ...gso.types, families, picks, pickBy, dropped, touched: [...touched(gso, e)] } };
  }

  // The edits as the JSON text handed over (Copy / Download), with the time saved.
  const serialize = (e) => JSON.stringify({ ...clone(e), saved: new Date().toISOString() }, null, 2);

  // Edits from pasted / loaded / stored JSON: {edits, ignored (unknown objects or types)}; throws on text that is not
  // an edits file.
  function parse(gso, text) {
    const raw = typeof text === 'string' ? JSON.parse(text) : text;
    if (!raw || typeof raw !== 'object' || raw.kind !== KIND) throw new Error('This is not a file of type changes from this page.');
    const only = (obj, ok) => Object.fromEntries(Object.entries(obj && typeof obj === 'object' ? obj : {}).filter(([, v]) => ok(v)));
    const str = (v) => typeof v === 'string';
    const e = { ...empty(), moves: only(raw.moves, (v) => str(v) || v === null), new_types: only(raw.new_types, str),
      picks: only(raw.picks, str), dropped: Array.isArray(raw.dropped) ? raw.dropped.filter(str) : [] };
    const out = normalize(gso, e);
    return { edits: out, ignored: count(e) - count(out) };
  }

  // Where the edits live. Always this browser (may be missing: private mode); the artifact's database too when the
  // viewer is the page's owner. claude: window.claude or undefined; ls: localStorage or undefined.
  function localStore(ls) {
    return {
      where: 'browser',
      read() { try { const t = ls && ls.getItem(LOCAL); return t ? JSON.parse(t) : null; } catch (err) { return null; } },
      write(e) { try { ls.setItem(LOCAL, JSON.stringify(e)); return true; } catch (err) { return false; } },
    };
  }
  async function accountStore(claude, timeoutMs = 10000) {
    if (!claude || typeof claude.use !== 'function') return null;
    const [user, db] = await Promise.all([claude.use('user'), claude.use('db')]);
    if (!db || !user || !(await user.isOwner())) return null;
    const ref = db.doc(DOC);
    let latest = null, busy = false;
    return {
      where: 'account',
      async read() {
        let timer;
        const late = new Promise((_, no) => { timer = setTimeout(() => no(new Error('timeout')), timeoutMs); });
        try { const snap = await Promise.race([ref.get(), late]); return snap.exists ? snap.data() : null; } finally { clearTimeout(timer); }
      },
      // One write at a time; a burst of changes ends in one write of the newest state.
      async write(e, onDone) {
        latest = JSON.parse(JSON.stringify(e));
        if (busy) return;
        busy = true;
        while (latest) {
          const body = latest;
          latest = null;
          try { await ref.set(body); if (onDone) onDone(null); } catch (err) { if (onDone) onDone(err); }
        }
        busy = false;
      },
    };
  }

  // The edits of one page view: {edits, view (apply), status, commit(edits), ready (promise)}. Starts from this
  // browser's copy; when the viewer is the owner, the account copy replaces it once it answers (unless the viewer
  // changed something meanwhile: then this view's edits are written to the account). onChange: repaint;
  // onStatus('account' | 'browser' | 'fail' | 'none'), status starts as 'loading' or 'browser' / 'none'.
  function session(gso, claude, ls, onChange, onStatus) {
    const local = localStore(ls);
    let account = null, changed = false, edits = empty();
    try { edits = parse(gso, local.read() || empty()).edits; } catch (err) { /* left by an older page: start clean */ }
    const okLocal = local.write(edits), quiet = okLocal ? 'browser' : 'none';
    const s = { edits, view: apply(gso, edits), status: claude ? 'loading' : quiet };
    const set = (st) => { s.status = st; onStatus(st); };
    const done = (err) => set(err ? 'fail' : 'account');
    s.commit = (e) => {
      if (e !== s.edits) {
        changed = true;
        Object.assign(s, { edits: e, view: apply(gso, e) });
        const ok = local.write(e);
        if (account) account.write(e, done); else if (s.status !== 'loading') set(ok ? 'browser' : 'none');
      }
      onChange();
    };
    s.ready = accountStore(claude).then(async (acc) => {
      if (!acc) return set(quiet);
      const remote = await acc.read();
      account = acc;
      if (remote && !changed) {
        const e = parse(gso, remote).edits;
        Object.assign(s, { edits: e, view: apply(gso, e) });
        local.write(e);
        onChange();
        set('account');
      } else if (remote || count(s.edits)) await acc.write(s.edits, done);
      else set('account');
    }).catch(() => set(account ? 'fail' : quiet));
    return s;
  }

  const api = { KIND, DOC, LOCAL, empty, normalize, move, setPick, setDropped, undo, changes, count, touched, apply,
    serialize, parse, localStore, accountStore, session, typeNow };
  root.TF = root.TF || {};
  root.TF.gsoEdits = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
