// Objects tab, third section: the Google Scanned Objects by type (what the object is: our labels, data.gso.types of
// tacfind/report/gso_types.py) and, inside a type, by shape group (almost the same shape and size: data.gso.groups of
// gso_groups.py). Reading order: totals, the proposed one object per type, an overview table, then one card per type.
(function (root) {
  'use strict';
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const title = (name) => name.replace(/_/g, ' ');
  const n = (x, one, many) => `${fmt(x)} ${x === 1 ? one : many}`;
  const yes = (b) => (b ? 'yes' : 'no');
  const longest = (o) => (o.size_mm ? o.size_mm[0] : null);

  // Page index -> shape group key at a level; objects without a mesh are a group of their own.
  function shapeKey(gso, level) {
    const key = gso.objects.map((o, k) => `alone${k}`);
    gso.groups.groups[String(level)].forEach((g, i) => { for (const k of g.members) key[k] = `g${i}`; });
    return key;
  }

  // {type: [page index]} in page order (objects taken out of every type by the user are left out).
  function byType(gso) {
    const t = {};
    gso.objects.forEach((o, k) => { if (o.type) (t[o.type] = t[o.type] || []).push(k); });
    return t;
  }

  // Totals at a level: {objects, types, groups}; fitOnly keeps only the objects that fit our hand by size.
  function totals(gso, level, fitOnly = false) {
    const key = shapeKey(gso, level);
    const ks = gso.objects.map((o, k) => k).filter((k) => gso.objects[k].type && (!fitOnly || gso.objects[k].fits_size));
    return { objects: ks.length, types: new Set(ks.map((k) => gso.objects[k].type)).size, groups: new Set(ks.map((k) => key[k])).size };
  }

  // Shape groups (more than one object) whose objects we labelled as different types: [{group, types: {type: count}}].
  function mixedGroups(gso, level) {
    return gso.groups.groups[String(level)].filter((g) => g.members.length > 1).map((g) => {
      const types = {};
      for (const k of g.members) if (gso.objects[k].type) types[gso.objects[k].type] = (types[gso.objects[k].type] || 0) + 1;
      return { group: g, types };
    }).filter((m) => Object.keys(m.types).length > 1);
  }

  // One row per type, biggest first: {type, family, members, shapes, longest [min, max] mm, fit, soft, pick, anyFit,
  // dropped (no object from it in the dataset)}.
  function typeRows(gso, level) {
    const key = shapeKey(gso, level), soft = new Set(gso.types.soft);
    return Object.entries(byType(gso)).map(([type, members]) => {
      const objs = members.map((k) => gso.objects[k]), sides = objs.map(longest).filter((x) => x != null);
      const fit = objs.filter((o) => o.fits_size).length;
      return { type, family: objs[0].family, members, shapes: new Set(members.map((k) => key[k])).size,
        longest: sides.length ? [Math.min(...sides), Math.max(...sides)] : null, fit, anyFit: fit > 0,
        soft: objs.filter((o) => o.soft_real).length, softType: soft.has(type), pick: gso.types.picks[type],
        dropped: (gso.types.dropped || []).includes(type) };
    }).sort((a, b) => b.members.length - a.members.length || a.type.localeCompare(b.type));
  }

  // The dataset objects, one per type not dropped: {rows [{type, pick, o}], dropped [type], types, pickFits, soft, noFit}.
  function picks(gso) {
    const all = typeRows(gso, gso.groups.default), rows = all.filter((r) => !r.dropped).map((r) => ({ ...r, o: gso.objects[r.pick] }));
    return { rows, dropped: all.filter((r) => r.dropped).map((r) => r.type), types: rows.length, pickFits: rows.filter((r) => r.o.fits_size).length,
      soft: rows.filter((r) => r.o.soft_real).length, noFit: rows.filter((r) => !r.anyFit).length };
  }

  // Shape groups inside one type for a filter state: [{rep, shown (this type's objects), others {type: count}}],
  // biggest first. fitOnly drops objects that do not fit by size; multiOnly keeps groups with more than one shown.
  function typeShapes(gso, level, type, state = {}) {
    const key = shapeKey(gso, level), groups = gso.groups.groups[String(level)], out = new Map();
    for (const k of byType(gso)[type] || []) {
      if (state.fitOnly && !gso.objects[k].fits_size) continue;
      const g = groups[Number(key[k].slice(1))];
      if (!out.has(key[k])) {
        const others = {};
        if (key[k][0] === 'g') for (const m of g.members) if (gso.objects[m].type && gso.objects[m].type !== type) others[gso.objects[m].type] = (others[gso.objects[m].type] || 0) + 1;
        out.set(key[k], { rep: key[k][0] === 'g' ? g.rep : k, shown: [], others });
      }
      out.get(key[k]).shown.push(k);
    }
    return [...out.values()].map((s) => ({ ...s, rep: s.shown.includes(s.rep) ? s.rep : s.shown[0] }))
      .filter((s) => !state.multiOnly || s.shown.length > 1).sort((a, b) => b.shown.length - a.shown.length);
  }

  // Types to draw for a filter state {text, family, type, multiOnly, fitOnly}: rows of typeRows with .shapeList.
  function visibleTypes(gso, level, state) {
    const q = (state.text || '').trim().toLowerCase();
    const match = (o) => [o.name, title(o.name), o.description, o.brand, o.type].some((s) => s && s.toLowerCase().includes(q));
    return typeRows(gso, level).filter((r) => (!state.family || r.family === state.family) && (!state.type || r.type === state.type))
      .map((r) => ({ ...r, shapeList: typeShapes(gso, level, r.type, state) }))
      .filter((r) => r.shapeList.length && (!q || r.shapeList.some((s) => s.shown.some((k) => match(gso.objects[k])))));
  }

  // Header lines at a level: [label, text].
  function summary(gso, level) {
    const line = (t) => `${n(t.objects, 'object', 'objects')} → ${n(t.types, 'type', 'types')} → ${n(t.groups, 'shape group', 'shape groups')}`;
    const L = gso.limits;
    return [
      ['All objects', `${line(totals(gso, level))} (at ${fmt(level)} mm).`],
      ['Fit our hand by size', `${line(totals(gso, level, true))}: longest side at most ${fmt(1000 * L.longest_m)} mm, shortest at least ${fmt(1000 * L.shortest_m)} mm (mass and softness not counted here).`],
      ['Shape groups that mix types', `${gso.groups.levels.map((l) => `${fmt(l)} mm: ${fmt(mixedGroups(gso, l).length)}`).join(' · ')}. These groups put objects of different types together (for example a box and a round bottle of the same size): places where the shape rule alone is not enough.`],
      ['Types', `our labels, not the dataset's: ${gso.types.source}. ${n(Object.keys(gso.types.families).length, 'family', 'families')}; soft in reality: ${gso.types.soft.join(', ')}.`],
      ['How shape is measured', `Each object's scan surface is laid onto the other's in the best way (moved and turned, never scaled); we take the average gap between the two surfaces in mm. Colour, print and brand do not count: the robot only feels shape. In a shape group every two objects differ by less than the chosen level, and no side differs by more than ${fmt(gso.groups.gap_ratio)} times the level. Two scans of the very same object would still differ by about ${fmt(gso.groups.floor_mm, 1)} mm.`],
    ];
  }

  const lazy = root.IntersectionObserver ? new root.IntersectionObserver((seen, obs) => {
    for (const e of seen) if (e.isIntersecting) { e.target.style.cssText = e.target.dataset.bg; obs.unobserve(e.target); }
  }, { rootMargin: '400px 0px' }) : { observe: (el) => { el.style.cssText = el.dataset.bg; } };

  function render(container, data) {
    const base = data.gso, ED = root.TF.gsoEdits;
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const sec = h('section', 'gso gsg');
    sec.id = 'gso-types';
    container.append(sec);
    if (!base || !base.groups || !base.types) {
      sec.append(h('h2', '', 'GSO objects by type and shape'), h('p', 'empty', 'Not built yet: run tacfind.report.gso_shapes, then scripts/report.py.'));
      return;
    }
    const jump = container.querySelector('.gso-jump');
    if (jump) {
      const b = h('button', 'linkish', 'GSO objects by type and shape');
      b.type = 'button';
      b.onclick = () => sec.scrollIntoView({ behavior: 'smooth' });
      jump.append(' · ', b);
    }
    // The page shows our labels plus the viewer's own corrections (gso_edits.js); gso is that edited view.
    let ui = null, place = null;
    const S = ED.session(base, root.claude, root.localStorage, () => { gso = S.view; paint(); }, (st) => ui && ui.setStatus(st));
    let gso = S.view;
    const sizeText = (o) => (o.size_mm ? `${o.size_mm.map((x) => fmt(x)).join(' × ')} mm` : 'no mesh');
    const pic = (k) => {
      const o = base.objects[k], s = h('span', 'gsg-pic');
      s.setAttribute('role', 'img');
      s.setAttribute('aria-label', title(o.name));
      s.title = [title(o.name), o.description, sizeText(o)].filter(Boolean).join('\n');
      if (o.image != null) {
        s.dataset.bg = root.TF.showcase.thumbStyle(base.sprites.threequarter[Math.floor(o.image / base.chunk)], o.image % base.chunk);
        lazy.observe(s);
      }
      return s;
    };
    const tile = (k, cls, caption = title(base.objects[k].name)) => h('figure', cls, pic(k), h('figcaption', '', caption));
    const edit = (k, cls) => ui.decorate(tile(k, cls), k);
    // A change keeps the card it was made in at the same place on screen.
    const commit = (e, anchor) => {
      const c = anchor && anchor.closest ? anchor.closest('[data-type]') : null;
      place = c ? { type: c.dataset.type, top: c.getBoundingClientRect().top } : null;
      S.commit(e);
    };
    ui = root.TF.gsoEditUI.editor({ h, ED, base, edits: () => S.edits, view: () => gso, commit, tile });
    ui.setStatus(S.status);

    let level = base.groups.default, sort = { key: 'objects', dir: -1 };
    const state = { text: '', family: '', type: '', multiOnly: false, fitOnly: false }, opened = new Set();
    const select = (label, opts) => { const s = h('select'); s.setAttribute('aria-label', label); s.append(...opts.map(([t, v]) => new root.Option(t, v))); return s; };
    const levelSel = select('Strictness', base.groups.levels.map((l) => [`${fmt(l)} mm${l === base.groups.default ? ' (default)' : ''}`, String(l)]));
    levelSel.value = String(level);
    const famSel = select('Family', [['All families', ''], ...Object.keys(base.types.families).map((f) => [f, f])]);
    const typeSel = select('Type', [['All types', '']]);
    const search = h('input');
    Object.assign(search, { type: 'search', placeholder: 'Search name, brand or type', ariaLabel: 'Search types' });
    const box = (label, field) => { const c = h('input'); c.type = 'checkbox'; c.onchange = () => { state[field] = c.checked; paint(); }; return h('label', '', c, ` ${label}`); };
    const notes = h('dl', 'kv'), shown = h('span', 'objcount'), cards = h('div', 'gsg-families');
    const head = h('tr'), body = h('tbody'), pickText = h('p', 'objsummary'), pickList = h('div', 'gsg-picks'), dropLine = h('p', 'muted');

    const COLS = [['pic', 'Picture'], ['type', 'Type'], ['family', 'Family'], ['objects', 'Objects'], ['shapes', 'Different shapes'],
      ['longest', 'Longest side (mm)'], ['fit', 'Fit our hand by size'], ['soft', 'Soft in reality']];
    const value = { type: (r) => r.type, family: (r) => r.family, objects: (r) => r.members.length, shapes: (r) => r.shapes,
      longest: (r) => (r.longest ? r.longest[1] : -1), fit: (r) => r.fit, soft: (r) => r.soft };
    for (const [key, label] of COLS) {
      const th = h('th', '', key === 'pic' ? label : h('button', 'gso-sort', label));
      if (key !== 'pic') th.firstChild.onclick = () => { sort = { key, dir: sort.key === key ? -sort.dir : (key === 'type' || key === 'family' ? 1 : -1) }; paint(); };
      head.append(th);
    }
    const cardOf = (type) => [...sec.querySelectorAll('[data-type]')].find((el) => el.dataset.type === type);
    function openType(type) {
      opened.add(type);
      Object.assign(state, { type: '', family: '' }); typeSel.value = ''; famSel.value = '';
      paint();
      const el = cardOf(type);
      if (el) el.scrollIntoView({ behavior: 'smooth' });
    }
    function tableRows(rows) {
      return [...rows].sort((a, b) => { const x = value[sort.key](a), y = value[sort.key](b); return (x < y ? -1 : x > y ? 1 : 0) * sort.dir; }).map((r) => {
        const tr = h('tr', 'gsg-row', h('td', 'gso-pic', pic(r.pick)), h('td', '', h('b', '', r.type), ' ', ui.mark(r.type)), h('td', '', r.family),
          h('td', 'num', fmt(r.members.length)), h('td', 'num', fmt(r.shapes)),
          h('td', 'num', r.longest ? (r.longest[1] - r.longest[0] < 1 ? fmt(r.longest[0]) : `${fmt(r.longest[0])}–${fmt(r.longest[1])}`) : 'n/a'),
          h('td', 'num', fmt(r.fit)), h('td', 'num', fmt(r.soft)));
        tr.onclick = () => openType(r.type);
        tr.title = `Open the ${r.type} card`;
        return tr;
      });
    }
    function paintPicks() {
      const P = picks(gso);
      pickText.textContent = `A proposal for you to review, not a decision. Rule: ${gso.types.rule} ${fmt(P.types)} types; the pick fits our hand by size in ${fmt(P.pickFits)}; in ${fmt(P.noFit)} types no object fits (marked with a dashed frame); ${fmt(P.soft)} picks are soft in reality.`;
      pickList.replaceChildren(...P.rows.map((r) => h('figure', `gsg-pick${r.o.fits_size ? '' : ' nofit'}`, pic(r.pick),
        h('figcaption', '', h('b', '', r.type), ' ', ui.mark(r.type), h('br'), title(r.o.name), gso.types.pickBy[r.type] === 'you' ? ' (chosen by you)' : '',
          h('br'), sizeText(r.o), h('br'), `fits our hand: ${yes(r.o.fits_size)}${r.anyFit ? '' : ' (no object of this type fits)'} · soft: ${yes(r.o.soft_real)}`))));
      dropLine.textContent = P.dropped.length ? `No object in the dataset from: ${P.dropped.join(', ')}.` : '';
      const all = typeRows(gso, level), keep = typeSel.value;
      typeSel.replaceChildren(new root.Option('All types', ''), ...all.map((r) => new root.Option(`${r.type} (${r.members.length})`, r.type)));
      typeSel.value = all.some((r) => r.type === keep) ? keep : '';
      state.type = typeSel.value;
    }

    function typeBody(r) {
      const o = gso.objects[r.pick];
      const groups = r.shapeList.filter((s) => s.shown.length > 1), single = r.shapeList.filter((s) => s.shown.length === 1);
      const mixed = (s) => (Object.keys(s.others).length ? h('p', 'gsg-mixed', `Mixes types: this shape group also holds ${Object.entries(s.others).map(([t, c]) => `${t} ${c}`).join(', ')}.`) : '');
      return [
        h('div', 'gsg-chosen', tile(r.pick, 'gsg-rep', r.dropped ? `Not in the dataset (would be: ${title(o.name)})` : `Picked for the dataset: ${title(o.name)}`),
          h('div', '', h('p', 'muted', `${sizeText(o)} · fits our hand: ${yes(o.fits_size)} · soft in reality: ${yes(o.soft_real)}${r.anyFit ? '' : ' · no object of this type fits our hand'}`),
            ui.typeControls(r))),
        ...groups.map((s) => h('article', 'gsg-card', h('h4', '', `Same shape: ${n(s.shown.length, 'object', 'objects')}`), mixed(s),
          h('div', 'gsg-body', edit(s.rep, 'gsg-rep'), h('div', 'gsg-members', ...s.shown.filter((k) => k !== s.rep).map((k) => edit(k, 'gsg-member')))))),
        single.length ? h('div', '', h('h4', '', `One of a kind in this type (${fmt(single.length)})`),
          h('div', 'gsg-alone', ...single.map((s) => h('div', '', edit(s.shown[0], 'gsg-member'), mixed(s))))) : '',
      ];
    }
    function typeCard(r) {
      const d = h('details', 'gsg-type', h('summary', '', h('b', '', r.type), ` · ${n(r.shapeList.reduce((s, x) => s + x.shown.length, 0), 'object', 'objects')} · ${n(r.shapeList.length, 'different shape', 'different shapes')}${r.anyFit ? '' : ' · none fits our hand'}${r.dropped ? ' · not in the dataset' : ''} `, ui.mark(r.type)));
      d.dataset.type = r.type;
      const fill = () => { if (d.childElementCount === 1) d.append(...typeBody(r)); };
      d.ontoggle = () => { if (d.open) { opened.add(r.type); fill(); } else opened.delete(r.type); };
      if (opened.has(r.type) || state.type) { d.open = true; fill(); }
      return d;
    }

    function paint() {
      paintPicks();
      notes.replaceChildren(...summary(gso, level).flatMap(([k, v]) => [h('dt', '', k), h('dd', '', v)]));
      const rows = visibleTypes(gso, level, state);
      body.replaceChildren(...tableRows(rows));
      const fams = [...new Set(rows.map((r) => r.family))];
      cards.replaceChildren(...fams.map((f) => h('div', 'gsg-family', h('h3', '', f), ...rows.filter((r) => r.family === f).map(typeCard))));
      shown.textContent = `${n(rows.length, 'type', 'types')} shown`;
      ui.paint();
      const el = place && cardOf(place.type);
      if (el && root.scrollBy) root.scrollBy(0, el.getBoundingClientRect().top - place.top);
      place = null;
    }
    levelSel.onchange = () => { level = Number(levelSel.value); paint(); };
    search.oninput = () => { state.text = search.value; paint(); };
    famSel.onchange = () => { state.family = famSel.value; paint(); };
    typeSel.onchange = () => { state.type = typeSel.value; paint(); };
    const set = base.dataset && container.querySelector('section.gss');
    const pointer = set ? h('p', 'gsg-pointer', h('button', 'linkish', `The dataset chosen from this: ${fmt(base.dataset.rows.length)} objects`)) : '';
    if (set) pointer.firstChild.onclick = () => set.scrollIntoView({ behavior: 'smooth' });
    sec.append(h('h2', '', 'GSO objects by type and shape'), pointer,
      h('p', 'objsummary', 'The Google Scanned Objects above, sorted by what they are (the type: shoe, bottle, plant pot, ...) and, inside a type, by shape group (objects of almost the same shape and size). The types are our labels, not the dataset\'s. Hover a picture for its name and size.'),
      ui.bar, ui.tray,
      h('div', 'objfilters gso-bar gsg-level', h('label', '', 'Strictness of a shape group ', levelSel)),
      h('div', 'panel', notes),
      h('h3', '', 'One object per type: our proposal for the training set'), pickText, pickList, dropLine,
      h('h3', '', 'All types'), h('p', 'muted', 'Click a header to sort, a row to open that type below.'),
      h('div', 'gso-scroll gsg-table-box', h('table', 'gso-table gsg-table', h('thead', '', head), body)),
      h('div', 'objfilters gso-bar', search, famSel, typeSel, box('only shape groups with more than one object', 'multiOnly'),
        box('only objects that fit our hand by size', 'fitOnly'), shown),
      cards, ui.selBar, ui.panel);
    paint();
  }

  const api = { totals, mixedGroups, typeRows, picks, typeShapes, visibleTypes, summary, render };
  root.TF = root.TF || {};
  root.TF.gsoGroups = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
