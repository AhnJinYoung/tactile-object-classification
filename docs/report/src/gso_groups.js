// Objects tab, third section: the Google Scanned Objects in shape groups (objects of almost the same shape and size),
// from data.gso.groups (tacfind/report/gso_groups.py on the distances of gso_shapes.py) and the GSO table's sprites.
// One card per group, biggest first; objects alone in their group in a compact grid at the end.
(function (root) {
  'use strict';
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const title = (name) => name.replace(/_/g, ' ');
  const fits = (o) => o.fits === 'yes' || o.fits === 'size only';
  const key = (level) => String(level);
  const lead = (g) => (g.shown.includes(g.rep) ? g.rep : g.shown[0]);  // the representative, or a shown member
  const n = (x, one, many) => `${fmt(x)} ${x === 1 ? one : many}`;

  // Groups at a level, each restricted to the objects a filter keeps; fitOnly drops the others first.
  function grouped(gso, level, fitOnly) {
    return gso.groups.groups[key(level)].map((g) => ({ ...g, shown: g.members.filter((k) => !fitOnly || fits(gso.objects[k])) }))
      .filter((g) => g.shown.length);
  }

  // Counts at a level: {objects, groups, multi (groups with more than one object), inMulti, alone, biggest [group]}.
  function counts(gso, level, fitOnly = false) {
    const gs = grouped(gso, level, fitOnly);
    const multi = gs.filter((g) => g.shown.length > 1);
    return { objects: gs.reduce((s, g) => s + g.shown.length, 0), groups: gs.length, multi: multi.length,
      inMulti: multi.reduce((s, g) => s + g.shown.length, 0), alone: gs.length - multi.length,
      biggest: [...multi].sort((a, b) => b.shown.length - a.shown.length).slice(0, 5) };
  }

  // Header summary at a level: [label, text] lines.
  function summary(gso, level) {
    const G = gso.groups;
    const line = (c) => `${n(c.objects, 'object', 'objects')} form ${n(c.groups, 'shape group', 'shape groups')}: ${n(c.multi, 'group holds', 'groups hold')} more than one object (${fmt(c.inMulti)} objects in all), ${n(c.alone, 'object has', 'objects have')} no look-alike.`;
    const big = (c) => c.biggest.map((g) => `${title(gso.objects[lead(g)].name)} and ${g.shown.length - 1} more`).join(' · ') || 'none';
    const all = counts(gso, level), fit = counts(gso, level, true);
    return [
      ['All objects', line(all)],
      ['Biggest groups', big(all)],
      ['Fit our hand by size', line(fit)],
      ['Biggest groups that fit', big(fit)],
      ['How it is measured', `Each object's scan surface is laid onto the other's in the best way (moved and turned, never scaled), then we take the average gap between the two surfaces in mm, both ways. Colour, print and brand do not count: the robot only feels shape. In a group, every two objects differ by less than the chosen level, and no side of one is more than ${fmt(G.gap_ratio)} times the level longer than the matching side of the other (the average gap alone hides size: a box can sit inside a slightly bigger one). Pairs whose sizes differ by more than ${fmt(G.max_gap_mm)} mm on some side were not compared (never the same shape). Two scans of the very same object would still differ by about ${fmt(G.floor_mm, 1)} mm (sampling).`],
    ];
  }

  // Groups to draw for a filter state {text, category, multiOnly, fitOnly}: [{rep, shown, spread_mm, gap_mm, size_mm}].
  function visibleGroups(gso, level, state) {
    const q = (state.text || '').trim().toLowerCase();
    const match = (o) => [o.name, title(o.name), o.description, o.brand].some((s) => s && s.toLowerCase().includes(q));
    return grouped(gso, level, state.fitOnly).filter((g) => (!state.multiOnly || g.shown.length > 1)
      && (!state.category || g.shown.some((k) => (gso.objects[k].category || '(none)') === state.category))
      && (!q || g.shown.some((k) => match(gso.objects[k]))));
  }

  const range = ([lo, hi]) => (hi - lo < 1 ? fmt(lo) : `${fmt(lo)}–${fmt(hi)}`);
  const sizeText = (g) => `${g.size_mm.map(range).join(' × ')} mm`;
  function categories(gso, members) {
    const c = {};
    for (const k of members) { const n = gso.objects[k].category || 'no category'; c[n] = (c[n] || 0) + 1; }
    return Object.entries(c).sort((a, b) => b[1] - a[1]).map(([n, v]) => (members.length > 1 ? `${n} ${v}` : n)).join(', ');
  }

  const lazy = root.IntersectionObserver ? new root.IntersectionObserver((seen, obs) => {
    for (const e of seen) if (e.isIntersecting) { e.target.style.cssText = e.target.dataset.bg; obs.unobserve(e.target); }
  }, { rootMargin: '400px 0px' }) : { observe: (el) => { el.style.cssText = el.dataset.bg; } };

  function render(container, data) {
    const gso = data.gso;
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const sec = h('section', 'gso gsg');
    sec.id = 'gso-groups';
    container.append(sec);
    if (!gso || !gso.groups) {
      sec.append(h('h2', '', 'GSO shape groups'), h('p', 'empty', 'Not built yet: run tacfind.report.gso_shapes, then scripts/report.py.'));
      return;
    }
    const G = gso.groups;
    const jump = container.querySelector('.gso-jump');
    if (jump) {
      const b = h('button', 'linkish', 'GSO shape groups');
      b.type = 'button';
      b.onclick = () => sec.scrollIntoView({ behavior: 'smooth' });
      jump.append(' · ', b);
    }
    const pic = (k, cls) => {
      const o = gso.objects[k], s = h('span', cls);
      s.setAttribute('role', 'img');
      s.setAttribute('aria-label', title(o.name));
      s.title = [title(o.name), o.description, o.size_mm && `${o.size_mm.map((x) => fmt(x)).join(' × ')} mm`].filter(Boolean).join('\n');
      if (o.image != null) {
        const sp = gso.sprites.threequarter[Math.floor(o.image / gso.chunk)];
        s.dataset.bg = root.TF.showcase.thumbStyle(sp, o.image % gso.chunk);
        lazy.observe(s);
      }
      return s;
    };
    const tile = (k, cls) => h('figure', cls, pic(k, 'gsg-pic'), h('figcaption', '', title(gso.objects[k].name)));

    let level = G.default;
    const state = { text: '', category: '', multiOnly: false, fitOnly: false };
    const levelSel = h('select');
    levelSel.setAttribute('aria-label', 'Strictness');
    levelSel.append(...G.levels.map((l) => new root.Option(`${fmt(l)} mm${l === G.default ? ' (default)' : ''}`, String(l))));
    levelSel.value = String(level);
    const explain = h('span', 'muted');
    const search = h('input');
    Object.assign(search, { type: 'search', placeholder: 'Search name or brand', ariaLabel: 'Search shape groups' });
    const cats = h('select');
    cats.setAttribute('aria-label', 'Category');
    const catCount = {};
    for (const o of gso.objects) catCount[o.category || '(none)'] = (catCount[o.category || '(none)'] || 0) + 1;
    cats.append(new root.Option('All categories', ''), ...Object.keys(catCount).sort((a, b) => catCount[b] - catCount[a]).map((k) => new root.Option(k, k)));
    const box = (label, field) => {
      const c = h('input');
      c.type = 'checkbox';
      c.onchange = () => { state[field] = c.checked; paint(); };
      return h('label', '', c, ` ${label}`);
    };
    const shown = h('span', 'objcount');
    const notes = h('dl', 'kv');
    const cards = h('div', 'gsg-cards');
    const alone = h('div', 'gsg-alone');
    const aloneBox = h('details', 'gsg-alone-box', h('summary', ''), alone);

    function card(g) {
      const others = g.shown.filter((k) => k !== g.rep);
      const facts = h('p', 'gsg-facts', h('b', '', `${g.shown.length} objects`), ` · size ${sizeText(g)}`,
        ` · surfaces differ by at most ${fmt(g.spread_mm, 1)} mm · ${categories(gso, g.shown)}`);
      const first = lead(g);
      return h('article', 'gsg-card', h('h3', '', title(gso.objects[first].name)), facts,
        h('div', 'gsg-body', tile(first, 'gsg-rep'), h('div', 'gsg-members', ...others.filter((k) => k !== first).map((k) => tile(k, 'gsg-member')))));
    }

    function paint() {
      explain.textContent = `Objects whose surfaces differ by less than ${fmt(level)} mm on average, and whose sides differ by less than ${fmt(G.gap_ratio * level)} mm, count as the same shape.`;
      notes.replaceChildren(...summary(gso, level).flatMap(([k, v]) => [h('dt', '', k), h('dd', '', v)]));
      const gs = visibleGroups(gso, level, state);
      const multi = gs.filter((g) => g.shown.length > 1), single = gs.filter((g) => g.shown.length === 1);
      cards.replaceChildren(...multi.map(card));
      alone.replaceChildren(...single.map((g) => tile(g.shown[0], 'gsg-member')));
      aloneBox.hidden = !single.length;
      aloneBox.firstChild.textContent = `Objects with no look-alike (${fmt(single.length)}): show`;
      shown.textContent = `${fmt(multi.length)} groups with look-alikes, ${fmt(single.length)} objects alone`;
    }
    levelSel.onchange = () => { level = Number(levelSel.value); paint(); };
    search.oninput = () => { state.text = search.value; paint(); };
    cats.onchange = () => { state.category = cats.value; paint(); };
    sec.append(h('h2', '', 'GSO shape groups'),
      h('p', 'objsummary', 'The Google Scanned Objects above, put together when they have almost the same shape and size, so that look-alikes can be handled as one. The large picture is the group\'s most typical object; hover a picture for its name and size.'),
      h('div', 'objfilters gso-bar gsg-level', h('label', '', 'Strictness ', levelSel), explain),
      h('div', 'panel', notes),
      h('div', 'objfilters gso-bar', search, cats, box('only groups with more than one object', 'multiOnly'),
        box('only objects that fit our hand', 'fitOnly'), shown),
      cards, aloneBox);
    paint();
  }

  const api = { counts, summary, visibleGroups, render };
  root.TF = root.TF || {};
  root.TF.gsoGroups = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
