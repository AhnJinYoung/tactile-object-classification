// Objects tab, after the YCB objects and the GSO dataset (gso_set.js): every Google Scanned Objects (GSO) model in one
// sortable, filterable table with its picture and physical facts, from data.gso (tacfind/report/gso_section.py: the
// catalogue of gso_catalogue.py and the renders of gso_render.py). Nothing here is typed by hand; a value the dataset
// does not give shows as n/a.
(function (root) {
  'use strict';
  const NA = null;
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const title = (name) => name.replace(/_/g, ' ');
  const FIT = { yes: 'yes', 'size only': 'by size (mass n/a)', no: 'no' };

  // [key, header, source line, cell(o) -> {text, sort} or NA]
  const COLUMNS = [
    ['name', 'Name', 'dataset', (o) => ({ text: title(o.name), sort: o.name.toLowerCase() })],
    ['type', 'Type', 'ours (AI label)', (o) => (o.type ? { text: o.type, sort: o.type } : NA)],
    ['family', 'Family', 'ours (AI label)', (o) => (o.family ? { text: o.family, sort: o.family } : NA)],
    ['category', 'Category', 'dataset', (o) => (o.category ? { text: o.category, sort: o.category } : NA)],
    ['brand', 'Brand', 'dataset', (o) => (o.brand ? { text: o.brand, sort: o.brand.toLowerCase() } : NA)],
    ['size', 'Size (mm)', 'ours, from the mesh', (o) => (o.size_mm ? { text: o.size_mm.map((x) => fmt(x)).join(' × '), sort: o.size_mm[0] } : NA)],
    ['volume', 'Volume (cm³)', 'ours, from the mesh', (o) => (o.volume_cm3 == null ? NA
      : { text: `${o.watertight ? '' : '~'}${fmt(o.volume_cm3, o.volume_cm3 < 10 ? 1 : 0)}`, sort: o.volume_cm3 })],
    ['mass', 'Mass (g)', 'dataset', (o) => (o.mass_g == null ? NA : { text: fmt(o.mass_g, 1), sort: o.mass_g })],
    ['mass_src', 'Mass source', 'dataset', (o) => (o.mass_g == null ? NA : { text: 'dataset, origin not stated', sort: 0 })],
    ['density', 'Density (g/cm³)', 'ours: mass / volume', (o) => (o.density_g_cm3 == null ? NA : { text: fmt(o.density_g_cm3, 2), sort: o.density_g_cm3 })],
    ['com', 'Centre of mass (mm)', 'dataset', (o) => {
      const c = o.sdf_inertial && o.sdf_inertial.com_m;
      return c ? { text: c.map((x) => fmt(1000 * x, 1)).join(', '), sort: c[2] } : NA;
    }],
    ['inertia', 'Inertia (kg·mm², xx yy zz)', 'dataset', (o) => {
      const i = o.sdf_inertial && o.sdf_inertial.inertia;
      return i ? { text: i.slice(0, 3).map((x) => fmt(1e6 * x, 1)).join(', '), sort: i[0] } : NA;
    }],
    ['friction', 'Friction', 'dataset', () => NA],
    ['material', 'Material', 'dataset', () => NA],
    ['rigidity', 'Rigidity', 'dataset; soft: our reading', (o) => ({ text: o.soft ? `rigid model; soft in reality (${o.soft})` : 'rigid model', sort: o.soft ? 1 : 0 })],
    ['pieces', 'Collision pieces', 'MuJoCo port', (o) => (o.collision_pieces == null ? NA : { text: String(o.collision_pieces), sort: o.collision_pieces })],
    ['faces', 'Mesh faces', 'MuJoCo port', (o) => (o.faces == null ? NA : { text: fmt(o.faces), sort: o.faces })],
    ['closed', 'Closed mesh', 'ours, from the mesh', (o) => (o.watertight == null ? NA : { text: o.watertight ? 'yes' : 'no', sort: o.watertight ? 1 : 0 })],
    ['fits', 'Fits our hand', 'ours: size and mass guide', (o) => (o.fits ? {
      text: o.fits === 'no' ? `no: ${o.fit_reasons.join(', ')}` : FIT[o.fits], sort: { yes: 0, 'size only': 1, no: 2 }[o.fits],
    } : NA)],
  ];

  const fits = (o) => o.fits === 'yes' || o.fits === 'size only';
  const count = (xs, f) => xs.filter(f).length;

  // Rows shown for a filter state {text, category ('' = all; '(none)' = without one), family, type, fitOnly}, sorted
  // by {key, dir}.
  function visible(gso, state, sort) {
    const q = (state.text || '').trim().toLowerCase();
    const rows = gso.objects.filter((o) => (!state.category || (o.category || '(none)') === state.category)
      && (!state.family || o.family === state.family) && (!state.type || o.type === state.type)
      && (!state.fitOnly || fits(o))
      && (!q || [o.name, title(o.name), o.description, o.brand].some((s) => s && s.toLowerCase().includes(q))));
    if (!sort) return rows;
    const col = COLUMNS.find((c) => c[0] === sort.key)[3];
    const key = (o) => { const v = col(o); return v ? v.sort : null; };
    return rows.map((o) => [o, key(o)]).sort(([, a], [, b]) => {
      if (a === b) return 0;
      if (a === null) return 1;  // n/a last in both directions
      if (b === null) return -1;
      return (a < b ? -1 : 1) * sort.dir;
    }).map(([o]) => o);
  }

  // Header summary: [label, text] lines from the data.
  function summary(gso) {
    const objs = gso.objects, n = objs.length, port = count(objs, (o) => o.in_port);
    const cats = {};
    for (const o of objs) cats[o.category || '(none)'] = (cats[o.category || '(none)'] || 0) + 1;
    const has = (f) => `${fmt(count(objs, f))} of ${fmt(n)}`;
    const reasons = {};
    for (const o of objs) for (const r of o.fit_reasons || []) reasons[r] = (reasons[r] || 0) + 1;
    const l = gso.limits;
    return [
      ['Objects', `${fmt(n)} in the official release (Gazebo Fuel, GoogleResearch); ${fmt(port)} in the MuJoCo port (kevinzakka/mujoco_scanned_objects); ${fmt(count(objs, (o) => o.image != null))} rendered here.`],
      ['Categories', Object.entries(cats).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(' · ')],
      ['Given by the dataset', `category ${has((o) => o.category)}, brand ${has((o) => o.brand)}, description ${has((o) => o.description)}; mass ${has((o) => o.mass_g != null)}, centre of mass ${has((o) => o.sdf_inertial && o.sdf_inertial.com_m)}, inertia ${has((o) => o.sdf_inertial && o.sdf_inertial.inertia)} (from model.sdf); friction and material: not given for any object. Every object is one rigid body. Other fields: ${Object.entries(gso.annotation_keys || {}).filter(([k]) => k !== 'brand').map(([k, v]) => `${k} ${fmt(v)}`).join(', ') || 'none'} (product codes, not shown).`],
      ['Measured by us', `size (bounding box of the scan in its own frame, longest first), volume and face count of the visual mesh; ${has((o) => o.watertight)} meshes are closed (a ~ marks the volume of an open mesh as approximate). Density needs a mass, so it is n/a for every object without one.`],
      ['Our reading', `soft in reality: categories ${Object.keys(gso.soft_categories).join(', ')} (${fmt(count(objs, (o) => o.soft))} objects). The simulation still treats them as rigid.`],
      ['Fits our hand', `the guide of the YCB set: longest side at most ${fmt(1000 * l.longest_m)} mm, shortest at least ${fmt(1000 * l.shortest_m)} mm, mass at most ${fmt(1000 * l.mass_kg)} g, not soft. Yes: ${fmt(count(objs, (o) => o.fits === 'yes'))}; by size, mass unknown: ${fmt(count(objs, (o) => o.fits === 'size only'))}; no: ${fmt(count(objs, (o) => o.fits === 'no'))} (${Object.entries(reasons).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ')}; one object can have several reasons).`],
    ];
  }

  function spriteStyle(gso, view, i) {
    const sp = gso.sprites[view][Math.floor(i / gso.chunk)];
    return root.TF.showcase.thumbStyle(sp, i % gso.chunk);
  }

  // Contents of the larger-views dialog of an object: title with the close button, facts, the three views, grid note.
  function bigViews(gso, o, h, close) {
    const views = { threequarter: 'Three-quarter view', side: 'Side view', hand: 'Next to our hand, from above' };
    const figs = Object.entries(views).map(([v, label]) => {
      const s = h('span', 'gso-big');
      s.style.cssText = spriteStyle(gso, v, o.image);
      s.setAttribute('role', 'img');
      s.setAttribute('aria-label', `${title(o.name)}: ${label}`);
      return h('figure', '', s, h('figcaption', '', label));
    });
    return [h('div', 'objhead', h('h3', '', title(o.name)), close),
      h('p', 'muted', [o.description, o.category, o.size_mm && `${o.size_mm.map((x) => fmt(x)).join(' × ')} mm`].filter(Boolean).join(' · ')),
      h('div', 'gso-views', ...figs), h('p', 'muted', 'Grid lines 10 mm apart (bold every 50 mm); ruler segments 10 mm.')];
  }

  // Sets a picture's background (which loads its sprite sheet) once it nears the viewport.
  const lazy = root.IntersectionObserver ? new root.IntersectionObserver((seen, obs) => {
    for (const e of seen) if (e.isIntersecting) { e.target.style.cssText = e.target.dataset.bg; obs.unobserve(e.target); }
  }, { rootMargin: '400px 0px' }) : { observe: (el) => { el.style.cssText = el.dataset.bg; } };

  function render(container, data) {
    const gso = data.gso;
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const sec = h('section', 'gso');
    sec.id = 'gso';
    container.append(sec);
    if (!gso) {
      sec.append(h('h2', '', 'Google Scanned Objects'), h('p', 'empty', 'Not built yet: run tacfind.report.gso_catalogue and gso_render, then scripts/report.py.'));
      return;
    }
    const jump = h('p', 'gso-jump', 'On this tab: ');
    const link = (label, el) => { const b = h('button', 'linkish', label); b.type = 'button'; b.onclick = () => el.scrollIntoView({ behavior: 'smooth' }); return b; };
    const set = gso.dataset && container.querySelector('section.gss');
    jump.append(link('YCB objects (above)', container), ...(set ? [' · ', link(`GSO dataset (${fmt(gso.dataset.rows.length)})`, set)] : []),
      ' · ', link(`Google Scanned Objects (${fmt(gso.objects.length)})`, sec));
    container.prepend(jump);

    const notes = h('dl', 'kv');
    for (const [k, v] of summary(gso)) notes.append(h('dt', '', k), h('dd', '', v));
    const state = { text: '', category: '', family: '', type: '', fitOnly: false };
    let sort = { key: 'name', dir: 1 };
    const search = h('input');
    Object.assign(search, { type: 'search', placeholder: 'Search name or brand', ariaLabel: 'Search objects' });
    const cats = h('select');
    cats.setAttribute('aria-label', 'Category');
    const catCount = {};
    for (const o of gso.objects) catCount[o.category || '(none)'] = (catCount[o.category || '(none)'] || 0) + 1;
    cats.append(new root.Option(`All categories (${fmt(gso.objects.length)})`, ''),
      ...Object.entries(catCount).sort((a, b) => b[1] - a[1]).map(([k, v]) => new root.Option(`${k} (${v})`, k)));
    const tally = (f) => { const c = {}; for (const o of gso.objects) if (f(o)) c[f(o)] = (c[f(o)] || 0) + 1; return Object.entries(c).sort((a, b) => b[1] - a[1]); };
    const pick = (label, field) => {
      const s = h('select');
      s.setAttribute('aria-label', label);
      s.append(new root.Option(`All ${label.toLowerCase()} (ours)`, ''), ...tally((o) => o[field]).map(([k, v]) => new root.Option(`${k} (${v})`, k)));
      s.onchange = () => { state[field] = s.value; paint(); };
      return s;
    };
    const fitBox = h('input');
    fitBox.type = 'checkbox';
    const shown = h('span', 'objcount');
    const bar = h('div', 'objfilters gso-bar', search, cats, pick('Families', 'family'), pick('Types', 'type'), h('label', '', fitBox, ' only objects that fit our hand'), shown);

    const head = h('tr', '', h('th', 'gso-pic', 'Picture'));
    for (const [key, label, src] of COLUMNS) {
      const th = h('th', '', h('button', 'gso-sort', label, h('small', '', src)));
      th.dataset.key = key;
      th.firstChild.onclick = () => { sort = { key, dir: sort.key === key ? -sort.dir : 1 }; paint(); };
      head.append(th);
    }
    const body = h('tbody');
    const rowEl = new Map(gso.objects.map((o) => [o, makeRow(o)]));
    function makeRow(o) {
      const pic = h('button', 'gso-img');
      pic.type = 'button';
      pic.setAttribute('aria-label', `${title(o.name)}: larger views`);
      if (o.image != null) {
        pic.dataset.bg = spriteStyle(gso, 'threequarter', o.image);
        lazy.observe(pic);
        pic.onclick = () => open(o);
      } else {
        pic.disabled = true;
        pic.textContent = 'no picture';
      }
      const tr = h('tr', '', h('td', 'gso-pic', pic));
      for (const [key, , , cell] of COLUMNS) {
        const v = cell(o);
        const td = h('td', v ? `c-${key}` : `c-${key} na`, v ? v.text : 'n/a');
        if (key === 'name' && o.description && o.description !== title(o.name)) td.append(h('small', '', o.description));
        if (key === 'fits') td.classList.add(`fit-${(o.fits || 'na').replace(' ', '-')}`);
        tr.append(td);
      }
      return tr;
    }
    const dialog = h('dialog', 'gso-dialog');
    function open(o) {
      const close = h('button', '', 'Close');
      close.type = 'button';
      close.onclick = () => dialog.close();
      dialog.replaceChildren(...bigViews(gso, o, h, close));
      dialog.showModal();
    }
    dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });

    function paint() {
      const rows = visible(gso, state, sort);
      body.replaceChildren(...rows.map((o) => rowEl.get(o)));
      shown.textContent = `${fmt(rows.length)} shown`;
      for (const th of head.querySelectorAll('th[data-key]')) {
        th.setAttribute('aria-sort', th.dataset.key === sort.key ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none');
      }
    }
    search.oninput = () => { state.text = search.value; paint(); };
    cats.onchange = () => { state.category = cats.value; paint(); };
    fitBox.onchange = () => { state.fitOnly = fitBox.checked; paint(); };
    const table = h('table', 'gso-table', h('thead', '', head), body);
    sec.append(h('h2', '', 'Google Scanned Objects'),
      h('p', 'objsummary', 'Candidates to replace our YCB objects. n/a: the dataset does not give the value. Column sources are under each header. Type and family are our labels, not the dataset\'s (see the section below). Click a picture for three larger views; click a header to sort.'),
      h('div', 'panel', notes), bar, h('div', 'gso-scroll', table), dialog);
    paint();
  }

  const api = { COLUMNS, visible, summary, render, spriteStyle, bigViews, lazy };
  root.TF = root.TF || {};
  root.TF.gso = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
