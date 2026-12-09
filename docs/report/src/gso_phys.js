// Objects tab, section "GSO dataset: 67 objects" (gso_set_view.js): the estimated physical values of one dataset
// object as a card (picture, point cloud with a colouring switch, facts, parts table, note), the material table with
// the rigidity scale, and the colouring switch. Data: data.gso.physics of tacfind/report/gso_physics.py (from the asset
// build tacfind/assets/build.py) and the items of gso_set.js.
(function (root) {
  'use strict';
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const signed = (x) => `${x >= 0 ? '+' : '−'}${fmt(Math.abs(x), 1)}`;
  const COLOURINGS = [['colour', 'True colour'], ['part', 'Parts'], ['rigidity', 'Rigidity']];

  // [label, text] facts of one dataset item (it: gso_set.js item; it.p: physics entry or null -> n/a).
  function facts(it) {
    const o = it.o, p = it.p, NA = 'n/a';
    const out = [['Size', `${o.size_mm.map((x) => fmt(x)).join(' × ')} mm`],
      ['Fits our hand', it.sizeProblems.length ? `no: ${it.sizeProblems.map((s) => s.text).join(', ')}` : 'yes, by size']];
    if (!p) return [...out, ...['Mass', 'Centre of mass', 'Spin resistance', 'Contact shape', 'Dropped on a floor, 2 s'].map((k) => [k, NA])];
    const [lo, hi] = p.mass_range_g, c = p.com_offset_mm, kgcm2 = (xs) => xs.map((x) => fmt(1e4 * x, 2)).join(' / ');
    const rest = (r) => (r.pass ? 'stays put' : 'fails') + (r.tilt_deg > 5 ? ` (tips over ${fmt(r.tilt_deg)}°)` : '');
    return [...out,
      ['Mass', `~${fmt(p.mass_g)} g (${fmt(lo)}–${fmt(hi)} g), estimated: ${p.mass_how}.`],
      ['Centre of mass', `${fmt(p.com_vs_uniform_mm, 1)} mm from where a uniform solid would put it; ${signed(c[0])}, ${signed(c[1])}, ${signed(c[2])} mm from the middle of its box (x, y, z).`],
      ['Spin resistance', `${kgcm2(p.inertia)} kg·cm² about its three main axes (uniform solid: ${kgcm2(p.inertia_uniform)}).`],
      ['Contact shape', `${p.pieces} convex pieces; felt surface ${fmt(p.felt_mm, 1)} mm from the scan on average (95 % within ${fmt(p.felt_p95_mm, 1)} mm).`],
      ['Dropped on a floor, 2 s', `with material softness: ${rest(p.rest.material)}, sinks ${fmt(p.rest.material.penetration_mm, 1)} mm; rigid: ${rest(p.rest.rigid)}.`]];
  }

  // A small bar of [lo, hi] on the fixed 0-1 rigidity scale (P.scale: colours at 0, 0.1, ... 1).
  function rigidityBar(h, P, lo, hi) {
    const bar = h('span', 'gph-rbar'), fill = h('span', '');
    const colour = P.scale[Math.round(10 * (lo + hi) / 2)];
    fill.style.cssText = `left: ${100 * lo}%; width: max(4px, ${100 * (hi - lo)}%); background: ${colour}`;
    bar.append(fill);
    bar.title = `rigidity ${fmt(lo, 2)}–${fmt(hi, 2)} on the scale 0 (plush) to 1 (steel)`;
    return bar;
  }

  function partsTable(h, P, p) {
    const head = h('tr', '', ...['Part', 'Material', 'Rigidity', 'Friction', 'Density (kg/m³)', 'Share of mass'].map((t) => h('th', '', t)));
    const rows = p.parts.map((q, k) => {
      const sw = h('span', 'gph-swatch');
      sw.style.background = P.palette[k % P.palette.length];
      return h('tr', '', h('td', '', sw, q.name + (q.hollow ? ' (hollow)' : '')), h('td', '', q.material),
        h('td', '', rigidityBar(h, P, q.rigidity, q.rigidity), ` ${fmt(q.rigidity, 2)}`), h('td', '', fmt(q.friction, 1)),
        h('td', '', fmt(q.density)), h('td', '', `${fmt(100 * q.mass_g / p.mass_g)} %`));
    });
    return h('table', 'gph-parts', h('thead', '', head), h('tbody', '', ...rows));
  }

  // Buttons for the three colourings; onPick(key). Returns {el, set(key)}.
  function colourSwitch(h, label, onPick, cls = 'gph-switch') {
    const el = h('div', cls, h('span', '', label));
    const set = (key) => { for (const b of el.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.key === key)); };
    for (const [key, text] of COLOURINGS) {
      const b = h('button', '', text);
      b.type = 'button';
      b.dataset.key = key;
      b.onclick = () => { set(key); onPick(key); };
      el.append(b);
    }
    return { el, set };
  }

  // One card: {el, setHow(colouring)}. it: gso_set.js item; tags: [{text}] shown on top; open(o): larger views.
  function card(h, gso, it, tags, open) {
    const P = gso.physics, p = it.p;
    const photo = h('button', 'gso-img gph-photo');
    photo.type = 'button';
    photo.setAttribute('aria-label', `${it.label}: three larger views`);
    photo.dataset.bg = root.TF.gso.spriteStyle(gso, 'threequarter', it.o.image);
    root.TF.gso.lazy.observe(photo);
    photo.onclick = () => open(it.o);
    const cloud = h('span', 'gph-cloud');
    cloud.setAttribute('role', 'img');
    cloud.setAttribute('aria-label', `${it.label}: point cloud, three views`);
    const setHow = (how) => {
      if (p && p.cell != null && P.sprites[how]) cloud.style.cssText = root.TF.showcase.thumbStyle(P.sprites[how], p.cell);
      sw.set(how);
    };
    const sw = colourSwitch(h, 'Points: ', setHow, 'gph-switch gph-mini');
    const left = h('div', 'gph-left', photo, h('p', 'muted gph-cap', 'Click the picture for three larger views.'));
    if (p && P) left.append(cloud, h('div', 'gph-views', ...P.views.map((v) => h('span', '', v))), sw.el);
    else left.append(h('p', 'muted', 'Point cloud: n/a (not built).'));
    const dl = h('dl', 'kv');
    for (const [k, v] of facts(it)) dl.append(h('dt', '', k), h('dd', v === 'n/a' ? 'na' : '', v));
    const right = h('div', 'gph-right', dl, ...(p ? [partsTable(h, P, p)] : []));
    const notes = [it.note, p && p.note && `Modelling: ${p.note}.`, p && p.doubt && `Unsure: ${p.doubt}.`].filter(Boolean);
    const el = h('article', 'gph-card',
      h('h4', '', it.label, h('small', '', it.name.replace(/_/g, ' '))),
      h('div', 'gph-tags', ...tags.map((t) => h('span', 'gph-tag', t.text))),
      h('div', 'gph-body', left, right), ...notes.map((t) => h('p', 'gph-note', t)));
    el.id = `gso-card-${it.name}`;
    el.dataset.name = it.name;
    setHow('colour');
    return { el, setHow };
  }

  function materialTable(h, P) {
    const r3 = (x) => `${fmt(x[0], 2)} (${fmt(x[1], 2)}–${fmt(x[2], 2)})`, pa = (x) => `${x.toExponential(0)} Pa`;
    const rows = P.materials.map((m) => h('tr', '', h('td', '', m.name), h('td', '', `${fmt(m.density[0])} (${fmt(m.density[1])}–${fmt(m.density[2])})`),
      h('td', '', r3(m.friction)), h('td', '', `${pa(m.stiffness[0])} (${pa(m.stiffness[1])}–${pa(m.stiffness[2])})`),
      h('td', '', rigidityBar(h, P, m.rigidity[1], m.rigidity[2]), ` ${r3(m.rigidity)}`), h('td', 'muted', m.source)));
    const head = h('tr', '', ...['Material', 'Density (kg/m³)', 'Friction on rubber', 'Stiffness', 'Rigidity (0–1)', 'Source'].map((t) => h('th', '', t)));
    return h('details', 'gph-mats', h('summary', '', `Materials and their values (${P.materials.length} materials; nominal value, then the range used for randomising)`),
      h('div', 'gso-scroll', h('table', 'gso-table', h('thead', '', head), h('tbody', '', ...rows))),
      h('p', 'muted', 'Sources: D densities (Engineering ToolBox, MatWeb); E stiffness (Engineering ToolBox, Ashby; foams Gibson & Ashby); F friction (Engineering ToolBox, fingertip tribology reviews); G our engineering guess for a structure (box face, fabric layer, plush). Friction against rubber depends strongly on load, roughness and cleanliness.'));
  }

  // The rigidity scale: 0 soft (plush) to 1 rigid (steel).
  function legend(h, P) {
    const bar = h('span', 'gph-scale');
    bar.style.background = `linear-gradient(to right, ${P.scale.join(', ')})`;
    return h('div', 'gph-legend', h('b', '', 'Rigidity scale: '), h('span', '', '0 soft (plush toy, 1 kPa)'), bar, h('span', '', '1 rigid (steel, 200 GPa)'),
      h('span', 'muted', ' · stiffness on a log scale. In "Parts" colouring the points take the colours of each card\'s parts table.'));
  }

  const api = { COLOURINGS, facts, rigidityBar, colourSwitch, card, materialTable, legend };
  root.TF = root.TF || {};
  root.TF.gsoPhys = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
