// Objects tab, inside "GSO dataset: 67 objects" (gso_set.js): the estimated physical values of every dataset object
// (data.gso.physics of tacfind/report/gso_physics.py, from the asset build tacfind/assets/build.py): a plain note, the
// material table, a colouring switch (true colour, parts, rigidity) and one card per object with its point cloud,
// parts and mass facts.
(function (root) {
  'use strict';
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const signed = (x) => `${x >= 0 ? '+' : '−'}${fmt(Math.abs(x), 1)}`;
  const COLOURINGS = [['colour', 'True colour'], ['part', 'Parts'], ['rigidity', 'Rigidity']];
  const NOTE = [
    'Every physical value here is an estimate from material, not a measurement. The dataset itself gives none: no mass, centre of mass, material, friction or stiffness, only the scanned shape and its colours.',
    'Parts: an AI model (Claude) looked at each object\'s pictures and name and gave every part a material; each point of the cloud takes its part by a simple rule (its colour or where it sits along the object). Checked only by these pictures.',
    'Values per material from engineering tables: density, friction against a rubber-like fingertip, stiffness. Rigidity is stiffness on a log scale, 0 = plush toy (1 kPa), 1 = steel (200 GPa).',
    'Mass from the product where the name or product says it (e.g. "12 fl oz"), else material × volume, hollow parts as thin walls. Centre of mass and spin resistance (inertia) from the filled shape with each part\'s density. Contact shape: convex pieces that keep cups and bowls open, each with its part\'s friction; every object was dropped on a floor in MuJoCo for 2 s.',
  ];

  // [label, text] facts of one object (o: physics object entry).
  function facts(o) {
    if (o.error) return [['Build', `failed: ${o.error}`]];
    const [lo, hi] = o.mass_range_g, c = o.com_offset_mm, kgcm2 = (xs) => xs.map((x) => fmt(1e4 * x, 2)).join(' / ');
    const rest = (r) => (r.pass ? 'stays put' : 'fails') + (r.tilt_deg > 5 ? ` (tips over ${fmt(r.tilt_deg)}°)` : '');
    return [
      ['Mass', `${fmt(o.mass_g)} g (${fmt(lo)}–${fmt(hi)} g). ${o.mass_how}.`],
      ['Centre of mass', `${signed(c[0])}, ${signed(c[1])}, ${signed(c[2])} mm from the middle of its box (x, y, z); ${fmt(o.com_vs_uniform_mm, 1)} mm from where a uniform solid would put it.`],
      ['Spin resistance', `${kgcm2(o.inertia)} kg·cm² about its three main axes (uniform solid: ${kgcm2(o.inertia_uniform)}).`],
      ['Contact shape', `${o.pieces} convex pieces; felt surface ${fmt(o.felt_mm, 1)} mm from the scan on average (95 % within ${fmt(o.felt_p95_mm, 1)} mm).`],
      ['Dropped on a floor, 2 s', `with material softness: ${rest(o.rest.material)}, sinks ${fmt(o.rest.material.penetration_mm, 1)} mm; rigid: ${rest(o.rest.rigid)}.`],
    ];
  }

  // One part line: swatch, name, material and its values.
  function partLine(h, p, colour) {
    const sw = h('span', 'gph-swatch');
    sw.style.background = colour;
    const vals = `rigidity ${fmt(p.rigidity, 2)} · friction ${fmt(p.friction, 1)} · ${fmt(p.density)} kg/m³ · ${fmt(p.mass_g)} g${p.hollow ? ' · hollow' : ''}`;
    return h('li', '', sw, h('b', '', p.name), ` ${p.material}: `, h('span', 'muted', vals));
  }

  function card(h, P, o, label, how) {
    const pic = h('span', 'gph-cloud');
    pic.setAttribute('role', 'img');
    pic.setAttribute('aria-label', `${label}: point cloud, three views`);
    if (o.cell != null && P.sprites[how]) pic.style.cssText = root.TF.showcase.thumbStyle(P.sprites[how], o.cell);
    const views = h('div', 'gph-views', ...P.views.map((v) => h('span', '', v)));
    const parts = h('ul', 'gph-parts', ...(o.parts || []).map((p, k) => partLine(h, p, P.palette[k % P.palette.length])));
    const dl = h('dl', 'kv');
    for (const [k, v] of facts(o)) dl.append(h('dt', '', k), h('dd', '', v));
    const flags = [o.soft && 'Soft in reality: the simulation keeps it rigid.', o.note, o.doubt && `Unsure: ${o.doubt}.`].filter(Boolean);
    return h('article', 'gph-card', h('h4', '', label, h('small', '', o.name.replace(/_/g, ' '))), pic, views, parts, dl,
      ...flags.map((f) => h('p', 'muted', f)));
  }

  function materialTable(h, P) {
    const r3 = (x) => `${fmt(x[0], 2)} (${fmt(x[1], 2)}–${fmt(x[2], 2)})`, pa = (x) => `${x.toExponential(0)} Pa`;
    const rows = P.materials.map((m) => h('tr', '', h('td', '', m.name), h('td', '', `${fmt(m.density[0])} (${fmt(m.density[1])}–${fmt(m.density[2])})`),
      h('td', '', r3(m.friction)), h('td', '', `${pa(m.stiffness[0])} (${pa(m.stiffness[1])}–${pa(m.stiffness[2])})`), h('td', '', r3(m.rigidity)), h('td', 'muted', m.source)));
    const head = h('tr', '', ...['Material', 'Density (kg/m³)', 'Friction on rubber', 'Stiffness', 'Rigidity (0–1)', 'Source'].map((t) => h('th', '', t)));
    return h('details', 'gph-mats', h('summary', '', 'Material table (nominal value and the range used for randomising)'),
      h('div', 'gso-scroll', h('table', 'gso-table', h('thead', '', head), h('tbody', '', ...rows))),
      h('p', 'muted', 'Sources: D densities (Engineering ToolBox, MatWeb); E stiffness (Engineering ToolBox, Ashby; foams Gibson & Ashby); F friction (Engineering ToolBox, fingertip tribology reviews); G our engineering guess for a structure (box face, fabric layer, plush). Friction against rubber depends strongly on load, roughness and cleanliness.'));
  }

  function render(sec, data) {
    const gso = data.gso, P = gso && gso.physics;
    if (!sec || !P) return;
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const labels = Object.fromEntries((gso.dataset ? gso.dataset.rows : []).map((r) => [r.name, r.label]));
    let how = 'colour';
    const grid = h('div', 'gph-grid');
    const paint = () => grid.replaceChildren(...P.objects.map((o) => card(h, P, o, labels[o.name] || o.name, how)));
    const sw = h('div', 'gph-switch', h('span', '', 'Points coloured by: '));
    for (const [key, text] of COLOURINGS) {
      const b = h('button', '', text);
      b.type = 'button';
      b.setAttribute('aria-pressed', String(key === how));
      b.onclick = () => { how = key; for (const x of sw.querySelectorAll('button')) x.setAttribute('aria-pressed', String(x === b)); paint(); };
      sw.append(b);
    }
    const bar = h('span', 'gph-scale');
    bar.style.background = `linear-gradient(to right, ${P.scale.join(', ')})`;
    const legend = h('div', 'gph-legend', h('span', '', 'Rigidity: 0 soft (plush)'), bar, h('span', '', '1 rigid (steel)'),
      h('span', 'muted', ' · Parts: the colours of each card\'s part list.'));
    const n = P.objects.filter((o) => !o.error);
    const passed = n.filter((o) => o.rest.material.pass && o.rest.rigid.pass).length;
    sec.append(h('h3', '', 'Point clouds and estimated physical values'),
      h('div', 'panel gph-note', ...NOTE.map((t, k) => h('p', k ? '' : 'gph-first', t))),
      h('p', 'muted', `${n.length} objects built; ${passed} stay put when dropped on a floor (both contact settings); ${n.filter((o) => o.composite).length} have parts of different materials. In the current TacSeek scene the hand's own friction and softness decide finger contacts, so these object values act only after a scene change.`),
      materialTable(h, P), sw, legend, grid);
    paint();
  }

  const api = { facts, render };
  root.TF = root.TF || {};
  root.TF.gsoPhys = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
