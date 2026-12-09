// Objects tab, section "GSO dataset: 67 objects": the data model of the 67 Google Scanned Objects chosen for TacSeek
// (data.gso.dataset of tacfind/report/gso_dataset.py, from tacfind/envs/gso67.yaml) joined with each object's measured
// facts (data.gso.objects) and estimated physics (data.gso.physics, tacfind/report/gso_physics.py): the main group of
// every object, its tags, the summary in plain words and the overview table's columns. gso_set_view.js draws it.
(function (root) {
  'use strict';
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const title = (name) => name.replace(/_/g, ' ');
  const list = (xs) => (xs.length ? `: ${xs.join(', ')}` : '');

  // The four headings of the cards, in display order. An object is listed once, under the first that applies in
  // PRECEDENCE; its other points show as tags.
  const GROUPS = [
    ['fit', 'Fit our hand', 'Rigid, one solid item, and inside our hand\'s size guide.'],
    ['size', 'Too large or too thin for our hand', 'Rigid and one item, but outside the size guide.'],
    ['soft', 'Soft in reality (simulated as rigid)', 'Fabric, plush, foam or a bendy cable: they give or bend in the hand; the simulation keeps every object rigid.'],
    ['loose', 'Several loose pieces or a retail pack', 'Not one solid item: two loose things scanned together, or a box or card the item is sold in.'],
  ];
  const PRECEDENCE = 'An object is listed once, under the first heading that applies in this order: several loose pieces or a retail pack, then soft in reality, then too large or too thin, else fit our hand. Its other points show as tags.';

  const physics = (gso, name) => ((gso.physics && gso.physics.objects) || []).find((o) => o.name === name && !o.error) || null;

  // Size problems of a page object ([] = fits our hand by size).
  function sizeProblems(gso, o) {
    const L = gso.limits, s = o.size_mm, out = [];
    if (s[0] > 1000 * L.longest_m) out.push({ key: 'long', text: `too long for our hand (${fmt(s[0])} mm)` });
    if (s[s.length - 1] < 1000 * L.shortest_m) out.push({ key: 'thin', text: `too thin (${fmt(s[s.length - 1])} mm)` });
    return out;
  }

  // The main group key of an item (see PRECEDENCE).
  function mainGroup(it) {
    if (it.flags.includes('pieces') || it.flags.includes('package')) return 'loose';
    if (it.flags.includes('soft')) return 'soft';
    return it.sizeProblems.length ? 'size' : 'fit';
  }

  // One item per dataset object: definition row + o (page object), p (physics or null), soft, twins, sizeProblems,
  // group, tags [{key, text}] (every point that needs attention).
  function items(gso) {
    const D = gso.dataset;
    const out = D.rows.map((r) => ({ ...r, o: gso.objects[r.index], p: physics(gso, r.name), soft: r.flags.includes('soft'), twins: [] }));
    for (const p of D.pairs) { out[p.a].twins.push(out[p.b].label); out[p.b].twins.push(out[p.a].label); }
    for (const it of out) {
      it.sizeProblems = sizeProblems(gso, it.o);
      it.group = mainGroup(it);
      it.tags = [...it.sizeProblems, ...it.flags.map((f) => ({ key: f, text: D.flags[f] })),
        ...(it.o.watertight ? [] : [{ key: 'open', text: 'open mesh' }]),
        ...(it.twins.length ? [{ key: 'twin', text: `feels almost like ${it.twins.join(', ')}` }] : [])];
    }
    return out;
  }

  // Why an object needs attention, in plain words ([] = nothing).
  const attention = (it) => it.tags.map((t) => t.text);

  // Tags not already said by the object's heading.
  const OWN = { loose: ['pieces', 'package'], soft: ['soft'], size: ['long', 'thin'], fit: [] };
  const extraTags = (it) => it.tags.filter((t) => !OWN[it.group].includes(t.key));

  // [label, text] lines on top of the section. ycb: data.gallery (or null).
  function summary(gso, ycb) {
    const its = items(gso), n = its.length, L = gso.limits, lim = 1000 * L.longest_m;
    const longest = its.map((it) => it.o.size_mm[0]).sort((a, b) => a - b);
    const med = (xs) => (xs.length % 2 ? xs[(xs.length - 1) / 2] : (xs[xs.length / 2 - 1] + xs[xs.length / 2]) / 2);
    const names = (f) => its.filter(f).map((it) => it.label);
    const flagged = (f) => names((it) => it.flags.includes(f));
    const fit = its.filter((it) => !it.sizeProblems.length).length, hand = its.filter((it) => it.origin === 'added by hand').length;
    const pairs = gso.dataset.pairs.map((p) => `${its[p.a].label} and ${its[p.b].label}`);
    const range = (xs) => `longest side ${fmt(xs[0])}–${fmt(xs[xs.length - 1])} mm (middle ${fmt(med(xs))} mm)`;
    const built = its.filter((it) => it.p).length;
    const lines = [
      ['What it is', `${n} objects chosen by the user on 2026-12-08: ${n - hand} from the one-object-per-type proposal and ${hand} added by hand. Not in the simulation yet.`],
      ['Fits our hand by size', `${fit} of ${n} (longest side at most ${fmt(lim)} mm, shortest at least ${fmt(1000 * L.shortest_m)} mm). ${names((it) => it.sizeProblems.some((s) => s.key === 'long')).length} are too long, ${names((it) => it.sizeProblems.some((s) => s.key === 'thin')).length} too thin. Sizes: ${range(longest)}.`],
      ['Soft in reality', `${flagged('soft').length}${list(flagged('soft'))}. The simulation keeps them rigid.`],
      ['Not one solid item', `several loose pieces: ${flagged('pieces').length}${list(flagged('pieces'))}. A retail box or pack: ${flagged('package').length}${list(flagged('package'))}.`],
      ['Other points', `the scan is not what the name says: ${flagged('mismatch').length}; with a cable, cord or string: ${flagged('cord').length}; with moving parts: ${flagged('moving').length}; open scan mesh (volume approximate): ${names((it) => !it.o.watertight).length}. All are one rigid body in the simulation.`],
      ['Look-alike pairs', pairs.length ? `${pairs.length} pairs feel almost the same by touch: ${pairs.join('; ')}.` : 'none.'],
      ['Physical values', gso.physics ? `estimated for ${built} of ${n} from the material of each part, not measured. The dataset itself gives no mass, material, friction or stiffness, only the scanned shape and colours.` : 'n/a: the dataset gives no mass, material, friction or stiffness; not estimated yet.'],
    ];
    const ycbObjs = ycb ? ycb.objects.filter((o) => o.split === 'train' || o.split === 'heldout') : [];
    if (ycbObjs.length) {
      const y = ycbObjs.map((o) => 10 * Math.max(...o.box_cm)).sort((a, b) => a - b);
      const yFit = ycbObjs.filter((o) => 10 * Math.max(...o.box_cm) <= lim && 10 * Math.min(...o.box_cm) >= 1000 * L.shortest_m).length;
      lines.push(['Compared with YCB', `YCB: ${ycbObjs.length} objects, ${range(y)}, ${yFit} fit by size. This set: ${n} objects, ${range(longest)}, ${fit} fit by size.`]);
    }
    return lines;
  }

  // How the mass was estimated, in two or three words.
  function massHow(how) {
    if (/^material x volume/.test(how)) return 'material × volume';
    if (/^name:/.test(how)) return 'from the label';
    if (/^product:/.test(how)) return 'product data';
    return 'typical for the product';
  }
  const span = (xs, d) => { const lo = Math.min(...xs), hi = Math.max(...xs); return { lo, hi, text: lo === hi ? fmt(lo, d) : `${fmt(lo, d)}–${fmt(hi, d)}` }; };
  const rest = (r) => (!r.material.pass || !r.rigid.pass ? 'fails' : r.material.tilt_deg > 5 ? `tips over ${fmt(r.material.tilt_deg)}°` : 'stays put');
  const NA = null;
  const phys = (f) => (it) => (it.p ? f(it.p, it) : NA);

  // [key, header, cell(it) -> {text, sort, small?, bar?: [lo, hi]} or NA (n/a)]
  const COLUMNS = [
    ['name', 'Name', (it) => ({ text: it.label, sort: it.label.toLowerCase(), small: title(it.name) })],
    ['group', 'Listed under', (it) => ({ text: GROUPS.find((g) => g[0] === it.group)[1], sort: GROUPS.findIndex((g) => g[0] === it.group) })],
    ['origin', 'Origin', (it) => ({ text: it.origin === 'added by hand' ? 'added by hand' : `type pick (${it.origin.slice(11)})`, sort: it.origin })],
    ['size', 'Size (mm)', (it) => ({ text: it.o.size_mm.map((x) => fmt(x)).join(' × '), sort: it.o.size_mm[0] })],
    ['fits', 'Fits our hand', (it) => ({ text: it.sizeProblems.length ? `no: ${it.sizeProblems.map((s) => s.key === 'long' ? 'too long' : 'too thin').join(', ')}` : 'yes', sort: it.sizeProblems.length })],
    ['mass', 'Mass (g, estimated)', phys((p) => ({ text: `~${fmt(p.mass_g)}`, sort: p.mass_g, small: massHow(p.mass_how) }))],
    ['parts', 'Parts · materials', phys((p) => ({ text: `${p.parts.length} · ${[...new Set(p.parts.map((q) => q.material))].join(', ')}`, sort: p.parts.length }))],
    ['rigidity', 'Rigidity (0 soft – 1 rigid)', phys((p) => { const s = span(p.parts.map((q) => q.rigidity), 2); return { text: s.text, sort: s.lo, bar: [s.lo, s.hi] }; })],
    ['friction', 'Friction on rubber', phys((p) => { const s = span(p.parts.map((q) => q.friction), 1); return { text: s.text, sort: s.lo }; })],
    ['com', 'Centre of mass shift (mm)', phys((p) => ({ text: fmt(p.com_vs_uniform_mm, 1), sort: p.com_vs_uniform_mm }))],
    ['pieces', 'Contact pieces', phys((p) => ({ text: String(p.pieces), sort: p.pieces }))],
    ['felt', 'Felt vs scan (mm)', phys((p) => ({ text: fmt(p.felt_mm, 1), sort: p.felt_mm }))],
    ['rest', 'Rest test (2 s on a floor)', phys((p) => ({ text: rest(p.rest), sort: rest(p.rest) }))],
    ['tags', 'Needs attention', (it) => ({ text: attention(it).join('; ') || '—', sort: it.tags.length })],
  ];

  // Items shown for {text, group ('' = all), attentionOnly}, sorted by {key, dir}; n/a last in both directions.
  function visible(gso, state, sort, its = items(gso)) {
    const q = (state.text || '').trim().toLowerCase();
    const rows = its.filter((it) => (!state.group || it.group === state.group) && (!state.attentionOnly || it.tags.length)
      && (!q || [it.label, it.name, title(it.name), it.note, it.origin].some((s) => s && s.toLowerCase().includes(q))));
    if (!sort) return rows;
    const col = COLUMNS.find((c) => c[0] === sort.key)[2];
    const key = (it) => { const v = col(it); return v ? v.sort : null; };
    return rows.map((it) => [it, key(it)]).sort(([, a], [, b]) => {
      if (a === b) return 0;
      if (a === null) return 1;
      if (b === null) return -1;
      return (a < b ? -1 : 1) * sort.dir;
    }).map(([it]) => it);
  }

  const api = { GROUPS, PRECEDENCE, items, attention, extraTags, summary, massHow, COLUMNS, visible };
  root.TF = root.TF || {};
  root.TF.gsoSet = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
