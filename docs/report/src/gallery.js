// Objects tab: one card per YCB catalogue object with its renders, sizes, use status and scripted lift result, from
// runs/dev/objects/objects.json (tacfind/report/gallery.py) as inlined by tacfind/report/page.py. Nothing here is
// typed by hand.
(function (root) {
  'use strict';
  const VIEWS = {
    threequarter: 'Three-quarter view (perspective)',
    side: 'Side view (orthographic)',
    top: 'Top view (orthographic)',
    hand: 'Next to the hand, from above (orthographic)',
  };
  const GRASP = {
    grabbable: 'grabbable (scripted)', sometimes: 'sometimes (scripted)', 'not lifted': 'not lifted by the script',
    'mesh missing': 'not tested (mesh missing)',
  };
  const FILTERS = [
    ['all', 'All', () => true],
    ['inuse', 'In use', (c) => c.inUse],
    ['notused', 'Not used', (c) => !c.inUse],
    ['grabbable', 'Grabbable', (c) => c.grasp === 'grabbable'],
    ['sometimes', 'Sometimes', (c) => c.grasp === 'sometimes'],
    ['notgrabbable', 'Not lifted', (c) => c.grasp !== 'grabbable' && c.grasp !== 'sometimes'],
  ];
  const num = (x, digits = 3) => Number(Number(x).toPrecision(digits));
  const cm = (x) => `${Number(x).toFixed(1)} cm`;
  const dims = (d) => (d ? `${d.map((x) => x.toFixed(1)).join(' × ')} cm` : 'n/a');
  // display groups: training library, objects that pass the selection rule, the rest
  const group = (o) => (o.split === 'train' ? 0 : o.split === 'heldout' ? 1 : o.unused_reasons.length ? 3 : 2);

  function status(o) {
    if (o.split) return { label: `in training set (${o.split === 'heldout' ? 'held out' : 'train'})`, cls: `sp-${o.split}` };
    if (!o.unused_reasons.length) return { label: 'not used: passes the selection rule, not selected', cls: 'sp-candidate' };
    return { label: `not used: ${o.unused_reasons.join(', ')}`, cls: 'sp-unused' };
  }

  function graspText(o, lift) {
    const g = o.grasp;
    if (!g) return 'not tested';
    if (g.status === 'grabbable' || g.status === 'sometimes') {
      return `${GRASP[g.status]}: held in ${g.successes}/${g.trials} trials with variant ${g.variant}`;
    }
    if (g.status === 'not lifted') {
      const n = lift ? Object.keys(lift.variants).length : 0;
      return `not lifted by the script (no success in ${g.trials} trials of any of the ${n} variants). This does not prove the hand cannot hold it.`;
    }
    return GRASP[g.status] || g.status;
  }

  function warnings(o, gallery) {
    const warn = [];
    if (o.sink_mm >= 2) warn.push(`At rest the scan dips ${o.sink_mm.toFixed(1)} mm into the table: its collision hulls do not reach the scan's surface there.`);
    if (o.rest_speed >= gallery.rest.speed) warn.push(`Still moving at the end of settling (speed ${num(o.rest_speed, 2)}): the height is a snapshot, not a resting height.`);
    if (o.split && o.unused_reasons.length) warn.push(`Outside the selection rule (${o.unused_reasons.join(', ')}), in the training library from before the rule was computed.`);
    if (o.grasp && o.grasp.nonphysical) warn.push(`Hold flagged as not clean: a rigid finger link goes ${num(o.grasp.link_depth_mm, 2)} mm into the object's collision hulls (limit ${num(1000 * gallery.lift.max_penetration_m, 2)} mm).`);
    return warn;
  }

  // Cards in display order (train, held out, rule-passing candidates, the rest; catalogue order within a group).
  function objectCards(gallery) {
    const labels = { ...VIEWS, ...(gallery.grasp_views || {}) };
    return gallery.objects.map((o, i) => ({ o, i }))
      .sort((a, b) => (group(a.o) - group(b.o)) || a.i - b.i)
      .map(({ o }) => {
        const s = status(o), g = o.grasp;
        const facts = [
          ['Status', s.label],
          ['Scripted lift', graspText(o, gallery.lift)],
          ['Mass', `${num(o.mass_g)} g${o.mass_estimate ? ' (estimate)' : ''}`],
          ['Size (PCA)', dims(o.dims_cm)],
          ['Size (scan axes)', dims(o.box_cm)],
          ['Height at rest', o.rest_height_cm == null ? 'n/a' : cm(o.rest_height_cm)],
          ['Material', `${o.material}${o.kind && o.kind !== 'rigid' ? `, ${o.kind}` : ''}`],
        ];
        if (g && g.images && Object.keys(g.images).length) facts.push(['Deepest contact in the hold', `pads ${num(g.pad_depth_mm, 2)} mm (soft by design), rigid links ${num(g.link_depth_mm, 2)} mm`]);
        const images = [...Object.keys(VIEWS).filter((v) => o.images && o.images[v]).map((v) => ({ view: v, label: labels[v], src: o.images[v] })),
          ...Object.keys((g && g.images) || {}).map((v) => ({ view: v, label: labels[v] || v, src: g.images[v] }))];
        return {
          name: o.name, title: o.name.replace(/_/g, ' '), split: o.split, splitLabel: s.label, statusClass: s.cls,
          inUse: Boolean(o.split), grasp: g ? g.status : 'untested', facts, warn: warnings(o, gallery), images,
        };
      });
  }

  // One line of counts over all cards.
  function summaryLine(gallery) {
    const cards = objectCards(gallery), n = (f) => cards.filter(f).length;
    const lifted = n((c) => c.grasp === 'grabbable'), some = n((c) => c.grasp === 'sometimes');
    const flagged = gallery.objects.filter((o) => o.grasp && o.grasp.nonphysical && o.grasp.status === 'grabbable').length;
    const cand = gallery.objects.filter((o) => !o.split && !o.unused_reasons.length).length;
    return `${cards.length} objects: ${n((c) => c.inUse)} in the training set, ${cand} more pass the selection rule, ` +
      `${n((c) => !c.inUse) - cand} fail it. Scripted lift: ${lifted} grabbable (${flagged} of them flagged), ${some} sometimes, ` +
      `${cards.length - lifted - some} not lifted.`;
  }

  // Notes above the cards: [title, text] from the gallery's recorded parameters.
  function galleryNotes(g) {
    const s = g.scale, h = g.hand, l = g.limits, n = g.objects.length;
    const held = g.objects.filter((o) => o.split === 'heldout').length, train = g.objects.filter((o) => o.split === 'train').length;
    const notes = [
      ['Hand', `Sharpa Wave right hand with every joint at 0 (flat open), measured on the model: thumb-to-index fingertip pad distance ${cm(h.thumb_index_cm)}; ${cm(h.length_cm)} long along the fingers and ${cm(h.width_cm)} wide, thumb included (collision meshes). In the hand view it lies palm down, ${num(g.hand_gap_cm)} cm from the object.`],
      ['Scale', `Every image shows grid paper with lines ${num(s.grid_cm)} cm apart (bold every ${num(s.major_cm)} cm) on the table and on a backdrop behind the object, and a ruler of ${num(s.grid_cm)} cm black and white segments. They are geoms at exact positions in the scene. Side, top and hand views are orthographic, so one scale holds across the whole image; the three-quarter view is in perspective.`],
      ['Size', `PCA: extents of the scan along the principal axes of the object's ${g.n_points}-point cloud, smallest to largest. For objects without a dominant axis (balls, cubes, the mug) the axes are arbitrary and these extents can exceed the true size (up to the diagonal). Scan axes: the bounding box of the scan in its own file frame (YCB scans are stored centred on their oriented bounding box).`],
      ['Height at rest', `Top of the scan above the table after the object is dropped upright (scan frame, z up) ${num(g.rest.drop_mm)} mm above the table and simulated until it rests (speed below ${g.rest.speed}: m/s and rad/s of its free joint), at most ${num(g.rest.settle_s)} s. Training worlds drop objects at random orientations.`],
      ['Selection rule', `Longest scan-axis extent at most ${num(100 * l.longest_m)} cm, mass at most ${num(1000 * l.mass_kg)} g, shortest extent at least ${num(100 * l.shortest_m)} cm, rigid single objects only (not soft or deformable, articulated, or part of a set whose listed mass is the whole set's). Masses: YCB object list (ycb_mass.json of the mesh repository).`],
      ['Objects', `${n} YCB objects (every object of the mesh repository): ${train} in training worlds, ${held} held out, ${n - train - held} not used.`],
    ];
    if (g.lift) {
      const v = Object.entries(g.lift.variants).map(([k, x]) => `${k} (${Object.entries(x).map(([a, b]) => `${a} ${b}`).join(', ') || 'as committed'})`).join('; ');
      notes.push(['Scripted lift', `Each object alone at the zone centre, ${g.lift.trials} trials per variant (random orientation in about half), finger gains ${g.lift.finger_gains}, palm-down pinch-and-lift as committed (explorer close, grasp_pre, grasp_tilt, grasp_shift) and variants that change it in one stated way: ${v}. Success: the lowest point lifted ${num(100 * g.lift.lift_height_m)} cm above the table and held there for ${num(g.lift.hold_time_s)} s (the env's success rule). Grabbable: some variant succeeds in at least 2 of ${g.lift.trials} trials; sometimes: in 1. The hold images are the simulated state at the end of the hold of that variant's first success. A failure only says this script fails, not that the hand cannot hold the object.`]);
    }
    return notes;
  }

  function render(container, data) {
    const doc = root.document;
    const h = (tag, cls, ...kids) => { const e = doc.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const g = data.gallery;
    if (!g) {
      container.replaceChildren(h('h2', '', 'Objects'), h('p', 'empty', 'The object gallery has not been rendered yet: run python scripts/report.py --objects.'));
      return;
    }
    const notes = h('dl', 'kv');
    for (const [k, v] of galleryNotes(g)) notes.append(h('dt', '', k), h('dd', '', v));
    const grid = h('div', 'objgrid'), cards = objectCards(g), els = [];
    for (const c of cards) {
      const facts = h('dl', 'kv');
      for (const [k, v] of c.facts) facts.append(h('dt', '', k), h('dd', '', v));
      const figs = h('div', 'objviews');
      for (const im of c.images) {
        const img = doc.createElement('img');
        Object.assign(img, { src: im.src, alt: `${c.title}: ${im.label}`, loading: 'lazy', width: 480, height: 360 });
        figs.append(h('figure', '', img, h('figcaption', '', im.label)));
      }
      const card = h('article', 'panel objcard', h('div', 'objhead', h('h3', '', c.title), h('span', `pill ${c.statusClass}`, c.inUse ? c.splitLabel.replace('in training set ', '') : 'not used')), facts,
        ...c.warn.map((w) => h('p', 'warn', w)), figs);
      card.id = `obj-${c.name}`;
      els.push([c, card]);
      grid.append(card);
    }
    const bar = h('div', 'objfilters');
    bar.setAttribute('role', 'group');
    bar.setAttribute('aria-label', 'Filter objects');
    const shown = h('span', 'objcount');
    const apply = (key) => {
      const f = FILTERS.find((x) => x[0] === key)[2];
      let k = 0;
      for (const [c, card] of els) { card.hidden = !f(c); k += f(c) ? 1 : 0; }
      for (const b of bar.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.key === key));
      shown.textContent = `${k} shown`;
    };
    for (const [key, label, f] of FILTERS) {
      const b = h('button', '', `${label} (${cards.filter(f).length})`);
      b.type = 'button';
      b.dataset.key = key;
      b.addEventListener('click', () => apply(key));
      bar.append(b);
    }
    bar.append(shown);
    container.replaceChildren(h('h2', '', 'Objects'), h('p', 'objsummary', summaryLine(g)), bar, h('div', 'panel', notes), grid);
    apply('all');
  }

  const api = { objectCards, galleryNotes, summaryLine, FILTERS, render };
  root.TF = root.TF || {};
  root.TF.gallery = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
