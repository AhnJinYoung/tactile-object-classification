// Objects tab: one card per YCB catalogue object with its renders, sizes, use status and scripted lift result, from
// runs/dev/objects/objects.json (tacfind/report/gallery.py) as inlined by tacfind/report/page.py. Nothing here is
// typed by hand. Images are cells of one sprite per view (tacfind/report/sprites.py), drawn as CSS backgrounds that
// are set only when a card nears the viewport. The user's own training / evaluation / not used choice per card lives in selection.js.
(function (root) {
  'use strict';
  if (typeof module === 'object' && module.exports && !(root.TF && root.TF.selection)) require('./selection.js');
  if (typeof module === 'object' && module.exports && !root.TF.showcase) require('./showcase.js');
  const S = root.TF.selection;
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
    ['inuse', 'In use', (c) => c.choice !== 'unused'],  // by the user's current choice
    ['notused', 'Not used', (c) => c.choice === 'unused'],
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
    if (o.split) return `in training set (${o.split === 'heldout' ? 'zero-shot' : 'train'})`;
    if (!o.unused_reasons.length) return 'not used: passes the selection rule, not selected';
    return `not used: ${o.unused_reasons.join(', ')}`;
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
    if (o.split && o.unused_reasons.length) warn.push(`Outside the selection rule (${o.unused_reasons.join(', ')}): chosen by hand for the object set.`);
    if (o.grasp && o.grasp.nonphysical) warn.push(`Hold flagged as not clean: a rigid finger link goes ${num(o.grasp.link_depth_mm, 2)} mm into the object's collision hulls (limit ${num(1000 * gallery.lift.max_penetration_m, 2)} mm).`);
    return warn;
  }

  // Cards in display order (train, zero-shot, rule-passing candidates, the rest; catalogue order within a group).
  function objectCards(gallery) {
    const labels = { ...VIEWS, ...(gallery.grasp_views || {}) };
    return gallery.objects.map((o, i) => ({ o, i }))
      .sort((a, b) => (group(a.o) - group(b.o)) || a.i - b.i)
      .map(({ o }) => {
        const s = status(o), g = o.grasp;
        const facts = [
          ['Repository status', s],
          ['Scripted lift', graspText(o, gallery.lift)],
          ['Mass', `${num(o.mass_g)} g${o.mass_estimate ? ' (estimate)' : ''}`],
          ['Size (PCA)', dims(o.dims_cm)],
          ['Size (scan axes)', dims(o.box_cm)],
          ['Height at rest', o.rest_height_cm == null ? 'n/a' : cm(o.rest_height_cm)],
          ['Material', `${o.material}${o.kind && o.kind !== 'rigid' ? `, ${o.kind}` : ''}`],
        ];
        if (g && g.images && Object.keys(g.images).length) facts.push(['Deepest contact in the hold', `pads ${num(g.pad_depth_mm, 2)} mm (soft by design), rigid links ${num(g.link_depth_mm, 2)} mm`]);
        const cell = (imgs, v) => ({ view: v, label: labels[v] || v, sprite: gallery.sprites[v], cell: imgs[v] });
        const images = [...Object.keys(VIEWS).filter((v) => o.images && v in o.images).map((v) => cell(o.images, v)),
          ...Object.keys((g && g.images) || {}).map((v) => cell(g.images, v))];
        return {
          name: o.name, title: o.name.replace(/_/g, ' '), split: o.split, splitLabel: s,
          inUse: Boolean(o.split), repo: S.repoState(o.split), choice: S.repoState(o.split), grasp: g ? g.status : 'untested', facts, warn: warnings(o, gallery), images,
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
      ['Selection rule', `A guide only (the object set is chosen by hand): longest scan-axis extent at most ${num(100 * l.longest_m)} cm, mass at most ${num(1000 * l.mass_kg)} g, shortest extent at least ${num(100 * l.shortest_m)} cm, rigid single objects only (not soft or deformable, articulated, or part of a set whose listed mass is the whole set's). In simulation every object is one rigid body, soft, deformable and articulated ones included. Masses: YCB object list (ycb_mass.json of the mesh repository).`],
      ['Objects', `${n} YCB objects (every object of the mesh repository): ${train} in training worlds, ${held} zero-shot, ${n - train - held} not used.`],
    ];
    if (g.lift) {
      const v = Object.entries(g.lift.variants).map(([k, x]) => `${k} (${Object.entries(x).map(([a, b]) => `${a} ${b}`).join(', ') || 'as committed'})`).join('; ');
      notes.push(['Scripted lift', `Each object alone at the zone centre, ${g.lift.trials} trials per variant (random orientation in about half), finger gains ${g.lift.finger_gains}, palm-down pinch-and-lift as committed (explorer close, grasp_pre, grasp_tilt, grasp_shift) and variants that change it in one stated way: ${v}. Success: the lowest point lifted ${num(100 * g.lift.lift_height_m)} cm above the table and held there for ${num(g.lift.hold_time_s)} s (the env's success rule). Grabbable: some variant succeeds in at least 2 of ${g.lift.trials} trials; sometimes: in 1. The hold images are the simulated state at the end of the hold of that variant's first success. A failure only says this script fails, not that the hand cannot hold the object.`]);
    }
    return notes;
  }

  // Sets a sprite cell's background (which loads the sprite) once it nears the viewport; at once without the API.
  const lazy = root.IntersectionObserver ? new root.IntersectionObserver((seen, obs) => {
    for (const e of seen) if (e.isIntersecting) { e.target.style.cssText = e.target.dataset.bg; obs.unobserve(e.target); }
  }, { rootMargin: '600px 0px' }) : { observe: (el) => { el.style.cssText = el.dataset.bg; } };

  function cardEl(h, c, onChange) {
    const facts = h('dl', 'kv');
    for (const [k, v] of c.facts) facts.append(h('dt', '', k), h('dd', '', v));
    const figs = h('div', 'objviews');
    for (const im of c.images) {
      const pic = h('span', 'objimg');
      pic.setAttribute('role', 'img');
      pic.setAttribute('aria-label', `${c.title}: ${im.label}`);
      pic.dataset.bg = root.TF.showcase.thumbStyle(im.sprite, im.cell);
      pic.style.aspectRatio = `${im.sprite.w} / ${im.sprite.h}`;
      lazy.observe(pic);
      figs.append(h('figure', '', pic, h('figcaption', '', im.label)));
    }
    const tri = S.control(h, c, onChange), tag = h('span', 'pill changed', `changed, repository: ${S.LABEL[c.repo]}`);
    const card = h('article', 'panel objcard', h('div', 'objhead', h('h3', '', c.title), h('div', 'row', tag, tri)), facts,
      ...c.warn.map((w) => h('p', 'warn', w)), figs);
    card.id = `obj-${c.name}`;
    return { card, paint: () => { S.paintControl(tri, c); tag.hidden = c.choice === c.repo; } };
  }

  function render(container, data) {
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const g = data.gallery;
    if (!g) {
      container.replaceChildren(h('h2', '', 'YCB objects: the set in use now'), h('p', 'empty', 'The object gallery has not been rendered yet: run python scripts/report.py --objects.'));
      return;
    }
    const notes = h('dl', 'kv');
    for (const [k, v] of galleryNotes(g)) notes.append(h('dt', '', k), h('dd', '', v));
    const cards = objectCards(g), store = S.viewerStore();
    let key = 'all', touched = false;
    const sections = Object.fromEntries(S.STATES.map((st) => [st, { head: h('h3', ''), empty: h('p', 'muted', 'No object of this section passes the filter.'), grid: h('div', 'objgrid') }]));
    const els = cards.map((c) => [c, cardEl(h, c, (cc, st) => { touched = true; move(cc, st); })]);
    const bar = h('div', 'objfilters'), shown = h('span', 'objcount');
    bar.setAttribute('role', 'group');
    bar.setAttribute('aria-label', 'Filter objects');
    const sel = S.summaryBar(h, cards, () => { touched = true; for (const c of cards) c.choice = c.repo; paint(); save(); });
    const save = () => store.save(Object.fromEntries(cards.filter((c) => c.choice !== c.repo).map((c) => [c.name, c.choice])));
    function paint() {  // cards to their section (card order kept), counts, filter state
      const f = FILTERS.find((x) => x[0] === key)[2];
      for (const [c, el] of els) { el.paint(); el.card.hidden = !f(c); sections[c.choice].grid.append(el.card); }
      for (const st of S.STATES) {
        const mine = cards.filter((c) => c.choice === st);
        sections[st].head.textContent = `${S.LABEL[st]} (${mine.length})`;
        sections[st].empty.hidden = mine.some(f);
      }
      for (const b of bar.querySelectorAll('button')) {
        const [k, label, bf] = FILTERS.find((x) => x[0] === b.dataset.key);
        b.textContent = `${label} (${cards.filter(bf).length})`;
        b.setAttribute('aria-pressed', String(k === key));
      }
      shown.textContent = `${cards.filter(f).length} shown`;
      sel.paint();
    }
    function move(c, st) {
      c.choice = st;
      const btn = els.find(([x]) => x === c)[1].card.querySelector('.tri');
      paint();
      btn.focus({ preventScroll: true });  // moving the card drops the focus
      save();
    }
    for (const [k, label] of FILTERS) {
      const b = h('button', '', label);
      b.type = 'button';
      b.dataset.key = k;
      b.addEventListener('click', () => { key = k; paint(); });
      bar.append(b);
    }
    bar.append(shown);
    const groups = S.STATES.map((st) => h('section', 'objsection', sections[st].head, sections[st].empty, sections[st].grid));
    container.replaceChildren(h('h2', '', 'YCB objects: the set in use now'), h('p', 'objsummary', summaryLine(g)), sel.el, bar, h('div', 'panel', notes), ...groups);
    paint();
    sel.storeNote(false);
    store.ready.then((ok) => { sel.storeNote(ok); return ok ? store.load() : null; }).then((changes) => {
      if (!changes || touched) return;  // a click before the stored choice arrived wins
      for (const c of cards) if (S.STATES.includes(changes[c.name])) c.choice = changes[c.name];
      paint();
    }).catch(() => sel.storeNote(false));
  }

  const api = { objectCards, galleryNotes, summaryLine, FILTERS, render };
  root.TF = root.TF || {};
  root.TF.gallery = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
