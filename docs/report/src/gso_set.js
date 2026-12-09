// Objects tab, right after the YCB objects: the TacSeek GSO dataset, the 67 Google Scanned Objects chosen by the user
// (data.gso.dataset of tacfind/report/gso_dataset.py, from tacfind/envs/gso67.yaml), with each object's measured facts
// (data.gso.objects), a summary in plain words, look-alike pairs and a filter for the objects that need attention.
(function (root) {
  'use strict';
  const fmt = (x, d = 0) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const title = (name) => name.replace(/_/g, ' ');
  const yes = (b) => (b ? 'yes' : 'no');
  const list = (xs) => (xs.length ? `: ${xs.join(', ')}` : '');

  // One item per dataset object: the definition row + o (its page object), soft, twins (labels of look-alikes).
  function items(gso) {
    const D = gso.dataset;
    const out = D.rows.map((r) => ({ ...r, o: gso.objects[r.index], soft: r.flags.includes('soft'), twins: [] }));
    for (const p of D.pairs) { out[p.a].twins.push(out[p.b].label); out[p.b].twins.push(out[p.a].label); }
    return out;
  }

  // Why an object needs attention, in plain words ([] = nothing).
  function attention(gso, it) {
    const L = gso.limits, s = it.o.size_mm, out = [];
    if (s && s[0] > 1000 * L.longest_m) out.push(`too long for our hand (${fmt(s[0])} mm)`);
    if (s && s[s.length - 1] < 1000 * L.shortest_m) out.push(`too thin (${fmt(s[s.length - 1])} mm)`);
    if (!it.o.watertight) out.push('open mesh');
    for (const f of it.flags) out.push(gso.dataset.flags[f]);
    if (it.twins.length) out.push(`feels almost like ${it.twins.join(', ')}`);
    return out;
  }

  // [label, text] lines on top of the section. ycb: data.gallery (or null).
  function summary(gso, ycb) {
    const its = items(gso), n = its.length, L = gso.limits, lim = 1000 * L.longest_m;
    const longest = its.map((it) => it.o.size_mm[0]).sort((a, b) => a - b);
    const med = (xs) => (xs.length % 2 ? xs[(xs.length - 1) / 2] : (xs[xs.length / 2 - 1] + xs[xs.length / 2]) / 2);
    const names = (f) => its.filter(f).map((it) => it.label);
    const flagged = (f) => names((it) => it.flags.includes(f));
    const fit = its.filter((it) => it.o.fits_size).length, hand = its.filter((it) => it.origin === 'added by hand').length;
    const over = [lim, 150, 200, 300].map((t) => `over ${fmt(t)} mm: ${longest.filter((x) => x > t).length}`).join(' · ');
    const pairs = gso.dataset.pairs.map((p) => `${its[p.a].label} and ${its[p.b].label} (${fmt(p.chamfer_mm, 1)} mm apart, sides within ${fmt(p.gap_mm)} mm)`);
    const range = (xs) => `longest side ${fmt(xs[0])}–${fmt(xs[xs.length - 1])} mm (middle ${fmt(med(xs))} mm)`;
    const lines = [
      ['What it is', `${n} objects chosen by the user on 2026-12-08: ${n - hand} from the one-object-per-type proposal and ${hand} added by hand. Types no longer decide anything.`],
      ['Fits our hand by size', `${fit} of ${n} (longest side at most ${fmt(lim)} mm, shortest at least ${fmt(1000 * L.shortest_m)} mm). ${longest.filter((x) => x > lim).length} are too long, ${its.filter((it) => it.o.size_mm[2] < 1000 * L.shortest_m).length} too thin.`],
      ['Longest side', `shortest ${fmt(longest[0])} mm, middle ${fmt(med(longest))} mm, longest ${fmt(longest[n - 1])} mm. ${over}.`],
      ['Soft in reality', `${flagged('soft').length}${list(flagged('soft'))}. The simulation keeps them rigid.`],
      ['Open meshes', `${names((it) => !it.o.watertight).length}${list(names((it) => !it.o.watertight))}.`],
      ['Not one solid item', `several loose pieces scanned together: ${flagged('pieces').length}${list(flagged('pieces'))}. A retail box or pack, not the item: ${flagged('package').length}${list(flagged('package'))}. The scan is not what the name says: ${flagged('mismatch').length}${list(flagged('mismatch'))}.`],
      ['Cables and moving parts', `with a cable, cord or string: ${flagged('cord').length}; with moving parts: ${flagged('moving').length} (all rigid in the simulation).`],
      ['Look-alikes in the set', pairs.length ? `${pairs.length} pairs feel almost the same by touch: ${pairs.join('; ')}.` : 'none.'],
    ];
    const ycbObjs = ycb ? ycb.objects.filter((o) => o.split === 'train' || o.split === 'heldout') : [];
    if (ycbObjs.length) {
      const y = ycbObjs.map((o) => 10 * Math.max(...o.box_cm)).sort((a, b) => a - b);
      const yFit = ycbObjs.filter((o) => 10 * Math.max(...o.box_cm) <= lim && 10 * Math.min(...o.box_cm) >= 1000 * L.shortest_m).length;
      lines.push(['Compared with our YCB set', `YCB: ${ycbObjs.length} objects, ${range(y)}, ${yFit} fit by size. This set: ${n} objects, ${range(longest)}, ${fit} fit by size.`]);
    }
    return lines;
  }

  // The estimated physics entry of an object (gso.physics of gso_phys.js), or null.
  const physics = (gso, name) => ((gso.physics && gso.physics.objects) || []).find((o) => o.name === name && !o.error) || null;

  // [key, header, cell(it, gso) -> {text, sort}]
  const COLUMNS = [
    ['name', 'Name', (it) => ({ text: it.label, sort: it.label.toLowerCase() })],
    ['origin', 'Where it came from', (it) => ({ text: it.origin, sort: it.origin })],
    ['size', 'Size (mm)', (it) => ({ text: it.o.size_mm.map((x) => fmt(x)).join(' × '), sort: it.o.size_mm[0] })],
    ['volume', 'Volume (cm³)', (it) => ({ text: `${it.o.watertight ? '' : '~'}${fmt(it.o.volume_cm3, it.o.volume_cm3 < 10 ? 1 : 0)}`, sort: it.o.volume_cm3 })],
    ['closed', 'Closed mesh', (it) => ({ text: yes(it.o.watertight), sort: it.o.watertight ? 1 : 0 })],
    ['pieces', 'Collision pieces', (it) => ({ text: String(it.o.collision_pieces), sort: it.o.collision_pieces })],
    ['physics', 'Mass (estimated), materials', (it, gso) => {
      const p = physics(gso, it.name);
      return p ? { text: `~${fmt(p.mass_g)} g · ${[...new Set(p.parts.map((q) => q.material))].join(', ')}`, sort: p.mass_g } : { text: 'n/a', sort: 0 };
    }],
    ['soft', 'Soft in reality', (it) => ({ text: yes(it.soft), sort: it.soft ? 1 : 0 })],
    ['fits', 'Fits our hand by size', (it) => ({ text: yes(it.o.fits_size), sort: it.o.fits_size ? 0 : 1 })],
    ['attention', 'Needs attention', (it, gso) => { const a = attention(gso, it); return { text: a.join('; ') || '—', sort: a.length }; }],
    ['note', 'Note', (it) => ({ text: it.note || '—', sort: it.note })],
  ];

  // Items shown for {text, attentionOnly}, sorted by {key, dir}.
  function visible(gso, state, sort) {
    const q = (state.text || '').trim().toLowerCase();
    const rows = items(gso).filter((it) => (!state.attentionOnly || attention(gso, it).length)
      && (!q || [it.label, it.name, title(it.name), it.note, it.origin].some((s) => s && s.toLowerCase().includes(q))));
    const col = COLUMNS.find((c) => c[0] === sort.key)[2];
    return rows.map((it) => [it, col(it, gso).sort]).sort(([, a], [, b]) => (a === b ? 0 : (a < b ? -1 : 1) * sort.dir)).map(([it]) => it);
  }

  function render(container, data) {
    const gso = data.gso;
    if (!gso || !gso.dataset) return;
    const G = root.TF.gso, h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const sec = h('section', 'gso gss');
    sec.id = 'gso-dataset';
    container.append(sec);
    const notes = h('dl', 'kv');
    for (const [k, v] of summary(gso, data.gallery)) notes.append(h('dt', '', k), h('dd', '', v));
    const state = { text: '', attentionOnly: false };
    let sort = { key: 'name', dir: 1 };
    const search = h('input');
    Object.assign(search, { type: 'search', placeholder: 'Search name or note', ariaLabel: 'Search the dataset' });
    const box = h('input');
    box.type = 'checkbox';
    const shown = h('span', 'objcount');
    const head = h('tr', '', h('th', 'gso-pic', 'Picture'));
    for (const [key, label] of COLUMNS) {
      const th = h('th', '', h('button', 'gso-sort', label));
      th.dataset.key = key;
      th.firstChild.onclick = () => { sort = { key, dir: sort.key === key ? -sort.dir : 1 }; paint(); };
      head.append(th);
    }
    const dialog = h('dialog', 'gso-dialog');
    dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });
    const open = (o) => {
      const close = h('button', '', 'Close');
      close.type = 'button';
      close.onclick = () => dialog.close();
      dialog.replaceChildren(...G.bigViews(gso, o, h, close));
      dialog.showModal();
    };
    const body = h('tbody'), rowEl = new Map();
    const row = (it) => {
      const pic = h('button', 'gso-img');
      pic.type = 'button';
      pic.setAttribute('aria-label', `${it.label}: larger views`);
      pic.dataset.bg = G.spriteStyle(gso, 'threequarter', it.o.image);
      G.lazy.observe(pic);
      pic.onclick = () => open(it.o);
      const tr = h('tr', '', h('td', 'gso-pic', pic));
      for (const [key, , cell] of COLUMNS) {
        const td = h('td', `c-${key}${key === 'fits' ? (it.o.fits_size ? ' fit-yes' : ' fit-no') : ''}`, cell(it, gso).text);
        if (key === 'name') td.append(h('small', '', title(it.name)));
        tr.append(td);
      }
      return tr;
    };
    function paint() {
      const rows = visible(gso, state, sort);
      body.replaceChildren(...rows.map((it) => { if (!rowEl.has(it.name)) rowEl.set(it.name, row(it)); return rowEl.get(it.name); }));
      shown.textContent = `${fmt(rows.length)} shown`;
      for (const th of head.querySelectorAll('th[data-key]')) {
        th.setAttribute('aria-sort', th.dataset.key === sort.key ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none');
      }
    }
    search.oninput = () => { state.text = search.value; paint(); };
    box.onchange = () => { state.attentionOnly = box.checked; paint(); };
    sec.append(h('h2', '', `GSO dataset: ${fmt(gso.dataset.rows.length)} objects`),
      h('p', 'objsummary', `The Google Scanned Objects chosen for TacSeek (${gso.dataset.source}). Name: our plain name, the dataset's name below it. Notes and flags come from looking at each object's pictures (an AI model, not the dataset). Click a picture for three larger views; click a header to sort.`),
      h('div', 'panel', notes),
      h('p', 'muted', gso.physics ? 'Mass and materials: our estimates from material (see "Point clouds and estimated physical values" below); the dataset gives none of them.' : 'Mass, friction and material: n/a for every object here. The dataset gives none of them; they must be weighed or estimated before training.'),
      h('div', 'objfilters gso-bar', search, h('label', '', box, ' only objects that need attention'), shown),
      h('div', 'gso-scroll', h('table', 'gso-table gss-table', h('thead', '', head), body)), dialog);
    paint();
  }

  const api = { items, attention, summary, COLUMNS, visible, render };
  root.TF = root.TF || {};
  root.TF.gsoSet = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
