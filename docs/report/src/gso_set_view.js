// Objects tab, section "GSO dataset: 67 objects": draws the items of gso_set.js as one section: summary, how the
// values were estimated, rigidity scale and material table, one overview table of all objects, then one card per object
// (gso_phys.js) under four headings. The search / heading / attention filters act on the table and the cards together.
(function (root) {
  'use strict';
  const fmt = (x) => Number(x).toLocaleString('en-US');
  const METHOD = [
    'Every physical value here is an estimate from material, not a measurement. The dataset itself gives none: no mass, centre of mass, material, friction or stiffness, only the scanned shape and its colours.',
    'Parts: an AI model (Claude) looked at each object\'s pictures and name and gave every part a material; each point of the cloud takes its part by a simple rule (its colour or where it sits along the object). Checked only by these pictures.',
    'Values per material from engineering tables: density, friction against a rubber-like fingertip, stiffness. Rigidity is stiffness on a log scale, 0 = plush toy (1 kPa), 1 = steel (200 GPa).',
    'Mass from the product where the name or product says it (e.g. "12 fl oz"), else typical for the product, else material × volume; hollow parts as thin walls. Centre of mass and spin resistance (inertia) from the filled shape with each part\'s density. Contact shape: convex pieces that keep cups and bowls open, each with its part\'s friction. Rest test: every object dropped on a floor in MuJoCo for 2 s. In the current TacSeek scene the hand\'s own contact values decide finger contacts, so these object values act only after a scene change.',
  ];

  function table(h, S, gso, its, open) {
    const head = h('tr', '', h('th', 'gso-pic', 'Picture'));
    const body = h('tbody'), rowOf = new Map();
    for (const it of its) {
      const pic = h('button', 'gso-img');
      pic.type = 'button';
      pic.setAttribute('aria-label', `${it.label}: larger views`);
      pic.dataset.bg = root.TF.gso.spriteStyle(gso, 'threequarter', it.o.image);
      root.TF.gso.lazy.observe(pic);
      pic.onclick = () => open(it.o);
      const tr = h('tr', '', h('td', 'gso-pic', pic));
      tr.dataset.name = it.name;
      for (const [key, , cell] of S.COLUMNS) {
        const v = cell(it), td = h('td', v ? `c-${key}` : `c-${key} na`);
        if (!v) td.append('n/a');
        else {
          if (v.bar) td.append(root.TF.gsoPhys.rigidityBar(h, gso.physics, ...v.bar), ' ');
          td.append(v.text);
          if (v.small) td.append(h('small', '', v.small));
        }
        if (key === 'fits') td.className += it.sizeProblems.length ? ' fit-no' : ' fit-yes';
        tr.append(td);
      }
      rowOf.set(it.name, tr);
    }
    return { head, body, rowOf };
  }

  function render(container, data) {
    const gso = data.gso, S = root.TF.gsoSet, PH = root.TF.gsoPhys;
    if (!gso || !gso.dataset) return;
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const its = S.items(gso), n = its.length;
    const sec = h('section', 'gso gss');
    sec.id = 'gso-dataset';
    container.append(sec);
    const dialog = h('dialog', 'gso-dialog');
    dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });
    const open = (o) => {
      const close = h('button', '', 'Close');
      close.type = 'button';
      close.onclick = () => dialog.close();
      dialog.replaceChildren(...root.TF.gso.bigViews(gso, o, h, close));
      dialog.showModal();
    };
    const notes = h('dl', 'kv');
    for (const [k, v] of S.summary(gso, data.gallery)) notes.append(h('dt', '', k), h('dd', '', v));

    // filters shared by the table and the cards
    const state = { text: '', group: '', attentionOnly: false };
    let sort = { key: 'name', dir: 1 };
    const search = h('input');
    Object.assign(search, { type: 'search', placeholder: 'Search name or note', ariaLabel: 'Search the dataset' });
    const groupSel = h('select');
    groupSel.setAttribute('aria-label', 'Heading');
    groupSel.append(new root.Option(`All headings (${n})`, ''),
      ...S.GROUPS.map(([k, label]) => new root.Option(`${label} (${its.filter((it) => it.group === k).length})`, k)));
    const box = h('input');
    box.type = 'checkbox';
    const shown = h('span', 'objcount');
    const bar = h('div', 'objfilters gso-bar', search, groupSel, h('label', '', box, ' only objects that need attention'), shown);

    const T = table(h, S, gso, its, open);
    for (const [key, label] of S.COLUMNS) {
      const th = h('th', '', h('button', 'gso-sort', label));
      th.dataset.key = key;
      th.firstChild.onclick = () => { sort = { key, dir: sort.key === key ? -sort.dir : 1 }; paint(); };
      T.head.append(th);
    }

    // cards under the four headings, alphabetical inside a heading
    const cards = new Map(its.map((it) => [it.name, PH.card(h, gso, it, S.extraTags(it), open)]));
    const groups = S.GROUPS.map(([key, label, text]) => {
      const head = h('h3', ''), empty = h('p', 'muted', 'No object under this heading passes the filter.');
      const mine = its.filter((it) => it.group === key).sort((a, b) => a.label.localeCompare(b.label));
      const el = h('section', 'objsection gss-group', head, h('p', 'muted', text), empty, h('div', 'gph-grid', ...mine.map((it) => cards.get(it.name).el)));
      el.id = `gss-group-${key}`;
      return { key, label, head, empty, mine, el };
    });
    const all = PH.colourSwitch(h, 'Colour the points of every card by: ', (how) => { for (const c of cards.values()) c.setHow(how); });
    all.set('colour');

    function paint() {
      const rows = S.visible(gso, state, sort, its), keep = new Set(rows.map((it) => it.name));
      T.body.replaceChildren(...rows.map((it) => T.rowOf.get(it.name)));
      for (const [name, c] of cards) c.el.hidden = !keep.has(name);
      for (const g of groups) {
        const k = g.mine.filter((it) => keep.has(it.name)).length;
        g.head.textContent = `${g.label} (${k === g.mine.length ? k : `${k} of ${g.mine.length} shown`})`;
        g.empty.hidden = k > 0;
      }
      shown.textContent = `${fmt(rows.length)} of ${fmt(n)} shown`;
      for (const th of T.head.querySelectorAll('th[data-key]')) {
        th.setAttribute('aria-sort', th.dataset.key === sort.key ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none');
      }
    }
    search.oninput = () => { state.text = search.value; paint(); };
    groupSel.onchange = () => { state.group = groupSel.value; paint(); };
    box.onchange = () => { state.attentionOnly = box.checked; paint(); };

    const P = gso.physics, h3 = (id, text) => { const e = h('h3', 'gss-h', text); e.id = id; return e; };
    sec.append(h('h2', '', `GSO dataset: ${fmt(n)} objects`),
      h('p', 'objsummary', `The next object set for TacSeek, chosen from Google Scanned Objects (${gso.dataset.source}); not in the simulation yet. Name: our plain name, the dataset's name below it. Flags and notes come from looking at each object's pictures (an AI model, not the dataset).`),
      h3('gss-summary', 'Summary'), h('div', 'panel', notes),
      ...(P ? [h('details', 'gph-method', h('summary', '', 'How the physical values were estimated'), ...METHOD.map((t) => h('p', '', t))),
        PH.legend(h, P), PH.materialTable(h, P)] : []),
      h3('gss-table', `All ${fmt(n)} at a glance`),
      h('p', 'muted', 'Click a header to sort, a picture for three larger views. n/a: not given or not estimated. The filters act on this table and on the cards below.'),
      bar, h('div', 'gso-scroll', h('table', 'gso-table gss-table', h('thead', '', T.head), T.body)),
      h3('gss-cards', 'One card per object'), h('p', 'muted', S.PRECEDENCE), all.el, ...groups.map((g) => g.el), dialog);
    paint();
    return { groups: groups.map((g) => [g.key, g.label, g.mine.length]) };
  }

  const api = { render };
  root.TF = root.TF || {};
  root.TF.gsoSetView = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
