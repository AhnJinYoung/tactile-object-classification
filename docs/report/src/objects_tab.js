// Objects tab layout: a short overview of the object sets and a sub-navigation that stays on screen while scrolling,
// then the YCB objects (gallery.js), the GSO dataset of 67 objects (gso_set_view.js) and, collapsed under "How the 67
// were chosen", the working material: the table of all Google Scanned Objects (gso.js) and the types and shape groups
// with their edit controls (gso_groups.js). Called once by app.js.
(function (root) {
  'use strict';
  const fmt = (x) => Number(x).toLocaleString('en-US');

  // [label, text] lines of the overview, from the data (missing parts left out).
  function overview(data) {
    const g = data.gallery, gso = data.gso, D = gso && gso.dataset, out = [];
    if (g) {
      const train = g.objects.filter((o) => o.split === 'train').length, held = g.objects.filter((o) => o.split === 'heldout').length;
      out.push(['YCB objects', `${train + held} objects in the simulation now (${train} for training, ${held} held out for zero-shot tests), chosen from the ${g.objects.length} objects of the YCB scans.`]);
    }
    if (D) {
      const hand = D.rows.filter((r) => r.origin === 'added by hand').length;
      out.push(['GSO dataset', `${D.rows.length} Google Scanned Objects chosen by the user on 2026-12-08 as the next set; not in the simulation yet. Their physical values are our estimates; the dataset gives none.`]);
      out.push(['How they were chosen', `from the full list of ${fmt(gso.objects.length)} Google Scanned Objects: we gave every object a type (shoe, mug, bottle, ...), proposed one object per type (one that fits our hand where the type has one), and the user kept these ${D.rows.length - hand} and added ${hand} by hand.`]);
    } else if (gso) {
      out.push(['Google Scanned Objects', `${fmt(gso.objects.length)} scanned household objects, candidates for a new set.`]);
    }
    return out;
  }

  function render(container, data) {
    const doc = root.document, T = root.TF;
    const h = (tag, cls, ...kids) => { const e = doc.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const slot = (tag, id, cls = '') => { const e = h(tag, cls); e.id = id; return e; };
    const ycb = slot('div', 'objects-ycb'), set = slot('div', 'objects-gso67');
    const chosen = slot('details', 'objects-chosen', 'objchosen'), inner = h('div', '');
    chosen.append(h('summary', '', h('b', '', 'How the 67 were chosen'),
      ' · the full Google Scanned Objects table and the objects by type and shape, with the edit controls (click to open)'), inner);
    const notes = h('dl', 'kv');
    for (const [k, v] of overview(data)) notes.append(h('dt', '', k), h('dd', '', v));
    const nav = h('nav', 'objnav');
    nav.setAttribute('aria-label', 'Object sets');
    const go = (label, target, before) => {
      const b = h('button', 'linkish', label);
      b.type = 'button';
      b.onclick = () => { if (before) before(); const el = typeof target === 'string' ? doc.getElementById(target) : target; if (el) el.scrollIntoView({ behavior: 'smooth' }); };
      return b;
    };
    container.replaceChildren(h('h2', '', 'Objects'), h('div', 'panel objoverview', notes), nav, ycb, set, chosen);
    T.gallery.render(ycb, data);
    T.gsoSetView.render(set, data);
    T.gso.render(inner, data);
    T.gsoGroups.render(inner, data);

    const D = data.gso && data.gso.dataset, n = D ? D.rows.length : 0;
    const links = [go('YCB objects', ycb)];
    if (D) {
      links.push(' · ', go(`GSO dataset (${n})`, 'gso-dataset'), h('span', 'objnav-sub', ' ( ', go('summary', 'gss-summary'), ' · ',
        go('table', 'gss-table'), ' · ', go('cards', 'gss-cards'), ' )'));
    }
    if (data.gso) {
      const opener = () => { chosen.open = true; };
      links.push(' · ', go('How the 67 were chosen', chosen, opener), h('span', 'objnav-sub', ' ( ',
        go(`all ${fmt(data.gso.objects.length)}`, 'gso', opener), ' · ', go('by type and shape', 'gso-types', opener), ' )'));
    }
    nav.append(h('span', 'muted', 'Jump to: '), ...links);
  }

  const api = { overview, render };
  root.TF = root.TF || {};
  root.TF.objectsTab = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
