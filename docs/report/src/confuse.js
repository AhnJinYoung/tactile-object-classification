// Confusable objects of a version's report (Reports tab, under the failure cases), from
// tacfind/report/confuse_block.py: measured headline sentences, the operating-point and confidence figures on top,
// and collapsed below them the top confusable pairs, the closed-loop gate runs and the pair figures.
(function (root) {
  'use strict';

  /** A table from {head, rows} (strings, formatted in Python). */
  function table(t, h) {
    return h('div', { class: 'scroll-x' }, h('table', {},
      h('thead', {}, h('tr', {}, t.head.map((c) => h('th', { scope: 'col' }, c)))),
      h('tbody', {}, t.rows.map((r) => h('tr', {}, r.map((c) => h('td', {}, c)))))));
  }

  function render(c, h, plot) {
    const out = [h('h4', {}, 'Confusable objects and the pick operating point (measured)'),
      h('ul', {}, c.headline.map((s) => h('li', {}, s))),
      ...c.top.map((f) => plot(f.src, f.caption, f.caption))];
    if (c.notes && c.notes.length) {
      out.push(h('p', { class: 'muted' }, 'Interpretation (not measured):'),
        h('ul', {}, c.notes.map((s) => h('li', {}, s))));
    }
    const more = [h('summary', {}, 'Details: top confusable pairs, closed-loop gate, pair figures')];
    more.push(h('p', { class: 'note' }, `Felt shape = the CoACD collision hulls the fingertips touch; distances are `
      + `Chamfer distances after the best rigid alignment. A pair is "same felt shape" below `
      + `${c.settings.delta_mm} mm; "separable by touch" when the best probe head confuses it in at most `
      + `${c.settings.probe_ok} of its 1.5 s windows.`));
    if (c.tables.pairs.rows.length) more.push(h('h4', {}, 'Top confusable pairs'), table(c.tables.pairs, h));
    if (c.tables.loop.rows.length) {
      more.push(h('h4', {}, 'Closed-loop pick gate (frozen v15, the hold timer restarts below tau)'),
        table(c.tables.loop, h));
    }
    more.push(...c.detail.map((f) => plot(f.src, f.caption, f.caption)));
    out.push(h('details', {}, more));
    return out;
  }

  root.TF = root.TF || {};
  root.TF.confuse = { render, table };
  if (typeof module !== 'undefined') module.exports = root.TF.confuse;
})(typeof window !== 'undefined' ? window : globalThis);
