// Evaluation block of a version's report (Reports tab), from tacfind/report/evaluation.py: right under the version's
// summary, a headline table of the key numbers (ours bold, the control version small next to them), then detail
// sections collapsed by default, the definitions collapsed at the end, and the evaluation clips in one shared player
// that loads a clip only when it is chosen. Numbers are formatted in Python; a cell is a string or
// {v, b: key number, sub: small muted text, title: tooltip with the counts}.
(function (root) {
  'use strict';

  function cell(c, h) {
    if (typeof c === 'string') return h('td', {}, c);
    const attrs = c.title ? { title: c.title } : {};
    return h('td', attrs, c.b ? h('strong', {}, c.v) : c.v, c.sub ? h('span', { class: 'ev-sub' }, c.sub) : null);
  }

  /** One table {title, caption, head, rows: [{head, cells}]} with caption, column and row headers. */
  function table(t, h, cls = '') {
    const head = h('tr', {}, h('td', {}), t.head.map((c) => h('th', { scope: 'col' }, c)));
    const rows = t.rows.map((r) => h('tr', {}, h('th', { scope: 'row' }, r.head), r.cells.map((c) => cell(c, h))));
    const caption = h('caption', {}, t.title ? h('strong', {}, t.title) : null, t.caption);
    return h('div', { class: `scroll-x ev-table ${cls}`.trim() },
      h('table', {}, caption, h('thead', {}, head), h('tbody', {}, rows)));
  }

  /** A collapsed detail section {title, note, tables, open}. */
  function section(s, h) {
    return h('details', s.open ? { class: 'ev-section', open: '' } : { class: 'ev-section' },
      h('summary', {}, s.title), s.note ? h('p', { class: 'ev-note' }, s.note) : null,
      s.tables.map((t) => table(t, h)));
  }

  function definitions(defs, h) {
    return h('details', { class: 'ev-section' }, h('summary', {}, 'Definitions'),
      h('dl', { class: 'ev-defs' }, defs.flatMap(([term, text]) => [h('dt', {}, term), h('dd', {}, text)])));
  }

  /** Setting badge {k, v, tone}: the text names the state, the tone only colours it. */
  const badge = (b, h) => h('span', { class: `ev-badge ev-${b.tone}` }, h('span', { class: 'ev-badge-k' }, b.k), b.v);

  /** Settings of the clip on show: badges (version, objects, target, outcome) and a one-row table of facts. */
  function settings(c, h) {
    return [h('div', { class: 'ev-badges' }, c.badges.map((b) => badge(b, h))),
      h('div', { class: 'scroll-x' }, h('table', { class: 'ev-facts' },
        h('caption', { class: 'sr-only' }, 'Clip settings'),
        h('thead', {}, h('tr', {}, c.facts.map(([k]) => h('th', { scope: 'col' }, k)))),
        h('tbody', {}, h('tr', {}, c.facts.map(([, v]) => h('td', {}, v))))))];
  }

  /** Shared player and one button per clip; nothing is downloaded until a clip is played. */
  function clips(list, h, preload) {
    const video = h('video', { id: 'eval-player', controls: '', muted: '', playsinline: '', preload });
    const caption = h('figcaption', { 'aria-live': 'polite' });
    const buttons = [];
    const show = (c, play) => {
      video.setAttribute('src', c.src);
      caption.replaceChildren(...settings(c, h));
      for (const b of buttons) b.setAttribute('aria-pressed', String(b.getAttribute('data-clip') === c.src));
      if (play && video.play) video.play().catch(() => {});
    };
    const outcome = (c) => c.badges.find((b) => b.k === 'Outcome');
    const items = list.map((c) => {
      const b = h('button', { type: 'button', class: 'sc-tile', 'data-clip': c.src, 'aria-pressed': 'false',
        title: c.title || '', onclick: () => show(c, true) }, h('strong', {}, c.label), badge(outcome(c), h));
      buttons.push(b);
      return b;
    });
    if (list.length) show(list[0], false);
    return [h('figure', { class: 'plot-video sc-player' }, video, caption),
      h('div', { class: 'sc-tiles ev-clips' }, items)];
  }

  /** The clip block: heading, shared player and buttons; [] without clips. */
  function episodes(ev, h, preload = 'none') {
    return ev.clips.length ? [h('h5', {}, 'Episodes (real speed; overview, side, hand)'), ...clips(ev.clips, h, preload)] : [];
  }

  /** The whole block; `withClips` false when the report shows the clips elsewhere (`episodes`). */
  function render(ev, h, withClips = true) {
    const parts = [h('h4', {}, 'Evaluation (measured)')];
    if (ev.headline) parts.push(table(ev.headline, h, 'ev-headline'));
    if (ev.note) parts.push(h('p', { class: 'ev-note' }, ev.note));
    parts.push(...ev.sections.map((s) => section(s, h)));
    if (ev.definitions && ev.definitions.length) parts.push(definitions(ev.definitions, h));
    if (withClips) parts.push(...episodes(ev, h));
    return h('section', { class: 'evaluation', 'aria-label': 'Evaluation' }, parts);
  }

  root.TF = root.TF || {};
  root.TF.evaluation = { render, table, episodes };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.evaluation;
})(typeof window !== 'undefined' ? window : globalThis);
