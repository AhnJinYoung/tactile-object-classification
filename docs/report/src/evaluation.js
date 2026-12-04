// Evaluation block of a version's report (Reports tab), from tacfind/report/evaluation.py: right under the version's
// summary, whatever evaluation tables the version has (each with a caption holding its definition; numbers are
// formatted in Python), then its evaluation clips in one shared player that loads a clip only when it is chosen.
(function (root) {
  'use strict';

  /** One generic table {title, caption, head, rows: [{head, cells}]}: caption, column and row headers. */
  function table(t, h) {
    const head = h('tr', {}, h('th', { scope: 'col' }, 'condition'), t.head.map((c) => h('th', { scope: 'col' }, c)));
    const rows = t.rows.map((r) => h('tr', {}, h('th', { scope: 'row' }, r.head), r.cells.map((c) => h('td', {}, c))));
    return h('div', { class: 'scroll-x ev-table' }, h('table', {},
      h('caption', {}, h('strong', {}, t.title), ' ', t.caption), h('thead', {}, head), h('tbody', {}, rows)));
  }

  /** Shared player and one button per clip; nothing is downloaded until a clip is played. */
  function clips(list, h) {
    const video = h('video', { id: 'eval-player', controls: '', muted: '', playsinline: '', preload: 'none' });
    const caption = h('figcaption', { 'aria-live': 'polite' }, '');
    const buttons = [];
    const show = (c, play) => {
      video.setAttribute('src', c.src);
      caption.textContent = `${c.label}. ${c.caption}`;
      for (const b of buttons) b.setAttribute('aria-pressed', String(b.getAttribute('data-clip') === c.src));
      if (play && video.play) video.play().catch(() => {});
    };
    const items = list.map((c) => {
      const b = h('button', { type: 'button', class: 'sc-tile', 'data-clip': c.src, 'aria-pressed': 'false',
        onclick: () => show(c, true) }, h('strong', {}, c.label), h('span', {}, c.caption));
      buttons.push(b);
      return b;
    });
    if (list.length) show(list[0], false);
    return [h('figure', { class: 'plot-video sc-player' }, video, caption),
      h('div', { class: 'sc-tiles ev-clips' }, items)];
  }

  function render(ev, h) {
    const parts = [h('h4', {}, 'Evaluation (measured)'), ...ev.intro.map((l) => h('p', {}, l)),
      ...ev.tables.map((t) => table(t, h))];
    if (ev.clips.length) {
      parts.push(h('h5', {}, 'Episodes (choose one to play it; real speed; three views: overview, side, hand)'),
        ...clips(ev.clips, h));
    }
    return h('section', { class: 'evaluation', 'aria-label': 'Evaluation' }, parts);
  }

  root.TF = root.TF || {};
  root.TF.evaluation = { render, table };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.evaluation;
})(typeof window !== 'undefined' ? window : globalThis);
