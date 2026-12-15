// Story block of a version report (tacfind/report/story.py): a visual summary at the top of the version, built from
// the run's files and saved diagnostics. Each section: a heading, a figure, a video and / or a measured table, the brief
// caption of docs/report/notes.yaml; the first section also lists the open decisions.
(function (root) {
  'use strict';

  function table(t, h) {
    return h('div', { class: 'scroll-x' }, h('table', {},
      h('thead', {}, h('tr', {}, t.head.map((c) => h('th', {}, c)))),
      h('tbody', {}, t.rows.map((r) => h('tr', {}, r.map((c) => h('td', {}, String(c))))))));
  }

  /** Nodes of the story block: [heading, (caption | figure | video | table)..., decisions] per section. */
  function render(story, h, plot) {
    const out = [];
    story.sections.forEach((s, i) => {
      out.push(h(s.level === 3 ? 'h3' : 'h4', {}, s.heading));
      if (s.caption) out.push(h('p', {}, s.caption));
      if (s.figure) out.push(plot(s.figure, s.heading));
      if (s.video) {
        out.push(h('figure', { class: 'plot-video' }, h('video', { src: s.video, controls: '', muted: '',
          playsinline: '', preload: 'metadata', 'aria-label': s.heading })));
      }
      if (s.table) out.push(table(s.table, h));
      if (i === 0 && story.decisions && story.decisions.length) {
        out.push(h('h4', {}, 'Open decisions'), h('ol', {}, story.decisions.map((d) => h('li', {}, d))));
      }
    });
    return out;
  }

  root.TF = root.TF || {};
  root.TF.story = { render, table };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.story;
})(typeof window !== 'undefined' ? window : globalThis);
