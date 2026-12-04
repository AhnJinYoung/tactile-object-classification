// Failure cases of a version's report (Reports tab, at the very bottom), from tacfind/report/failure_block.py: a
// funnel of the target-present episodes (all -> target touched -> target lifted -> target kept) with each drop split
// by failure class, the class table, failure rates by scene size and target size, one card per class (numbers, one
// chart of what sets it apart from the successes, most affected objects, two clips) and the interpretations.
// Numbers are formatted in Python; charts are drawn here as SVG from the JSON. Class colours: fixed order --s1...
(function (root) {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const COLOR = { A: 's1', B: 's2', C: 's3', D: 's4', E: 's5', F: 's7' };
  const fill = (c) => (COLOR[c] ? `var(--${COLOR[c]})` : 'var(--plan)');
  const pct = (x) => `${(100 * x).toFixed(x < 0.01 && x > 0 ? 1 : 0)} %`;

  /** SVG element (falls back to `h` without a DOM, for tests). */
  function s(h, tag, attrs, ...kids) {
    if (!root.document) return h(tag, attrs, ...kids);
    const e = root.document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k);
    return e;
  }
  const tip = (h, text) => s(h, 'title', {}, text);

  /** Funnel of one split: a bar per stage (share of all target-present episodes), and right of it the episodes lost
   *  at that stage, one segment per class (letter label when wide enough; tooltip with the count). */
  function funnel(f, h) {
    const W = 420, L = 112, R = 10, row = 30, H = row * f.stages.length + 8, X = (v) => L + v * (W - L - R);
    const kids = [];
    f.stages.forEach((st, i) => {
      const y = 4 + i * row;
      kids.push(s(h, 'text', { x: L - 6, y: y + 13, 'text-anchor': 'end', class: 'fc-lab' }, st.label),
        s(h, 'text', { x: L - 6, y: y + 24, 'text-anchor': 'end', class: 'fc-sub' }, pct(st.share)),
        s(h, 'rect', { x: L, y, width: Math.max(X(st.share) - L, 1), height: 20, rx: 3, class: 'fc-stage' },
          tip(h, `${st.label}: ${st.k.toLocaleString('en')} of ${f.n.toLocaleString('en')} (${pct(st.share)})`)));
      let x = X(st.share) + 2;
      for (const d of (f.drops[i] || [])) {
        const w = X(d.share) - L;
        if (w <= 0) continue;
        kids.push(s(h, 'rect', { x, y, width: Math.max(w - 2, 0.5), height: 20, rx: 2, style: `fill:${fill(d.cls)}` },
          tip(h, `${d.cls} ${d.name}: ${d.k.toLocaleString('en')} episodes (${pct(d.share)})`)));
        if (w > 22) kids.push(s(h, 'text', { x: x + w / 2 - 1, y: y + 14, 'text-anchor': 'middle', class: 'fc-in' }, d.cls));
        x += w;
      }
    });
    return h('figure', { class: 'fc-funnel' }, h('figcaption', {}, h('strong', {}, f.split), ` (${f.n.toLocaleString('en')} episodes)`),
      s(h, 'svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${f.split}: ${f.stages.map((st) => `${st.label} ${pct(st.share)}`).join(', ')}` }, kids));
  }

  /** Stacked bars: per bin the share of episodes of each class (bottom A ... top E), 2 px gaps; n under each bar. */
  function stacked(c, h) {
    const W = 260, H = 150, m = { l: 34, r: 6, t: 8, b: 34 }, bw = (W - m.l - m.r) / c.labels.length;
    const top = Math.max(0.05, ...c.labels.map((_, i) => c.series.reduce((a, se) => a + se.values[i], 0)));
    const Y = (v) => H - m.b - (v / top) * (H - m.t - m.b), kids = [];
    for (const v of [0, top / 2, top]) {
      kids.push(s(h, 'line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'grid' }),
        s(h, 'text', { x: m.l - 4, y: Y(v) + 3, 'text-anchor': 'end', class: 'axis' }, v.toFixed(2)));
    }
    c.labels.forEach((lab, i) => {
      let acc = 0;
      const x = m.l + i * bw + 3;
      for (const se of c.series) {
        const v = se.values[i];
        if (v > 0) {
          kids.push(s(h, 'rect', { x, y: Y(acc + v) + 1, width: bw - 6, height: Math.max(Y(acc) - Y(acc + v) - 2, 0.5),
            style: `fill:${fill(se.cls)}` }, tip(h, `${c.x_label} ${lab}, class ${se.cls}: ${pct(v)} of ${c.n[i]}`)));
        }
        acc += v;
      }
      kids.push(s(h, 'text', { x: x + (bw - 6) / 2, y: H - m.b + 12, 'text-anchor': 'middle', class: 'axis' }, lab),
        s(h, 'text', { x: x + (bw - 6) / 2, y: H - m.b + 22, 'text-anchor': 'middle', class: 'fc-sub' }, `n ${c.n[i]}`));
    });
    kids.push(s(h, 'text', { x: (W + m.l) / 2, y: H - 2, 'text-anchor': 'middle', class: 'axis' }, c.x_label));
    return h('figure', { class: 'chart fc-small' }, h('figcaption', {}, h('strong', {}, c.title)),
      s(h, 'svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${c.title}: failure share per ${c.x_label}` }, kids));
  }

  /** Grouped bars: the share per bin of each group (the class against the successes), median in the legend. */
  function grouped(c, h) {
    const W = 300, H = 150, m = { l: 34, r: 6, t: 8, b: 30 }, nb = c.labels.length, ng = c.groups.length;
    const bw = (W - m.l - m.r) / nb, gw = (bw - 6) / ng;
    const top = Math.max(0.05, ...c.groups.flatMap((g) => g.share));
    const Y = (v) => H - m.b - (v / top) * (H - m.t - m.b), kids = [];
    for (const v of [0, top / 2, top]) {
      kids.push(s(h, 'line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'grid' }),
        s(h, 'text', { x: m.l - 4, y: Y(v) + 3, 'text-anchor': 'end', class: 'axis' }, v.toFixed(2)));
    }
    c.labels.forEach((lab, i) => {
      c.groups.forEach((g, j) => {
        const v = g.share[i], x = m.l + i * bw + 3 + j * gw;
        if (v > 0) {
          kids.push(s(h, 'rect', { x: x + 1, y: Y(v), width: Math.max(gw - 2, 1), height: Y(0) - Y(v), rx: 1.5,
            style: `fill:${fill(g.cls)}` }, tip(h, `${g.name}, ${c.x_label} ${lab}: ${pct(v)} of ${g.n}`)));
        }
      });
      if (nb <= 8 || i % 2 === 0) {
        kids.push(s(h, 'text', { x: m.l + i * bw + bw / 2, y: H - m.b + 12, 'text-anchor': 'middle', class: 'axis' }, lab));
      }
    });
    kids.push(s(h, 'text', { x: (W + m.l) / 2, y: H - 2, 'text-anchor': 'middle', class: 'axis' }, c.x_label));
    const legend = h('ul', { class: 'fc-legend' }, c.groups.map((g) => h('li', {},
      h('span', { class: 'fc-key', style: `background:${fill(g.cls)}` }), `${g.name} (n ${g.n}${g.median ? `, median ${g.median}` : ''})`)));
    return h('figure', { class: 'chart fc-chart' }, h('figcaption', {}, h('strong', {}, c.title)),
      s(h, 'svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${c.title}: ${c.groups.map((g) => `${g.name} median ${g.median}`).join('; ')}` }, kids),
      legend);
  }

  const badge = (b, h) => h('span', { class: `ev-badge ev-${b.tone}` }, h('span', { class: 'ev-badge-k' }, b.k), b.v);

  /** One clip with its settings strip (the Evaluation block's badge and facts styles). */
  function clip(c, h) {
    return h('figure', { class: 'plot-video fc-clip' },
      h('video', { src: c.src, controls: '', muted: '', playsinline: '', preload: 'none', 'aria-label': c.label }),
      h('figcaption', {}, h('div', { class: 'ev-badges' }, c.badges.map((b) => badge(b, h))),
        h('div', { class: 'scroll-x' }, h('table', { class: 'ev-facts' }, h('caption', { class: 'sr-only' }, 'Clip settings'),
          h('thead', {}, h('tr', {}, c.facts.map(([k]) => h('th', { scope: 'col' }, k)))),
          h('tbody', {}, h('tr', {}, c.facts.map(([, v]) => h('td', {}, v)))))),
        h('p', { class: 'ev-note' }, c.why)));
  }

  function card(c, h) {
    const objs = c.objects.map((o) => h('div', { class: 'fc-objs' }, h('strong', {}, o.split), ': ',
      o.rows.map((r, i) => [i ? ', ' : '', h('span', { title: `${r.k} of ${r.n} episodes` }, `${r.object} ${r.rate}`)])));
    return h('article', { class: 'fc-card', id: `failure-${c.id}`, style: `--fc:${fill(c.id)}` },
      h('h5', {}, h('span', { class: 'fc-letter' }, c.id), ' ', c.name),
      h('p', {}, c.sentence),
      h('div', { class: 'fc-nums' }, c.numbers.map((n) => h('div', { class: 'fc-num', title: n.title || '' },
        h('span', { class: 'fc-big' }, n.v), h('span', { class: 'fc-sub' }, n.label)))),
      h('div', { class: 'fc-body' }, c.chart ? grouped(c.chart, h) : null,
        h('div', {}, h('p', { class: 'fc-head' }, c.objects_title), objs,
          c.facts && c.facts.length ? h('ul', { class: 'fc-facts' }, c.facts.map((t) => h('li', {}, t))) : null)),
      c.clips.length ? h('div', { class: 'fc-clips' }, c.clips.map((x) => clip(x, h))) : null);
  }

  /** Class colour key {cls, name} (identity is never colour alone: the bars carry the letters and tooltips). */
  const legend = (items, h) => h('ul', { class: 'fc-legend fc-inline' }, items.map((i) => h('li', {},
    h('span', { class: 'fc-key', style: `background:${fill(i.cls)}` }), `${i.cls} ${i.name}`)));

  function render(f, h) {
    const table = root.TF.evaluation.table;
    return h('section', { class: 'failures', 'aria-label': 'Failure cases' },
      h('h4', {}, 'Failure cases (measured)'), h('p', { class: 'ev-note' }, f.note),
      h('div', { class: 'fc-overview' }, h('div', { class: 'fc-funnels' }, f.funnel.map((x) => funnel(x, h)),
        legend(f.legend, h)), table(f.table, h, 'fc-table')),
      h('h5', {}, f.scene_title), legend(f.legend, h), h('div', { class: 'fc-grid' }, f.scene.map((c) => stacked(c, h))),
      f.classes.map((c) => card(c, h)),
      h('h5', {}, 'What this suggests (interpretation, not measured)'),
      h('ul', { class: 'fc-suggests' }, f.suggests.map((t) => h('li', {}, t))),
      f.definitions.length ? h('details', { class: 'ev-section' }, h('summary', {}, 'How the classes and numbers are defined'),
        h('dl', { class: 'ev-defs' }, f.definitions.flatMap(([t, d]) => [h('dt', {}, t), h('dd', {}, d)]))) : null);
  }

  root.TF = root.TF || {};
  root.TF.failures = { render, funnel, stacked, grouped };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.failures;
})(typeof window !== 'undefined' ? window : globalThis);
