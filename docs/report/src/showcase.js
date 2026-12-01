// Showcase block of a version's report (Reports tab), from tacfind/report/showcase.py: summary, per-object outcome
// table (worst first within each split), contact sheets, cluttered scenes, and the per-object clips. One shared player
// loads a clip only when its tile is chosen, so the page stays light; tiles are buttons with a small poster image.
(function (root) {
  'use strict';
  const doc = root.document;

  function h(tag, attrs, ...kids) {
    const e = doc.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k);
    return e;
  }
  const fix = (v, d) => (v === null || v === undefined ? 'n/a' : Number(v).toFixed(d));
  const name = (s) => s.replace(/_/g, ' ');
  const lifts = (o) => `${o.successes}/${o.attempts}`;

  /** Peak pad force cell text: over the limit gets a text marker as well as the colour. */
  function forceText(force, limit) {
    if (force === null || force === undefined) return 'n/a';
    return force > limit ? `${force.toFixed(1)} ▲ over ${limit} N` : force.toFixed(1);
  }

  function table(sc) {
    const head = h('tr', {}, ['object', 'split', 'lifts', 'median time to lift (s)', 'peak pad force (N)',
      'deepest contact (mm)'].map((c) => h('th', { scope: 'col' }, c)));
    const rows = sc.objects.map((o) => h('tr', {}, h('td', {}, name(o.object)), h('td', {}, o.split),
      h('td', {}, lifts(o)), h('td', {}, fix(o.time, 2)),
      h('td', { class: o.force > sc.forceLimit ? 'over' : '' }, forceText(o.force, sc.forceLimit)),
      h('td', {}, fix(o.depth, 1))));
    return h('div', { class: 'scroll-x sc-table' }, h('table', {}, h('thead', {}, head), h('tbody', {}, rows)));
  }

  function gallery(sc) {
    const video = h('video', { id: 'showcase-player', controls: '', loop: '', muted: '', playsinline: '', preload: 'none' });
    const caption = h('figcaption', { 'aria-live': 'polite' }, 'Choose an object below to load its clip.');
    const tiles = [];
    const show = (o, play) => {
      video.src = o.clip;
      if (o.poster) video.poster = o.poster; else video.removeAttribute('poster');
      caption.textContent = `${name(o.object)} (${o.split}): ${lifts(o)} lifts; this clip: ${(o.outcome || 'n/a').toLowerCase()}.`;
      for (const t of tiles) t.setAttribute('aria-pressed', String(t.dataset.clip === o.clip));
      if (play) video.play().catch(() => {});
    };
    const groups = sc.groups.map((g) => h('div', {}, h('h5', {}, g.title), h('div', { class: 'sc-tiles' },
      g.objects.map((o) => {
        const t = h('button', { type: 'button', class: 'sc-tile', 'data-clip': o.clip, 'aria-pressed': 'false',
          onclick: () => show(o, true) }, o.poster ? h('img', { src: o.poster, alt: '', loading: 'lazy' }) : null,
        h('span', {}, `${name(o.object)} · ${lifts(o)}`));
        tiles.push(t);
        return t;
      }))));
    const first = sc.groups[0] && sc.groups[0].objects[0];
    if (first) show(first, false);  // preload="none": nothing is downloaded until play
    return [h('figure', { class: 'plot-video sc-player' }, video, caption), ...groups];
  }

  function render(sc) {
    const parts = [h('h4', {}, 'Showcase'), ...sc.summary.map((l) => h('p', {}, l)), table(sc),
      h('p', { class: 'muted' }, `Real pad sensor range: 30 N; the hand's maximum load: ${sc.forceLimit} N. `
        + `Peak pad forces above ${sc.forceLimit} N are marked ▲.`)];
    for (const s of sc.sheets) {
      parts.push(h('h5', {}, `Contact sheet: ${s.title.toLowerCase()}`), h('figure', { class: 'plot' },
        h('img', { src: s.src, alt: `Contact sheet of the hand view at the lift, ${s.title.toLowerCase()}`, loading: 'lazy' })));
    }
    if (sc.clutter.length) {
      parts.push(h('h5', {}, 'Cluttered scenes'), h('div', { class: 'videos' }, sc.clutter.map((c) => h('figure', {},
        h('video', { src: c.clip, poster: c.poster || '', controls: '', muted: '', playsinline: '', preload: 'none' }),
        h('figcaption', {}, c.title)))));
    }
    if (sc.groups.length) parts.push(h('h5', {}, 'Per-object clips'), ...gallery(sc));
    return h('section', { class: 'showcase', 'aria-label': 'Showcase' }, parts);
  }

  root.TF = root.TF || {};
  root.TF.showcase = { render, forceText };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.showcase;
})(typeof window !== 'undefined' ? window : globalThis);
