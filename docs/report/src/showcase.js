// Showcase block of a version's report (Reports tab), from tacfind/report/showcase.py: summary, per-object outcome
// table (worst first within each split), contact sheets, and the clips (cluttered scenes, training, zero-shot, failed
// attempts). One shared player loads a clip only when its tile is chosen, so the page stays light; tiles are buttons
// whose picture is a cell of one poster sprite per group. A group's clips may be joined into one file: a tile then
// plays its time span of it (`start` / `end` s) and loops within it.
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

  /** Source of tile `t`: its clip, or its time span of the group's joined clip (a media fragment). */
  const clipSrc = (t) => (t.end === undefined ? t.clip : `${t.clip}#t=${t.start},${t.end}`);

  function gallery(sc) {
    let span = null;  // {start, end} s of the chosen tile in a joined clip; the browser pauses at its end
    const replay = () => {
      if (span && video.currentTime >= span.end - 0.2) {
        video.currentTime = span.start;
        video.play().catch(() => {});
      }
    };
    const video = h('video', { id: 'showcase-player', controls: '', loop: '', muted: '', playsinline: '', preload: 'none',
      onpause: replay, ontimeupdate: replay });
    const caption = h('figcaption', { 'aria-live': 'polite' }, 'Choose an object below to load its clip.');
    const tiles = [];
    const show = (t, play) => {
      video.src = clipSrc(t);
      span = t.end === undefined ? null : { start: t.start, end: t.end };
      caption.textContent = t.caption;
      for (const b of tiles) b.setAttribute('aria-pressed', String(b.dataset.clip === clipSrc(t)));
      if (play) video.play().catch(() => {});
    };
    const groups = sc.groups.map((g) => h('div', {}, h('h5', {}, g.title), h('div', { class: 'sc-tiles' },
      g.tiles.map((t, i) => {
        const pic = g.sprite ? h('span', { class: 'sc-thumb', style: thumbStyle(g.sprite, i) }) : null;
        const b = h('button', { type: 'button', class: 'sc-tile', 'data-clip': clipSrc(t), 'aria-pressed': 'false',
          onclick: () => show(t, true) }, pic, h('span', {}, t.label));
        tiles.push(b);
        return b;
      }))));
    const first = sc.groups[0] && sc.groups[0].tiles[0];
    if (first) show(first, false);  // preload="none": nothing is downloaded until play
    return [h('figure', { class: 'plot-video sc-player' }, video, caption), ...groups];
  }

  /** CSS of tile `i`'s picture: its cell of the group's poster sprite (one image per group, not one per clip). */
  function thumbStyle(sp, i) {
    const col = i % sp.cols, row = Math.floor(i / sp.cols);
    const pos = (k, n) => (n > 1 ? (100 * k) / (n - 1) : 0);
    return `background-image:url("${sp.src}");background-size:${sp.cols * 100}% ${sp.rows * 100}%;`
      + `background-position:${pos(col, sp.cols)}% ${pos(row, sp.rows)}%;aspect-ratio:${sp.w} / ${sp.h}`;
  }

  const clips = (sc) => (sc.groups.length ? [h('h5', {}, 'Clips (choose one to play it)'), ...gallery(sc)] : []);

  /** The block; `withClips` false when the report shows the clips elsewhere (`clips`). */
  function render(sc, withClips = true) {
    const parts = [h('h4', {}, 'Showcase'), ...sc.summary.map((l) => h('p', {}, l)), table(sc),
      h('p', { class: 'muted' }, `Real pad sensor range: 30 N; the hand's maximum load: ${sc.forceLimit} N. `
        + `Peak pad forces above ${sc.forceLimit} N are marked ▲.`)];
    if (sc.reel) {
      parts.push(h('h5', {}, 'All clips in one video'),
        h('p', { class: 'muted' }, 'Every training object, then every zero-shot object, then the failure cases.'),
        h('video', { src: sc.reel, controls: '', preload: 'none', playsinline: '', class: 'reel',
          style: 'width:100%', 'aria-label': 'All showcase clips joined into one video' }));
    }
    for (const s of sc.sheets) {
      parts.push(h('h5', {}, `Contact sheet: ${s.title.toLowerCase()}`), h('figure', { class: 'plot' },
        h('img', { src: s.src, alt: `Contact sheet of the hand view at the lift, ${s.title.toLowerCase()}`, loading: 'lazy' })));
    }
    if (withClips) parts.push(...clips(sc));
    return h('section', { class: 'showcase', 'aria-label': 'Showcase' }, parts);
  }

  root.TF = root.TF || {};
  root.TF.showcase = { render, clips, forceText, thumbStyle, clipSrc };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.showcase;
})(typeof window !== 'undefined' ? window : globalThis);
