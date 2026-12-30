// Reports tab: the training-run versions (docs/report/runs.yaml + the fetched run files, tacfind/report/versions.py).
// One version's report picked in a dropdown, newest first and selected by default. The choice lives in the URL hash
// (#reports/v4), so a link can point at one version.
(function (root) {
  'use strict';
  const doc = root.document;
  const PILL = { running: 'st-running', invalid: 'st-failed', done: 'st-done' };
  const RETURN_NOTE = 'Line: rolling mean over a trailing window of logged iterations (window = max(3, logs / 20)); '
    + 'band: the smoothed standard deviation of episode returns. Return is logged only on iterations in which episodes ended.';

  function h(tag, attrs, ...kids) {
    const e = doc.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k);
    return e;
  }
  const msteps = (s) => (s ? `${(s / 1e6).toFixed(1)} M` : 'n/a');
  const pill = (s) => h('span', { class: `pill ${PILL[s] || 'st-unknown'}` }, s);

  /** Version named in a hash like "#reports/v4", else null. */
  function hashVersion(hash) {
    const m = /^#reports\/(.+)$/.exec(hash || '');
    return m ? decodeURIComponent(m[1]) : null;
  }

  /** The version to show: the one the hash names when it exists, else the newest (the list is newest first). */
  function pick(versions, wanted) {
    return versions.find((v) => v.version === wanted) || versions[0] || null;
  }

  function plot(src, title, caption) {
    return h('figure', { class: 'plot' }, h('img', { src, alt: title, loading: 'lazy' }),
      caption ? h('figcaption', {}, caption) : null);
  }

  function latestVideo(v) {
    return v.video ? [h('h4', {}, 'Latest training video'), h('figure', { class: 'plot-video' },
      h('video', { src: v.video, controls: '', loop: '', muted: '', playsinline: '', preload: 'metadata' }),
      h('figcaption', {}, 'World 0 of the newest rollout video in three views: overview, side, hand close-up.'))] : [];
  }

  /** The videos of a report, one list of nodes each, the final policy's first: the story's milestones (newest first),
      the evaluation clips, the showcase clips, the latest training video, other story videos. */
  function videos(v) {
    const story = (v.story ? v.story.sections : []).filter((s) => s.video);
    const milestone = (s) => /^video\/\d/.test(s.id);
    const show = (sections) => sections.map((s) => root.TF.story.render({ sections: [s] }, h, plot));
    return [...show(story.filter(milestone)), v.evaluation ? root.TF.evaluation.episodes(v.evaluation, h, 'metadata') : [],
      v.showcase ? root.TF.showcase.clips(v.showcase) : [], latestVideo(v), ...show(story.filter((s) => !milestone(s)))]
      .filter((nodes) => nodes.length);
  }

  /** Final evaluation (tacfind/report/final.py): the success rates, right under the first video. */
  const final = (f) => (f ? [h('h4', {}, f.heading), h('p', {}, f.note), root.TF.story.table(f.table, h)] : []);

  function detail(v) {
    const box = h('div', { class: 'panel', id: 'report-detail' });
    const when = v.start ? `${v.start.replace('T', ' ').slice(0, 16)} to ${(v.end || 'now').replace('T', ' ').slice(0, 16)}` : v.date;
    box.append(h('h3', {}, v.title, ' ', pill(v.status)),
      h('p', { class: 'muted' }, `${v.status}; ${msteps(v.steps)} env steps; ${when}.`));
    const [first = [], ...more] = v.fetched ? videos(v) : [];
    const player = first.findIndex((n) => n.tagName === 'FIGURE') + 1;  // the clip buttons come below the numbers
    box.append(...first.slice(0, player), ...final(v.final), ...first.slice(player), ...more.flat());
    for (const w of v.warnings) box.append(h('p', { class: 'callout' }, w));
    if (!v.fetched) {
      box.append(h('p', {}, `No run files fetched yet: python scripts/milestone.py ${v.version}`));
      return box;
    }
    if (v.story) {
      const told = { ...v.story, sections: v.story.sections.filter((s) => !s.video) };
      box.append(...root.TF.story.render(told, h, plot));
    }
    box.append(h('h4', {}, 'What defines this version'), h('div', { class: 'scroll-x' }, h('table', { class: 'defs' },
      h('tbody', {}, v.defines.map(([k, val]) => h('tr', {}, h('th', { scope: 'row' }, k), h('td', {}, val)))))));
    box.append(h('h4', {}, 'Status at the last log (measured)'), h('ul', {}, v.lines.map((l) => h('li', {}, l))));
    if (v.architecture) {
      box.append(h('h4', {}, 'Architecture'), plot(v.architecture.src, 'Architecture', v.architecture.caption));
    }
    if (v.evaluation) box.append(root.TF.evaluation.render(v.evaluation, h, false));
    const f = v.figures;
    if (v.perception) box.append(...root.TF.perception.detail(v, h, plot));
    if (v.trace && v.trace.video) {
      box.append(h('h4', {}, 'How recognition is scored (video)'), h('figure', { class: 'plot-video' },
        h('video', { src: v.trace.video, controls: '', muted: '', playsinline: '', preload: 'metadata' }),
        h('figcaption', {}, 'The three recorded episodes below (A target lift, B distractor lift, C zero-shot target '
          + 'lift) in real time: at every step the touch code is compared with the shape code of every library object '
          + 'by cosine similarity, the most similar one is the best guess, and a step is scored only while an object '
          + 'is touched. All numbers are read from the recorded trace; the confidence and its label are drawn beside them.')));
    }
    if (v.trace) box.append(root.TF.trace.render(v.trace, h));
    if (v.probe) box.append(...root.TF.probe.render(v.probe, h, plot));
    if (f.return) box.append(h('h4', {}, 'Average return'), plot(f.return, 'Average episode return', RETURN_NOTE));
    if (f.rewards) box.append(h('h4', {}, 'Reward terms paid'), plot(f.rewards, 'Reward terms paid',
      'Per-step mean of each reward term this version pays (or that was logged non-zero); same smoothing.'));
    if (f.behaviour) box.append(h('h4', {}, 'Measured behaviour (not rewarded)'), plot(f.behaviour, 'Measured behaviour',
      'Rates measured in the rollouts; they are not reward terms: contact, grab and lift-success shares, objects touched, '
      + 'surface coverage, shares of steps with pad force over 30 / 50 N and penetration over 5 / 10 mm, where logged.'));
    if (f.objects) box.append(h('h4', {}, 'Per-object lift success'), plot(f.objects, 'Per-object lift success'));
    if (f.health) box.append(h('h4', {}, 'Health'), plot(f.health, 'Run health',
      'Env steps/s, worlds with a buffer overflow, constraint rows per world, PPO KL, policy entropy, value loss.'));
    if (v.showcase) box.append(root.TF.showcase.render(v.showcase, false));
    if (v.links.length) {
      box.append(h('p', {}, 'Links: ', v.links.flatMap((l, i) => [i ? ' · ' : '',
        h('a', { href: l.href, target: '_blank', rel: 'noopener' }, l.label)])));
    }
    if (v.failures) box.append(root.TF.failures.render(v.failures, h));  // the bottom: failures, then confusability
    if (v.confuse) box.append(...root.TF.confuse.render(v.confuse, h, plot));
    return box;
  }

  let state = null;

  /** Show the version `wanted` (or the newest) in the detail area and the dropdown. */
  function select(wanted) {
    if (!state || !state.versions.length) return;
    const v = pick(state.versions, wanted);
    state.select.value = v.version;
    doc.getElementById('report-detail').replaceWith(detail(v));
  }

  function render(container, data) {
    const tab = data.reports || { versions: [], compare: null };
    if (!tab.versions.length) {
      container.replaceChildren(h('h2', {}, 'Version report'),
        h('p', { class: 'empty' }, 'No run versions listed in docs/report/runs.yaml yet.'));
      return;
    }
    const sel = h('select', { id: 'report-version' }, tab.versions.map((v) =>
      h('option', { value: v.version }, `${v.title} (${v.status})`)));
    sel.addEventListener('change', () => { root.location.hash = `reports/${encodeURIComponent(sel.value)}`; });
    const parts = [h('h2', {}, 'Version report'), h('div', { class: 'toolbar' },
      h('label', { for: 'report-version' }, 'Version (newest first)'), sel), h('div', { id: 'report-detail' })];
    container.replaceChildren(...parts);
    state = { versions: tab.versions, select: sel };
    select(hashVersion(root.location.hash));
  }

  root.TF = root.TF || {};
  root.TF.reports = { render, select, pick, hashVersion, detail };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.reports;
})(typeof window !== 'undefined' ? window : globalThis);
