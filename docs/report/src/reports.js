// Reports tab: the training-run versions (docs/report/runs.yaml + the fetched run files, tacfind/report/versions.py).
// First a comparison of all versions, then one version's report picked in a dropdown, newest first and selected by
// default. The choice lives in the URL hash (#reports/v4), so a link can point at one version.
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
  const num = (v) => (v === null || v === undefined ? 'n/a' : String(Number(v.toPrecision(3))));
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

  function compareTable(versions) {
    const head = h('tr', {}, ['rank', 'version', 'reward', 'env steps', 'best hold share', 'objects lifted', 'status']
      .map((c) => h('th', { scope: 'col' }, c)));
    const rows = versions.map((v) => h('tr', {}, h('td', {}, v.rank ? `${v.rank}${v.plotted ? '' : ' (not drawn)'}` : '–'),
      h('td', {}, h('a', { href: `#reports/${encodeURIComponent(v.version)}` }, v.title)),
      h('td', {}, v.rewardShort || 'n/a'), h('td', {}, msteps(v.steps)), h('td', {}, num(v.bestHold)),
      h('td', {}, v.lifted ?? 'n/a'), h('td', {}, pill(v.status))));
    return h('div', { class: 'scroll-x' }, h('table', {}, h('thead', {}, head), h('tbody', {}, rows)));
  }

  function detail(v) {
    const box = h('div', { class: 'panel', id: 'report-detail' });
    const when = v.start ? `${v.start.replace('T', ' ').slice(0, 16)} to ${(v.end || 'now').replace('T', ' ').slice(0, 16)}` : v.date;
    box.append(h('h3', {}, v.title, ' ', pill(v.status)),
      h('p', { class: 'muted' }, `${v.status}; ${msteps(v.steps)} env steps; ${when}.`));
    for (const w of v.warnings) box.append(h('p', { class: 'callout' }, w));
    if (!v.fetched) {
      box.append(h('p', {}, `No run files fetched yet: python scripts/milestone.py ${v.version}`));
      return box;
    }
    box.append(h('h4', {}, 'What defines this version'), h('div', { class: 'scroll-x' }, h('table', { class: 'defs' },
      h('tbody', {}, v.defines.map(([k, val]) => h('tr', {}, h('th', { scope: 'row' }, k), h('td', {}, val)))))));
    box.append(h('h4', {}, 'Status at the last log (measured)'), h('ul', {}, v.lines.map((l) => h('li', {}, l))));
    const f = v.figures;
    if (v.perception) box.append(...root.TF.perception.detail(v, h, plot));
    if (v.trace && v.trace.video) {
      box.append(h('h4', {}, 'How recognition is scored (video)'), h('figure', { class: 'plot-video' },
        h('video', { src: v.trace.video, controls: '', muted: '', playsinline: '', preload: 'metadata' }),
        h('figcaption', {}, 'The three recorded episodes below (A target lift, B distractor lift, C held-out target '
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
    if (v.video) {
      box.append(h('h4', {}, 'Latest training video'), h('figure', { class: 'plot-video' },
        h('video', { src: v.video, controls: '', loop: '', muted: '', playsinline: '', preload: 'metadata' }),
        h('figcaption', {}, 'World 0 of the newest rollout video in three views: overview, side, hand close-up.')));
    }
    if (v.showcase) box.append(root.TF.showcase.render(v.showcase));
    if (v.links.length) {
      box.append(h('p', {}, 'Links: ', v.links.flatMap((l, i) => [i ? ' · ' : '',
        h('a', { href: l.href, target: '_blank', rel: 'noopener' }, l.label)])));
    }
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
    const parts = [h('h2', {}, 'All versions')];
    if (!tab.versions.length) {
      container.replaceChildren(...parts, h('p', { class: 'empty' }, 'No run versions listed in docs/report/runs.yaml yet.'));
      return;
    }
    parts.push(h('p', { class: 'muted' }, 'Every training run is called by its version. Numbers come from the fetched '
      + 'run files; best hold share is the highest 10-log mean share of steps holding an object off the table (carried '
      + 'share when logged, else grab_frac); objects lifted counts training objects with any lift success.'));
    if (tab.compare) {
      const c = tab.compare, f = c.figures;
      const rule = `The figures draw at most the ${c.top} best versions, ranked without the reward: training objects lifted `
        + 'at least once, then the best hold share, then the best contact share; invalid versions only when fewer than '
        + `${c.top} valid ones exist. The table lists every version with its rank.`;
      parts.push(plot(f.return, 'Average return of each version, normalised to its own best', 'This shows the '
        + 'tendency only: each line is divided by that version\'s own best smoothed return, because the versions pay '
        + 'different rewards; heights are not comparable between versions (a version that never earned reward stays at 0). '
        + rule));
      parts.push(plot(f.behaviour, 'Behaviour of each version on a common scale', 'Directly comparable between '
        + 'versions (none of these is a reward): share of steps holding an object off the table, share of steps with a '
        + 'pad on an object (smoothed), and the number of training objects lifted at least once so far.'));
    }
    parts.push(compareTable(tab.versions));
    if (tab.perception && tab.perception.length) {
      parts.push(h('h3', {}, 'Perception versions'), h('p', { class: 'muted' }, 'Recognition with a frozen actor; '
        + 'not in the ranking or the return figures above (their return is the frozen actor\'s). Training: mean of the '
        + 'last 10 logs; held-out: last probe on objects never seen in training.'), root.TF.perception.table(tab.perception, h));
    }
    const sel = h('select', { id: 'report-version' }, tab.versions.map((v) =>
      h('option', { value: v.version }, `${v.title} (${v.status})`)));
    sel.addEventListener('change', () => { root.location.hash = `reports/${encodeURIComponent(sel.value)}`; });
    parts.push(h('h2', {}, 'Version report'), h('div', { class: 'toolbar' },
      h('label', { for: 'report-version' }, 'Version (newest first)'), sel), h('div', { id: 'report-detail' }));
    container.replaceChildren(...parts);
    state = { versions: tab.versions, select: sel };
    select(hashVersion(root.location.hash));
  }

  root.TF = root.TF || {};
  root.TF.reports = { render, select, pick, hashVersion };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.reports;
})(typeof window !== 'undefined' ? window : globalThis);
