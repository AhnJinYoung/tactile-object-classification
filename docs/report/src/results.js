// Running tab: the run queue (queue.js); below it, folded away, a chart that compares older runs and the environment
// check video.
(function (root) {
  'use strict';
  const doc = root.document;
  const COLORS = ['--s1', '--s2', '--s3', '--s4', '--s5', '--s6', '--s7', '--s8'];

  function h(tag, attrs, ...kids) {
    const e = doc.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k);
    return e;
  }
  const color = (i) => `var(${COLORS[i % COLORS.length]})`;  // follows the theme

  function videoFigure(src, caption) {
    return h('figure', {}, h('video', { src, controls: '', loop: '', muted: '', playsinline: '', preload: 'metadata' }),
      h('figcaption', {}, caption));
  }

  function compareView(runs, state, rerender) {
    const withCurves = runs.filter((r) => r.curves.step.length);
    if (!withCurves.length) return null;
    const names = [...new Set(withCurves.flatMap((r) => Object.keys(r.curves.metrics)))].sort();
    if (!names.includes(state.metric)) state.metric = names.includes('rollout/success_rate') ? 'rollout/success_rate' : names[0];
    if (!state.compare) state.compare = new Set(withCurves.slice(-4).map((r) => r.id));
    const sel = h('select', { id: 'cmp-metric', onchange: (e) => { state.metric = e.target.value; rerender(); } },
      names.map((n) => h('option', n === state.metric ? { value: n, selected: '' } : { value: n }, n)));
    const boxes = withCurves.map((r) => h('label', {}, h('input', Object.assign({ type: 'checkbox', id: `cmp-${r.id}`,
      onchange: (e) => { e.target.checked ? state.compare.add(r.id) : state.compare.delete(r.id); rerender(); } },
    state.compare.has(r.id) ? { checked: '' } : {})), ` ${r.name}`));
    const chosen = withCurves.filter((r) => state.compare.has(r.id)).slice(0, 8);
    const series = chosen.map((r, i) => ({ name: r.name, color: color(i), xs: r.curves.step.map((s, j) => s ?? j),
      ys: r.curves.metrics[state.metric] || [] }));
    return h('div', { class: 'panel' }, h('div', { class: 'row' }, h('label', { for: 'cmp-metric' }, 'Metric'), sel),
      h('div', { class: 'checks' }, boxes),
      series.length ? root.TF.charts.lineChart({ title: state.metric, series, legend: true })
        : h('p', { class: 'muted' }, 'Select runs to compare.'),
      chosen.length < state.compare.size ? h('p', { class: 'muted' }, 'At most 8 runs are drawn at once.') : null);
  }

  // The compare chart redraws alone: the queue above keeps its clock and the fold stays open.
  function olderRuns(data) {
    const state = {}, box = h('div');
    const draw = () => {
      const focus = doc.activeElement && doc.activeElement.id;
      box.replaceChildren(compareView(data.runs, state, draw) || h('p', { class: 'muted' }, 'No curves yet.'));
      if (focus) doc.getElementById(focus)?.focus();
    };
    draw();
    return h('details', { class: 'q-older' }, h('summary', {}, 'Older runs: compare curves'), h('h2', {}, 'Compare runs'), box,
      data.envCheck ? [h('h2', {}, 'Environment check'), h('div', { class: 'videos' }, videoFigure(data.envCheck.video,
        'Environment check, not a training result: the scripted touch explorer in one simulated world, with no learning. The bars show the simulator\'s confidence label and whether a fingertip touches the target.'))] : null);
  }

  function render(container, data) {
    container.replaceChildren(root.TF.queue.render(data.queue), olderRuns(data));
  }

  root.TF = root.TF || {};
  root.TF.results = { render };
})(typeof window !== 'undefined' ? window : globalThis);
