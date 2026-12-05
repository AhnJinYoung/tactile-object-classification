// Perception parts of the Reports tab (tacfind/report/perception_figs.py): for a version that trains recognition with
// a frozen actor, the latest-values line and its recognition figures; on top of the tab, a small table comparing the
// perception versions. `h` and `plot` are the element helpers of reports.js.
(function (root) {
  'use strict';
  const num = (v) => (v === null || v === undefined ? 'n/a' : v.toFixed(2));
  const FIGS = [
    ['recognition', 'Recognition (measured)', 'Top-1 accuracy of naming the touched object, among the objects in the '
      + 'scene and among the whole library of the split. Line: training objects (smoothed, band); dots: the zero-shot '
      + 'probe every 10 iterations on objects never seen in training; grey lines: chance.'],
    ['confidence', 'Confidence (measured)', 'AUROC of the confidence head separating touches on the target from touches '
      + 'on distractors (0.5 = chance), and its mean prediction against the label mean (share of touches on the target).'],
    ['ctime', 'Recognition by contact time (measured)', 'Library top-1 and AUROC grouped by how long the hand had been '
      + 'in contact (training: mean of the last 10 logs; zero-shot: last probe).'],
    ['touches', 'Touch data per object', 'Share of touched windows per object, rarest first (the frozen actor decides '
      + 'what is touched); grey line: uniform share. Per-object recognition accuracy is not logged by these runs.'],
    ['losses', 'Losses', 'Training losses with the zero-shot probe where logged. The zero-shot contrastive loss is lower '
      + 'partly because its library is smaller (16 vs 40 objects).'],
  ];

  /** Nodes of a perception version's report: summary line and figures (rollout figures are not drawn). */
  function detail(v, h, plot) {
    const out = [h('p', { class: 'note' }, v.perception.line, ' The actor is frozen, so its return and rewards are '
      + 'not shown for this version.')];
    for (const [key, title, caption] of FIGS) {
      if (v.figures[key]) out.push(h('h4', {}, title), plot(v.figures[key], title, caption));
    }
    return out;
  }

  /** Comparison table of the perception versions (newest first). */
  function table(rows, h) {
    const head = h('tr', {}, ['version', 'env steps', 'top-1 scene (train / zero-shot)', 'top-1 library (train / zero-shot)',
      'AUROC (train / zero-shot)'].map((c) => h('th', { scope: 'col' }, c)));
    const body = rows.map((r) => h('tr', {}, h('td', {}, h('a', { href: `#reports/${encodeURIComponent(r.version)}` }, r.title)),
      h('td', {}, r.steps ? `${(r.steps / 1e6).toFixed(1)} M` : 'n/a'),
      h('td', {}, `${num(r.scene)} / ${num(r.sceneHeld)} (chance ${num(r.chance)})`),
      h('td', {}, `${num(r.library)} / ${num(r.libraryHeld)}`), h('td', {}, `${num(r.auroc)} / ${num(r.aurocHeld)}`)));
    return h('div', { class: 'scroll-x' }, h('table', {}, h('thead', {}, head), h('tbody', {}, body)));
  }

  root.TF = root.TF || {};
  root.TF.perception = { detail, table, num };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.perception;
})(typeof window !== 'undefined' ? window : globalThis);
