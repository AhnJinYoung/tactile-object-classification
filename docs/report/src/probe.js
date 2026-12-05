// "Probe: linear and k-NN heads on frozen features" block of a version's report (tacfind/report/probe.py): how well
// a linear head and a k-NN head, trained on frozen features of contact steps, name the touched object (T1) and tell
// the target from a distractor (T2). Tables from the page data, figures drawn by the report build (matplotlib WebP).
// `h` and `plot` are the element helpers of reports.js.
(function (root) {
  'use strict';
  const f2 = (v) => (v === null || v === undefined || Number.isNaN(v) ? 'n/a' : Number(v).toFixed(2));
  const pct = (v) => `${Math.round(100 * v)} %`;
  const SPLITS = [['train', 'training objects'], ['heldout', 'zero-shot objects']];
  const name = (o) => o.replace(/_/g, ' ');

  /** Rows of the T1 table: one per feature (in the order of the training split), both splits side by side. */
  function t1Rows(p) {
    const held = Object.fromEntries(p.heldout.t1.map((r) => [r.key, r]));
    return p.train.t1.map((r) => ({ feature: r.feature, train: r, heldout: held[r.key] }));
  }

  function t1Table(p, h) {
    const tr = p.train, he = p.heldout;
    const head = [
      h('tr', {}, h('th', { scope: 'col', rowspan: '2' }, 'feature'),
        h('th', { scope: 'colgroup', colspan: '4' }, `${tr.classes}-way, training objects (chance ${f2(tr.chance.uniform)})`),
        h('th', { scope: 'colgroup', colspan: '4' }, `${he.classes}-way, zero-shot objects (chance ${f2(he.chance.uniform)})`)),
      h('tr', {}, ['linear top-1', `linear ${tr.top}`, 'linear balanced', 'k-NN top-1 (k 1 / 5 / 20)',
        'linear top-1', `linear ${he.top}`, 'linear balanced', 'k-NN top-1 (k 1 / 5 / 20)'].map((c) => h('th', { scope: 'col' }, c))),
    ];
    const cells = (r, top) => (r ? [f2(r.linear.top1), f2(r.linear[top]), f2(r.linear.balanced),
      `${f2(r.knn.k1)} / ${f2(r.knn.k5)} / ${f2(r.knn.k20)}`] : ['n/a', 'n/a', 'n/a', 'n/a']);
    const body = t1Rows(p).map((r) => h('tr', {}, h('th', { scope: 'row' }, r.feature),
      ...cells(r.train, tr.top).map((c) => h('td', {}, c)), ...cells(r.heldout, he.top).map((c) => h('td', {}, c))));
    return h('div', { class: 'scroll-x' }, h('table', {}, h('thead', {}, head), h('tbody', {}, body)));
  }

  function t2Table(p, h) {
    const held = Object.fromEntries(p.heldout.t2.map((r) => [r.key, r]));
    const head = h('tr', {}, ['feature', 'linear AUROC (train / zero-shot)', 'k-NN AUROC, k 20 (train / zero-shot)']
      .map((c) => h('th', { scope: 'col' }, c)));
    const body = p.train.t2.map((r) => h('tr', {}, h('th', { scope: 'row' }, r.feature),
      h('td', {}, `${f2(r.linear)} / ${f2(held[r.key] && held[r.key].linear)}`),
      h('td', {}, `${f2(r.knn)} / ${f2(held[r.key] && held[r.key].knn)}`)));
    for (const v of Object.keys(p.train.conf_head)) {
      body.push(h('tr', {}, h('th', { scope: 'row' }, `trained confidence head ${v} (reference)`),
        h('td', { colspan: '2' }, `${f2(p.train.conf_head[v])} / ${f2(p.heldout.conf_head[v])}`)));
    }
    return h('div', { class: 'scroll-x' }, h('table', {}, h('thead', {}, head), h('tbody', {}, body)));
  }

  /** One line per split: sample counts, best and worst objects, main confusions. */
  function splitLines(p, h) {
    return h('ul', {}, SPLITS.map(([key, label]) => {
      const s = p[key];
      const objs = (list) => list.map(([o, a]) => `${name(o)} ${f2(a)}`).join(', ');
      return h('li', {}, `${label}: ${s.n.toLocaleString('en')} contact steps (${s.n_test.toLocaleString('en')} test) from `
        + `${s.worlds} worlds (${s.test_worlds} test) and ${s.episodes.toLocaleString('en')} episodes; target touches `
        + `${pct(s.target_share)} of the test steps. Best feature ${s.best}: best objects ${objs(s.bestObjects)}; worst `
        + `${objs(s.worst)}. Main confusions (share of the touched object's test steps): `
        + `${s.confusions.map(([a, b, v]) => `${name(a)} as ${name(b)} ${f2(v)}`).join('; ')}. Shuffled-label check `
        + `(z_touch): linear ${f2(s.sanity_shuffled.linear_top1)}, k-NN ${f2(s.sanity_shuffled.knn_top1)}.`);
    }));
  }

  /** Nodes of the probe block. */
  function render(p, h, plot) {
    const st = p.settings;
    const out = [h('h4', {}, 'Probe: linear and k-NN heads on frozen features (measured)'),
      h('p', { class: 'note' }, `How much object identity the frozen features carry. The frozen actor plays standard `
        + `3-8-object scenes with sampled actions (${p.label}); every ${st.stride}th control step whose 1.5 s window `
        + `touched exactly one object is kept (at most ${st.cap.toLocaleString('en')} per object). Heads are trained on `
        + `${pct(1 - st.test_frac)} of the worlds and scored on the other ${pct(st.test_frac)}, so no episode is on both sides; `
        + 'zero-shot objects are probed with their own heads on other zero-shot worlds. Linear: multinomial logistic '
        + 'regression on standardised features, weight decay chosen on a world-split validation slice. k-NN: cosine '
        + 'on standardised features, similarity-weighted vote. Raw window summary: per pad mean and max force and '
        + 'contact share, hand joint angle mean and spread over the window (59 numbers).'),
      h('h4', {}, 'T1: which object is touched (test accuracy)'), t1Table(p, h),
      h('h4', {}, 'T2: target or distractor (test AUROC, chance 0.50)'), t2Table(p, h),
      h('p', { class: 'muted' }, 'e_touch does not see the target, so its T2 score shows only what object identity and '
        + 'scene statistics allow.'),
      splitLines(p, h)];
    const F = p.figures;
    if (F.objects) out.push(plot(F.objects, 'Per-object probe accuracy', 'Test accuracy per object of the best '
      + 'feature, worst first: linear head bars, k-NN dots; grey line: chance.'));
    if (F.confusion_train) out.push(plot(F.confusion_train, 'Confusion matrix, training objects', 'Rows: touched object; '
      + 'columns: predicted; each row sums to 1.'));
    if (F.confusion_heldout) out.push(plot(F.confusion_heldout, 'Confusion matrix, zero-shot objects', 'Rows: touched '
      + 'object; columns: predicted; each row sums to 1.'));
    if (F.ctime) out.push(plot(F.ctime, 'Probe top-1 by contact time', 'Linear-head test top-1 grouped by how long the '
      + 'hand had been in contact in the episode.'));
    return out;
  }

  root.TF = root.TF || {};
  root.TF.probe = { render, t1Rows };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.probe;
})(typeof window !== 'undefined' ? window : globalThis);
