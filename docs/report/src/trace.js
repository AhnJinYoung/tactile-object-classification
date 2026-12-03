// "How a touch becomes a confidence" block of a version's report (tacfind/report/trace.py): one recorded episode per
// scenario, a time scrubber with play / pause that keeps the multi-view clip in sync, and a left-to-right pipeline of
// what the networks compute at the chosen step. Data: one JSON per scenario (tacfind/viz/trace_export.py), fetched
// only when the block scrolls into view or a scenario is chosen. Drawing helpers: tracedraw.js.
(function (root) {
  'use strict';
  const doc = root.document;
  const D = () => root.TF.tracedraw;
  const METRICS = {
    contrib: ['share of the confidence logit', 'each target token\'s additive share of the confidence logit'],
    explained: ['explained strength', 'size of what the touch tokens explain of each target token'],
    residual: ['difference magnitude', 'size of target token minus what is explained'],
  };
  const STAGES = [
    ['Fingertips', 'Pad force of the five fingertips over the last 1.5 s (rows thumb to pinky, newest at the right; '
      + 'blank = no contact). The touch encoder reads this together with the joints and wrenches: 192 numbers per step.'],
    ['Touch encoder', 'A 1-D CNN turns the last 30 observations into z_touch, 128 learned numbers (top strip); a linear '
      + 'layer splits it into 8 touch tokens (rows). Single cells have no assigned meaning.'],
    ['Target encoder', 'The target\'s point cloud (512 points shown) is summarised into 64 target tokens at the circled '
      + 'points; each surface point belongs to its nearest token. Drag the shape or use the turn slider to rotate it.'],
    ['Cross-attention', 'Each target token attends over the 8 touch tokens (matrix: 8 rows, one column per target '
      + 'token; each column sums to 1). The shape shows the chosen per-token value as its difference from the mean over '
      + 'the tokens at this step.'],
    ['Difference features', 'Features of [target token, explained, difference] are averaged over the 64 tokens into '
      + 'z_diff, 128 learned numbers (top); below: its change since the previous step.'],
    ['Confidence', 'A linear head reads z_diff: the confidence b̂ that the touched object is the target. Dashed: the '
      + 'label b (share of the target\'s surface touched in the last 1.5 s, full at 25 %).'],
  ];

  const absMax = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;
  const fix = (v, d = 2) => (v === null || v === undefined ? 'n/a' : Number(v).toFixed(d));
  const name = (s) => (s ? s.replace(/_/g, ' ') : 'nothing');

  /** Decoded episode: the JSON with its int8 arrays decoded and the fixed colour ranges of the whole episode. */
  function prepare(json) {
    const q = Object.fromEntries(Object.entries(json.q).map(([k, v]) => [k, D().decode(v)]));
    const S = json.steps, M = q.contrib.shape[1], dev = {};
    for (const key of Object.keys(METRICS)) {  // per-step deviation from the mean over the target tokens
      const out = new Float32Array(S * M);
      for (let k = 0; k < S; k += 1) {
        const row = D().at(q[key], k), mean = row.reduce((a, b) => a + b, 0) / M;
        row.forEach((v, i) => { out[k * M + i] = v - mean; });
      }
      dev[key] = { shape: [S, M], v: out, lim: absMax(out) };
    }
    const zd = q.z_diff, C = zd.shape[1], delta = new Float32Array(S * C);
    for (let k = 1; k < S; k += 1) for (let c = 0; c < C; c += 1) delta[k * C + c] = zd.v[k * C + c] - zd.v[(k - 1) * C + c];
    const forceMax = Math.max(1, ...json.pad_force.flat());
    return { ...json, q, dev, delta: { v: delta, lim: absMax(delta), C }, forceMax };
  }

  /** The 5 x H window of pad forces ending at step k (null = no contact or before the episode). */
  function padWindow(ep, k) {
    const H = ep.history;
    return ep.pads.map((_, p) => Array.from({ length: H }, (__, j) => {
      const s = k - (H - 1) + j;
      return s >= 0 && ep.pad_valid[s][p] ? ep.pad_force[s][p] : null;
    }));
  }

  function render(tr, h) {
    const st = { ep: null, sc: null, k: 0, az: 0.6, metric: 'contrib', cache: {}, raf: 0 };
    const canvas = (label) => h('canvas', { role: 'img', 'aria-label': label });
    const cv = { pads: canvas('Pad force heat map'), z: canvas('z_touch strip'), tok: canvas('Touch tokens'),
      shape: canvas('Target point cloud with token centres'), heat: canvas('Target shape coloured per token'),
      attn: canvas('Attention matrix'), zd: canvas('z_diff strip'), dz: canvas('Change of z_diff'),
      curve: canvas('Confidence and label over the episode') };
    const out = Object.fromEntries(['pads', 'z', 'shape', 'attn', 'zd', 'conf', 'sims'].map((k) => [k, h('p', { class: 'tr-read' })]));
    const bar = h('span', { class: 'tr-fill' }), mark = h('span', { class: 'tr-mark', title: 'label b' });
    const video = h('video', { muted: '', playsinline: '', preload: 'none' });
    const scrub = h('input', { type: 'range', min: '0', max: '0', value: '0', step: '1', 'aria-label': 'Control step' });
    const clock = h('span', { class: 'tr-clock mono' }, '–');
    const play = h('button', { type: 'button', class: 'primary' }, 'Play');
    const turn = h('input', { type: 'range', min: '0', max: '360', value: '34', 'aria-label': 'Turn the target shape' });
    const metric = h('select', { 'aria-label': 'Value drawn on the shape' },
      Object.entries(METRICS).map(([k, [label]]) => h('option', { value: k }, label)));
    const guess = h('p', { class: 'tr-guess', 'aria-live': 'polite' });
    const about = h('p', { class: 'muted' });
    const buttons = tr.scenarios.map((sc) => h('button', { type: 'button', 'aria-pressed': 'false', onclick: () => load(sc) },
      `${sc.letter}: ${sc.title}`));
    const stageBody = [
      [cv.pads, out.pads], [cv.z, cv.tok, out.z], [cv.shape, out.shape],
      [h('label', {}, 'Colour by ', metric), cv.heat, cv.attn, out.attn],
      [cv.zd, cv.dz, out.zd], [h('div', { class: 'tr-bar' }, bar, mark), out.conf, cv.curve, out.sims]];
    const pipe = h('ol', { class: 'tr-pipe' }, STAGES.map(([title, caption], i) => h('li', { class: 'tr-stage' },
      h('h5', {}, `${i + 1}. ${title}`), h('p', { class: 'tr-cap' }, caption), ...stageBody[i],
      i === 2 ? h('label', { class: 'tr-turn' }, 'Turn ', turn) : null)));

    function draw() {
      const ep = st.ep;
      if (!ep) return;
      const d = D(), th = d.theme(section), k = st.k, q = ep.q, S = ep.steps;
      scrub.value = String(k);
      clock.textContent = `t ${fix((k + 1) * ep.dt)} s / ${fix(S * ep.dt)} s · step ${k + 1} of ${S}`;
      const win = padWindow(ep, k);
      d.grid(cv.pads, 5, ep.history, (r, c) => (win[r][c] === null ? null : d.sequential(th, win[r][c], ep.forceMax)), 300, 80);
      const now = ep.pads.map((p, i) => (ep.pad_valid[k][i] ? `${p} ${fix(ep.pad_force[k][i], 1)} N` : null)).filter(Boolean);
      out.pads.textContent = now.length ? `Contact now: ${now.join(', ')}. Colour: 0 to ${fix(ep.forceMax, 1)} N.` : 'No pad contact now.';
      const z = d.at(q.z_touch, k), tok = d.at(q.tokens, k), C = z.length;
      d.grid(cv.z, 1, C, (r, c) => d.diverging(th, z[c], d.range(q.z_touch)), 300, 14);
      d.grid(cv.tok, 8, C, (r, c) => d.diverging(th, tok[r * C + c], d.range(q.tokens)), 300, 64);
      out.z.textContent = `‖z_touch‖ ${fix(Math.hypot(...z))}. Blue negative, orange positive; colour range ±${fix(d.range(q.z_touch))} (z_touch), ±${fix(d.range(q.tokens))} (tokens), fixed over the episode.`;
      const cl = ep.cloud, el = 0.45;
      d.cloud(cv.shape, cl.xyz, st.az, el, () => th.muted, 220, 180, cl.centres, th);
      out.shape.textContent = `${cl.centres.length} target tokens; the target is ${name(ep.target)}.`;
      const dv = st.metric, dev = ep.dev[dv], M = dev.shape[1], row = dev.v.subarray(k * M, (k + 1) * M);
      d.cloud(cv.heat, cl.xyz, st.az, el, (i) => d.diverging(th, row[cl.token[i]], dev.lim), 220, 180, null, th);
      const att = d.at(q.attn, k), T = q.attn.shape[2];
      d.grid(cv.attn, T, M, (r, c) => d.sequential(th, att[c * T + r], 1 / T * 2), 300, 48);
      const raw = d.at(q[dv], k), spread = Math.max(...raw) - Math.min(...raw);
      out.attn.textContent = `Largest attention weight now ${fix(Math.max(...att), 3)} (uniform: ${fix(1 / T, 3)}); `
        + `colour 0 to ${fix(2 / T, 2)}. ${METRICS[dv][1][0].toUpperCase()}${METRICS[dv][1].slice(1)}: tokens span `
        + `${fix(spread, 3)} now (mean ${fix(raw.reduce((a, b) => a + b, 0) / M, 3)}); shape colour ±${fix(dev.lim, 3)} around the mean.`;
      const zd = d.at(q.z_diff, k), Cd = zd.length, dz = ep.delta.v.subarray(k * Cd, (k + 1) * Cd);
      d.grid(cv.zd, 1, Cd, (r, c) => d.diverging(th, zd[c], d.range(q.z_diff)), 300, 14);
      d.grid(cv.dz, 1, Cd, (r, c) => d.diverging(th, dz[c], ep.delta.lim), 300, 14);
      out.zd.textContent = `‖z_diff‖ ${fix(Math.hypot(...zd))}; change since the previous step ‖Δ‖ ${k ? fix(Math.hypot(...dz)) : 'n/a'}. `
        + `Colour ±${fix(d.range(q.z_diff))} (z_diff), ±${fix(ep.delta.lim)} (change).`;
      bar.style.width = `${100 * ep.b_hat[k]}%`;
      mark.style.left = `${100 * ep.b[k]}%`;
      out.conf.textContent = `b̂ ${fix(ep.b_hat[k])} · label b ${fix(ep.b[k])}`;
      d.curve(cv.curve, ep.b_hat, ep.b, k, th, 300, 110);
      const sims = ep.sim[k].map((v, i) => `${name(ep.objects[i])} ${fix(v)}`).join(', ');
      out.sims.textContent = `Cosine of the touch embedding to each scene object's target embedding: ${sims}.`;
      const line = `Touched: ${name(ep.touched[k])}, best guess: ${ep.top1[k] ? name(ep.top1[k]) : 'none (no contact in the last 1.5 s)'}.`;
      if (guess.textContent !== line) guess.textContent = line;
    }

    function seek(k) {
      if (!st.ep) return;
      st.k = Math.max(0, Math.min(st.ep.steps - 1, k));
      if (video.paused && video.readyState > 0) video.currentTime = (st.k + 0.5) / st.ep.fps;
      draw();
    }
    function tick() {
      if (!st.ep || video.paused) return;
      const k = D().stepAt(video.currentTime, st.ep.fps, st.ep.steps);
      if (k !== st.k) { st.k = k; draw(); }
      st.raf = root.requestAnimationFrame(tick);
    }
    async function load(sc) {
      video.pause();
      st.sc = sc;
      buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(tr.scenarios[i] === sc)));
      about.textContent = `Loading scenario ${sc.letter}…`;
      try {
        st.cache[sc.key] = st.cache[sc.key] || prepare(await (await fetch(sc.data)).json());
      } catch (err) {
        about.textContent = `Could not load ${sc.data} (the page must be served next to its files).`;
        return;
      }
      if (st.sc !== sc) return;
      st.ep = st.cache[sc.key];
      video.src = sc.clip;
      video.setAttribute('aria-label', `Episode clip, views left to right: ${sc.views.join(', ')}`);
      video.preload = 'auto';
      scrub.max = String(st.ep.steps - 1);
      const s = sc.selection, kind = sc.key.endsWith('target') ? 'target' : 'distractor';
      about.textContent = `Scene: ${sc.objects.map(name).join(', ')}. Target: ${name(sc.target)}; the hand lifted `
        + `${name(sc.lifted)}${sc.first_contact_s ? `; first pad contact at ${fix(sc.first_contact_s)} s` : ''}. `
        + `How it was picked: of ${sc.scan.worlds} worlds (first episode each, mean action), the ${s.n} ${kind} lifts in `
        + `scenes of 3 or more objects${kind === 'distractor' ? ' where the target was never touched' : ''} have b̂ at the `
        + `hold (last 0.5 s) median ${fix(s.median)} (quartiles ${fix(s.q25)} to ${fix(s.q75)}); this is the one closest to the median.`;
      seek(0);
    }

    play.addEventListener('click', () => {
      if (!st.ep) return;
      if (video.paused) {
        if (st.k >= st.ep.steps - 1) video.currentTime = 0;
        video.play().then(() => { play.textContent = 'Pause'; tick(); }).catch(() => {});
      } else video.pause();
    });
    video.addEventListener('pause', () => { play.textContent = 'Play'; root.cancelAnimationFrame(st.raf); });
    video.addEventListener('loadedmetadata', () => seek(st.k));
    video.addEventListener('ended', () => { play.textContent = 'Play'; });
    scrub.addEventListener('input', () => { video.pause(); seek(Number(scrub.value)); });
    turn.addEventListener('input', () => { st.az = (Number(turn.value) * Math.PI) / 180; draw(); });
    metric.addEventListener('change', () => { st.metric = metric.value; draw(); });
    for (const c of [cv.shape, cv.heat]) {  // drag to turn the shape
      c.addEventListener('pointerdown', (e) => {
        const x0 = e.clientX, az0 = st.az;
        c.setPointerCapture(e.pointerId);
        const move = (m) => { st.az = az0 + (m.clientX - x0) / 60; turn.value = String(Math.round(((st.az * 180) / Math.PI % 360 + 360) % 360)); draw(); };
        c.addEventListener('pointermove', move);
        c.addEventListener('pointerup', () => c.removeEventListener('pointermove', move), { once: true });
      });
    }

    const section = h('section', { class: 'trace', 'aria-label': 'How a touch becomes a confidence' },
      h('h4', {}, 'How a touch becomes a confidence'),
      h('p', {}, 'One recorded episode per scenario, step by step: what the fingertips feel, the learned touch embedding, '
        + 'how it is compared with the target shape, and the confidence b̂ that the touched object is the target. The '
        + `actor is the frozen blind policy (${tr.label}). Every value is measured from the networks; the vectors are `
        + 'learned, so no meaning is claimed for single cells.'),
      h('div', { class: 'toolbar', role: 'group', 'aria-label': 'Scenario' }, buttons), about,
      h('div', { class: 'tr-controls' }, play, scrub, clock),
      h('figure', { class: 'tr-video' }, video, guess), pipe);
    if ('IntersectionObserver' in root) {
      const io = new root.IntersectionObserver((seen) => {
        if (seen.some((e) => e.isIntersecting)) { io.disconnect(); if (!st.sc) load(tr.scenarios[0]); }
      });
      io.observe(section);
    } else load(tr.scenarios[0]);
    root.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
    new root.MutationObserver(draw).observe(doc.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return section;
  }

  root.TF = root.TF || {};
  root.TF.trace = { render, prepare, padWindow };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.trace;
})(typeof window !== 'undefined' ? window : globalThis);
