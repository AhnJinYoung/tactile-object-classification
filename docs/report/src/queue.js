// Results tab, the run queue (tacfind/report/queue.py): one card per running experiment (health gauge, four checks,
// progress, end time, success so far), what comes next, what finished lately. The page is static: between
// measurements the browser estimates the progress; newer measurements come from the page's database (queue/status).
(function (root) {
  'use strict';
  const doc = root.document;
  const DOC = 'queue/status', TICK_MS = 30000, STALE_S = 12 * 3600, CLOCK_SLACK_S = 600;
  const WORDS = { 'Going well': 'good', Mixed: 'mixed', 'In trouble': 'bad' };
  const ZONES = [[0, 0.4, 'bad'], [0.4, 0.75, 'mixed'], [0.75, 1, 'good']];  // WORDS of queue.py on the gauge
  const CHECKS = { running: 'Training', learning: 'Progress', compare: 'Comparison', goal: 'Goal' };
  const LEVELS = new Map([[1, 'good'], [0.5, 'mixed'], [0, 'bad'], [null, 'none']]);
  const LEVEL_NAME = { good: 'good', mixed: 'mixed', bad: 'bad', none: 'not known yet' };
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  function fill(e, attrs, kids) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'class' && !e.namespaceURI?.endsWith('svg')) e.className = v; else e.setAttribute(k, v);
    }
    for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k);
    return e;
  }
  const h = (tag, attrs, ...kids) => fill(doc.createElement(tag), attrs, kids);
  const s = (tag, attrs, ...kids) => fill(doc.createElementNS('http://www.w3.org/2000/svg', tag), attrs, kids);

  // ---- numbers and times (unix seconds; shown in the viewer's time zone)
  const two = (n) => String(n).padStart(2, '0');
  function when(t) {
    const d = new Date(t * 1000);
    return `${d.getDate()} ${MONTHS[d.getMonth()]} ${two(d.getHours())}:${two(d.getMinutes())}`;
  }
  function span(sec) {
    const min = Math.max(1, Math.round(sec / 60)), hours = Math.floor(min / 60);
    if (hours >= 48) return `${Math.floor(hours / 24)} days ${hours % 24} h`;
    return hours ? `${hours} h ${min % 60} min` : `${min} min`;
  }
  const rate = (v) => (v === null ? 'n/a' : `${(100 * v).toFixed(v < 0.1 ? 1 : 0)} %`);
  const msteps = (n) => Math.round(n / 1e6);
  const day = (iso) => { const [y, m, d] = iso.split('-').map(Number); return d ? `${d} ${MONTHS[m - 1]} ${y}` : iso; };

  /** Where a run is at time `now`: measured percent, percent estimated by its speed (never over 100), end, remaining
      seconds; stale (no measurement for 12 h): nothing is estimated any more. */
  function estimate(run, now) {
    const age = Math.max(0, now - run.measured_at), stale = age > STALE_S;
    const measured = Math.min(100, (100 * run.steps) / run.planned);
    const grown = (100 * (age / run.iter_s) * run.steps_per_iter) / run.planned;
    return { measured, percent: stale ? measured : Math.min(100, measured + grown), stale, eta: run.eta, left: Math.max(0, run.eta - now) };
  }

  // ---- measurements from the database: untrusted, so rebuilt field by field from numbers and short strings
  const number = (v, lo, hi) => {
    const n = typeof v === 'number' ? Number(v) : NaN;
    if (!(n >= lo && n <= hi)) throw new Error('not a number in range');
    return n;
  };
  const orNull = (v, lo, hi) => (v === null || v === undefined ? null : number(v, lo, hi));
  const list = (v, lo, hi) => { if (!Array.isArray(v) || v.length > 200) throw new Error('not a list'); return v.map((x) => number(x, lo, hi)); };

  /** The measured fields of a database entry, or null when anything in it is malformed. */
  function clean(raw, now) {
    try {
      const T = [1.6e9, now + CLOCK_SLACK_S], E = [1.6e9, 4e9], big = 1e13, checks = raw.health.checks, word = raw.health.word;
      const out = {
        measured_at: number(raw.measured_at, ...T), started: orNull(raw.started, ...T), eta: number(raw.eta, ...E),
        steps: number(raw.steps, 0, big), planned: number(raw.planned, 1, big), iter_s: number(raw.iter_s, 1e-3, 1e6),
        steps_per_iter: number(raw.steps_per_iter, 1, big), near: orNull(raw.near, 0, 1), search: orNull(raw.search, 0, 1),
        goal: number(raw.goal, 0, 1),
        series: { steps: list(raw.series.steps, 0, big), near: list(raw.series.near, 0, 1), search: list(raw.series.search, 0, 1) },
        health: { score: number(raw.health.score, 0, 1), word, checks: Object.keys(CHECKS).map((key) => {
          const c = checks.find((x) => x.key === key);
          if (!LEVELS.has(c.level) || typeof c.text !== 'string') throw new Error('not a check');
          return { key, level: c.level, text: c.text.slice(0, 160) };
        }) },
      };
      const n = out.series.steps.length;
      return Object.hasOwn(WORDS, word) && out.series.near.length === n && out.series.search.length === n ? out : null;
    } catch (err) { return null; }
  }

  /** The running list with every entry replaced by the database's one where that is well formed and newer; name,
      sentence and machine stay the page's own. */
  function merge(running, status, now) {
    const stored = status && Array.isArray(status.running) ? status.running : [];
    return running.map((run) => {
      const newer = stored.filter((r) => r && r.version === run.version).map((r) => clean(r, now))
        .filter((r) => r && r.measured_at > (run.measured_at || 0));
      return newer.length ? { ...run, ...newer[0] } : run;
    });
  }

  // ---- drawing
  const polar = (r, f) => [100 - r * Math.cos(Math.PI * f), 100 - r * Math.sin(Math.PI * f)].map((v) => v.toFixed(2)).join(' ');
  function gauge(health) {
    const word = health ? health.word : 'No numbers yet', level = health ? WORDS[word] : 'none';
    const arcs = ZONES.map(([a, b, name]) => s('path', { class: `q-zone q-${name}${name === level ? ' q-on' : ''}`,
      d: `M${polar(82, a + (a ? 0.008 : 0))} A82 82 0 0 1 ${polar(82, b - (b < 1 ? 0.008 : 0))}` }));
    const needle = health ? [s('path', { class: 'q-needle', d: 'M96.5 100 L100 34 L103.5 100 Z',
      transform: `rotate(${(180 * health.score - 90).toFixed(1)} 100 100)` }), s('circle', { class: 'q-hub', cx: 100, cy: 100, r: 7 })] : [];
    return h('div', { class: 'q-gauge' }, s('svg', { viewBox: '0 0 200 112', role: 'img',
      'aria-label': `Gauge from red to green: ${word}` }, arcs, needle), h('div', { class: `q-word q-${level}` }, word));
  }

  // One light per level; the shape differs too, so it reads without colour.
  const SHAPES = {
    good: () => [s('circle', { cx: 10, cy: 10, r: 9 }), s('path', { class: 'q-sign', d: 'M5.8 10.4 L8.8 13.3 L14.2 7.2' })],
    mixed: () => [s('path', { d: 'M10 1.6 L19 17.6 H1 Z', 'stroke-linejoin': 'round' }), s('path', { class: 'q-sign', d: 'M10 7 V11.6 M10 14.4 V14.6' })],
    bad: () => [s('rect', { x: 1.5, y: 1.5, width: 17, height: 17, rx: 3 }), s('path', { class: 'q-sign', d: 'M6.6 6.6 L13.4 13.4 M13.4 6.6 L6.6 13.4' })],
    none: () => [s('circle', { cx: 10, cy: 10, r: 8, class: 'q-open' })],
  };
  function light(c) {
    const level = LEVELS.get(c.level);
    return h('li', {}, s('svg', { viewBox: '0 0 20 20', class: `q-light q-${level}`, role: 'img', 'aria-label': LEVEL_NAME[level] }, SHAPES[level]()),
      h('div', {}, h('b', {}, CHECKS[c.key]), h('span', {}, c.text)));
  }

  function sparkline(label, value, steps, ys, goal) {
    const W = 220, H = 56, X = (x) => 2 + ((W - 8) * x) / (steps[steps.length - 1] || 1), Y = (y) => H - 3 - (H - 6) * y;
    const d = ys.map((y, i) => `${i ? 'L' : 'M'}${X(steps[i]).toFixed(1)} ${Y(y).toFixed(1)}`).join(' '), n = ys.length - 1;
    const chart = n < 1 ? null : s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${label}: ${rate(value)}, goal ${rate(goal)}` },
      s('line', { class: 'q-base', x1: 0, x2: W, y1: Y(0), y2: Y(0) }), s('line', { class: 'q-goal', x1: 0, x2: W, y1: Y(goal), y2: Y(goal) }),
      s('path', { class: 'q-line', d }), s('circle', { class: 'q-dot', cx: X(steps[n]).toFixed(1), cy: Y(ys[n]).toFixed(1), r: 3.5 }));
    return h('div', { class: 'q-rate' }, h('div', { class: 'q-label' }, label),
      h('div', { class: 'q-value' }, h('b', {}, rate(value)), h('span', {}, `goal ${rate(goal)}`)), chart);
  }

  const chip = (text) => h('span', { class: 'q-chip' }, s('svg', { viewBox: '0 0 16 16', 'aria-hidden': 'true' },
    s('rect', { x: 4, y: 4, width: 8, height: 8, rx: 1 }), s('path', { d: 'M6 1.5V4M10 1.5V4M6 12v2.5M10 12v2.5M1.5 6H4M1.5 10H4M12 6h2.5M12 10h2.5' })), text);

  /** The progress block and paint(now), which moves its estimated part. */
  function progress(run) {
    const solid = h('div', { class: 'q-solid' }), guess = h('div', { class: 'q-guess' });
    const bar = h('div', { class: 'q-bar', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-label': 'Share of the planned steps' }, solid, guess);
    const scale = h('div', { class: 'q-scale', 'aria-hidden': 'true' }), total = run.planned / 1e8;
    for (let k = 0; k <= Math.min(20, Math.floor(total + 0.01)); k += 1) {
      const at = `left:${Math.min(100, (100 * k) / total).toFixed(2)}%`;
      if (k && k < total - 0.01) bar.append(h('i', { style: at }));
      scale.append(h('span', { style: at }, k ? `${100 * k}${k + 1 > total + 0.01 ? ' M' : ''}` : '0'));
    }
    const nowText = h('span', { class: 'q-now' }), end = h('b', {}), left = h('span', {}), news = h('p', { class: 'q-news' });
    const measured = estimate(run, run.measured_at).measured;
    function paint(now) {
      const e = estimate(run, now), ahead = !e.stale && e.percent - e.measured >= 0.05;
      solid.style.width = `${e.measured.toFixed(2)}%`;
      Object.assign(guess.style, { left: `${e.measured.toFixed(2)}%`, width: `${(e.percent - e.measured).toFixed(2)}%` });
      bar.setAttribute('aria-valuenow', Math.round(e.measured));
      nowText.textContent = Math.round(e.percent) > Math.round(e.measured) ? `about ${Math.round(e.percent)} % by now` : '';
      end.textContent = e.stale ? 'not known' : `about ${when(e.eta)} (estimate)`;
      left.textContent = e.stale ? '' : e.left ? `${span(e.left)} left` : 'should have ended, waiting for news';
      news.textContent = e.stale ? `no news since ${when(run.measured_at)}` : `measured ${when(run.measured_at)}${ahead ? ', lighter part estimated' : ''}`;
      news.className = `q-news${e.stale ? ' q-stale' : ''}`;
    }
    const box = h('div', { class: 'q-progress' },
      h('div', { class: 'q-head' }, h('span', { class: 'q-percent' }, `${Math.round(measured)} %`),
        h('span', {}, `${msteps(run.steps)} of ${msteps(run.planned)} M steps`), nowText), bar, scale, news,
      h('dl', { class: 'q-facts' }, h('div', {}, h('dt', {}, 'Started'), h('dd', {}, h('b', {}, run.started ? when(run.started) : 'n/a'))),
        h('div', {}, h('dt', {}, 'Ends'), h('dd', {}, end, left)), h('div', {}, h('dt', {}, 'Runs on'), h('dd', {}, chip(run.machine)))));
    return { box, paint };
  }

  const report = (version) => h('a', { class: 'q-open-report', href: `#reports/${encodeURIComponent(version)}`, 'aria-label': `Open report of ${version}` }, 'Open report');

  function card(run) {
    const head = h('header', {}, h('div', {}, h('h3', {}, run.title), h('p', {}, run.what)), report(run.version));
    if (!run.measured_at) {
      return { node: h('article', { class: 'q-card' }, head, h('p', { class: 'muted' }, 'Its first numbers have not arrived yet.'), chip(run.machine)), paint() {} };
    }
    const p = progress(run), { steps, near, search } = run.series;
    return { paint: p.paint, node: h('article', { class: 'q-card' }, head, p.box, h('div', { class: 'q-body' }, gauge(run.health),
      h('ul', { class: 'q-checks' }, run.health.checks.map(light)),
      h('div', { class: 'q-rates' }, sparkline('Lifts it when the hand starts near', run.near, steps, near, run.goal),
        sparkline('Finds and lifts it on its own', run.search, steps, search, run.goal)))) };
  }

  const upNext = (q, i) => h('li', {}, h('span', { class: 'q-num', 'aria-hidden': 'true' }, String(i + 1)),
    h('div', { class: 'q-item' }, h('b', {}, q.title), h('p', {}, q.what)), h('span', { class: 'q-wait' }, `waits for ${q.waits_for}`));
  const finished = (r) => h('li', {}, h('a', { href: `#reports/${encodeURIComponent(r.version)}` }, r.title),
    h('span', { class: 'q-when' }, `${r.status === 'done' ? 'finished' : 'stopped'}, ${day(r.date)}`), h('p', {}, r.outcome));

  /** Subscribes to the stored measurements; resolves true when the first answer came in time. The built-in numbers are
      on the page meanwhile and stay when there is no database, no answer or an error. */
  async function follow(claude, onStatus, timeoutMs = 10000) {
    if (!claude || typeof claude.use !== 'function') return false;
    let timer;
    const late = new Promise((done) => { timer = setTimeout(() => done(false), timeoutMs); });
    const answer = (async () => {
      const db = await claude.use('db');
      if (!db) return false;
      const ref = db.doc(DOC), take = (snap) => { if (snap.exists) onStatus(snap.data()); return snap.exists; };
      if (typeof ref.onSnapshot !== 'function') return take(await ref.get());
      return new Promise((done) => { ref.onSnapshot((snap) => done(take(snap)), () => done(false)); });
    })().catch(() => false);
    try { return await Promise.race([answer, late]); } finally { clearTimeout(timer); }
  }

  /** The board as one element; call it once per page view (it keeps its own clock and database subscription). */
  function render(queue, claude = root.claude, clock = () => Date.now() / 1000) {
    const cards = h('div', { class: 'q-cards' });
    let painters = [], shown = queue.running;
    const paint = () => painters.forEach((p) => p(clock()));
    const draw = () => {
      const made = shown.map(card);
      painters = made.map((c) => c.paint);
      cards.replaceChildren(...made.map((c) => c.node));
      paint();
    };
    draw();
    const timer = setInterval(paint, TICK_MS);
    if (timer.unref) timer.unref();  // Node tests end without waiting for it
    const board = h('div', { class: 'q-board' }, h('h2', {}, 'Running now'), queue.running.length ? cards : h('p', { class: 'empty' }, 'Nothing is running.'),
      h('div', { class: 'q-lists' },
        h('section', {}, h('h2', {}, 'Up next'), h('ol', { class: 'q-next' }, queue.next.map(upNext)), queue.next_note ? h('p', { class: 'q-note' }, queue.next_note) : null),
        h('section', {}, h('h2', {}, 'Finished lately'), h('ul', { class: 'q-recent' }, queue.recent.map(finished)))));
    board.ready = follow(claude, (status) => {
      const next = merge(shown, status, clock());
      if (next.some((r, i) => r !== shown[i])) { shown = next; draw(); }
    });
    return board;
  }

  root.TF = root.TF || {};
  root.TF.queue = { render, estimate, clean, merge, follow, when, span };
  if (typeof module === 'object' && module.exports) module.exports = root.TF.queue;
})(typeof window !== 'undefined' ? window : globalThis);
