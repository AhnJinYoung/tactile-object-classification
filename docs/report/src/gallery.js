// Objects tab, YCB objects: one box per object of the YCB mesh catalogue (one three-quarter picture, name, material,
// mass and a Training / Eval / Out choice), in three groups stacked in that order. A changed choice only marks its box
// as pending; Refresh at the top moves every pending box to its group and saves the split (selection.js). Data from
// runs/dev/objects/objects.json (tacfind/report/gallery.py) as inlined by tacfind/report/page.py, whose splits come
// from tacfind/envs/ycb.py. Pictures are cells of one sprite (tacfind/report/sprites.py), set when a box nears the view.
(function (root) {
  'use strict';
  if (typeof module === 'object' && module.exports && !(root.TF && root.TF.selection)) require('./selection.js');
  if (typeof module === 'object' && module.exports && !root.TF.showcase) require('./showcase.js');
  const S = root.TF.selection;
  const VIEW = 'threequarter';
  const num = (x, digits = 3) => Number(Number(x).toPrecision(digits));

  /** Cards in catalogue order: {name, title, material, mass, image, repo, group (applied), choice (pending)}. */
  function objectCards(gallery) {
    const sprite = gallery.sprites[VIEW];
    return gallery.objects.map((o) => {
      const repo = S.repoState(o.split), cell = o.images ? o.images[VIEW] : undefined;
      return {
        name: o.name, title: o.name.replace(/_/g, ' '), repo, group: repo, choice: repo,
        material: `${o.material}${o.kind && o.kind !== 'rigid' ? `, ${o.kind}` : ''}`,
        mass: `${num(o.mass_g)} g${o.mass_estimate ? ' (estimate)' : ''}`,
        image: sprite && cell !== undefined ? { sprite, cell } : null,
      };
    });
  }

  // Sets a sprite cell's background (which loads the sprite) once it nears the viewport; at once without the API.
  const lazy = root.IntersectionObserver ? new root.IntersectionObserver((seen, obs) => {
    for (const e of seen) if (e.isIntersecting) { e.target.style.cssText = e.target.dataset.bg; obs.unobserve(e.target); }
  }, { rootMargin: '600px 0px' }) : { observe: (el) => { el.style.cssText = el.dataset.bg; } };

  function cardEl(h, c, onPick) {
    const pic = h('span', 'ycbimg');
    if (c.image) {
      pic.setAttribute('role', 'img');
      pic.setAttribute('aria-label', `${c.title}, three-quarter view`);
      pic.dataset.bg = root.TF.showcase.thumbStyle(c.image.sprite, c.image.cell);
      lazy.observe(pic);
    } else pic.textContent = 'no picture';
    const choices = h('div', 'ycbchoice');
    choices.setAttribute('role', 'radiogroup');
    choices.setAttribute('aria-label', `${c.title}: use`);
    const buttons = S.STATES.map((st) => {
      const b = h('button', 'ycbopt', h('span', 'ycbbox'), S.LABEL[st]);
      Object.assign(b, { type: 'button' });
      b.dataset.state = st;
      b.setAttribute('role', 'radio');
      b.addEventListener('click', () => onPick(c, st));
      choices.append(b);
      return b;
    });
    const note = h('p', 'ycbpending', '');
    const card = h('article', 'ycbcard', pic, h('h4', '', c.title),
      h('p', 'ycbfacts', h('span', '', c.material), h('span', '', c.mass)), choices, note);
    card.id = `obj-${c.name}`;
    const paint = () => {
      for (const b of buttons) b.setAttribute('aria-checked', String(b.dataset.state === c.choice));
      card.classList.toggle('pending', c.choice !== c.group);
      note.textContent = c.choice !== c.group ? `Moves to ${S.LABEL[c.choice]} on Refresh` : '';
    };
    return { card, paint };
  }

  function render(container, data) {
    const h = (tag, cls, ...kids) => { const e = root.document.createElement(tag); if (cls) e.className = cls; e.append(...kids); return e; };
    const g = data.gallery;
    if (!g) {
      container.replaceChildren(h('h2', '', 'YCB objects'), h('p', 'empty', 'The object gallery has not been rendered yet: run python scripts/report.py --objects.'));
      return;
    }
    const cards = objectCards(g), store = S.viewerStore();
    let touched = false;
    const els = new Map(cards.map((c) => [c, cardEl(h, c, (cc, st) => { touched = true; cc.choice = st; paint(); })]));
    const groups = Object.fromEntries(S.STATES.map((st) => [st, { head: h('h3', ''), grid: h('div', 'ycbgrid') }]));
    const refreshBtn = h('button', 'primary ycbrefresh', ''), copyBtn = h('button', '', 'Copy split');
    refreshBtn.type = copyBtn.type = 'button';
    const status = h('span', 'ycbstatus', ''), counts = h('span', 'ycbcounts', '');
    status.setAttribute('role', 'status');
    const ta = h('textarea', 'code');
    Object.assign(ta, { readOnly: true, spellcheck: false, hidden: true, rows: 5 });
    ta.setAttribute('aria-label', 'Split as JSON');

    function paint() {  // boxes to their applied group (catalogue order kept), counts, Refresh state
      for (const c of cards) els.get(c).paint();
      for (const st of S.STATES) {
        const mine = cards.filter((c) => c.group === st);
        groups[st].grid.replaceChildren(...mine.map((c) => els.get(c).card));
        groups[st].head.textContent = `${S.LABEL[st]} (${mine.length})`;
      }
      const n = S.pending(cards).length;
      refreshBtn.textContent = n ? `Refresh (${n} to move)` : 'Refresh';
      refreshBtn.disabled = n === 0;
      const changed = cards.filter((c) => c.group !== c.repo).length;
      counts.textContent = `${S.STATES.map((st) => `${S.LABEL[st]} ${cards.filter((c) => c.group === st).length}`).join(' · ')}` +
        ` · ${changed} differ from the repository`;
    }
    refreshBtn.addEventListener('click', () => {
      touched = true;
      const moved = S.refresh(cards);
      paint();
      status.textContent = `${moved} moved. Saving...`;
      store.save(S.splitOf(cards), (ok) => {
        status.textContent = ok ? `${moved} moved. Split saved.` : `${moved} moved. Not saved here (sign in as the owner, or copy the split).`;
      });
    });
    copyBtn.addEventListener('click', () => {
      const text = `${JSON.stringify(S.splitOf(cards), null, 1)}\n`;
      const fallback = () => { ta.value = text; ta.hidden = false; ta.focus(); ta.select(); status.textContent = 'Clipboard refused: the split is selected below, press Ctrl+C or Cmd+C.'; };
      try { root.navigator.clipboard.writeText(text).then(() => { ta.hidden = true; status.textContent = 'Split copied (applied groups only).'; }, fallback); } catch (e) { fallback(); }
    });
    const bar = h('div', 'panel ycbbar', h('div', 'row', refreshBtn, copyBtn, counts, status),
      h('p', 'muted', 'Pick Training, Eval or Out on each object. A changed box is marked; Refresh moves the marked boxes to their groups and saves the split. Copy split gives the applied split as JSON. The training set itself is in tacfind/envs/ycb.py.'), ta);
    const sections = S.STATES.map((st) => h('section', `ycbgroup ycb-${st}`, groups[st].head, groups[st].grid));
    container.replaceChildren(bar, h('h2', '', `YCB objects (${cards.length})`), ...sections);
    paint();
    store.ready.then((ok) => (ok ? store.load() : null)).then((split) => {
      if (!split || touched) return;  // a click before the stored split arrived wins
      S.restore(cards, split);
      paint();
      status.textContent = 'Your saved split is shown.';
    }).catch(() => {});
  }

  const api = { objectCards, render };
  root.TF = root.TF || {};
  root.TF.gallery = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
