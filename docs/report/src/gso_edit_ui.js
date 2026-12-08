// Objects tab, GSO types: the controls for correcting our type labels by hand (gso_edits.js holds the logic). A bar
// at the top of the section (count, where the edits are kept, select several, my changes, copy / download / load,
// reset), the "Taken out, not placed yet" tray, the controls on every object and type card, the "Move to..." chooser
// and the bar of a multiple selection. gso_groups.js builds the editor and calls back here on every repaint.
(function (root) {
  'use strict';
  const title = (name) => name.replace(/_/g, ' ');
  const STATUS = {
    loading: 'Checking your account for saved changes...',
    account: 'Saved to your account: the same on every device where you open this page signed in.',
    browser: 'Saved in this browser only (Copy or Download them to keep them elsewhere).',
    fail: 'Could not save to your account just now; kept in this browser. Try again or Download them.',
    none: 'Not saved: this browser keeps no data for this page. Copy or Download your changes before you leave.',
  };

  // opt: {h, ED (gsoEdits), base (generated gso), edits(), view() (edited gso), commit(edits, anchor), tile(k, cls)}.
  function editor(opt) {
    const { h, ED, base } = opt, sel = new Set();
    let selectMode = false, status = 'browser';
    const button = (label, onclick, cls = '') => { const b = h('button', `gse-btn ${cls}`, label); b.type = 'button'; b.onclick = onclick; return b; };
    const check = (label, checked, onchange, cls = '') => {
      const c = h('input'); c.type = 'checkbox'; c.checked = checked; c.onchange = () => onchange(c.checked, c);
      return h('label', `gse-check ${cls}`, c, ` ${label}`);
    };
    const tryCommit = (fn, anchor) => { try { opt.commit(fn(), anchor); return null; } catch (err) { return err.message; } };

    // Bar: what is changed, where it is kept, and the actions on all changes.
    const count = h('b'), where = h('span', 'gse-where'), list = h('ol', 'gse-list'), msg = h('p', 'gse-msg');
    const listBox = h('div', 'gse-panel'), loadBox = h('div', 'gse-panel'), confirmBox = h('div', 'gse-panel gse-confirm');
    [listBox, loadBox, confirmBox].forEach((b) => { b.hidden = true; });
    const toggle = (box) => { const open = box.hidden; [listBox, loadBox, confirmBox].forEach((b) => { b.hidden = true; }); box.hidden = !open; };
    const selBtn = button('Select several', () => { selectMode = !selectMode; if (!selectMode) sel.clear(); opt.commit(opt.edits()); });
    const say = (text) => { msg.textContent = text; };
    async function copy() {
      const text = ED.serialize(opt.edits());
      try { await root.navigator.clipboard.writeText(text); say('Copied. Paste it to Claude in the chat.'); } catch (err) {
        paste.value = text; loadBox.hidden = false; paste.select(); say('This browser blocked copying: the changes are in the box below, select and copy them.');
      }
    }
    async function download() {
      const dl = root.claude && root.claude.use ? await root.claude.use('downloads') : null;
      if (!dl) { say('Downloads are not available here: use Copy my changes.'); return; }
      const data = ED.serialize(opt.edits());
      try { await dl.save({ filename: 'gso-type-changes.json', data }); say('Downloaded gso-type-changes.json.'); } catch (err) {
        say(err && err.code === 'declined' ? 'Download cancelled.' : 'Download failed: use Copy my changes.');
      }
    }
    const paste = h('textarea', 'gse-paste');
    Object.assign(paste, { rows: 5, placeholder: 'Paste changes copied from this page here, or choose a file below.' });
    paste.setAttribute('aria-label', 'Changes to load');
    const file = h('input');
    Object.assign(file, { type: 'file', accept: '.json,application/json,text/plain' });
    file.onchange = async () => { if (file.files[0]) paste.value = await file.files[0].text(); };
    function load() {
      try {
        const { edits, ignored } = ED.parse(base, paste.value);
        opt.commit(edits);
        say(`Loaded ${ED.count(edits)} changes${ignored ? ` (${ignored} for objects or types not on this page were left out)` : ''}. They replace the changes you had.`);
        loadBox.hidden = true;
      } catch (err) { say(`Not loaded: ${err instanceof SyntaxError ? 'the text is not complete JSON.' : err.message}`); }
    }
    loadBox.append(h('p', '', 'Load changes: they replace your current changes.'), paste, h('label', 'gse-file', 'or a file: ', file),
      h('div', 'gse-row', button('Load these changes', load, 'main'), button('Cancel', () => { loadBox.hidden = true; })));
    const bar = h('div', 'gse-bar',
      h('p', 'gse-help', 'Fix our labels by hand. Untick "In this type" to take an object out (it waits in the tray at the top); "Move to..." puts it into another type or a new one; "Use this one" makes it the dataset pick of its type. "Select several" moves many objects at once (or shift-click pictures). Your changes are a layer over our labels: Claude writes them into the types file later.'),
      h('div', 'gse-row', count, where),
      h('div', 'gse-row', selBtn, button('Show my changes', () => toggle(listBox)), button('Copy my changes', copy),
        button('Download my changes', download), button('Load changes', () => toggle(loadBox)),
        button('Reset all my changes', () => toggle(confirmBox), 'warn')),
      msg, listBox, loadBox, confirmBox);

    // Tray, multiple selection bar, Move to... chooser.
    const tray = h('div', 'gse-tray'), selBar = h('div', 'gse-selbar'), panel = h('div', 'gse-overlay');
    panel.hidden = true;
    panel.setAttribute('role', 'dialog');
    panel.onclick = (ev) => { if (ev.target === panel) panel.hidden = true; };
    root.document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') panel.hidden = true; });
    function chooser(names, anchor) {
      const view = opt.view(), counts = {};
      for (const o of view.objects) if (o.type) counts[o.type] = (counts[o.type] || 0) + 1;
      const find = h('input'), box = h('div', 'gse-types'), err = h('p', 'gse-msg');
      Object.assign(find, { type: 'search', placeholder: 'Find a type' });
      find.setAttribute('aria-label', 'Find a type');
      const go = (type, family = null) => {
        const e = tryCommit(() => ED.move(base, opt.edits(), names, type, family), anchor);
        if (e) err.textContent = e; else { panel.hidden = true; sel.clear(); }
      };
      const fill = () => {
        const q = find.value.trim().toLowerCase();
        box.replaceChildren(...Object.entries(view.types.families).map(([f, types]) => {
          const shown = types.filter((t) => !q || t.toLowerCase().includes(q) || f.includes(q));
          return shown.length ? h('div', '', h('h4', '', f), ...shown.map((t) => button(`${t} (${counts[t] || 0})`, () => go(t), 'gse-type'))) : '';
        }));
      };
      find.oninput = fill;
      const name = h('input'), fam = h('select');
      Object.assign(name, { type: 'text', placeholder: 'Name of the new type' });
      name.setAttribute('aria-label', 'Name of the new type');
      fam.setAttribute('aria-label', 'Family of the new type');
      fam.append(new root.Option('Choose its family', ''), ...Object.keys(base.types.families).map((f) => new root.Option(f, f)));
      panel.replaceChildren(h('div', 'gse-dialog',
        h('h3', '', names.length === 1 ? `Move ${title(names[0])} to...` : `Move ${names.length} objects to...`), find, box,
        h('details', 'gse-new', h('summary', '', 'New type...'), h('div', 'gse-row', name, fam, button('Create and move', () => go(name.value, fam.value || '?'), 'main'))),
        err, h('div', 'gse-row', button('Take out (no type yet)', () => go(null)), button('Cancel', () => { panel.hidden = true; }))));
      fill();
      panel.hidden = false;
      find.focus();
    }

    // Controls under one object's picture (type cards and tray); shift-click on the picture selects it.
    function decorate(fig, k) {
      const o = opt.view().objects[k], name = o.name, view = opt.view();
      const ctl = h('div', 'gse-ctl');
      if (o.type) ctl.append(check('In this type', true, (on, c) => { if (!on) tryCommit(() => ED.move(base, opt.edits(), [name], null), c); }));
      ctl.append(button('Move to...', (ev) => chooser([name], ev.currentTarget)));
      if (o.type && view.types.picks[o.type] === k) ctl.append(h('span', 'gse-tag pick', 'Dataset pick'));
      else if (o.type) ctl.append(button('Use this one', (ev) => tryCommit(() => ED.setPick(base, opt.edits(), name), ev.currentTarget)));
      if (o.changed) ctl.append(h('span', 'gse-tag mine', o.type ? `Changed by you (was ${o.origType})` : `Taken out of ${o.origType}`),
        button(o.type ? 'Undo' : 'Put back', (ev) => tryCommit(() => ED.undo(base, opt.edits(), 'move', name), ev.currentTarget)));
      if (selectMode) ctl.prepend(check('Select', sel.has(name), (on) => { if (on) sel.add(name); else sel.delete(name); paintSel(); }, 'gse-sel'));
      fig.classList.toggle('gse-selected', sel.has(name));
      fig.classList.toggle('gse-changed', !!o.changed);
      fig.addEventListener('click', (ev) => {
        if (!ev.shiftKey || ev.target.closest('.gse-ctl')) return;
        ev.preventDefault();
        if (sel.has(name)) sel.delete(name); else sel.add(name);
        if (!selectMode) { selectMode = true; opt.commit(opt.edits()); } else { fig.classList.toggle('gse-selected', sel.has(name)); paintSel(); }
      });
      fig.append(ctl);
      return fig;
    }

    // Type card controls: the pick's origin, "no object from this type", and the changed mark.
    function typeControls(r) {
      const view = opt.view(), by = view.types.pickBy[r.type], dropped = view.types.dropped.includes(r.type);
      const mine = opt.edits().dropped.includes(r.type);
      const out = h('div', 'gse-typectl');
      if (by === 'you') out.append(h('span', 'gse-tag mine', 'Pick chosen by you'), button('Undo', (ev) => tryCommit(() => ED.undo(base, opt.edits(), 'pick', r.type), ev.currentTarget)));
      if (by === 'file') out.append(h('span', 'gse-tag', 'Pick chosen earlier (in the types file)'));
      if (by === 'auto') out.append(h('span', 'gse-tag', 'Pick by the simple rule (the proposed pick was moved out or the type is new)'));
      const c = check('No object from this type in the dataset', dropped, (on, el) => tryCommit(() => ED.setDropped(base, opt.edits(), r.type, on), el));
      if (dropped && !mine) c.firstChild.disabled = true;  // dropped in the types file itself
      out.append(c);
      return out;
    }
    const mark = (type) => (opt.view().types.touched.includes(type) ? h('span', 'gse-tag mine', 'changed by you') : '');

    function paintSel() {
      selBar.hidden = !sel.size;
      const names = [...sel];
      selBar.replaceChildren(h('b', '', `${names.length} selected`),
        button('Move to...', (ev) => chooser(names, ev.currentTarget), 'main'),
        button('Take out', (ev) => { if (!tryCommit(() => ED.move(base, opt.edits(), names, null), ev.currentTarget)) sel.clear(); }),
        button('Clear selection', () => { sel.clear(); opt.commit(opt.edits()); }));
    }
    // Refreshes the bar, the change list, the confirm box and the tray (call on every repaint).
    function paint() {
      const e = opt.edits(), view = opt.view(), n = ED.count(e);
      count.textContent = n ? `${n} change${n === 1 ? '' : 's'} by you.` : 'No changes by you yet.';
      where.textContent = ` ${STATUS[status]}`;
      selBtn.textContent = selectMode ? 'Stop selecting' : 'Select several';
      selBtn.setAttribute('aria-pressed', String(selectMode));
      list.replaceChildren(...ED.changes(base, e).map((c) => h('li', '', `${c.text} `, button('Undo', () => opt.commit(ED.undo(base, opt.edits(), c.kind, c.key))))));
      listBox.replaceChildren(n ? list : h('p', 'muted', 'No changes yet.'));
      confirmBox.replaceChildren(h('p', '', `Reset all ${n} changes? The page goes back to our labels.`),
        h('div', 'gse-row', button('Yes, reset all', () => { confirmBox.hidden = true; sel.clear(); opt.commit(ED.empty()); say('All your changes were reset.'); }, 'warn'),
          button('No', () => { confirmBox.hidden = true; })));
      const out = view.objects.map((o, k) => (o.changed && !o.type ? k : -1)).filter((k) => k >= 0);
      tray.hidden = !out.length;
      tray.replaceChildren(h('h3', '', `Taken out, not placed yet (${out.length})`),
        h('p', 'muted', 'These objects belong to no type now. Use "Move to..." to place them, or "Put back".'),
        h('div', 'gsg-alone', ...out.map((k) => decorate(opt.tile(k, 'gsg-member'), k))));
      paintSel();
    }
    const setStatus = (s) => { status = s; where.textContent = ` ${STATUS[s]}`; };
    return { bar, tray, selBar, panel, decorate, typeControls, mark, paint, setStatus };
  }

  const api = { editor, STATUS };
  root.TF = root.TF || {};
  root.TF.gsoEditUI = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
