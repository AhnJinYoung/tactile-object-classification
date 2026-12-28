// A tiny DOM for Node tests of page code that builds elements (no layout, no CSS): createElement, children, text,
// classes, attributes, dataset, events (onclick / onchange / addEventListener), and querySelectorAll for one compound
// selector (tag, .class, [attr], [attr="value"]). Used by tests/js/gso_edit_ui.test.js.
class Node {
  constructor(tag) {
    Object.assign(this, { tagName: tag.toUpperCase(), children: [], parentNode: null, attrs: {}, dataset: {}, style: {},
      hidden: false, listeners: {}, _text: '' });
    this.classList = {
      contains: (c) => this.className.split(/\s+/).includes(c),
      toggle: (c, on) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        if (on ?? !set.has(c)) set.add(c); else set.delete(c);
        this.className = [...set].join(' ');
      },
    };
    this.className = '';
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(this.tagName)) this.value = '';
  }
  get childElementCount() { return this.children.filter((c) => c instanceof Node).length; }
  get firstChild() { return this.children[0] ?? null; }
  get textContent() { return this._text + this.children.map((c) => (c instanceof Node ? c.textContent : String(c))).join(''); }
  set textContent(t) { this.children = []; this._text = String(t); }
  append(...kids) { for (const k of kids) { if (k === '' || k == null) continue; if (k instanceof Node) k.parentNode = this; this.children.push(k); } }
  prepend(...kids) { const old = this.children; this.children = []; this.append(...kids); this.children.push(...old); }
  replaceChildren(...kids) { this.children = []; this._text = ''; this.append(...kids); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatch(type, ev = {}) {
    const event = { target: this, currentTarget: this, preventDefault() {}, ...ev };
    if (this[`on${type}`]) this[`on${type}`](event);
    for (const fn of this.listeners[type] || []) fn(event);
  }
  click() { if (this.tagName === 'INPUT' && this.type === 'checkbox') { this.checked = !this.checked; this.dispatch('change'); } else this.dispatch('click'); }
  matches(sel) {
    const m = sel.match(/^([a-z0-9]*)((?:\.[\w-]+)*)((?:\[[\w-]+(?:="[^"]*")?\])*)$/i);
    if (!m) throw new Error(`selector not supported: ${sel}`);
    if (m[1] && this.tagName !== m[1].toUpperCase()) return false;
    if (m[2] && !m[2].slice(1).split('.').every((c) => this.classList.contains(c))) return false;
    for (const [, k, v] of m[3].matchAll(/\[([\w-]+)(?:="([^"]*)")?\]/g)) {
      const val = k.startsWith('data-') ? this.dataset[k.slice(5)] : this.attrs[k];
      if (val === undefined || (v !== undefined && val !== v)) return false;
    }
    return true;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (n) => { for (const c of n.children) if (c instanceof Node) { if (!c.hiddenTree && c.matches(sel)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
  closest(sel) { for (let n = this; n; n = n.parentNode) if (n instanceof Node && n.matches(sel)) return n; return null; }
  getBoundingClientRect() { return { top: 0, left: 0, width: 0, height: 0 }; }
  scrollIntoView() {}
  focus() {}
  select() {}
}

// A window-like root: document, Option, IntersectionObserver-less lazy loading, localStorage (Map-backed).
function makeRoot() {
  const store = new Map();
  const document = { createElement: (t) => new Node(t), createElementNS: (ns, t) => new Node(t), addEventListener() {}, body: new Node('body') };
  return {
    document, Node,
    Option: function Option(text, value) { const o = new Node('option'); o.textContent = text; o.value = value; return o; },
    localStorage: { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)), store },
    navigator: {},
  };
}

module.exports = { Node, makeRoot };
