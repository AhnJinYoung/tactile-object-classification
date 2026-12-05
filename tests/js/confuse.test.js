// Confusable-objects block (confuse.js): renders from the page data without a DOM; tables and figures collapsed.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const confuse = require(path.join(SRC, 'confuse.js'));

const h = (tag, attrs, ...kids) => ({ tag, attrs, kids: kids.flat() });
const text = (n) => (typeof n === 'string' ? n : n && n.kids ? n.kids.map(text).join(' ') : '');

test('confuse block: headline first, figures on top, details hold the tables and the pair figures', () => {
  const c = { headline: ['Training objects: of 1481 wrong and false picks ...'],
    top: [{ src: 'reports/v15/confusability/operating_point.webp', caption: 'Offline pick gate' }],
    detail: [{ src: 'reports/v15/confusability/error_split.webp', caption: 'Wrong and false picks by class' }],
    settings: { delta_mm: 5, probe_ok: 0.1 },
    tables: { pairs: { head: ['split', 'target'], rows: [['training objects', 'baseball']] },
      loop: { head: ['split', 'tau'], rows: [] } } };
  const out = confuse.render(c, h, (src, title, caption) => h('figure', { src }, caption));
  assert.equal(out[0].tag, 'h4');
  assert.equal(out[2].attrs.src, c.top[0].src);
  const details = out[out.length - 1];
  assert.equal(details.tag, 'details');
  const s = text(details);
  for (const k of ['Top confusable pairs', 'baseball', 'Wrong and false picks by class', '5 mm']) {
    assert.ok(s.includes(k), k);
  }
  assert.ok(!s.includes('Closed-loop'), 'no closed-loop table without rows');
});
