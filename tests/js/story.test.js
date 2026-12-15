// Story block (story.js): renders from the page data without a DOM, decisions after the first section.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const story = require(path.join(SRC, 'story.js'));

const h = (tag, attrs, ...kids) => ({ tag, attrs, kids: kids.flat() });
const plot = (src, title) => ({ tag: 'figure', src, title });

test('story block: a section video renders as a plot-video figure with its own source', () => {
  const out = story.render({ sections: [{ id: 'v', heading: 'Clips', video: 'reports/v/story/t.mp4' }] }, h, plot);
  assert.deepEqual(out.map((n) => n.tag), ['h4', 'figure']);
  assert.equal(out[1].attrs.class, 'plot-video');
  assert.equal(out[1].kids[0].attrs.src, 'reports/v/story/t.mp4');
});

test('story block: heading, caption, figure and table per section; decisions follow the first section', () => {
  const s = {
    sections: [{ id: 'night', heading: 'The night', caption: 'Plan vs ran.', table: { head: ['a', 'b'], rows: [[1, 'x']] } },
      { id: 'curves', heading: 'Curves', figure: 'reports/v/story/c.webp', level: 3 }],
    decisions: ['first', 'second'],
  };
  const out = story.render(s, h, plot);
  assert.deepEqual(out.map((n) => n.tag), ['h4', 'p', 'div', 'h4', 'ol', 'h3', 'figure']);
  assert.equal(out[4].kids.length, 2);
  assert.equal(out[6].src, 'reports/v/story/c.webp');
  const cells = out[2].kids[0].kids[1].kids[0].kids;
  assert.deepEqual(cells.map((c) => c.kids[0]), ['1', 'x']);
});
