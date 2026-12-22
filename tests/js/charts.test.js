// Chart helpers, the results tab's grouping of metrics by stage and the reports tab's version choice (no DOM needed).
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { SRC } = require('./reference.js');
const charts = require(path.join(SRC, 'charts.js'));
const results = require(path.join(SRC, 'results.js'));

test('ticks are round numbers inside the range', () => {
  assert.deepStrictEqual(charts.ticks(0, 1, 4), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepStrictEqual(charts.ticks(-0.05, 1.05, 3), [0, 0.5, 1]);
  assert.deepStrictEqual(charts.ticks(1200, 98000, 3), [25000, 50000, 75000]);
});

test('number format', () => {
  assert.equal(charts.fmt(1234567), '1.23M');
  assert.equal(charts.fmt(51234), '51.2k');
  assert.equal(charts.fmt(0.12345), '0.123');
  assert.equal(charts.fmt(null), '–');
});

test('metrics group under the stage that logs them; shared ones under "Across stages"', () => {
  const curves = { step: [1, 2, 3, 4], stage: ['a', 'a', 'b', 'b'],
    metrics: { 'loss/x': [1, 0.5, null, null], 'loss/ppo': [null, null, 2, 1], 'perf/sps': [5, 5, 6, 6], 'conf/none': [null, null, null, null] } };
  assert.deepStrictEqual([...results.metricGroups(curves)], [['Stage a', ['loss/x']], ['Stage b', ['loss/ppo']], ['Across stages', ['perf/sps']]]);
  assert.deepStrictEqual(results.stagesOf(curves), [{ name: 'a', x0: 1 }, { name: 'b', x0: 3 }]);
});

test('reports tab: the hash names a version; otherwise the newest (first) is shown', () => {
  const reports = require(path.join(SRC, 'reports.js'));
  const versions = [{ version: 'v4' }, { version: 'v3' }];
  assert.equal(reports.hashVersion('#reports/v3'), 'v3');
  assert.equal(reports.hashVersion('#reports'), null);
  assert.equal(reports.pick(versions, 'v3').version, 'v3');
  assert.equal(reports.pick(versions, null).version, 'v4');
  assert.equal(reports.pick(versions, 'v9').version, 'v4');
  assert.equal(reports.pick([], null), null);
});

test('showcase: pad forces over the limit carry a text marker, not only a colour', () => {
  const showcase = require(path.join(SRC, 'showcase.js'));
  assert.equal(showcase.forceText(60.04, 50), '60.0 ▲ over 50 N');
  assert.equal(showcase.forceText(12.34, 50), '12.3');
  assert.equal(showcase.forceText(null, 50), 'n/a');
});

test('showcase: a tile picture is its cell of the group sprite', () => {
  const showcase = require(path.join(SRC, 'showcase.js'));
  const sp = { src: 's.webp', cols: 8, rows: 3, w: 240, h: 66 };
  assert.match(showcase.thumbStyle(sp, 9), /background-size:800% 300%;background-position:14\.28\d*% 50%;aspect-ratio:240 \/ 66/);
  assert.match(showcase.thumbStyle({ ...sp, cols: 1, rows: 1 }, 0), /background-position:0% 0%/);
});

test('showcase: a tile of a joined clip plays its time span, a single clip plays whole', () => {
  const showcase = require(path.join(SRC, 'showcase.js'));
  assert.equal(showcase.clipSrc({ clip: 'p.mp4', start: 10.1, end: 20.2 }), 'p.mp4#t=10.1,20.2');
  assert.equal(showcase.clipSrc({ clip: 'a.mp4' }), 'a.mp4');
});

test('perception: a version report shows its summary and only the figures it has, health left to reports.js', () => {
  const perception = require(path.join(SRC, 'perception.js'));
  const h = (tag, attrs, ...kids) => ({ tag, kids: kids.flat() });
  const plot = (src) => ({ tag: 'figure', src });
  const nodes = perception.detail({ perception: { line: 'Latest: x.' }, figures: { recognition: 'r.webp', health: 'h.webp' } }, h, plot);
  assert.equal(nodes[0].kids[0], 'Latest: x.');
  assert.deepStrictEqual(nodes.filter((n) => n.tag === 'figure').map((n) => n.src), ['r.webp']);
  assert.equal(perception.num(0.123), '0.12');
  assert.equal(perception.num(null), 'n/a');
});
