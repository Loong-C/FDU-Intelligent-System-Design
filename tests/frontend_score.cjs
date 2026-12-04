const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const script = fs.readFileSync(path.join(__dirname, '../web/interface.js'), 'utf8');

function viewer() {
  const elements = new Map(), urls = new Map(), revoked = [], decoders = [];
  const el = id => {
    if (!elements.has(id)) elements.set(id, {
      hidden: ['scoreImage', 'scoreControls', 'modePopover'].includes(id), style: {},
      clientWidth: 320, clientHeight: 500, naturalWidth: 800, naturalHeight: 1200, complete: true,
      addEventListener() {}, setAttribute() {}, removeAttribute(key) {delete this[key];}, appendChild() {},
    });
    return elements.get(id);
  };
  vm.runInNewContext(script, {
    document: {getElementById: el, addEventListener() {}, createElementNS() {return {setAttribute() {}};}},
    window: {addEventListener() {}}, ResizeObserver: class {observe() {}},
    URL: {createObjectURL(file) {const url = 'blob:' + urls.size; urls.set(url, file); return url;}, revokeObjectURL(url) {revoked.push(url);}},
    Image: class {
      naturalWidth = 800; naturalHeight = 1200;
      decode() {return new Promise((resolve, reject) => decoders.push({resolve, reject}));}
    },
  });
  const choose = (name, type = 'image/png', size = 100) => {
    el('scoreFile').files = [{name, type, size}];
    return el('scoreFile').onchange();
  };
  return {el, choose, decoders, revoked, urls};
}

test('import, zoom, fit and clear keep the score browser-local and release resources', async () => {
  const {el, choose, decoders, revoked} = viewer();
  const pending = choose('score.png'); decoders[0].resolve(); await pending;
  assert.equal(el('scoreImage').hidden, false);
  assert.equal(el('scoreName').textContent, 'score.png');
  assert.equal(el('scoreControls').hidden, false);
  const initial = parseFloat(el('scoreImage').style.width);
  el('scoreZoomIn').onclick();
  assert.ok(parseFloat(el('scoreImage').style.width) > initial);
  el('scoreFit').onclick();
  assert.equal(parseFloat(el('scoreImage').style.width), initial);
  el('scoreClear').onclick();
  assert.equal(el('scoreImage').src, undefined);
  assert.equal(el('scoreControls').hidden, true);
  assert.deepEqual(revoked, ['blob:0']);
});

test('unsupported, empty and oversized files do not replace an existing score', async () => {
  const {el, choose, decoders, urls} = viewer();
  const pending = choose('valid.png'); decoders[0].resolve(); await pending;
  for (const [type, size] of [['application/pdf', 20], ['image/png', 0], ['image/jpeg', 21*1024*1024]]) {
    await choose('invalid', type, size);
    assert.equal(el('scoreName').textContent, 'valid.png');
    assert.match(el('scoreMessage').textContent, /20 MB/);
    assert.equal(urls.size, 1);
  }
});

test('corrupt image preserves the previous score and reports an error', async () => {
  const {el, choose, decoders, revoked} = viewer();
  const valid = choose('valid.png'); decoders[0].resolve(); await valid;
  const broken = choose('broken.png'); decoders[1].reject(Error('decode failed')); await broken;
  assert.equal(el('scoreImage').src, 'blob:0');
  assert.match(el('scoreMessage').textContent, /无法读取/);
  assert.deepEqual(revoked, ['blob:1']);
});

test('latest file wins if image decoding finishes out of order; clear cancels pending loads', async () => {
  const {el, choose, decoders, revoked} = viewer();
  const first = choose('first.png'), second = choose('second.png');
  decoders[1].resolve(); await second;
  decoders[0].resolve(); await first;
  assert.equal(el('scoreName').textContent, 'second.png');
  assert.deepEqual(revoked, ['blob:0']);
  const third = choose('third.png'); el('scoreClear').onclick();
  decoders[2].resolve(); await third;
  assert.equal(el('scoreImage').hidden, true);
  assert.equal(el('scoreImage').src, undefined);
  assert.deepEqual(revoked, ['blob:0', 'blob:1', 'blob:2']);
});
