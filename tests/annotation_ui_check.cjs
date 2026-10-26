// Run: node tests/annotation_ui_check.cjs (no browser dependencies).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('app/annotation/main.py', 'utf8');
const script = html.split('<script>')[1].split('</script>')[0].replace('};init();', '};');
const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, {value: '', checked: false, textContent: ''});
  return elements.get(id);
};
const canvas = element('#canvas');
Object.assign(canvas, {width: 1920, height: 1080,
  getBoundingClientRect: () => ({left: 20, top: 10, width: 960, height: 540}),
  getContext: () => ({drawImage(){}, strokeRect(){}, fillRect(){}}), setPointerCapture(){}});
const context = vm.createContext({document: {querySelector: element}, window: {},
  Image: class {complete = true;}, confirm: () => true, console});
vm.runInContext(script, context);
vm.runInContext(`
  const p = point({clientX: 500, clientY: 280});
  if (p.x !== 960 || p.y !== 540) throw Error('CSS resize coordinate mapping');
  c.onpointerdown({clientX:120,clientY:110,pointerId:1});
  c.onpointermove({clientX:220,clientY:160}); c.onpointerup();
`, context);
const boxes = () => JSON.parse(vm.runInContext('JSON.stringify(boxes)', context));
assert.deepEqual(boxes(), [[200, 200, 400, 300]]);
vm.runInContext(`
  c.onpointerdown({clientX:500,clientY:300,pointerId:2});
  c.onpointermove({clientX:600,clientY:350}); c.onpointerup();
`, context);
assert.equal(boxes().length, 2);
vm.runInContext(`
  c.onpointerdown({clientX:170,clientY:135,pointerId:3});
  c.onpointermove({clientX:180,clientY:145}); c.onpointerup();
`, context);
assert.deepEqual(boxes()[0], [220, 220, 420, 320]);
vm.runInContext(`
  c.onpointerdown({clientX:230,clientY:170,pointerId:4});
  c.onpointermove({clientX:250,clientY:190}); c.onpointerup();
`, context);
assert.deepEqual(boxes()[0], [220, 220, 460, 360]);
vm.runInContext("q('#delete').onclick()", context);
assert.equal(boxes().length, 1);
assert.equal(element('#overlay').checked, false);
console.log('PASS: resized coordinates, multiple boxes, move, resize, delete, overlay default');
