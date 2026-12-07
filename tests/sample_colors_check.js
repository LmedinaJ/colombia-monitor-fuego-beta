// Prueba el JS generado del canvas con pequeños sustitutos de Leaflet/DOM.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
for (const match of html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)) {
  new vm.Script(match[1]);
}
const start = html.indexOf('const sampleColors =');
const end = html.indexOf('const panel = L.control', start);
const drawing = html.indexOf('function updateDrawingStyle()', end);
const drawingEnd = html.indexOf("map.on('draw:created'", drawing);
assert(start >= 0 && end > start && drawing > end && drawingEnd > drawing);
const initial = html.slice(start, end);
const code = initial + html.slice(drawing, drawingEnd);
const controlName = code.match(/(\w+)\.setDrawingOptions/)[1];

for (const saved of [null, '{"0":"#123abc","1":"invalid"}', 'broken JSON']) {
  const context = {L: {}, localStorage: {getItem: () => saved}};
  vm.runInNewContext(initial + ';globalThis.colors = sampleColors;', context);
  assert.equal(context.colors[0], saved && saved.startsWith('{') ? '#123abc' : '#0066ff');
  assert.equal(context.colors[1], '#ff3333');
}

for (const blocked of [false, true]) {
  let stored;
  const inputs = {'.rf-color-nonfire': {}, '.rf-color-fire': {}};
  const layers = [];
  const group = {eachLayer: fn => layers.forEach(fn), addLayer: layer => layers.push(layer),
    clearLayers: () => {layers.length = 0;}};
  const polygon = () => ({setStyle(value) {this.style = value;}, bindTooltip() {}});
  const marker = (_, options) => ({icon: options.icon, setIcon(value) {this.icon = value;}, bindTooltip() {}});
  const draw = {setDrawingOptions(value) {this.options = value;}};
  const context = {assert, group, layers, inputs, draw, selector: {value: '0'},
    panelNode: {querySelector: name => inputs[name]},
    localStorage: {
      getItem() {if (blocked) throw Error('blocked'); return null;},
      setItem(_, value) {if (blocked) throw Error('blocked'); stored = value;},
    },
    L: {divIcon: options => options, marker,
      geoJSON(data, options) {return {eachLayer(fn) {
        data.features.forEach(feature => {
          const layer = feature.geometry.type === 'Point' ? options.pointToLayer(feature, [0, 0]) : polygon();
          layer.feature = feature; fn(layer);
        });
      }};},
    },
    crypto: {randomUUID: () => 'test-id'}, [controlName]: draw};
  vm.runInNewContext(code + `
    const nonfire = {type:'Feature',geometry:{type:'Polygon',coordinates:[]},properties:{class_id:0,sample_id:'a'}};
    const fire = {type:'Feature',geometry:{type:'Point',coordinates:[0,0]},properties:{class_id:1,sample_id:'b'}};
    populate({type:'FeatureCollection',features:[nonfire,fire]});
    assert.equal(layers[0].style.color, '#0066ff');
    assert.equal(layers[0].style.fillColor, '#0066ff');
    assert(layers[1].icon.html.includes('#ff3333'));
    const original = JSON.stringify([nonfire.properties,fire.properties]);
    inputs['.rf-color-nonfire'].value = '#ff00ff'; inputs['.rf-color-nonfire'].oninput();
    assert.equal(layers[0].style.color, '#ff00ff');
    assert.equal(draw.options.rectangle.shapeOptions.fillColor, '#ff00ff');
    assert(draw.options.marker.icon.html.includes('#ff00ff'));
    inputs['.rf-color-fire'].value = '#00ffff'; inputs['.rf-color-fire'].oninput();
    assert(layers[1].icon.html.includes('#00ffff'));
    selector.value = '1'; selector.onchange();
    assert.equal(draw.options.polygon.shapeOptions.color, '#00ffff');
    assert(draw.options.marker.icon.html.includes('#00ffff'));
    const next = {type:'Feature',geometry:{type:'Point',coordinates:[0,0]},properties:{class_id:0}};
    populate({type:'FeatureCollection',features:[next]});
    assert(layers[0].icon.html.includes('#ff00ff'));
    assert.equal(JSON.stringify([nonfire.properties,fire.properties]), original);
    inputs['.rf-color-nonfire'].value = 'invalid'; inputs['.rf-color-nonfire'].oninput();
    assert.equal(sampleColors[0], '#ff00ff');
  `, context);
  if (!blocked) {
    assert.equal(JSON.parse(stored)['0'], '#ff00ff');
    assert.equal(JSON.parse(stored)['1'], '#00ffff');
  }
}
console.log('Sample colors: blue/red defaults, live styling, loaded/new samples, storage and labels verified.');
