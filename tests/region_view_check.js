// Prueba el código generado de la vista antes y después de que la salida del notebook sea visible.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const start = html.indexOf('(function initializeRegionView()');
const end = html.indexOf('})();', start) + 5;
assert(start >= 0 && end > start);
const code = html.slice(start,end);
const mapName = code.match(/const map = (\w+),/)[1];

for(const initiallyVisible of [true,false]) {
  const container = {isConnected:true, clientWidth:initiallyVisible ? 900 : 0, clientHeight:650};
  const frames = [], fits = [], calls = [];
  let resized, disconnected = false;
  const map = {getContainer:()=>container, invalidateSize:options=>calls.push(options),
    fitBounds:(bounds,options)=>fits.push([bounds,options]), once() {}};
  const context = {[mapName]:map, requestAnimationFrame:fn=>frames.push(fn),
    ResizeObserver:class {
      constructor(fn) {resized=fn;}
      observe(value) {assert.equal(value,container);}
      disconnect() {disconnected=true;}
    }};
  const flush = () => {while(frames.length) frames.shift()();};
  vm.runInNewContext(code,context);
  flush();
  assert.equal(fits.length,initiallyVisible ? 1 : 0);
  container.clientWidth=900;
  resized(); flush();
  assert.equal(fits.length,1);
  assert.equal(calls[0].pan,false);
  assert.equal(fits[0][1].animate,false);
  assert(disconnected);
  // Cambiar el tamaño después no debe deshacer el desplazamiento ni el zoom del usuario.
  resized(); flush();
  assert.equal(fits.length,1);
}
// Los navegadores antiguos igual se ajustan cuando una salida oculta pasa a ser visible.
{
  const container={isConnected:true,clientWidth:0,clientHeight:650};
  const callbacks=[], fits=[];
  const map={getContainer:()=>container,invalidateSize() {},fitBounds:bounds=>fits.push(bounds)};
  vm.runInNewContext(code,{[mapName]:map,requestAnimationFrame:fn=>callbacks.push(fn),
    setTimeout:fn=>callbacks.push(fn)});
  callbacks.shift()();
  assert.equal(fits.length,0);
  container.clientWidth=900;
  while(callbacks.length) callbacks.shift()();
  assert.equal(fits.length,1);
}
console.log('Region view: visible/hidden output, delayed sizing, fallback and no later recentering verified.');
