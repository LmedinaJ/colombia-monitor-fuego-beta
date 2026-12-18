// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Visor de la clasificación mensual por macroregión (rf_macroregion_monthly)
// La que sube el cuaderno de macroregion/ (M_3): una imagen por región y mes, r14_2026-10, con las bandas fire (1 fuego,
// 0 no fuego, 255 sin dato), probability (× 100) y dayOfYear (día de la observación del mosaico).
//
// Elige un mes y una región (o todas las que tienen clasificación ese mes). Carga, recortado a la zona:
//   - el mosaico Sentinel-2 del mes en swir2-nir-red (prendido) y, debajo, el del mes anterior (prendido): apagando el
//     del mes se ve si una mancha ya estaba antes;
//   - el fuego del mes en rojo (prendido), el fuego coloreado por día de observación, la probabilidad y el sin dato;
//   - los focos VIIRS del mes (NOAA-20 y S-NPP, píxeles de 375 m) como referencia independiente.
// El panel muestra modelo, umbral y hectáreas por región; el botón compara con VIIRS (qué parte de los focos tiene fuego
// clasificado cerca). Un clic en el mapa muestra el valor del píxel. Las capas se prenden, apagan y se les cambia la
// opacidad desde el control de capas del mapa. Al pie del panel, las regiones y meses de las muestras con que se
// entrenó el modelo de lo dibujado (propiedad 'entrenamiento' que M_3 pone a cada imagen).
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var COLECCION = 'projects/mapbiomas-fire-485203/assets/FIRE/CATALOG_01/MONITOR_01/RF_MONTHLY/rf_macroregion_monthly';
// Los mosaicos del toolkit: una colección por banda, imágenes con period_key aaaa_mm (los mismos que usa el 06 de Luis)
var MOSAICO = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/';
var regiones = ee.FeatureCollection('projects/mapbiomas-fire-485203/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1');
var VIIRS = ee.ImageCollection('NASA/LANCE/NOAA20_VIIRS/C2').merge(ee.ImageCollection('NASA/LANCE/SNPP_VIIRS/C2'));
var TODAS = 'todas';

// Reflectancia en %. Color verdadero: en r14 oct-2026 el 2-98 % de red, green y blue va de ~3 a ~15
var VIS_MOSAICO = {bands: ['swir2', 'nir', 'red'], min: 3, max: 51, gamma: 1.15};   // el mismo del visor 06
var PALETA_PROB = ['000004', '781c6d', 'ed6925', 'fcffa4'];
var PALETA_DIA = ['ffffb2', 'fecc5c', 'fd8d3c', 'f03b20', 'bd0026', '54278f'];        // del día 1 al último del mes
var ROJO = 'ff0000', AMARILLO = 'ffff00', GRIS = '9e9e9e', CIAN = '00ffff';
var ESCALA_AREA = 30;          // hectáreas con bestEffort: aproximadas; bájala para más exactitud (más lento)
var RADIO_VIIRS = 375;         // m alrededor del centro del foco: medio píxel VIIRS más su error de ubicación

// ---------------------------------------------------------------
// 2. Datos
// ---------------------------------------------------------------
function clave(fecha) { return fecha.replace('-', '_'); }              // '2026-10' → '2026_10'
function anio(fecha) { return Number(fecha.slice(0, 4)); }
function mes(fecha) { return Number(fecha.slice(5, 7)); }
function mesAnterior(fecha) {
  var y = anio(fecha), m = mes(fecha) - 1;
  if (m === 0) { y -= 1; m = 12; }
  return y + '-' + (m < 10 ? '0' : '') + m;
}
function diasDelMes(y, m) { return new Date(Date.UTC(y, m, 0)).getUTCDate(); }
function diaDelAnio(y, m, d) { return Math.round((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 864e5) + 1; }
function fechaDeDia(y, doy) { return new Date(Date.UTC(y, 0, doy)).toISOString().slice(0, 10); }

function mosaico(k) {
  return ee.Image.cat(['red', 'nir', 'swir2'].map(function (b) {
    return ee.ImageCollection(MOSAICO + b).filter(ee.Filter.eq('period_key', k)).mosaic().select([0], [b]);
  }));
}

function imagenes(fecha, region) {
  var col = ee.ImageCollection(COLECCION).filter(ee.Filter.eq('date', fecha));
  return region === TODAS ? col : col.filter(ee.Filter.eq('region', region));
}

// Las imágenes juntas. Cada una trae 255 fuera de su región en los tiles del borde: sin enmascararlo, el 255 de una
// región taparía el fuego de la vecina al juntarlas.
function clasificacion(fecha, region) {
  return imagenes(fecha, region).map(function (i) { return i.updateMask(i.select('fire').neq(255)); }).mosaic();
}

// Globales y SIN máscara: 0 donde no hay foco. confidence ≥ 1 = foco (con count() se contaría todo el planeta)
function focosViirs(fecha) {
  var ini = ee.Date(fecha + '-01');
  return VIIRS.filterDate(ini, ini.advance(1, 'month')).select('confidence').max().gte(1).selfMask().rename('viirs');
}

function hectareas(fuego, geom) {
  return ee.Image.pixelArea().divide(10000).updateMask(fuego.eq(1).unmask(0)).reduceRegion({
    reducer: ee.Reducer.sum(), geometry: geom, scale: ESCALA_AREA, maxPixels: 1e13, bestEffort: true, tileScale: 16
  }).values().get(0);
}

// ---------------------------------------------------------------
// 3. Panel
// ---------------------------------------------------------------
var meta = [];            // [[id, region, fecha, modelo, umbral], ...] de la colección
var nombres = {};         // región → nombre
var actual = null;        // lo dibujado: {fecha, region, zona, img}
var pedido = 0;           // número de la última carga: las respuestas viejas se ignoran
var entrena = {};         // modelo → sus muestras, una línea por región: 'r10: 2022-02, 2024-01'

var panel = ui.Panel({style: {width: '370px', padding: '8px'}});
ui.root.insert(0, panel);
panel.add(ui.Label('Fuego – clasificación mensual por macroregión', {fontWeight: 'bold', fontSize: '15px'}));
var mesSel = ui.Select({placeholder: 'Cargando…', style: {stretch: 'horizontal'}});
var regSel = ui.Select({placeholder: 'Elige un mes', style: {stretch: 'horizontal'}});
mesSel.setDisabled(true);
regSel.setDisabled(true);
var info = ui.Label('', {fontSize: '12px', whiteSpace: 'pre', fontFamily: 'monospace'});
var btnViirs = ui.Button({label: 'Comparar con los focos VIIRS del mes', style: {stretch: 'horizontal'}});
var infoViirs = ui.Label('', {fontSize: '12px', whiteSpace: 'pre'});
var infoPunto = ui.Label('Haz clic en el mapa para ver el valor de un píxel.', {fontSize: '12px', whiteSpace: 'pre', color: '555555'});
panel.add(ui.Label('Mes', {fontSize: '12px'}));
panel.add(mesSel);
panel.add(ui.Label('Región', {fontSize: '12px'}));
panel.add(regSel);
panel.add(info);
panel.add(btnViirs);
panel.add(infoViirs);
panel.add(infoPunto);

function cuadro(color, texto) {
  return ui.Panel([ui.Label('', {backgroundColor: '#' + color, padding: '7px', margin: '2px 6px 2px 0'}),
                   ui.Label(texto, {fontSize: '11px', margin: '2px 0'})], ui.Panel.Layout.flow('horizontal'));
}
function rampa(paleta, desde, hasta) {
  var cajas = paleta.map(function (c) { return ui.Label('', {backgroundColor: '#' + c, padding: '7px 9px', margin: '0'}); });
  return ui.Panel([ui.Label(desde, {fontSize: '11px', margin: '2px 4px 0 0'})].concat(cajas)
                  .concat([ui.Label(hasta, {fontSize: '11px', margin: '2px 0 0 4px'})]), ui.Panel.Layout.flow('horizontal'));
}
var NOTA = {fontSize: '11px', color: '555555', margin: '0 0 6px 0'};
panel.add(ui.Label('Leyenda', {fontWeight: 'bold', fontSize: '12px', margin: '10px 0 2px 0'}));
panel.add(ui.Label('Mosaico (swir2, nir, red): la vegetación sana se ve verde; lo quemado hace poco, rojo oscuro o vino; ' +
                   'el suelo desnudo, rosado; el agua, negra. Se cargan el del mes y, debajo, el del mes anterior: apaga ' +
                   'el del mes para ver si una mancha ya estaba antes.', NOTA));
panel.add(cuadro(ROJO, 'Fuego del mes (fire = 1)'));
panel.add(ui.Label('Los píxeles que el modelo dio por quemados: su probabilidad pasó el umbral de la región (la columna ' +
                   'umbral de la tabla de arriba).', NOTA));
panel.add(cuadro(AMARILLO, 'Foco VIIRS del mes (capa apagada al abrir)'));
panel.add(ui.Label('Fuegos activos que vieron los satélites VIIRS en el mes (píxeles de 375 m). Es una referencia ' +
                   'independiente: no todo foco deja una cicatriz visible a 10 m, ni toda cicatriz tuvo un foco detectado.', NOTA));
panel.add(cuadro(GRIS, 'Sin dato: sin observación ese mes (capa apagada)'));
panel.add(ui.Label('Ninguna imagen sin nubes en el mes: ahí el modelo no pudo clasificar. No quiere decir "no fuego".', NOTA));
panel.add(ui.Label('Fuego por día de observación', {fontSize: '11px', margin: '4px 0 0 0'}));
panel.add(rampa(PALETA_DIA, 'día 1', 'último'));
panel.add(ui.Label('Para cada píxel con fuego, la fecha de la imagen que eligió el mosaico: la de NBR más bajo del mes, ' +
                   'que suele ser la primera después de la quema. Amarillo = primeros días, naranja y rojo = mitad del mes, ' +
                   'morado = últimos días. No es la fecha exacta del incendio, y dos manchas vecinas con colores distintos ' +
                   'pueden ser solo imágenes de días distintos. Un clic en el mapa da la fecha exacta del píxel.', NOTA));
panel.add(ui.Label('Probabilidad de fuego', {fontSize: '11px', margin: '4px 0 0 0'}));
panel.add(rampa(PALETA_PROB, '0 %', '100 %'));
panel.add(ui.Label('Qué tan seguro está el modelo de que el píxel se quemó: negro y morado = poco probable, naranja = ' +
                   'dudoso, amarillo claro = muy probable. Compárala con el umbral de la tabla de arriba: lo que queda justo ' +
                   'debajo puede ser fuego que se quedó fuera, y lo que queda apenas por encima, posibles falsas alarmas.', NOTA));
panel.add(ui.Label('Muestras con que se entrenó el modelo', {fontWeight: 'bold', fontSize: '12px', margin: '10px 0 2px 0'}));
panel.add(ui.Label('Cada línea es una región que aportó muestras al modelo y los meses de sus tablas. Una región que no ' +
                   'aparece no entró al entrenamiento: el modelo la clasifica con lo aprendido en las demás.', NOTA));
var pie = ui.Label('', {fontSize: '11px', whiteSpace: 'pre-wrap'});
panel.add(pie);

// ---------------------------------------------------------------
// 4. Dibujar
// ---------------------------------------------------------------
function filasDe(fecha, region) {
  return meta.filter(function (f) { return f[2] === fecha && (region === TODAS || f[1] === region); });
}

// El pie: con qué muestras se entrenó cada modelo de lo dibujado, y si la región elegida no aportó ninguna
function textoPie(filas, region) {
  var r = region === TODAS ? '' : 'r' + (region < 10 ? '0' : '') + region;
  return filas.map(function (f) { return f[3]; }).filter(function (v, i, a) { return a.indexOf(v) === i; })
    .map(function (m) {
      var t = entrena[m];
      if (!t) return m + '\n(sin detalle: la imagen no trae la propiedad entrenamiento)';
      return m + '\n' + t + (r && t.indexOf(r + ':') < 0 ? '\n' + r + ' no aportó muestras a este modelo.' : '');
    }).join('\n\n');
}

function dibujar() {
  var fecha = mesSel.getValue(), region = regSel.getValue();
  if (!fecha || region === null || region === undefined) return;
  var id = ++pedido;
  var filas = filasDe(fecha, region);
  var zona = regiones.filter(ee.Filter.inList('region', filas.map(function (f) { return f[1]; })));
  var dentro = ee.Image().byte().paint(zona, 1);
  var img = clasificacion(fecha, region);
  var fuego = img.select('fire');
  var y = anio(fecha), m = mes(fecha), k = clave(fecha), kAnt = clave(mesAnterior(fecha));
  actual = {fecha: fecha, region: region, zona: zona, img: img};
  pie.setValue(textoPie(filas, region));

  Map.layers().reset();
  // Los dos prendidos: el del mes tapa al anterior; al apagarlo se ve si la mancha ya estaba el mes anterior
  Map.addLayer(mosaico(kAnt).updateMask(dentro), VIS_MOSAICO, 'Mosaico mes anterior (swir2, nir, red) ' + kAnt);
  Map.addLayer(mosaico(k).updateMask(dentro), VIS_MOSAICO, 'Mosaico (swir2, nir, red) ' + k);
  Map.addLayer(img.select('probability'), {min: 0, max: 100, palette: PALETA_PROB}, 'Probabilidad de fuego (%)', false);
  Map.addLayer(fuego.unmask(255).eq(255).updateMask(dentro).selfMask(), {palette: [GRIS]}, 'Sin dato', false);
  Map.addLayer(img.select('dayOfYear').updateMask(fuego.eq(1)),
               {min: diaDelAnio(y, m, 1), max: diaDelAnio(y, m, diasDelMes(y, m)), palette: PALETA_DIA},
               'Fuego por día de observación', false);
  Map.addLayer(fuego.eq(1).selfMask(), {palette: [ROJO]}, 'Fuego ' + k);
  Map.addLayer(focosViirs(fecha).updateMask(dentro), {palette: [AMARILLO]}, 'Focos VIIRS del mes (375 m)', false);
  Map.addLayer(zona.style({color: CIAN, width: 2, fillColor: '00000000'}), {}, 'Región');
  Map.centerObject(zona, region === TODAS ? 7 : 9);

  infoViirs.setValue('');
  info.setValue('Calculando las hectáreas…');
  // Una fila por región: cada imagen solo tiene fuego dentro de su región, así que basta su propia geometría
  var tabla = imagenes(fecha, region).map(function (i) {
    return ee.Feature(null, {region: i.get('region'), ha: hectareas(i.select('fire'), i.geometry())});
  });
  tabla.aggregate_array('region').zip(tabla.aggregate_array('ha')).evaluate(function (pares, err) {
    if (id !== pedido) return;
    var ha = {};
    if (!err) pares.forEach(function (p) { ha[p[0]] = p[1]; });
    var lineas = ['Región                   ha fuego  umbral'];
    var total = 0;
    filas.sort(function (a, b) { return a[1] - b[1]; }).forEach(function (f) {
      total += ha[f[1]] || 0;
      var nombre = ('r' + (f[1] < 10 ? '0' : '') + f[1] + ' ' + (nombres[f[1]] || '') + '                        ').slice(0, 24);
      lineas.push(nombre + ('          ' + (err ? '?' : Math.round(ha[f[1]] || 0))).slice(-10) + '  ' + f[4]);
    });
    if (filas.length > 1) lineas.push(('Total                   ').slice(0, 24) + ('          ' + Math.round(total)).slice(-10));
    var modelos = filas.map(function (f) { return f[3]; }).filter(function (v, i, a) { return a.indexOf(v) === i; });
    lineas.push('', 'Modelo: ' + modelos.join(', '));
    if (err) lineas.push('No se pudieron calcular las hectáreas: ' + err);
    info.setValue(lineas.join('\n'));
  });
}

// Qué parte de los focos VIIRS del mes tiene fuego clasificado a ≤ RADIO_VIIRS. No es una validación (VIIRS ve el
// fuego activo, el mosaico la cicatriz, y un foco pequeño puede no dejar cicatriz visible a 10 m), pero una caída
// fuerte de un mes a otro o entre regiones avisa de omisión.
function compararViirs() {
  if (!actual) return;
  var id = pedido;
  var focos = focosViirs(actual.fecha).sample({region: actual.zona.geometry(), scale: 375, geometries: true, tileScale: 16});
  var cerca = actual.img.select('fire').eq(1).unmask(0).reduceRegions({
    collection: focos.map(function (f) { return f.buffer(RADIO_VIIRS); }), reducer: ee.Reducer.max(), scale: 10, tileScale: 16});
  infoViirs.setValue('Comparando con VIIRS…');
  ee.Dictionary({n: focos.size(), con: cerca.filter(ee.Filter.eq('max', 1)).size()}).evaluate(function (d, err) {
    if (id !== pedido) return;
    if (err) { infoViirs.setValue('No se pudo comparar con VIIRS: ' + err); return; }
    infoViirs.setValue('Focos VIIRS del mes en la zona: ' + d.n + '\nCon fuego clasificado a ≤ ' + RADIO_VIIRS + ' m: ' + d.con +
                       (d.n ? ' (' + Math.round(100 * d.con / d.n) + ' %)' : ''));
  });
}

// Valor del píxel donde se hace clic
Map.onClick(function (c) {
  if (!actual) return;
  var y = anio(actual.fecha);
  infoPunto.setValue('Leyendo el píxel…');
  actual.img.reduceRegion(ee.Reducer.first(), ee.Geometry.Point([c.lon, c.lat]), 10).evaluate(function (v, err) {
    if (err) { infoPunto.setValue('No se pudo leer el píxel: ' + err); return; }
    if (!v || v.fire === null || v.fire === undefined) {
      infoPunto.setValue('Sin clasificación en este punto (fuera de la zona o sin observación ese mes).');
      return;
    }
    infoPunto.setValue('Punto ' + c.lat.toFixed(4) + ', ' + c.lon.toFixed(4) + '\nFuego: ' + (v.fire === 1 ? 'sí' : 'no') +
                       ' | Probabilidad: ' + v.probability + ' %\nObservación del mosaico: ' + fechaDeDia(y, v.dayOfYear));
  });
});
Map.style().set('cursor', 'crosshair');

// ---------------------------------------------------------------
// 5. Menús: solo lo que hay en la colección
// ---------------------------------------------------------------
function llenarRegiones() {
  var fecha = mesSel.getValue();
  var regs = filasDe(fecha, TODAS).map(function (f) { return f[1]; }).sort(function (a, b) { return a - b; });
  var items = regs.map(function (r) { return {label: 'r' + (r < 10 ? '0' : '') + r + ' – ' + (nombres[r] || ''), value: r}; });
  if (regs.length > 1) items.unshift({label: 'Todas las del mes (' + regs.length + ')', value: TODAS});
  var antes = regSel.getValue();
  regSel.items().reset(items);
  regSel.setDisabled(false);
  var queda = items.filter(function (i) { return i.value === antes; }).length ? antes : items[0].value;
  regSel.setValue(queda, false);
  dibujar();
}

mesSel.onChange(llenarRegiones);
regSel.onChange(dibujar);
btnViirs.onClick(compararViirs);

ee.Dictionary({
  imgs: ee.ImageCollection(COLECCION).reduceColumns(ee.Reducer.toList(5), ['system:index', 'region', 'date', 'model', 'umbral']).get('list'),
  regs: regiones.reduceColumns(ee.Reducer.toList(2), ['region', 'region_nam']).get('list'),
  ent: ee.ImageCollection(COLECCION).filter(ee.Filter.notNull(['entrenamiento']))
         .reduceColumns(ee.Reducer.toList(2), ['model', 'entrenamiento']).get('list')
}).evaluate(function (d, err) {
  if (err) { mesSel.setPlaceholder('No se pudo leer la colección'); print(err); return; }
  d.ent.forEach(function (p) { entrena[p[0]] = p[1]; });
  meta = d.imgs;
  d.regs.forEach(function (r) { nombres[r[0]] = String(r[1]).split('_').slice(2).join(' '); });
  var fechas = meta.map(function (f) { return f[2]; }).filter(function (v, i, a) { return a.indexOf(v) === i; }).sort().reverse();
  mesSel.items().reset(fechas);
  mesSel.setPlaceholder('Elige un mes (' + fechas.length + ')');
  mesSel.setDisabled(false);
  if (fechas.length) mesSel.setValue(fechas[0]);       // dispara llenarRegiones
});

Map.setOptions('SATELLITE');
Map.setCenter(-71.5, 4.5, 6);
