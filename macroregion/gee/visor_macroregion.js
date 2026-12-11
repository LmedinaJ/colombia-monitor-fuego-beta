// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Visor de la clasificación mensual por macroregión (rf_macroregion_monthly)
// La que sube el cuaderno de macroregion/ (M_3): una imagen por región y mes, r14_2026-10, con las bandas fire (1 fuego,
// 0 no fuego, 255 sin dato), probability (× 100) y dayOfYear.
// Elige una imagen del menú y carga, recortado a su región:
//   - el mosaico Sentinel-2 del mes en color verdadero (prendido) y en falso color swir2-nir-red (apagado);
//   - el fuego del mes en rojo, encima del mosaico (prendido);
//   - la probabilidad y el sin dato (apagados).
// Las capas se prenden y apagan, y se les cambia la opacidad, desde el control de capas del mapa.
// =================================================================

var COLECCION = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_MONTHLY/rf_macroregion_monthly';
// Los mosaicos del toolkit: una colección por banda, imágenes con period_key aaaa_mm (los mismos que usa el 06 de Luis)
var MOSAICO = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/';
var regiones = ee.FeatureCollection('projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1');

// Reflectancia en %. Color verdadero: en r14 oct-2026 el 2-98 % de red, green y blue va de ~3 a ~15
var VIS_COLOR = {bands: ['red', 'green', 'blue'], min: 2, max: 16, gamma: 1.2};
var VIS_FALSO = {bands: ['swir2', 'nir', 'red'], min: 3, max: 51, gamma: 1.15};     // el mismo del visor 06
var VIS_PROB = {min: 0, max: 100, palette: ['000004', '781c6d', 'ed6925', 'fcffa4']};
var ROJO = 'ff0000';

function mosaico(clave) {
  return ee.Image.cat(['blue', 'green', 'red', 'nir', 'swir2'].map(function (b) {
    return ee.ImageCollection(MOSAICO + b).filter(ee.Filter.eq('period_key', clave)).mosaic().select([0], [b]);
  }));
}

var panel = ui.Panel({style: {width: '320px', padding: '8px'}});
ui.root.insert(0, panel);
panel.add(ui.Label('Fuego – clasificación mensual por macroregión', {fontWeight: 'bold', fontSize: '15px'}));
var menu = ui.Select({placeholder: 'Cargando imágenes…', style: {stretch: 'horizontal'}});
menu.setDisabled(true);
var info = ui.Label('', {fontSize: '12px', whiteSpace: 'pre'});
panel.add(menu);
panel.add(info);
panel.add(ui.Panel([ui.Label('', {backgroundColor: '#' + ROJO, padding: '7px', margin: '2px 6px 2px 0'}),
                    ui.Label('Fuego del mes (fire = 1)', {fontSize: '11px'})], ui.Panel.Layout.flow('horizontal')));

function dibujar(id) {
  // id = rNN_AAAA-MM
  var region = regiones.filter(ee.Filter.eq('region', Number(id.slice(1, 3))));
  var clave = id.slice(4, 8) + '_' + id.slice(9, 11);
  var img = ee.Image(COLECCION + '/' + id);
  var dentro = ee.Image().byte().paint(region, 1);
  var mos = mosaico(clave).updateMask(dentro);
  Map.layers().reset();
  Map.addLayer(mos, VIS_COLOR, 'Mosaico color verdadero ' + clave);
  Map.addLayer(mos, VIS_FALSO, 'Mosaico falso color (swir2, nir, red) ' + clave, false);
  Map.addLayer(img.select('probability').updateMask(img.select('probability').neq(255)), VIS_PROB,
               'Probabilidad de fuego (%)', false);
  Map.addLayer(img.select('fire').eq(255).selfMask(), {palette: ['9e9e9e']}, 'Sin dato', false);
  Map.addLayer(img.select('fire').eq(1).selfMask(), {palette: [ROJO]}, 'Fuego ' + clave);
  Map.addLayer(region.style({color: '00ffff', width: 2, fillColor: '00000000'}), {}, 'Región ' + id.slice(0, 3));
  Map.centerObject(region, 9);
  info.setValue('Cargando…');
  img.toDictionary(['model', 'umbral', 'classified_at']).evaluate(function (p, err) {
    info.setValue(err ? 'No se pudo leer la imagen: ' + err :
                  'Modelo: ' + p.model + '\nUmbral: ' + p.umbral + '\nClasificada: ' + p.classified_at);
  });
}

menu.onChange(dibujar);
// El menú lista solo lo que hay en la colección, de lo más nuevo a lo más viejo (por mes y luego por región)
ee.ImageCollection(COLECCION).aggregate_array('system:index').evaluate(function (ids, err) {
  if (err) { menu.setPlaceholder('No se pudo leer la colección'); print(err); return; }
  ids.sort(function (a, b) { return a.slice(4) === b.slice(4) ? (a < b ? -1 : 1) : (a.slice(4) < b.slice(4) ? 1 : -1); });
  menu.items().reset(ids);
  menu.setPlaceholder('Elige región y mes (' + ids.length + ')');
  menu.setDisabled(false);
  if (ids.length) menu.setValue(ids[0]);
});

Map.setOptions('SATELLITE');
Map.setCenter(-73.5, 4.5, 6);
