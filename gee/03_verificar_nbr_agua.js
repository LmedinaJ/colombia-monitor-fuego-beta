// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Verificar los píxeles con NBR = 1 por el byte ×0,01
// Mosaico igual que M1 (Cloud Score+ >= 0,40, qualityMosaic('nbr'), bandas x0,01 en byte).
// Muestra dónde el SWIR2 del byte vale 0 (reflectancia < 1 %): ahí el NBR da nir/nir = 1
// aunque el NBR real no lo sea. Compara el NBR del byte con el de la reflectancia sin truncar.
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var SAMPLES_ROOT = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES';
var TABLE_NAME = 'r01_arco_macarena_caguan_2025_08';   // nombre corto de la tabla de muestras
var SAMPLE_ID = '0004';                                // set de muestras ('' = el primero que aparezca)
var SHIFT = 0;          // 0 = mes de la tabla; -3 = tres meses antes (para revisar NBR_3m_pre), etc.
var CS_THRESHOLD = 0.40;
var SCALE = 10;
var MAX_LISTED = 25;    // píxeles marcados que se imprimen con sus coordenadas

var QA_BAND = 'cs';
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var bandsIn = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];
var bandsOut = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];

var BLOCKLIST_MODULES = [
  'users/geomapeamentoipam/MapBiomas__Fogo:00_Tools/module-blockList',
  'users/mapbiomasworkspace1/mapbiomas-fire:00_Tools/module-blockList'
];
var blocked = [];
BLOCKLIST_MODULES.forEach(function (path) {
  try { blocked = blocked.concat(require(path).sentinel()); }
  catch (e) { print('Lista de escenas excluidas no disponible: ' + path); }
});

// ---------------------------------------------------------------
// 2. Mosaico como M1, con y sin truncar
// ---------------------------------------------------------------
function addNbr(image) {
  var nbr = image.expression('( b("nir") - b("swir2") ) / ( b("nir") + b("swir2") )')
    .multiply(-1).add(1).multiply(1000).toInt16().rename('nbr');
  return image.addBands(nbr);
}

function monthCollection(geom, start) {
  var col = s2.filterBounds(geom).filterDate(start, start.advance(1, 'month'));
  if (blocked.length > 0) col = col.filter(ee.Filter.inList('system:index', blocked).not());
  return col.linkCollection(csPlus, [QA_BAND]).map(function (img) {
    return addNbr(img.updateMask(img.select(QA_BAND).gte(CS_THRESHOLD)).select(bandsIn, bandsOut));
  });
}

function nbrOf(img) {
  return img.select('nir').subtract(img.select('swir2')).divide(img.select('nir').add(img.select('swir2')));
}

// Capas de diagnóstico del mosaico del mes
function diagnose(geom, year, month) {
  var d = new Date(year, month - 1 + SHIFT, 1);
  var start = ee.Date.fromYMD(d.getFullYear(), d.getMonth() + 1, 1);
  var col = monthCollection(geom, start);
  var q = col.qualityMosaic('nbr');
  var raw = q.select(bandsOut);                                   // 0-10000 sin truncar
  var byteImg = raw.multiply(0.01).toByte().toFloat();            // lo que guarda M1
  var nbrByte = nbrOf(byteImg).rename('nbr_byte');
  var nbrRaw = nbrOf(raw).rename('nbr_raw');
  return {
    start: start,
    raw: raw,
    byteImg: byteImg,
    nbrByte: nbrByte,
    nbrRaw: nbrRaw,
    swir2Zero: byteImg.select('swir2').eq(0).rename('swir2_cero'),
    nbrOne: nbrByte.gte(0.999).rename('nbr_uno'),
    scenes: col.select('nir').count().rename('escenas'),
    stack: ee.Image.cat([
      byteImg.select(['nir', 'swir2']).rename(['nir_byte', 'swir2_byte']),
      raw.select(['nir', 'swir2']).rename(['nir_raw', 'swir2_raw']),
      nbrByte, nbrRaw,
      q.select('nbr').rename('puntaje_nbr'),
      col.select('nir').count().rename('escenas')
    ])
  };
}

// ---------------------------------------------------------------
// 3. Buscar la tabla de muestras
// ---------------------------------------------------------------
function listAll(parent, pageToken, acc, done) {
  var params = {pageSize: 1000};
  if (pageToken) params.pageToken = pageToken;
  ee.data.listAssets(parent, params, function (res, err) {
    if (err) { print('Error listando ' + parent + ': ' + err); done(acc); return; }
    acc = acc.concat(res.assets || []);
    if (res.nextPageToken) listAll(parent, res.nextPageToken, acc, done);
    else done(acc);
  });
}

function findTables(folder, done) {
  listAll(folder, null, [], function (assets) {
    var tables = assets.filter(function (a) { return a.type === 'TABLE'; })
                       .map(function (a) { return a.id || a.name; });
    var folders = assets.filter(function (a) { return a.type === 'FOLDER'; });
    if (folders.length === 0) { done(tables); return; }
    var pending = folders.length;
    folders.forEach(function (f) {
      findTables(f.id || f.name, function (sub) {
        tables = tables.concat(sub);
        if (--pending === 0) done(tables);
      });
    });
  });
}

// ---------------------------------------------------------------
// 4. Verificación
// ---------------------------------------------------------------
function run(assetId) {
  var m = TABLE_NAME.match(/_(\d{4})_(\d{2})$/);
  var year = parseInt(m[1], 10), month = parseInt(m[2], 10);
  var samples = ee.FeatureCollection(assetId);
  var geom = samples.geometry().bounds();
  var dg = diagnose(geom, year, month);

  print('Tabla:', assetId);
  print('Mosaico de:', dg.start.format('YYYY-MM'), '(SHIFT = ' + SHIFT + ')');

  // Mapa
  Map.centerObject(samples, 10);
  Map.addLayer(dg.byteImg, {bands: ['swir2', 'nir', 'red'], min: 3, max: 51, gamma: 1.15}, 'falso color (byte)');
  Map.addLayer(dg.swir2Zero.selfMask(), {palette: ['ff00ff']}, 'swir2 byte = 0', true);
  Map.addLayer(dg.nbrOne.selfMask(), {palette: ['ffff00']}, 'NBR del byte >= 0,999', false);
  Map.addLayer(dg.nbrRaw, {min: -0.5, max: 0.8, palette: ['0000ff', 'ffffff', '00aa00']}, 'NBR sin truncar', false);
  Map.addLayer(dg.nbrByte, {min: -0.5, max: 1, palette: ['0000ff', 'ffffff', '00aa00']}, 'NBR del byte', false);
  Map.addLayer(samples.style({color: '00ffff', pointSize: 2, width: 1, fillColor: '00000000'}), {}, 'muestras');

  // Valores en cada muestra
  var sampled = dg.stack.sampleRegions({
    collection: samples, properties: ['fire'], scale: SCALE, geometries: true, tileScale: 4
  });
  var zero = sampled.filter(ee.Filter.eq('swir2_byte', 0));
  var one = sampled.filter(ee.Filter.gte('nbr_byte', 0.999));

  ee.Dictionary({
    muestras_con_valor: sampled.size(),
    swir2_byte_igual_0: zero.size(),
    nbr_byte_mayor_0999: one.size(),
    nbr_sin_truncar_medio_en_ellas: zero.aggregate_mean('nbr_raw'),
    nbr_byte_medio_en_ellas: zero.aggregate_mean('nbr_byte'),
    nir_byte_medio_en_ellas: zero.aggregate_mean('nir_byte')
  }).evaluate(function (d) { print('Resumen (píxeles de las muestras):', d); });

  print('Histograma del SWIR2 en byte (0 = reflectancia < 1 %):',
        ui.Chart.feature.histogram(sampled, 'swir2_byte', 30));
  print('Primeras muestras con swir2 byte = 0 (lon, lat, nir, nbr):',
        zero.limit(MAX_LISTED).map(function (f) {
          var c = f.geometry().centroid(1).coordinates();
          return ee.Feature(null, {
            lon: c.get(0), lat: c.get(1), fire: f.get('fire'), nir_byte: f.get('nir_byte'),
            swir2_raw: f.get('swir2_raw'), nbr_byte: f.get('nbr_byte'), nbr_raw: f.get('nbr_raw'),
            escenas: f.get('escenas')
          });
        }));

  // Clic en el mapa: valores de ese píxel
  Map.onClick(function (c) {
    var pt = ee.Geometry.Point([c.lon, c.lat]);
    dg.stack.reduceRegion({reducer: ee.Reducer.first(), geometry: pt, scale: SCALE})
      .evaluate(function (v) { print('Clic ' + c.lon.toFixed(5) + ', ' + c.lat.toFixed(5) + ':', v); });
  });
  print('Haz clic en el mapa para ver nir/swir2 (byte y sin truncar), el NBR de cada uno y el número de escenas.');
}

findTables(SAMPLES_ROOT, function (all) {
  var hits = all.filter(function (id) {
    var last = id.split('/').pop();
    return last.indexOf(TABLE_NAME) >= 0 && (SAMPLE_ID === '' || last.indexOf('samples_' + SAMPLE_ID + '_') === 0);
  });
  if (hits.length === 0) { print('No se encontró la tabla ' + TABLE_NAME + ' (id ' + SAMPLE_ID + ') en ' + SAMPLES_ROOT); return; }
  if (hits.length > 1) print('Hay varias tablas, se usa la primera:', hits);
  run(hits[0]);
});
