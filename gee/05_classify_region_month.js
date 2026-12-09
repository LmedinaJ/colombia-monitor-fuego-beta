// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Clasificar el fuego de un mes en una región con el RF exportado por 04_train_rf_regions.js
// Eliges región, modelo y mes. El script revisa qué mosaicos mensuales ya están exportados (los que necesita el modelo: el mes,
// los 12 anteriores y los 12 del año anterior) y, si faltan, avisa y los calcula al vuelo si lo permites.
// Dos modos: «mensual» clasifica el mosaico del mes (una imagen por región y mes) y «diario» clasifica cada fecha y cada tile del mes que
// tenga escenas Sentinel-2 (una imagen por región, tile y día, con el mismo nombre y propiedades que la corrida de Python/Colab).
// En los dos las variables de los 12 meses anteriores y del año anterior son las mismas.
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var MODELS_FOLDER = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_MODELS';
var REGIONS_ASSET = 'projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1';
// Mosaicos mensuales exportados por 01_export_monthly_mosaics.js (una colección por banda, imágenes con period_key aaaa_mm)
var MOSAIC_BASE = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/';
// La colección de imágenes donde se guarda lo que se exporta (una imagen por región y mes: r01_2026-11). Se crea sola si no existe.
// Un asset no se puede reemplazar: si la imagen de esa región y mes ya está, hay que borrarla antes de exportar de nuevo.
var OUTPUT_COLLECTION = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_MONTHLY/rf_monitor_fuego_monthly';

// Modo diario: la misma colección donde guarda la corrida de Python/Colab, con el mismo formato: una imagen por región, tile y día
// (r01_18NVG_2026-11-28), banda fire (1 fuego, 0 no fuego, 255 sin dato) y las propiedades region, month, date, tile, tag, model,
// model_trained_at, pixel_m y classified_at. Si Python ya guardó esa región, tile y día, esa tarea falla (un asset no se reemplaza).
var OUTPUT_DAILY_COLLECTION = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_DAILY/rf_monitor_fuego';

var YEARS = [/*2024, 2025, */2026];          // años que ofrece el selector
var SCALE = 10;                          // metros; el mismo de las muestras (scale_m)

// Las variables del modelo, en el orden y con los nombres del entrenamiento (04_train_rf_regions.js)
var VARIABLES = ['nir_qualityNBR', 'NBR_min_anterior', 'NDMI_qualityNBR', 'green_qualityNBR', 'NBR_min', 'NBR2_min',
                 'AWEInsh_min', 'BAI_max', 'NDVI_12m_pre', 'NBR_12m_pre', 'MIRBI_12m_pre', 'MIRBI_3m_pre', 'NBR_3m_pre'];

// Qué modelo usa cada región. Las regiones sin muestras no tienen modelo propio y comparten el de otra región (el comentario dice
// cuál y por qué). PROPUESTA: confirmar. Los nombres salen de 04_train_rf_regions.js: rf_rXX_multi, o rf_rXX_AAAA-MM con un solo mes.
var REGION_MODELS = {
  1: 'rf_r01_multi',
  2: 'rf_r02_2025-01',            // solo tiene un mes de muestras
  3: 'rf_r03_multi',
  4: 'rf_r03_multi',              // sin muestras: Amazonia (bioma 1), comparte con r03
  5: 'rf_r03_multi',              // sin muestras: Amazonia, vecina de r03
  6: 'rf_r06_multi',
  7: 'rf_r09_multi',              // sin muestras: Amazonia oriental, comparte con la transición Amazonia-Orinoquia
  8: 'rf_r09_multi',              // sin muestras: Amazonia nororiental, comparte con la transición Amazonia-Orinoquia
  9: 'rf_r09_multi',
  10: 'rf_r01_multi',             // sin muestras ni región hermana (bioma 3): Piedemonte Meta-Macarena, cercana a r01
  11: 'rf_r13_multi',             // sin muestras ni región hermana (bioma 3): Piedemonte Casanare-Arauca, cercana a r13
  12: 'rf_r14_multi',             // sin muestras: Altillanura (bioma 2), comparte con r14
  13: 'rf_r13_multi',
  14: 'rf_r14_multi',
  15: 'rf_r15_multi',
  16: 'rf_r16_multi',
  17: 'rf_r18_multi',             // sin muestras: Cordillera Oriental (bioma 4), comparte con r18
  18: 'rf_r18_multi',
  19: 'rf_r19_multi',
  20: 'rf_r20_multi',
  21: 'rf_r21_multi',
  22: 'rf_r22_multi',
  23: 'rf_r23_multi',
  24: 'rf_r22_multi',             // sin muestras ni región hermana (bioma 6): Valle del Cauca, comparte con r22
  25: 'rf_r27_multi',             // sin muestras ni región hermana (bioma 8): Pacífico norte, comparte con r27
  26: 'rf_r20_multi',             // sin muestras ni región hermana (bioma 8): Pacífico sur, comparte con r20
  27: 'rf_r27_multi',
  28: 'rf_r28_multi',
  29: 'rf_r29_multi',
  30: 'rf_r30_multi',
  31: 'rf_r31_multi'
};

// Cloud Score+ y mosaico, igual que 01_export_monthly_mosaics.js y 03_samples_fromMosaic.js
var QA_BAND = 'cs';
var MOSAIC_CS = 0.40;
var EXPORTED_MINMAX = {NBR2_min: 10000, AWEInsh_min: 1000, BAI_max: 10};   // factor de escala del int16 de los mosaicos exportados

// ---------------------------------------------------------------
// 2. Mosaicos mensuales: exportados o al vuelo (las mismas reglas que 03_samples_fromMosaic.js)
// ---------------------------------------------------------------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var bandsIn = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];
var bandsOut = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];

var BLOCKLIST_MODULES = [
  'users/geomapeamentoipam/MapBiomas__Fogo:00_Tools/module-blockList',
  'users/mapbiomasworkspace1/mapbiomas-fire:00_Tools/module-blockList'
];
function blockedScenes() {
  var ids = [];
  BLOCKLIST_MODULES.forEach(function (path) {
    try { ids = ids.concat(require(path).sentinel()); }
    catch (e) { print('Lista de escenas excluidas no disponible: ' + path); }
  });
  return ids;
}
var blocked = blockedScenes();

function addNbr(image) {
  var nbr = image.expression('( b("nir") - b("swir2") ) / ( b("nir") + b("swir2") )')
    .multiply(-1).add(1).multiply(1000).toInt16().rename('nbr');
  return image.addBands(nbr);
}

// tile (opcional): solo las escenas de ese tile Sentinel-2 (MGRS, por ejemplo '18NVG')
function maskedCollection(geom, start, end, threshold, tile) {
  var col = s2.filterBounds(geom).filterDate(start, end);
  if (tile) col = col.filter(ee.Filter.eq('MGRS_TILE', tile));
  if (blocked.length > 0) col = col.filter(ee.Filter.inList('system:index', blocked).not());
  return col.linkCollection(csPlus, [QA_BAND]).map(function (img) {
    return img.updateMask(img.select(QA_BAND).gte(threshold)).select(bandsIn, bandsOut);
  });
}

function addIndices(image) {
  var b = image.select(bandsOut).multiply(0.0001);
  var g = b.select('green'), r = b.select('red'), n = b.select('nir');
  var s1 = b.select('swir1'), s2b = b.select('swir2');
  return image.addBands([
    s1.subtract(s2b).divide(s1.add(s2b)).rename('NBR2'),
    g.subtract(s1).multiply(4).subtract(n.multiply(0.25).add(s2b.multiply(2.75))).rename('AWEInsh'),
    ee.Image(1).divide(ee.Image(0.1).subtract(r).pow(2).add(ee.Image(0.06).subtract(n).pow(2))).rename('BAI')
  ]);
}

function keyOf(year, month, shift) {
  var d = new Date(year, month - 1 + shift, 1);
  return d.getFullYear() + '_' + (d.getMonth() < 9 ? '0' : '') + (d.getMonth() + 1);
}

function monthKeys(year, month, from, to) {
  var keys = [];
  for (var shift = from; shift <= to; shift++) keys.push(keyOf(year, month, shift));
  return keys;
}

// Una banda del mosaico mensual exportado (reflectancia x100); sin dato si ese mes no está
function monthBand(collection, name, key) {
  var empty = ee.Image.constant(0).selfMask().rename(name).toFloat();
  var col = ee.ImageCollection(MOSAIC_BASE + collection).filter(ee.Filter.eq('period_key', key))
    .map(function (img) { return img.select([0], [name]).toFloat(); });
  return col.merge(ee.ImageCollection([empty])).mosaic();
}

// Las bandas del mosaico de un mes (reflectancia x100, byte): del asset exportado o armadas aquí desde las escenas
function monthSix(geom, year, month, bands, fromAssets) {
  if (fromAssets) {
    var key = keyOf(year, month, 0);
    return ee.Image.cat(bands.map(function (n) { return monthBand(n, n, key); }));
  }
  var start = ee.Date.fromYMD(year, month, 1);
  var collection = maskedCollection(geom, start, start.advance(1, 'month'), MOSAIC_CS).map(addNbr);
  return collection.qualityMosaic('nbr').select(bands).multiply(0.01).toByte().toFloat();
}

function monthIndices(six) {
  var b = six.divide(100);
  var n = b.select('nir'), r = b.select('red'), s1 = b.select('swir1'), s2b = b.select('swir2');
  return ee.Image.cat([
    n.subtract(r).divide(n.add(r)).rename('NDVI'),
    n.subtract(s2b).divide(n.add(s2b)).rename('NBR'),
    n.subtract(s1).divide(n.add(s1)).rename('NDMI'),
    s2b.multiply(10).subtract(s1.multiply(9.8)).add(2).rename('MIRBI')
  ]);
}

// Índices de los mosaicos exportados de esos meses como UNA colección (ver 03_samples_fromMosaic.js)
function exportedIndices(keys) {
  var of = function (name) { return ee.ImageCollection(MOSAIC_BASE + name); };
  return of('red').filter(ee.Filter.inList('period_key', keys)).map(function (img) {
    var key = img.get('period_key');
    var band = function (name) {
      return ee.Image(of(name).filter(ee.Filter.eq('period_key', key)).first()).select([0], [name]).toFloat();
    };
    var six = ee.Image.cat([img.select([0], ['red']).toFloat(), band('nir'), band('swir1'), band('swir2')]);
    return monthIndices(six).set('period_key', key);
  });
}

var NO_MONTH = 'ninguno';
function emptyMonth() {
  return ee.ImageCollection([ee.Image.constant([0, 0, 0, 0]).selfMask().rename(['NDVI', 'NBR', 'NDMI', 'MIRBI']).toFloat()
    .set('period_key', NO_MONTH)]);
}

// Los índices mensuales de esos meses: los exportados se leen del asset y los que faltan se arman al vuelo
function indicesFor(geom, keys, have) {
  var present = keys.filter(function (k) { return have[k]; });
  var missing = keys.filter(function (k) { return !have[k]; });
  var col = emptyMonth();
  if (present.length) col = col.merge(exportedIndices(present));
  if (missing.length) {
    col = col.merge(ee.ImageCollection.fromImages(missing.map(function (k) {
      return monthIndices(monthSix(geom, parseInt(k.slice(0, 4), 10), parseInt(k.slice(5), 10), ['red', 'nir', 'swir1', 'swir2'], false))
        .set('period_key', k);
    })));
  }
  return col;
}

// Mínimos y máximos de las escenas entre dos fechas (el mes completo, o del primer día del mes hasta un día)
function minMaxRange(geom, start, end, tile) {
  var idx = maskedCollection(geom, start, end, MOSAIC_CS, tile).map(addIndices);
  return ee.Image.cat([
    idx.select('NBR2').min().multiply(10000).round().divide(10000).rename('NBR2_min'),
    idx.select('AWEInsh').min().multiply(1000).round().divide(1000).rename('AWEInsh_min'),
    idx.select('BAI').max().multiply(10).min(32767).round().divide(10).rename('BAI_max')
  ]);
}

// El mosaico de un solo día (reflectancia x100, byte): las escenas de esa fecha con la misma regla del mosaico mensual
function daySix(geom, day, bands, tile) {
  var start = ee.Date(day);
  var collection = maskedCollection(geom, start, start.advance(1, 'day'), MOSAIC_CS, tile).map(addNbr);
  return collection.qualityMosaic('nbr').select(bands).multiply(0.01).toByte().toFloat();
}

// Donde el tile tiene datos ese día (nubes incluidas): fuera de ahí no hay imagen, y dentro lo no clasificable queda en 255
function dayCovered(geom, day, tile) {
  var start = ee.Date(day);
  return s2.filterBounds(geom).filterDate(start, start.advance(1, 'day')).filter(ee.Filter.eq('MGRS_TILE', tile))
    .select('B8').mosaic().mask();
}

// Las 13 variables del modelo para el mes (year, month); have = {aaaa_mm: true} de los meses con mosaico exportado completo.
// Con day ('aaaa-mm-dd') y tile las bandas del mes son las de las escenas de ese tile ese día; minmaxMode dice qué escenas del
// mismo tile dan los mínimos y máximos: 'acumulado' (del primer día del mes hasta ese día) o 'mes' (todo el mes)
function featureImage(geom, year, month, have, minmaxExported, day, minmaxMode, tile) {
  var now = day ? daySix(geom, day, ['green', 'red', 'nir', 'swir1', 'swir2'], tile)
                : monthSix(geom, year, month, ['green', 'red', 'nir', 'swir1', 'swir2'], !!have[keyOf(year, month, 0)]);
  var nowIdx = monthIndices(now);
  var past = indicesFor(geom, monthKeys(year, month, -12, -1), have);
  var last = indicesFor(geom, monthKeys(year - 1, 1, 0, 11), have);
  var recent = past.filter(ee.Filter.inList('period_key', monthKeys(year, month, -3, -1).concat([NO_MONTH])));
  var monthStart = ee.Date.fromYMD(year, month, 1);
  var minmax;
  if (day) minmax = minMaxRange(geom, monthStart, minmaxMode === 'acumulado' ? ee.Date(day).advance(1, 'day') : monthStart.advance(1, 'month'), tile);
  else if (minmaxExported) {
    minmax = ee.Image.cat(Object.keys(EXPORTED_MINMAX).map(function (name) {
      return monthBand(name.toLowerCase(), name, keyOf(year, month, 0)).divide(EXPORTED_MINMAX[name]);
    }));
  } else minmax = minMaxRange(geom, monthStart, monthStart.advance(1, 'month'));
  var features = ee.Image.cat([
    now.select(['nir', 'green'], ['nir_qualityNBR', 'green_qualityNBR']),
    nowIdx.select(['NDMI', 'NBR'], ['NDMI_qualityNBR', 'NBR_min']),
    past.select(['NDVI', 'NBR', 'MIRBI']).median().rename(['NDVI_12m_pre', 'NBR_12m_pre', 'MIRBI_12m_pre']),
    recent.select(['MIRBI', 'NBR']).median().rename(['MIRBI_3m_pre', 'NBR_3m_pre']),
    last.select('NBR').min().rename('NBR_min_anterior'),
    minmax
  ]);
  // Donde el mes no tiene dato (nubes todo el mes) no se clasifica: el resultado queda en 255
  return {image: features.select(VARIABLES).unmask(-9999), valid: now.select('nir').mask(), covered: day ? dayCovered(geom, day, tile) : null};
}

// ---------------------------------------------------------------
// 3. Revisar qué mosaicos hay exportados
// ---------------------------------------------------------------
// Meses con la banda exportada, por banda: {red: ['2025_01', ...], ...}; lo que necesita el modelo es el mes (5 bandas), los demás meses
// (4 bandas) y los tres mínimos y máximos del mes
var BAND_COLLECTIONS = ['green', 'red', 'nir', 'swir1', 'swir2', 'nbr2_min', 'aweinsh_min', 'bai_max'];

function checkMosaics(year, month, done) {
  var request = {};
  BAND_COLLECTIONS.forEach(function (b) { request[b] = ee.ImageCollection(MOSAIC_BASE + b).aggregate_array('period_key'); });
  ee.Dictionary(request).evaluate(function (keysByBand, err) {
    if (err) { done(null, err); return; }
    var has = function (band, key) { return (keysByBand[band] || []).indexOf(key) >= 0; };
    var nowKey = keyOf(year, month, 0);
    // En modo diario el mosaico del mes no se usa (las bandas salen de las escenas del día), así que un mes en curso no se marca como faltante
    var daily = modeSelect.getValue() === 'daily';
    var needed = monthKeys(year, month, -12, daily ? -1 : 0).concat(monthKeys(year - 1, 1, 0, 11))
      .filter(function (k, i, all) { return all.indexOf(k) === i; }).sort();
    var four = ['red', 'nir', 'swir1', 'swir2'];
    var have = {}, missing = [];
    needed.forEach(function (k) {
      var bands = k === nowKey ? four.concat(['green']) : four;
      if (bands.every(function (b) { return has(b, k); })) have[k] = true; else missing.push(k);
    });
    done({needed: needed, have: have, missing: missing,
          minmaxExported: daily || ['nbr2_min', 'aweinsh_min', 'bai_max'].every(function (b) { return has(b, nowKey); })}, null);
  });
}

// ---------------------------------------------------------------
// 4. Interfaz
// ---------------------------------------------------------------
var regions = ee.FeatureCollection(REGIONS_ASSET);
var regionNames = {};          // número -> nombre
var modelsInFolder = {};       // nombre -> true, lo que hay en RF_MODELS
var infoInFolder = {};         // nombre -> true, los modelos que tienen su tabla _info
var last = null;               // lo último que se clasificó: {image, name, props, geom}

var panel = ui.Panel({style: {width: '380px', padding: '8px'}});
ui.root.insert(0, panel);
panel.add(ui.Label('Clasificar el fuego de un mes', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Elige región, modelo y mes. Se revisan los mosaicos exportados y se avisa de los que faltan.',
                   {fontSize: '12px', color: '555555'}));

var regionSelect = ui.Select({placeholder: 'Cargando regiones…', style: {stretch: 'horizontal'}});
var modelSelect = ui.Select({placeholder: 'Modelo', style: {stretch: 'horizontal'}});
var yearSelect = ui.Select({items: YEARS.map(String), value: String(YEARS[YEARS.length - 1]), style: {stretch: 'horizontal'}});
var monthSelect = ui.Select({items: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map(function (m) { return {label: 'mes ' + m, value: m}; }),
                             value: 1, style: {stretch: 'horizontal'}});
var modeSelect = ui.Select({items: [{label: 'Mensual: el mosaico del mes', value: 'monthly'},
                                    {label: 'Diario: cada fecha del mes con escenas', value: 'daily'}],
                            value: 'monthly', style: {stretch: 'horizontal'}});
var minmaxSelect = ui.Select({items: [{label: 'Mínimos y máximos: acumulado hasta el día', value: 'acumulado'},
                                      {label: 'Mínimos y máximos: el mes completo', value: 'mes'}],
                              value: 'acumulado', style: {stretch: 'horizontal', shown: false}});
modeSelect.onChange(function (mode) { minmaxSelect.style().set('shown', mode === 'daily'); });
var onTheFly = ui.Checkbox('Calcular al vuelo los meses que no estén exportados', true);
var infoLabel = ui.Label('', {fontSize: '12px', whiteSpace: 'pre'});
var checkBtn = ui.Button({label: 'Revisar mosaicos', style: {stretch: 'horizontal'}});
var classifyBtn = ui.Button({label: 'Clasificar y ver en el mapa', style: {stretch: 'horizontal'}});
var exportBtn = ui.Button({label: 'Exportar esta región a la colección', style: {stretch: 'horizontal'}});
var biomeLabel = ui.Label('Exportar por bioma (el año y mes elegidos, cada región con su modelo):', {fontSize: '12px', color: '555555'});
var biomePanel = ui.Panel();              // una casilla por bioma, se llena cuando cargan las regiones
var exportBiomesBtn = ui.Button({label: 'Exportar los biomas marcados', style: {stretch: 'horizontal'}});
var biomeChecks = {};                     // bioma -> casilla
var regionBiome = {};                     // número de región -> bioma

panel.add(regionSelect);
panel.add(modelSelect);
panel.add(ui.Panel([yearSelect, monthSelect], ui.Panel.Layout.flow('horizontal')));
panel.add(modeSelect);
panel.add(minmaxSelect);
panel.add(onTheFly);
panel.add(infoLabel);
panel.add(checkBtn);
panel.add(classifyBtn);
panel.add(exportBtn);
panel.add(biomeLabel);
panel.add(biomePanel);
panel.add(exportBiomesBtn);

function pad2(n) { return (n < 10 ? '0' : '') + n; }

function selection() {
  return {region: Number(regionSelect.getValue()), model: modelSelect.getValue(),
          year: Number(yearSelect.getValue()), month: Number(monthSelect.getValue())};
}

function setInfo(lines) { infoLabel.setValue(lines.join('\n')); }

// Falso color del mosaico mensual (swir2, nir, red), como en 03_samples_fromMosaic.js
var visFalseColor = {bands: ['swir2', 'nir', 'red'], min: 3, max: 51, gamma: 1.15};

// Carga en el mapa el mosaico del mes elegido (el exportado si está, y si no el armado al vuelo), el contorno de la región y centra
function showMosaic(sel, report) {
  var region = regions.filter(ee.Filter.eq('region', sel.region));
  var geom = region.geometry();
  var key = keyOf(sel.year, sel.month, 0);
  var fromAssets = !!report.have[key];
  Map.layers().reset();
  Map.addLayer(monthSix(geom.bounds(), sel.year, sel.month, ['swir2', 'nir', 'red'], fromAssets).clip(geom), visFalseColor,
               'mosaico ' + key + (fromAssets ? ' (exportado)' : ' (al vuelo)'));
  Map.addLayer(region.style({color: '00ffff', width: 2, fillColor: '00000000'}), {}, 'región ' + sel.region);
  Map.centerObject(region, 8);
}

function ensureCollection(id) {
  try {
    ee.data.getAsset(id);
  } catch (e) {
    ee.data.createAsset({type: 'IMAGE_COLLECTION'}, id);
  }
}

// r01_2026-11
function imageName(regionNumber, year, month) { return 'r' + pad2(regionNumber) + '_' + year + '-' + pad2(month); }

// La clasificación de una región y un mes con un modelo: {region, image, name, geom, props}
// fire: 1 fuego, 0 no fuego, 255 sin dato. El modelo exportado como asset solo clasifica (no da probabilidad)
function buildClassification(regionNumber, model, year, month, report) {
  var region = regions.filter(ee.Filter.eq('region', regionNumber));
  var geom = region.geometry();
  var features = featureImage(geom.bounds(), year, month, report.have, report.minmaxExported);
  var classifier = ee.Classifier.load(MODELS_FOLDER + '/' + model);
  var image = features.image.classify(classifier).toByte().rename('fire').updateMask(features.valid).unmask(255).clip(geom);
  return {region: region, image: image, name: imageName(regionNumber, year, month), geom: geom,
          props: {region: regionNumber, region_name: regionNames[regionNumber] || '', year: year, month: month,
                  date: year + '-' + pad2(month), model: model, mosaicos_al_vuelo: report.missing.join(','),
                  minmax_al_vuelo: !report.minmaxExported, classified_at: new Date().toISOString(),
                  'system:time_start': Date.UTC(year, month - 1, 1)}};
}

// Crea la tarea de exportación de una clasificación a la colección de salida
function exportClassification(c) {
  Export.image.toAsset({
    image: c.image.set(c.props), description: 'rf_monthly_' + c.name, assetId: OUTPUT_COLLECTION + '/' + c.name,
    region: c.geom.bounds(), scale: SCALE, maxPixels: 1e13
  });
}

// ---- Modo diario ----
// Las escenas del mes sobre la región, como pares 'aaaa-mm-dd|tile' (por ejemplo '2026-11-28|18NVG')
function dailyScenes(regionNumber, year, month, done) {
  var geom = regions.filter(ee.Filter.eq('region', regionNumber)).geometry();
  var start = ee.Date.fromYMD(year, month, 1);
  // Solo las escenas que ya tienen Cloud Score+: las más recientes pueden estar en S2 y todavía no en Cloud Score+
  s2.filterBounds(geom).filterDate(start, start.advance(1, 'month')).linkCollection(csPlus, [QA_BAND])
    .filter(ee.Filter.listContains('system:band_names', QA_BAND)).map(function (img) {
    return ee.Feature(null, {pair: ee.Date(img.get('system:time_start')).format('YYYY-MM-dd').cat('|').cat(ee.String(img.get('MGRS_TILE')))});
  }).aggregate_array('pair').distinct().sort().evaluate(done);
}

// Los nombres de lo que ya está en la colección diaria para esa región y mes (de Python o de GEE): un asset no se reemplaza, así que
// al exportar un mes en curso por segunda vez solo se crea lo que falta. Si la colección no existe todavía, no hay nada
function existingDaily(regionNumber, year, month, done) {
  var start = ee.Date.fromYMD(year, month, 1);
  ee.ImageCollection(OUTPUT_DAILY_COLLECTION).filterDate(start, start.advance(1, 'month'))
    .filter(ee.Filter.eq('region', regionNumber)).aggregate_array('system:index')
    .evaluate(function (names, err) { done(err || !names ? [] : names); });
}

function dailyName(regionNumber, pair) {
  var parts = pair.split('|');
  return 'r' + pad2(regionNumber) + '_' + parts[1] + '_' + parts[0];
}

// Cuándo se entrenó el modelo, de su tabla _info (04_train_rf_regions.js); vacío si el modelo no la tiene
function trainedAt(model) {
  return infoInFolder[model] ? ee.FeatureCollection(MODELS_FOLDER + '/' + model + '_info').first().get('entrenado') : '';
}

// La clasificación de un tile en un día: {region, image, name, geom, props}, con el nombre y las propiedades de la corrida de Python:
// r01_18NVG_2026-11-28, y source, region, month (aaaa-mm), date, tile, tag, model, model_trained_at, pixel_m y classified_at (aaaa-mm-dd).
// source es rf_daily_gee (la de Python es rf_daily) y tag r01_cs040_10m (región, umbral de Cloud Score+ y píxel; el de Python lleva las clases SCL).
// minmax_mode y mosaicos_al_vuelo son propias de GEE.
// Con estos modelos el asset solo clasifica, así que no hay banda probability: solo fire
function buildDailyClassification(regionNumber, model, pair, year, month, report, minmaxMode, classifier) {
  var parts = pair.split('|'), date = parts[0], tile = parts[1];
  var region = regions.filter(ee.Filter.eq('region', regionNumber));
  var geom = region.geometry();
  var features = featureImage(geom.bounds(), year, month, report.have, report.minmaxExported, date, minmaxMode, tile);
  var image = features.image.classify(classifier).toByte().rename('fire').updateMask(features.valid).unmask(255)
    .updateMask(features.covered).clip(geom);
  var d = date.split('-');
  return {region: region, image: image, name: 'r' + pad2(regionNumber) + '_' + tile + '_' + date, geom: geom, date: date, tile: tile,
          props: {source: 'rf_daily_gee', region: regionNumber, month: year + '-' + pad2(month), date: date, tile: tile,
                  tag: 'r' + pad2(regionNumber) + '_cs' + ('00' + Math.round(MOSAIC_CS * 100)).slice(-3) + '_' + SCALE + 'm',
                  model: model, model_trained_at: trainedAt(model), pixel_m: SCALE,
                  classified_at: new Date().toISOString().slice(0, 10),
                  minmax_mode: minmaxMode, mosaicos_al_vuelo: report.missing.join(','),
                  'system:time_start': Date.UTC(Number(d[0]), Number(d[1]) - 1, Number(d[2]))}};
}

function exportDailyClassification(c) {
  Export.image.toAsset({
    image: c.image.set(c.props), description: 'rf_daily_' + c.name, assetId: OUTPUT_DAILY_COLLECTION + '/' + c.name,
    region: c.geom.bounds(), scale: SCALE, maxPixels: 1e13
  });
}

// Crea las tareas diarias de varias regiones, una región tras otra (de cada una hay que preguntar primero sus escenas y lo que ya está)
function exportDailyRegions(list, year, month, report, minmaxMode, done) {
  var made = [], skipped = [], already = [], i = 0;
  (function next() {
    if (i >= list.length) { done(made, skipped, already); return; }
    var r = list[i++];
    var model = REGION_MODELS[r];
    if (!model || !modelsInFolder[model]) { skipped.push('r' + pad2(r) + ' (modelo ' + model + ' no está en RF_MODELS)'); next(); return; }
    dailyScenes(r, year, month, function (pairs, err) {
      if (err || !pairs) { skipped.push('r' + pad2(r) + ' (' + err + ')'); next(); return; }
      existingDaily(r, year, month, function (names) {
        var classifier = ee.Classifier.load(MODELS_FOLDER + '/' + model);
        pairs.forEach(function (pair) {
          if (names.indexOf(dailyName(r, pair)) >= 0) { already.push(dailyName(r, pair)); return; }
          var c = buildDailyClassification(r, model, pair, year, month, report, minmaxMode, classifier);
          exportDailyClassification(c);
          made.push(c.name);
        });
        next();
      });
    });
  })();
}

function describeCheck(sel, report) {
  var lines = ['Región ' + sel.region + ' – ' + (regionNames[sel.region] || '?'),
               'Modelo: ' + sel.model + (modelsInFolder[sel.model] ? '' : '   ← NO ESTÁ en RF_MODELS'),
               'Mes: ' + sel.year + '-' + pad2(sel.month),
               'Mosaicos mensuales necesarios: ' + report.needed.length + ' (exportados: ' +
                 (report.needed.length - report.missing.length) + ')'];
  lines.push(report.missing.length ? 'Faltan ' + report.missing.length + ': ' + report.missing.join(', ') : 'Están todos exportados.');
  lines.push(modeSelect.getValue() === 'daily' ? 'Mínimos y máximos: de las escenas del mismo tile (' + minmaxSelect.getValue() + ')' :
             'Mínimos y máximos del mes: ' + (report.minmaxExported ? 'exportados' : 'se calculan al vuelo'));
  return lines;
}

// Cuando se elige región se propone su modelo; se puede cambiar
regionSelect.onChange(function (region) {
  var proposed = REGION_MODELS[Number(region)];
  if (proposed && modelsInFolder[proposed]) modelSelect.setValue(proposed, false);
  else if (proposed) modelSelect.setValue(null, false);
  setInfo(['Región ' + region + ' – ' + (regionNames[region] || '?'),
           'Modelo asignado: ' + (proposed || 'ninguno') + (proposed && !modelsInFolder[proposed] ? '   ← NO ESTÁ en RF_MODELS' : '')]);
});

checkBtn.onClick(function () {
  var sel = selection();
  setInfo(['Revisando los mosaicos exportados…']);
  checkMosaics(sel.year, sel.month, function (report, err) {
    if (err) { setInfo(['Error: ' + err]); return; }
    if (sel.region) {
      showMosaic(sel, report);
      setInfo(describeCheck(sel, report).concat(['', 'Mosaico del mes cargado en el mapa.']));
    } else {
      setInfo(describeCheck(sel, report).concat(['', 'Elige una región para verlo en el mapa.']));
    }
  });
});

classifyBtn.onClick(function () {
  var sel = selection();
  if (!sel.region || !sel.model) { setInfo(['Elige región y modelo.']); return; }
  if (!modelsInFolder[sel.model]) { setInfo(['El modelo ' + sel.model + ' no está en RF_MODELS: expórtalo con 04_train_rf_regions.js.']); return; }
  setInfo(['Revisando los mosaicos exportados…']);
  checkMosaics(sel.year, sel.month, function (report, err) {
    if (err) { setInfo(['Error: ' + err]); return; }
    var lines = describeCheck(sel, report);
    if ((report.missing.length || !report.minmaxExported) && !onTheFly.getValue()) {
      setInfo(lines.concat(['', 'Faltan mosaicos y «calcular al vuelo» está apagado: no se clasifica.']));
      return;
    }
    if (modeSelect.getValue() === 'daily') { classifyDaily(sel, report, lines); return; }
    var c = buildClassification(sel.region, sel.model, sel.year, sel.month, report);
    last = c;
    showMosaic(sel, report);
    Map.addLayer(c.image.updateMask(c.image.eq(1)), {palette: ['ff0000']}, c.name + ' | fuego');
    setInfo(lines.concat(['', 'Clasificado en el mapa (capa «fuego»). Para guardarlo, exporta a la colección.']));
  });
});

// Clasifica cada tile y fecha del mes con escenas: muestra el acumulado del mes y una capa por escena (apagadas)
function classifyDaily(sel, report, lines) {
  setInfo(lines.concat(['', 'Buscando las escenas del mes…']));
  dailyScenes(sel.region, sel.year, sel.month, function (pairs, err) {
    if (err || !pairs || !pairs.length) {
      setInfo(lines.concat(['', 'No hay escenas Sentinel-2 ese mes en la región.' + (err ? ' ' + err : '')]));
      return;
    }
    var mode = minmaxSelect.getValue();
    var classifier = ee.Classifier.load(MODELS_FOLDER + '/' + sel.model);
    var items = pairs.map(function (pair) {
      return buildDailyClassification(sel.region, sel.model, pair, sel.year, sel.month, report, mode, classifier);
    });
    last = {daily: items};
    showMosaic(sel, report);
    Map.addLayer(ee.ImageCollection(items.map(function (c) { return c.image.eq(1); })).max().selfMask(), {palette: ['ff0000']},
                 'Fuego acumulado del mes (' + pairs.length + ' escenas)');
    items.forEach(function (c) {
      Map.addLayer(c.image.updateMask(c.image.eq(1)), {palette: ['ff7f00']}, 'Fuego ' + c.tile + ' ' + c.date, false);
    });
    setInfo(lines.concat(['', pairs.length + ' tiles y fechas clasificados: ' + pairs.map(function (p) { return p.replace('|', ' '); }).join(', '),
                          'Capa «Fuego acumulado del mes» y una capa por escena (apagadas). Para guardarlo, exporta.']));
  });
}

exportBtn.onClick(function () {
  if (!last) { setInfo([infoLabel.getValue(), '', 'Primero clasifica.']); return; }
  if (last.daily) {
    ensureCollection(OUTPUT_DAILY_COLLECTION);
    var first = last.daily[0].props, ym = first.month.split('-');
    existingDaily(first.region, Number(ym[0]), Number(ym[1]), function (names) {
      var fresh = last.daily.filter(function (c) { return names.indexOf(c.name) < 0; });
      fresh.forEach(exportDailyClassification);
      setInfo([infoLabel.getValue(), '', fresh.length + ' tareas creadas en ' + OUTPUT_DAILY_COLLECTION.split('/').pop() +
               (last.daily.length > fresh.length ? ' (' + (last.daily.length - fresh.length) + ' ya estaban y no se repiten)' : '') +
               ' → pestaña Tasks → Run en cada una.']);
    });
    return;
  }
  ensureCollection(OUTPUT_COLLECTION);
  exportClassification(last);
  setInfo([infoLabel.getValue(), '', 'Tarea creada: ' + last.name + ' → pestaña Tasks → Run.']);
});

// Exportar por bioma: todas las regiones de los biomas marcados, para el año y el mes elegidos, cada una con su modelo de REGION_MODELS
exportBiomesBtn.onClick(function () {
  var sel = selection();
  var picked = Object.keys(biomeChecks).filter(function (b) { return biomeChecks[b].getValue(); });
  if (!picked.length) { setInfo(['Marca al menos un bioma.']); return; }
  var todo = Object.keys(regionBiome).map(Number).filter(function (r) { return picked.indexOf(regionBiome[r]) >= 0; })
    .sort(function (a, b) { return a - b; });
  setInfo(['Revisando los mosaicos exportados de ' + sel.year + '-' + pad2(sel.month) + '…']);
  checkMosaics(sel.year, sel.month, function (report, err) {
    if (err) { setInfo(['Error: ' + err]); return; }
    var lines = ['Mes: ' + sel.year + '-' + pad2(sel.month), 'Biomas: ' + picked.join(', ') + ' (' + todo.length + ' regiones)',
                 'Mosaicos necesarios: ' + report.needed.length + ' (faltan ' + report.missing.length + ')'];
    if ((report.missing.length || !report.minmaxExported) && !onTheFly.getValue()) {
      setInfo(lines.concat(['', 'Faltan mosaicos y «calcular al vuelo» está apagado: no se creó ninguna tarea.']));
      return;
    }
    if (modeSelect.getValue() === 'daily') {
      ensureCollection(OUTPUT_DAILY_COLLECTION);
      setInfo(lines.concat(['', 'Buscando las fechas de cada región y creando las tareas…']));
      exportDailyRegions(todo, sel.year, sel.month, report, minmaxSelect.getValue(), function (done, skippedDaily, already) {
        print('Tareas diarias creadas (' + done.length + ') en ' + OUTPUT_DAILY_COLLECTION + ':', done);
        if (already.length) print('Ya estaban en la colección (' + already.length + '), no se repiten:', already);
        if (skippedDaily.length) print('Regiones sin tarea:', skippedDaily);
        setInfo(lines.concat(['', done.length + ' tareas diarias creadas → pestaña Tasks → Run en cada una.'],
                             already.length ? [already.length + ' ya estaban y no se repiten.'] : [],
                             skippedDaily.length ? ['Sin tarea: ' + skippedDaily.join('; ')] : []));
      });
      return;
    }
    ensureCollection(OUTPUT_COLLECTION);
    var made = [], skipped = [];
    todo.forEach(function (r) {
      var model = REGION_MODELS[r];
      if (!model || !modelsInFolder[model]) { skipped.push('r' + pad2(r) + ' (modelo ' + model + ' no está en RF_MODELS)'); return; }
      var c = buildClassification(r, model, sel.year, sel.month, report);
      exportClassification(c);
      made.push(c.name);
    });
    print('Tareas creadas (' + made.length + ') en ' + OUTPUT_COLLECTION + ':', made);
    if (skipped.length) print('Regiones sin tarea:', skipped);
    setInfo(lines.concat(['', made.length + ' tareas creadas → pestaña Tasks → Run en cada una.'],
                         skipped.length ? ['Sin modelo (no se exportaron): ' + skipped.join('; ')] : []));
  });
});

// ---------------------------------------------------------------
// 5. Llenar las listas (regiones y modelos)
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

listAll(MODELS_FOLDER, null, [], function (assets) {
  var names = [];
  assets.forEach(function (a) {
    var name = (a.id || a.name).split('/').pop();
    if (/^rf_r\d+/.test(name) && /_info$/.test(name)) infoInFolder[name.replace(/_info$/, '')] = true;
    else if (/^rf_r\d+/.test(name)) { modelsInFolder[name] = true; names.push(name); }
  });
  names.sort();
  modelSelect.items().reset(names);
  modelSelect.setPlaceholder('Modelo (' + names.length + ' en RF_MODELS)');
  var missing = Object.keys(REGION_MODELS).filter(function (r) { return !modelsInFolder[REGION_MODELS[r]]; });
  if (missing.length) print('Regiones cuyo modelo asignado NO está en RF_MODELS:', missing.map(function (r) { return r + ' → ' + REGION_MODELS[r]; }));
});

// Las propiedades de las regiones, para comprobar que se agrupan bien (la lista del asset no viene ordenada)
['region', 'region_nam', 'Bioma', 'id_bioma'].forEach(function (property) {
  print('Propiedad «' + property + '» de las regiones:', regions.aggregate_array(property));
});

regions.reduceColumns(ee.Reducer.toList(4), ['region', 'region_nam', 'Bioma', 'id_bioma']).get('list').evaluate(function (rows) {
  rows.sort(function (a, b) { return a[0] - b[0]; });
  rows.forEach(function (row) { regionNames[row[0]] = row[1]; regionBiome[row[0]] = row[2]; });
  var biomes = Object.keys(regionBiome).map(function (r) { return regionBiome[r]; })
    .filter(function (b, i, all) { return all.indexOf(b) === i; }).sort();
  biomes.forEach(function (b) {
    var n = Object.keys(regionBiome).filter(function (r) { return regionBiome[r] === b; }).length;
    biomeChecks[b] = ui.Checkbox(b + ' (' + n + ' regiones)', false);
    biomePanel.add(biomeChecks[b]);
  });
  regionSelect.items().reset(rows.map(function (row) { return {label: 'r' + pad2(row[0]) + ' ' + row[1], value: row[0]}; }));
  regionSelect.setPlaceholder('Elige una región (' + rows.length + ')');
  // Una línea por región: número, bioma, modelo asignado y nombre. Sirve para revisar REGION_MODELS (cada región tiene que estar una vez)
  print('Regiones (' + rows.length + '): número | bioma | modelo asignado | nombre', rows.map(function (row) {
    return pad2(row[0]) + ' | ' + row[2] + ' (' + row[3] + ') | ' + (REGION_MODELS[row[0]] || 'SIN MODELO ASIGNADO') + ' | ' + row[1];
  }));
  var missing = rows.map(function (row) { return row[0]; }).filter(function (r) { return !REGION_MODELS[r]; });
  var extra = Object.keys(REGION_MODELS).map(Number).filter(function (r) { return !regionNames[r]; });
  if (missing.length) print('Regiones del asset que no están en REGION_MODELS:', missing);
  if (extra.length) print('Regiones de REGION_MODELS que no están en el asset:', extra);
});
