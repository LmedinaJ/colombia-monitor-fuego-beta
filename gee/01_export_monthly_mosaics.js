// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Exportar mosaicos mensuales Sentinel-2 (MINNBR)
// Misma lógica que M1 (src/core/M1_export_logic.py y M1_export_ui.py):
// S2_SR_HARMONIZED + Cloud Score+, qualityMosaic('nbr'), una imagen por banda y
// mes, a assets de GEE y a GCS (CHUNKS, que M2 junta en el COG).
//
// Bandas: las 7 de siempre (blue, green, red, nir, swir1, swir2, dayOfYear) más
// NBR2_min, AWEInsh_min y BAI_max: el mínimo o máximo de cada índice entre todas
// las escenas del mes, que no se pueden sacar del mosaico (guarda una sola escena
// por píxel). Las nuevas van en int16 con un factor de escala (propiedad scale_factor).
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var COUNTRY = 'colombia';
var SENSOR = 'sentinel2';
var BUCKET = 'mapbiomas-fire';
var GCS_LIBRARY = 'sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES';
var GEE_LIBRARY = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES';
var REGIONS_ASSET = 'projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1';

var QA_BAND = 'cs';
var CS_THRESHOLD = 0.40;
var SCALE = 10;
var FIRST_YEAR = 2018;
var TASK_FLAG = 'MONITOR';      // prefijo de la descripción de las tareas

// Escenas que se excluyen (las mismas listas que usa M1). Si no cargan, se exporta sin excluir.
var BLOCKLIST_MODULES = [
  'users/geomapeamentoipam/MapBiomas__Fogo:00_Tools/module-blockList',
  'users/mapbiomasworkspace1/mapbiomas-fire:00_Tools/module-blockList'
];

var bandsIn = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];
var bandsOut = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];

// Bandas que se pueden exportar. scale: factor del int16 (null = como M1: byte x0.01 o doy)
var BANDS = [
  {name: 'blue', scale: null}, {name: 'green', scale: null}, {name: 'red', scale: null},
  {name: 'nir', scale: null}, {name: 'swir1', scale: null}, {name: 'swir2', scale: null},
  {name: 'dayOfYear', scale: null},
  {name: 'NBR2_min', scale: 10000},      // -1 a 1
  {name: 'AWEInsh_min', scale: 1000},
  {name: 'BAI_max', scale: 10}           // con tope en 3276.7
];
var NODATA = -32768;                     // sin dato de las bandas nuevas en GCS

// ---------------------------------------------------------------
// 2. Mosaico (igual que get_quality_mosaic de M1)
// ---------------------------------------------------------------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var regiones = ee.FeatureCollection(REGIONS_ASSET);
var countryGeom = regiones.geometry();
var countryBounds = countryGeom.bounds();

function addNbr(image) {
  var nbr = image.expression('( b("nir") - b("swir2") ) / ( b("nir") + b("swir2") )')
    .multiply(-1).add(1).multiply(1000).toInt16().rename('nbr');
  return image.addBands(nbr);
}

function addDoy(image) {
  var doy = ee.Image(ee.Number.parse(image.date().format('D'))).toInt16().rename('dayOfYear');
  return image.addBands(doy);
}

function processS2(img) {
  var optical = img.updateMask(img.select(QA_BAND).gte(CS_THRESHOLD)).select(bandsIn, bandsOut);
  return addDoy(addNbr(optical));
}

// Índices de cada escena sobre reflectancia 0-1 (las bandas vienen en 0-10000)
function addIndices(img) {
  var b = img.select(bandsOut).multiply(0.0001);
  var g = b.select('green'), r = b.select('red'), n = b.select('nir');
  var s1 = b.select('swir1'), s2b = b.select('swir2');
  return ee.Image.cat([
    s1.subtract(s2b).divide(s1.add(s2b)).rename('NBR2'),
    g.subtract(s1).multiply(4).subtract(n.multiply(0.25).add(s2b.multiply(2.75))).rename('AWEInsh'),
    ee.Image(1).divide(ee.Image(0.1).subtract(r).pow(2).add(ee.Image(0.06).subtract(n).pow(2))).rename('BAI')
  ]);
}

function blockedScenes() {
  var ids = [];
  BLOCKLIST_MODULES.forEach(function (path) {
    try {
      ids = ids.concat(require(path).sentinel());
    } catch (e) {
      print('Lista de escenas excluidas no disponible: ' + path);
    }
  });
  return ids;
}
var blocked = blockedScenes();

// Mosaico del mes con todas las bandas. method: 'minnbr' o 'median'
function monthMosaic(year, month, method) {
  var start = ee.Date.fromYMD(year, month, 1);
  var collection = s2.filterDate(start, start.advance(1, 'month')).filterBounds(countryBounds);
  if (blocked.length > 0) collection = collection.filter(ee.Filter.inList('system:index', blocked).not());
  collection = collection.linkCollection(csPlus, [QA_BAND]).map(processS2);

  var mosaic = method === 'median' ? collection.median() : collection.qualityMosaic('nbr');
  var spectral = mosaic.select(bandsOut).multiply(0.01).toByte();
  var doy = mosaic.select('dayOfYear').toInt16();

  // Mínimos y máximos entre todas las escenas del mes, en int16 con factor de escala
  var idx = collection.map(addIndices);
  var extra = ee.Image.cat([
    idx.select('NBR2').min().multiply(10000).round().toInt16().rename('NBR2_min'),
    idx.select('AWEInsh').min().multiply(1000).round().toInt16().rename('AWEInsh_min'),
    idx.select('BAI').max().multiply(10).min(32767).round().toInt16().rename('BAI_max')
  ]);
  return spectral.addBands(doy).addBands(extra).clip(countryBounds);
}

// ---------------------------------------------------------------
// 3. Nombres y rutas (igual que M0_auth_config.py)
// ---------------------------------------------------------------
function pad(n) { return (n < 10 ? '0' : '') + n; }

// image_colombia_fire_sentinel2_minnbr_<banda>_AAAA_MM
function mosaicName(year, month, method, band) {
  return 'image_' + COUNTRY + '_fire_' + SENSOR + '_' + method + '_' + band + '_' + year + '_' + pad(month);
}

function assetCollection(method, band) {
  return GEE_LIBRARY + '/' + SENSOR.toUpperCase() + '/MONTHLY/' + method.toUpperCase() + '/' + band.toLowerCase();
}

function gcsFolder(method, year, month) {
  return GCS_LIBRARY + '/' + SENSOR.toUpperCase() + '/MONTHLY/' + method.toUpperCase() + '/' + year + '_' + pad(month) + '/CHUNKS';
}

// ---------------------------------------------------------------
// 4. Exportaciones
// ---------------------------------------------------------------
function bandInfo(name) {
  return BANDS.filter(function (b) { return b.name === name; })[0];
}

function ensureCollection(id) {
  try {
    ee.data.getAsset(id);
  } catch (e) {
    ee.data.createAsset({type: 'IMAGE_COLLECTION'}, id);
  }
}

function exportToAsset(mosaic, year, month, method, band, overwrite) {
  var name = mosaicName(year, month, method, band);
  var collection = assetCollection(method, band);
  var tStart = ee.Date.fromYMD(year, month, 1);
  var info = bandInfo(band);
  var props = {
    'system:time_start': tStart.millis(), 'system:time_end': tStart.advance(1, 'month').millis(),
    year: year, month: month, period: 'monthly', period_key: year + '_' + pad(month),
    name: name, country: COUNTRY, sensor: SENSOR, mosaic: method, band: band,
    produced_for: 'mapbiomas-fire', cs_threshold: CS_THRESHOLD
  };
  if (info.scale) {
    props.scale_factor = info.scale;
    props.data_type = 'int16';
  }
  ensureCollection(collection);
  var assetId = collection + '/' + name;
  if (overwrite) {
    try { ee.data.deleteAsset(assetId); } catch (e) { /* no existía */ }
  }
  Export.image.toAsset({
    image: mosaic.select(band).clip(countryGeom).set(props),
    description: TASK_FLAG + '_ASSET_' + name,
    assetId: assetId,
    pyramidingPolicy: {'.default': 'mean'},
    region: countryBounds,
    scale: SCALE,
    maxPixels: 1e13
  });
}

function exportToGcs(mosaic, year, month, method, band) {
  var name = mosaicName(year, month, method, band);
  var info = bandInfo(band);
  var image = mosaic.select(band);
  if (info.scale) image = image.unmask(NODATA);
  Export.image.toCloudStorage({
    image: image,
    description: TASK_FLAG + '_GCS_' + name,
    bucket: BUCKET,
    fileNamePrefix: gcsFolder(method, year, month) + '/' + name + '_',
    region: countryBounds,
    scale: SCALE,
    maxPixels: 1e13,
    fileFormat: 'GeoTIFF',
    formatOptions: {cloudOptimized: true}
  });
}

// ---------------------------------------------------------------
// 5. Assets que ya existen (para marcarlos y no repetirlos)
// ---------------------------------------------------------------
var existing = {};      // 'banda|aaaa_mm' -> true

function listNames(parent, pageToken, acc, done) {
  var params = {pageSize: 1000};
  if (pageToken) params.pageToken = pageToken;
  ee.data.listAssets(parent, params, function (res, err) {
    if (err || !res) { done(acc); return; }       // la colección todavía no existe
    acc = acc.concat((res.assets || []).map(function (a) { return (a.id || a.name).split('/').pop(); }));
    if (res.nextPageToken) listNames(parent, res.nextPageToken, acc, done);
    else done(acc);
  });
}

function loadExisting(method, bands, done) {
  existing = {};
  var pending = bands.length;
  if (pending === 0) { done(); return; }
  bands.forEach(function (band) {
    listNames(assetCollection(method, band), null, [], function (names) {
      names.forEach(function (n) {
        var m = n.match(/_(\d{4})_(\d{2})$/);
        if (m) existing[band + '|' + m[1] + '_' + m[2]] = true;
      });
      if (--pending === 0) done();
    });
  });
}

// ---------------------------------------------------------------
// 6. Panel
// ---------------------------------------------------------------
var panel = ui.Panel({style: {width: '380px', padding: '8px'}});
ui.root.insert(0, panel);

panel.add(ui.Label('Mosaicos mensuales Sentinel-2', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Elige años, meses y bandas. Revisa y exporta: se crea una tarea por banda, mes y destino.',
                   {fontSize: '12px', color: '555555'}));

var methodSelect = ui.Select({items: ['minnbr', 'median'], value: 'minnbr', style: {stretch: 'horizontal'}});
panel.add(ui.Label('Método del mosaico', {fontSize: '12px'}));
panel.add(methodSelect);

function checkRow(title, items, defaults, perRow) {
  var boxes = items.map(function (it) {
    return ui.Checkbox({label: String(it), value: defaults.indexOf(it) >= 0, style: {margin: '2px 8px 2px 0'}});
  });
  panel.add(ui.Label(title, {fontWeight: 'bold', fontSize: '12px'}));
  for (var i = 0; i < boxes.length; i += perRow) {
    panel.add(ui.Panel(boxes.slice(i, i + perRow), ui.Panel.Layout.flow('horizontal')));
  }
  return {
    items: items, boxes: boxes,
    chosen: function () { return items.filter(function (it, k) { return boxes[k].getValue(); }); },
    setAll: function (v) { boxes.forEach(function (b) { b.setValue(v); }); }
  };
}

var thisYear = new Date().getFullYear();
var years = [];
for (var y = FIRST_YEAR; y <= thisYear; y++) years.push(y);
var months = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
var bandNames = BANDS.map(function (b) { return b.name; });

var yearRow = checkRow('Años', years, [thisYear], 5);
var monthRow = checkRow('Meses', months, [], 6);
var bandRow = checkRow('Bandas', bandNames, bandNames, 3);

var toAsset = ui.Checkbox({label: 'Exportar a asset de GEE', value: true});
var toGcs = ui.Checkbox({label: 'Exportar a GCS (CHUNKS)', value: true});
var overwrite = ui.Checkbox({label: 'Reemplazar los assets que ya existen', value: false});
panel.add(ui.Label('Destino', {fontWeight: 'bold', fontSize: '12px'}));
panel.add(toAsset);
panel.add(toGcs);
panel.add(overwrite);
panel.add(ui.Label('Desde GEE no se puede borrar en GCS: si el archivo ya existe, bórralo antes con M1 o gsutil.',
                   {fontSize: '11px', color: '555555'}));

var allMonths = ui.Button({label: 'Todos los meses', onClick: function () { monthRow.setAll(true); }});
var noMonths = ui.Button({label: 'Ningún mes', onClick: function () { monthRow.setAll(false); }});
panel.add(ui.Panel([allMonths, noMonths], ui.Panel.Layout.flow('horizontal')));

var checkBtn = ui.Button({label: 'Revisar', style: {stretch: 'horizontal'}});
var exportBtn = ui.Button({label: 'Exportar', style: {stretch: 'horizontal'}});
var info = ui.Label('', {fontSize: '12px', whiteSpace: 'pre'});
panel.add(checkBtn);
panel.add(exportBtn);
panel.add(info);

// Lista de lo que se exportaría: [{year, month, band}]
function plan() {
  var list = [];
  yearRow.chosen().forEach(function (yy) {
    monthRow.chosen().forEach(function (mm) {
      bandRow.chosen().forEach(function (band) { list.push({year: yy, month: mm, band: band}); });
    });
  });
  return list;
}

function isNew(item) { return !existing[item.band + '|' + item.year + '_' + pad(item.month)]; }

checkBtn.onClick(function () {
  var list = plan();
  if (list.length === 0) { info.setValue('Elige al menos un año, un mes y una banda.'); return; }
  info.setValue('Revisando los assets que ya existen…');
  loadExisting(methodSelect.getValue(), bandRow.chosen(), function () {
    var fresh = list.filter(isNew).length;
    info.setValue(list.length + ' combinaciones de año, mes y banda.\n' +
                  fresh + ' nuevas, ' + (list.length - fresh) + ' ya existen como asset.\n' +
                  'Con "Reemplazar" se vuelven a crear; si no, se saltan en el asset.');
  });
});

exportBtn.onClick(function () {
  var list = plan();
  if (list.length === 0) { info.setValue('Elige al menos un año, un mes y una banda.'); return; }
  if (!toAsset.getValue() && !toGcs.getValue()) { info.setValue('Elige al menos un destino.'); return; }
  var method = methodSelect.getValue();
  info.setValue('Revisando los assets que ya existen…');
  loadExisting(method, bandRow.chosen(), function () {
    var tasks = 0, skipped = 0, cache = {};
    list.forEach(function (item) {
      var key = item.year + '_' + item.month;
      cache[key] = cache[key] || monthMosaic(item.year, item.month, method);
      var mosaic = cache[key];
      if (toAsset.getValue()) {
        if (isNew(item) || overwrite.getValue()) {
          exportToAsset(mosaic, item.year, item.month, method, item.band, overwrite.getValue());
          tasks++;
        } else {
          skipped++;
        }
      }
      if (toGcs.getValue()) {
        exportToGcs(mosaic, item.year, item.month, method, item.band);
        tasks++;
      }
    });
    info.setValue(tasks + ' tareas creadas' + (skipped ? ', ' + skipped + ' assets saltados por existir' : '') +
                  '.\nAbre la pestaña Tasks y pulsa Run en cada una.');
  });
});
