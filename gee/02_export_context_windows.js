// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Exportar las ventanas de contexto de un mes (12 meses, 3 meses y año anterior)
// Para el mes que se elija calcula, a partir de los mosaicos mensuales YA exportados por 01_export_monthly_mosaics.js, las variables
// que antes se recalculaban en cada clasificación (con 24 mosaicos por escena o por mes):
//   - 12 meses antes del mes:  NDVI_12m_pre, NBR_12m_pre, MIRBI_12m_pre   (mediana de los índices de los 12 mosaicos anteriores)
//   - 3 meses antes del mes:   MIRBI_3m_pre, NBR_3m_pre                    (mediana de los 3 últimos)
//   - año calendario anterior: NBR_min_anterior, NDVI_mediana_anterior     (mínimo del NBR y mediana del NDVI de enero a diciembre de año - 1)
// Para diciembre de 2026, las ventanas de 12 y 3 meses son de diciembre de 2025 a noviembre de 2026 y de septiembre a noviembre de 2026.
// Con ellas, 05_classify_region_month.js (GEE) y la clasificación diaria de Python leen siete bandas ya hechas en vez de calcularlas.
//
// Salida (igual que 01): una imagen por variable y mes, a assets de GEE y a GCS (CHUNKS, que se juntan en el COG).
// Los valores van en int16 con factor de escala (propiedad scale_factor): NDVI y NBR ×10000, MIRBI ×1000. Sin dato: -32768 en GCS.
// El mes de la imagen (period_key) es el mes que se va a clasificar, no el último de la ventana.
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var COUNTRY = 'colombia';
var SENSOR = 'sentinel2';
var METHOD = 'minnbr';                 // los mosaicos mensuales de los que salen las ventanas
var BUCKET = 'mapbiomas-fire';
var GCS_LIBRARY = 'sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES';
var GEE_LIBRARY = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES';
var REGIONS_ASSET = 'projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1';

// De dónde se leen los mosaicos mensuales (una colección por banda, imágenes con period_key aaaa_mm)
var MOSAIC_BASE = GEE_LIBRARY + '/SENTINEL2/MONTHLY/MINNBR/';
// A dónde se escriben las ventanas: una colección por variable en GEE, y una carpeta por mes en GCS
var WINDOWS_FOLDER = 'MONTHLY/MINNBR_WINDOWS';

var SCALE = 10;
var FIRST_YEAR = 2019;                 // el primer año con 12 meses anteriores exportados (los mosaicos empiezan en 2018)
var TASK_FLAG = 'MONITOR';             // prefijo de la descripción de las tareas
var NODATA = -32768;                   // sin dato de las bandas int16 en GCS

// Las variables: group dice de qué ventana sale cada una; scale, el factor del int16
var VARIABLES = [
  {name: 'NDVI_12m_pre', group: '12m', scale: 10000},
  {name: 'NBR_12m_pre', group: '12m', scale: 10000},
  {name: 'MIRBI_12m_pre', group: '12m', scale: 1000},
  {name: 'MIRBI_3m_pre', group: '3m', scale: 1000},
  {name: 'NBR_3m_pre', group: '3m', scale: 10000},
  {name: 'NBR_min_anterior', group: 'anterior', scale: 10000},
  {name: 'NDVI_mediana_anterior', group: 'anterior', scale: 10000}
];
var GROUP_TEXT = {'12m': '12 meses', '3m': '3 meses', 'anterior': 'año anterior'};

// ---------------------------------------------------------------
// 2. Las ventanas, a partir de los mosaicos mensuales exportados
// ---------------------------------------------------------------
var regiones = ee.FeatureCollection(REGIONS_ASSET);
var countryGeom = regiones.geometry();
var countryBounds = countryGeom.bounds();

function pad(n) { return (n < 10 ? '0' : '') + n; }

function keyOf(year, month, shift) {
  var d = new Date(year, month - 1 + shift, 1);
  return d.getFullYear() + '_' + pad(d.getMonth() + 1);
}

function monthKeys(year, month, from, to) {
  var keys = [];
  for (var shift = from; shift <= to; shift++) keys.push(keyOf(year, month, shift));
  return keys;
}

// Los meses de cada ventana para el mes que se va a clasificar
function windowKeys(year, month) {
  return {'12m': monthKeys(year, month, -12, -1), '3m': monthKeys(year, month, -3, -1), 'anterior': monthKeys(year - 1, 1, 0, 11)};
}

// Reflectancia x100 (byte) -> índices de un mosaico mensual, igual que en el entrenamiento
function monthIndices(six) {
  var b = six.divide(100);
  var n = b.select('nir'), r = b.select('red'), s1 = b.select('swir1'), s2b = b.select('swir2');
  return ee.Image.cat([
    n.subtract(r).divide(n.add(r)).rename('NDVI'),
    n.subtract(s2b).divide(n.add(s2b)).rename('NBR'),
    s2b.multiply(10).subtract(s1.multiply(9.8)).add(2).rename('MIRBI')
  ]);
}

// Índices de los mosaicos exportados de esos meses, como UNA colección (los meses de keys tienen que tener las cuatro bandas)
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

// Imagen vacía (enmascarada) con las bandas de monthIndices, para que la ventana tenga sus bandas aunque no haya ningún mes
var NO_MONTH = 'ninguno';
function emptyMonth() {
  return ee.ImageCollection([ee.Image.constant([0, 0, 0]).selfMask().rename(['NDVI', 'NBR', 'MIRBI']).toFloat()
    .set('period_key', NO_MONTH)]);
}

// Las siete variables del mes (year, month) como una imagen de siete bandas. have = {aaaa_mm: true} de los meses con mosaico completo:
// los demás no se usan (la mediana y el mínimo los ignoran)
function windowImage(year, month, have) {
  var keys = windowKeys(year, month);
  var present = function (list) { return list.filter(function (k) { return have[k]; }); };
  var past = emptyMonth();
  if (present(keys['12m']).length) past = past.merge(exportedIndices(present(keys['12m'])));
  var recent = past.filter(ee.Filter.inList('period_key', keys['3m'].concat([NO_MONTH])));
  var last = emptyMonth();
  if (present(keys['anterior']).length) last = last.merge(exportedIndices(present(keys['anterior'])));
  return ee.Image.cat([
    past.select(['NDVI', 'NBR', 'MIRBI']).median().rename(['NDVI_12m_pre', 'NBR_12m_pre', 'MIRBI_12m_pre']),
    recent.select(['MIRBI', 'NBR']).median().rename(['MIRBI_3m_pre', 'NBR_3m_pre']),
    last.select('NBR').min().rename('NBR_min_anterior'),
    last.select('NDVI').median().rename('NDVI_mediana_anterior')
  ]);
}

// ---------------------------------------------------------------
// 3. Nombres y rutas (la misma convención de 01_export_monthly_mosaics.js)
// ---------------------------------------------------------------
// image_colombia_fire_sentinel2_minnbr_<variable>_AAAA_MM
function windowName(year, month, variable) {
  return 'image_' + COUNTRY + '_fire_' + SENSOR + '_' + METHOD + '_' + variable.toLowerCase() + '_' + year + '_' + pad(month);
}

function assetFolder() {
  return GEE_LIBRARY + '/' + SENSOR.toUpperCase() + '/' + WINDOWS_FOLDER;
}

function assetCollection(variable) {
  return assetFolder() + '/' + variable.toLowerCase();
}

function gcsFolder(year, month) {
  return GCS_LIBRARY + '/' + SENSOR.toUpperCase() + '/' + WINDOWS_FOLDER + '/' + year + '_' + pad(month) + '/CHUNKS';
}

// ---------------------------------------------------------------
// 4. Exportaciones
// ---------------------------------------------------------------
function variableInfo(name) {
  return VARIABLES.filter(function (v) { return v.name === name; })[0];
}

function ensureFolder(id) {
  try {
    ee.data.getAsset(id);
  } catch (e) {
    ee.data.createAsset({type: 'FOLDER'}, id);
  }
}

function ensureCollection(id) {
  try {
    ee.data.getAsset(id);
  } catch (e) {
    ee.data.createAsset({type: 'IMAGE_COLLECTION'}, id);
  }
}

// El valor entero de una variable: x factor de escala, redondeado, en int16
function scaled(image, info) {
  return image.select(info.name).multiply(info.scale).round().toInt16();
}

// Datos de cómo se hizo una imagen: los meses que sí entraron en su ventana y los que faltaron
function windowProps(year, month, info, have) {
  var keys = windowKeys(year, month)[info.group];
  var used = keys.filter(function (k) { return have[k]; });
  var missing = keys.filter(function (k) { return !have[k]; });
  var tStart = ee.Date.fromYMD(year, month, 1);
  return {
    'system:time_start': tStart.millis(), 'system:time_end': tStart.advance(1, 'month').millis(),
    year: year, month: month, period: 'monthly', period_key: year + '_' + pad(month),
    name: windowName(year, month, info.name), country: COUNTRY, sensor: SENSOR, mosaic: METHOD, variable: info.name,
    window: info.group, scale_factor: info.scale, data_type: 'int16',
    source_months: used.join(','), missing_months: missing.join(','), source_collection: MOSAIC_BASE,
    produced_for: 'mapbiomas-fire'
  };
}

function exportToAsset(image, year, month, info, have, overwrite) {
  var name = windowName(year, month, info.name);
  var collection = assetCollection(info.name);
  ensureFolder(assetFolder());
  ensureCollection(collection);
  var assetId = collection + '/' + name;
  if (overwrite) {
    try { ee.data.deleteAsset(assetId); } catch (e) { /* no existía */ }
  }
  Export.image.toAsset({
    image: scaled(image, info).clip(countryGeom).set(windowProps(year, month, info, have)),
    description: TASK_FLAG + '_ASSET_' + name,
    assetId: assetId,
    pyramidingPolicy: {'.default': 'mean'},
    region: countryBounds,
    scale: SCALE,
    maxPixels: 1e13
  });
}

function exportToGcs(image, year, month, info) {
  var name = windowName(year, month, info.name);
  Export.image.toCloudStorage({
    image: scaled(image, info).unmask(NODATA),
    description: TASK_FLAG + '_GCS_' + name,
    bucket: BUCKET,
    fileNamePrefix: gcsFolder(year, month) + '/' + name + '_',
    region: countryBounds,
    scale: SCALE,
    maxPixels: 1e13,
    fileFormat: 'GeoTIFF',
    formatOptions: {cloudOptimized: true}
  });
}

// ---------------------------------------------------------------
// 5. Qué hay: mosaicos mensuales exportados y ventanas que ya existen
// ---------------------------------------------------------------
var MOSAIC_BANDS = ['red', 'nir', 'swir1', 'swir2'];

// Los meses con las cuatro bandas exportadas: {aaaa_mm: true}
function loadMosaics(done) {
  var request = {};
  MOSAIC_BANDS.forEach(function (b) { request[b] = ee.ImageCollection(MOSAIC_BASE + b).aggregate_array('period_key'); });
  ee.Dictionary(request).evaluate(function (keysByBand, err) {
    if (err) { done(null, err); return; }
    var have = {};
    (keysByBand.red || []).forEach(function (k) {
      if (MOSAIC_BANDS.every(function (b) { return (keysByBand[b] || []).indexOf(k) >= 0; })) have[k] = true;
    });
    done(have, null);
  });
}

var existing = {};      // 'variable|aaaa_mm' -> true, las ventanas que ya están como asset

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

function loadExisting(variables, done) {
  existing = {};
  var pending = variables.length;
  if (pending === 0) { done(); return; }
  variables.forEach(function (name) {
    listNames(assetCollection(name), null, [], function (names) {
      names.forEach(function (n) {
        var m = n.match(/_(\d{4})_(\d{2})$/);
        if (m) existing[name + '|' + m[1] + '_' + m[2]] = true;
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

panel.add(ui.Label('Ventanas de contexto (12 meses, 3 meses y año anterior)', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Elige los meses que se van a clasificar. Se calculan con los mosaicos mensuales ya exportados; se crea una tarea por ' +
                   'variable, mes y destino.', {fontSize: '12px', color: '555555'}));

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
var variableNames = VARIABLES.map(function (v) { return v.name; });

var yearRow = checkRow('Años del mes a clasificar', years, [thisYear], 5);
var monthRow = checkRow('Meses a clasificar', months, [], 6);
var variableRow = checkRow('Variables', variableNames, variableNames, 1);

var toAsset = ui.Checkbox({label: 'Exportar a asset de GEE', value: true});
var toGcs = ui.Checkbox({label: 'Exportar a GCS (CHUNKS)', value: true});
var overwrite = ui.Checkbox({label: 'Reemplazar los assets que ya existen', value: false});
var allowMissing = ui.Checkbox({label: 'Exportar aunque falten meses (se ignoran en la mediana)', value: false});
panel.add(ui.Label('Destino', {fontWeight: 'bold', fontSize: '12px'}));
panel.add(toAsset);
panel.add(toGcs);
panel.add(overwrite);
panel.add(allowMissing);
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

// Los meses elegidos: [{year, month}]
function targets() {
  var list = [];
  yearRow.chosen().forEach(function (yy) {
    monthRow.chosen().forEach(function (mm) { list.push({year: yy, month: mm}); });
  });
  return list;
}

// Cuántos meses de cada ventana están exportados, para un mes
function coverage(target, have) {
  var keys = windowKeys(target.year, target.month), out = {};
  Object.keys(keys).forEach(function (g) {
    var ok = keys[g].filter(function (k) { return have[k]; }).length;
    out[g] = {ok: ok, total: keys[g].length, missing: keys[g].filter(function (k) { return !have[k]; })};
  });
  return out;
}

function complete(cov, info_) { return cov[info_.group].missing.length === 0; }

checkBtn.onClick(function () {
  var list = targets();
  if (list.length === 0) { info.setValue('Elige al menos un año y un mes.'); return; }
  info.setValue('Revisando los mosaicos exportados y las ventanas que ya existen…');
  loadMosaics(function (have, err) {
    if (err) { info.setValue('Error: ' + err); return; }
    loadExisting(variableRow.chosen(), function () {
      var lines = [];
      list.forEach(function (t) {
        var cov = coverage(t, have), key = t.year + '_' + pad(t.month);
        var done = variableRow.chosen().filter(function (v) { return existing[v + '|' + key]; }).length;
        lines.push(t.year + '-' + pad(t.month) + '   12 meses: ' + cov['12m'].ok + '/' + cov['12m'].total +
                   '   3 meses: ' + cov['3m'].ok + '/' + cov['3m'].total +
                   '   año anterior: ' + cov['anterior'].ok + '/' + cov['anterior'].total +
                   '   ventanas ya en asset: ' + done + '/' + variableRow.chosen().length);
        var missing = [].concat(cov['12m'].missing, cov['anterior'].missing).filter(function (k, i, all) { return all.indexOf(k) === i; });
        if (missing.length) lines.push('   faltan los mosaicos de: ' + missing.join(', '));
      });
      info.setValue(lines.join('\n') + '\n\nCon «Exportar aunque falten meses» se hace igual; si no, esas variables se saltan.');
    });
  });
});

exportBtn.onClick(function () {
  var list = targets(), chosen = variableRow.chosen();
  if (list.length === 0 || chosen.length === 0) { info.setValue('Elige al menos un año, un mes y una variable.'); return; }
  if (!toAsset.getValue() && !toGcs.getValue()) { info.setValue('Elige al menos un destino.'); return; }
  info.setValue('Revisando los mosaicos exportados y las ventanas que ya existen…');
  loadMosaics(function (have, err) {
    if (err) { info.setValue('Error: ' + err); return; }
    loadExisting(chosen, function () {
      var tasks = 0, skippedExisting = 0, skippedMissing = [];
      list.forEach(function (t) {
        var cov = coverage(t, have), key = t.year + '_' + pad(t.month);
        var image = windowImage(t.year, t.month, have);
        chosen.forEach(function (name) {
          var v = variableInfo(name);
          if (!complete(cov, v) && !allowMissing.getValue()) { skippedMissing.push(name + ' ' + t.year + '-' + pad(t.month)); return; }
          if (toAsset.getValue()) {
            if (!existing[name + '|' + key] || overwrite.getValue()) {
              exportToAsset(image, t.year, t.month, v, have, overwrite.getValue());
              tasks++;
            } else {
              skippedExisting++;
            }
          }
          if (toGcs.getValue()) {
            exportToGcs(image, t.year, t.month, v);
            tasks++;
          }
        });
      });
      info.setValue(tasks + ' tareas creadas' + (skippedExisting ? ', ' + skippedExisting + ' assets saltados por existir' : '') +
                    '.\nAbre la pestaña Tasks y pulsa Run en cada una.' +
                    (skippedMissing.length ? '\n\nSin tarea por faltar mosaicos (' + skippedMissing.length + '): ' + skippedMissing.join(', ') : ''));
    });
  });
});
