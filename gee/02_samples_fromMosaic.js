// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Visor de mosaicos Sentinel-2 para muestras
// UI: elige una tabla de muestras (ej. r03_..._2025_04) y el script arma
// el mosaico MINNBR (igual que M1 y el toolkit) SOLO para esa región
// y ese mes.
//
// Bandas de salida (BAND_SET = 'legacy'): blue, green, red, nir, swir1, swir2
// (reflectancia x 100), nbr, dayOfYear. Con 'v2' ver featureStack().
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var sampleYears = [2025];       // años de las tablas de muestras a listar, por ejemplo [2024, 2025]

// Banda y umbral de Cloud Score+, como en M1 y el toolkit
var QA_BAND = 'cs';
var DEFAULT_THRESHOLD = 0.40;

// 'minnbr' o 'median'
var METHOD = 'minnbr';

// Bandas del CSV de muestras:
//  'v3'     bandas del mosaico mensual (igual que M1): *_qualityNBR, NDMI, NBR_min
//           y las ventanas de 12 y 3 meses antes como mediana de los mosaicos mensuales previos,
//           más NBR_min_anterior y NDVI_mediana_anterior (el mínimo y la mediana de los 12 mosaicos del año calendario anterior)
//  'v2'     16 bandas calculadas desde las escenas S2 (*_qualityNBR, mín/máx del mes, año anterior, 12m y 3m antes)
//  'legacy' blue..swir2, nbr, dayOfYear + LAGS y deltas de abajo
var BAND_SET = 'v3';

// v3: de dónde salen los mosaicos mensuales (el del mes de la muestra, los 12 anteriores y los 12 del año calendario anterior)
//  'scenes' se arman aquí desde las escenas S2 con las mismas reglas de M1 (01_export_monthly_mosaics.js): Cloud Score+ >= MOSAIC_CS,
//           qualityMosaic('nbr') (el píxel de menor NBR), bandas x0.01 como byte. Sirve para cualquier mes, exportado o no, y todos
//           los meses se arman igual. Son hasta 25 mosaicos por tabla, así que el cálculo es pesado: si sale
//           "Computed value is too large" con 'scenes', usa 'assets'. No aplica la lista de escenas excluidas si no se puede
//           cargar el módulo (mira el aviso de la Console): los mosaicos exportados de M1 sí la aplican.
//  'assets' se leen de los mosaicos exportados a GEE (MOSAIC_BASE): es lo más liviano, pero un mes que no esté exportado queda sin dato
var MOSAIC_SOURCE = 'scenes';
// Mosaicos exportados (una colección por banda, imágenes con period_key aaaa_mm), hechos con este umbral de nubes
var MOSAIC_BASE = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/';
var MOSAIC_CS = 0.40;
// v3: NBR2_min, AWEInsh_min y BAI_max (mínimo o máximo entre las escenas del mes), que el mosaico no guarda
//  'none'     no se incluyen
//  'scenes'   se calculan aquí desde las escenas S2, con el mismo redondeo que los exportados
//  'exported' se leen de las colecciones que crea 01_export_monthly_mosaics.js (tienen que existir)
var MINMAX_SOURCE = 'scenes';
var EXPORTED_MINMAX = {NBR2_min: 10000, AWEInsh_min: 1000, BAI_max: 10};   // factor de escala del int16

// solo legacy: meses antes del mes de la muestra a agregar (ej. [1, 3]); [] = ninguno
var LAGS = [1, 3];
// También agrega las diferencias actual - antes de los meses con lag
var ADD_DELTAS = true;

// Al crear la tarea de exportación de una tabla, imprime en la Console lo que hace falta para diagnosticar:
// cuántos meses hay en cada ventana, las bandas del resultado y la primera muestra con sus valores.
// Mientras se prueba déjalo en true; para lanzar muchas tablas (región o todas) ponlo en false.
var DEBUG = true;

// Cómo se toman los píxeles de los polígonos de muestras (cada píxel tomado es una fila del CSV):
//  'stratified' un número fijo de píxeles al azar de cada clase (fuego y no fuego) entre todos los polígonos de la tabla,
//               POINTS_PER_CLASS de cada una. Deja las clases equilibradas y el CSV de tamaño controlado
//  'all'        todos los píxeles de todos los polígonos (sampleRegions). Una tabla con millones de píxeles (r23 tiene 1,2
//               millones, r01 unos 100 mil) falla con "Computed value is too large"
// Con 'stratified' las filas conservan lon, lat y fire, pero no las demás propiedades de cada polígono.
// Usa los mismos valores en todas las tablas de un modelo.
var SAMPLING = 'stratified';
var POINTS_PER_CLASS = 1000;
var SAMPLING_SEED = 1;

// Tamaño de píxel en metros para el CSV de muestras y la exportación del mosaico (10 o 20).
// El modelo RF lo toma del CSV (columna scale_m) y clasifica las escenas diarias al mismo tamaño.
var SCALE = 10;

// Destino del botón "Exportar este mosaico a asset" (solo con 'v2' y 'legacy': en 'v3' los mosaicos ya están exportados)
var exportFolder = 'projects/YOUR_PROJECT/assets/YOUR_FOLDER';   // <- definir antes de exportar

// Carpeta de Google Drive para los valores de banda de las muestras (CSV)
var driveFolder = 'FuegoMonitor';

// A dónde se exportan las muestras con sus valores de banda; en el panel hay una casilla para cada destino (estos son sus valores
// iniciales). Los dos pueden ir a la vez, pero lo normal es uno: así no se repite lo que ya se exportó al otro.
//  Drive: un CSV por tabla y set.  Asset: una tabla de GEE por tabla y set, con el mismo nombre del CSV. La carpeta del asset tiene
//  que existir y un asset no se puede reemplazar: si ya está, bórralo antes de exportar de nuevo.
var EXPORT_TO_DRIVE = false;
var EXPORT_TO_ASSET = true;
var samplesValuesFolder = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES/SAMPLES_DELTAS';

var samplesRoot = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES';
// Regiones: el campo 'region' (ej. 31) coincide con el rXX de los nombres de muestras,
// el campo 'region_nam' tiene el nombre (ej. Colombia_r31_Sierra_Nevada_de_Santa_Marta)
var regiones = ee.FeatureCollection('projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1');
var REGION_FIELD = 'region';
var REGION_NAME_FIELD = 'region_nam';

var visFalseColor = {bands: ['swir2', 'nir', 'red'], min: 3, max: 51, gamma: 1.15};

// Colores de las muestras según la columna 'fire'
var SAMPLE_COLORS = {fire: 'ED2700', noFire: '2B00ED'};   // 1 = fuego (rojo), 0 = no fuego (azul)

// ---------------------------------------------------------------
// 2. Sentinel-2 + Cloud Score+
// ---------------------------------------------------------------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var bandsIn = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];
var bandsOut = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];

// Escenas que se excluyen (las mismas listas que usa M1). Si no cargan, se sigue sin excluir.
var BLOCKLIST_MODULES = [
  'users/geomapeamentoipam/MapBiomas__Fogo:00_Tools/module-blockList',
  'users/mapbiomasworkspace1/mapbiomas-fire:00_Tools/module-blockList'
];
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

// El NBR más bajo puntúa más alto
function addNbr(image) {
  var nbr = image.expression('( b("nir") - b("swir2") ) / ( b("nir") + b("swir2") )')
    .multiply(-1).add(1).multiply(1000).toInt16().rename('nbr');
  return image.addBands(nbr);
}

function addDoy(image) {
  var doy = ee.Image(ee.Number.parse(image.date().format('D'))).toInt16().rename('dayOfYear');
  return image.addBands(doy);
}

// Escenas S2 entre dos fechas, con máscara de nubes y bandas renombradas
function maskedCollection(geom, start, end, threshold) {
  var col = s2.filterBounds(geom).filterDate(start, end);
  if (blocked.length > 0) col = col.filter(ee.Filter.inList('system:index', blocked).not());
  return col
    .linkCollection(csPlus, [QA_BAND])
    .map(function (img) {
      return img.updateMask(img.select(QA_BAND).gte(threshold)).select(bandsIn, bandsOut);
    });
}

// Colección S2 mensual de una región (con máscara de nubes)
function monthlyCollection(geom, year, month, threshold) {
  var start = ee.Date.fromYMD(year, month, 1);
  return maskedCollection(geom, start, start.advance(1, 'month'), threshold)
    .map(function (img) { return addDoy(addNbr(img)); });
}

// Índices espectrales sobre reflectancia 0-1 (las bandas vienen en 0-10000)
function addIndices(image) {
  var b = image.select(bandsOut).multiply(0.0001);
  var g = b.select('green'), r = b.select('red'), n = b.select('nir');
  var s1 = b.select('swir1'), s2b = b.select('swir2');
  return image.addBands([
    n.subtract(r).divide(n.add(r)).rename('NDVI'),
    n.subtract(s2b).divide(n.add(s2b)).rename('NBR'),
    s1.subtract(s2b).divide(s1.add(s2b)).rename('NBR2'),
    n.subtract(s1).divide(n.add(s1)).rename('NDMI'),
    g.subtract(s1).multiply(4).subtract(n.multiply(0.25).add(s2b.multiply(2.75))).rename('AWEInsh'),
    ee.Image(1).divide(ee.Image(0.1).subtract(r).pow(2).add(ee.Image(0.06).subtract(n).pow(2))).rename('BAI'),
    s2b.multiply(10).subtract(s1.multiply(9.8)).add(2).rename('MIRBI')
  ]);
}

// Mosaico mensual, bandas x 100, más nbr y dayOfYear, recortado a la región
function monthComposite(geom, year, month, threshold) {
  var collection = monthlyCollection(geom, year, month, threshold);
  var mosaic = METHOD === 'median' ? collection.median() : collection.qualityMosaic('nbr');
  return mosaic.select(bandsOut).multiply(0.01)
    .addBands(mosaic.select(['nbr', 'dayOfYear']))
    .clip(geom);
}

// ---------------------------------------------------------------
// 3. Tablas de muestras -> (región, año, mes)
// ---------------------------------------------------------------
// samples_0001_colombia_r03_arco_caqueta_putumayo_2025_04 -> r03_arco_caqueta_putumayo_2025_04
function shortName(id) {
  return id.split('/').pop().replace(/^samples_\d+_(colombia_)?/, '');
}

// samples_0004_colombia_r03_... -> '0004' (una región y mes pueden tener varios sets de muestras)
function sampleIdOf(id) {
  var m = id.split('/').pop().match(/^samples_(\d+)_/);
  return m ? m[1] : '';
}

// r03_arco_caqueta_putumayo_2025_04 -> {region: 3, year: 2025, month: 4}
function parseName(n) {
  var m = n.match(/^r(\d+)_.*_(\d{4})_(\d{2})$/);
  if (!m) return null;
  return {region: parseInt(m[1], 10), year: parseInt(m[2], 10), month: parseInt(m[3], 10)};
}

// Lista todos los assets de una carpeta, siguiendo la paginación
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

// Recorre las carpetas y junta las tablas: {id, updated (aaaa-mm-dd)}
function findTables(folder, done) {
  listAll(folder, null, [], function (assets) {
    var tables = assets.filter(function (a) { return a.type === 'TABLE'; })
                       .map(function (a) { return {id: a.id || a.name, updated: (a.updateTime || '').slice(0, 10)}; });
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
// 4. Interfaz
// ---------------------------------------------------------------
var jobs = {};         // nombre corto -> {name, region, year, month, sets: [{id, sampleId, updated}], set}
var jobNames = [];     // nombres cortos ordenados
var current = null;    // tabla elegida; current.set es el set elegido (null hasta elegir)

var panel = ui.Panel({style: {width: '340px', padding: '8px'}});
ui.root.insert(0, panel);

panel.add(ui.Label('Muestras de fuego – mosaico S2 ' + METHOD,
                   {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Elige una tabla de muestras: solo se calcula esa región y ese mes.',
                   {fontSize: '12px', color: '555555'}));

var tableSelect = ui.Select({placeholder: 'Cargando tablas de muestras…', style: {stretch: 'horizontal'}});
tableSelect.setDisabled(true);

// Solo se muestra cuando la región y el mes tienen más de un set de muestras
var setSelect = ui.Select({placeholder: 'Elige un set de muestras…', style: {stretch: 'horizontal', shown: false}});
var setWarning = ui.Label('', {fontSize: '12px', color: 'b00020', whiteSpace: 'pre', shown: false});

var prevBtn = ui.Button({label: '◀ Anterior', style: {stretch: 'horizontal'}});
var nextBtn = ui.Button({label: 'Siguiente ▶', style: {stretch: 'horizontal'}});

var thrLabel = ui.Label('Umbral de Cloud Score+ (' + QA_BAND + ')', {fontSize: '12px'});
var thrSlider = ui.Slider({min: 0.30, max: 0.80, value: DEFAULT_THRESHOLD, step: 0.05,
                           style: {stretch: 'horizontal'}});

var showSamples = ui.Checkbox('Mostrar muestras', true);
var showRegion  = ui.Checkbox('Mostrar contorno de la región', true);

// Leyenda de las muestras
function legendRow(color, text) {
  return ui.Panel([
    ui.Label('', {backgroundColor: '#' + color, padding: '6px', margin: '4px 6px 0 0'}),
    ui.Label(text, {fontSize: '12px', margin: '2px 0 0 0'})
  ], ui.Panel.Layout.flow('horizontal'));
}
var legend = ui.Panel([
  legendRow(SAMPLE_COLORS.fire,   'fire = 1 (fuego)'),
  legendRow(SAMPLE_COLORS.noFire, 'fire = 0 (no fuego)')
]);

var infoLabel = ui.Label('', {fontSize: '12px', whiteSpace: 'pre'});
var exportBtn = ui.Button({label: 'Exportar este mosaico a asset', style: {stretch: 'horizontal'}});
var exportSamplesBtn = ui.Button({label: 'Exportar muestras + bandas (esta tabla)',
                                  style: {stretch: 'horizontal'}});
var exportRegionSamplesBtn = ui.Button({label: 'Exportar muestras + bandas (esta REGIÓN)',
                                        style: {stretch: 'horizontal'}});
var exportAllSamplesBtn = ui.Button({label: 'Exportar muestras + bandas (TODAS las tablas)',
                                     style: {stretch: 'horizontal'}});
var exportRegionsBtn = ui.Button({label: 'Exportar regiones → Drive (GeoJSON)',
                                  style: {stretch: 'horizontal'}});

panel.add(tableSelect);
panel.add(setWarning);
panel.add(setSelect);
panel.add(ui.Panel([prevBtn, nextBtn], ui.Panel.Layout.flow('horizontal')));
panel.add(thrLabel);
panel.add(thrSlider);
panel.add(showSamples);
panel.add(showRegion);
panel.add(legend);
panel.add(infoLabel);
if (BAND_SET !== 'v3') panel.add(exportBtn);   // en v3 los mosaicos mensuales ya están exportados
panel.add(ui.Label('Destino de las muestras (lo que esté marcado):', {fontSize: '12px', color: '555555'}));
var exportDriveCheck = ui.Checkbox('Drive (CSV en la carpeta ' + driveFolder + ')', EXPORT_TO_DRIVE);
var exportAssetCheck = ui.Checkbox('Asset de GEE (SAMPLES_DELTAS)', EXPORT_TO_ASSET);
panel.add(exportDriveCheck);
panel.add(exportAssetCheck);
panel.add(exportSamplesBtn);
panel.add(exportRegionSamplesBtn);
panel.add(exportAllSamplesBtn);
panel.add(exportRegionsBtn);

// ---------------------------------------------------------------
// 5. Cargar la tabla elegida
// ---------------------------------------------------------------
// Sets de una tabla como texto, marcando el elegido
function setsText(job) {
  return job.sets.map(function (x) {
    return (x === job.set ? '> ' : '  ') + 'id ' + x.sampleId + '  actualizado ' + (x.updated || '?');
  }).join('\n');
}

function loadJob(name) {
  current = jobs[name];
  if (!current) return;

  // Con un solo set se usa directo; con varios el usuario elige
  current.set = current.sets.length === 1 ? current.sets[0] : null;
  var many = current.sets.length > 1;
  setSelect.items().reset(current.sets.map(function (x, i) {
    return {label: 'id ' + x.sampleId + '  (actualizado ' + (x.updated || '?') + ')', value: String(i)};
  }));
  setSelect.setValue(null, false);
  setSelect.style().set('shown', many);
  setWarning.setValue(many ? current.sets.length + ' sets de muestras para esta región y mes.\nElige cuál usar.' : '');
  setWarning.style().set('shown', many);
  render();
}

function render() {
  var region = regiones.filter(ee.Filter.eq(REGION_FIELD, current.region));
  var geom = region.geometry();
  var thr = thrSlider.getValue();
  var name = current.name;
  var set = current.set;
  var samples = set ? ee.FeatureCollection(set.id) : null;

  Map.layers().reset();
  Map.addLayer(monthComposite(geom, current.year, current.month, thr),
               visFalseColor, name + ' | S2 ' + METHOD);
  if (showRegion.getValue()) {
    Map.addLayer(region.style({color: '00ffff', width: 2, fillColor: '00000000'}),
                 {}, 'región ' + current.region);
  }
  if (samples && showSamples.getValue()) {
    Map.addLayer(samples.filter(ee.Filter.eq('fire', 0))
                   .style({color: SAMPLE_COLORS.noFire, pointSize: 3, width: 1, fillColor: '00000000'}),
                 {}, name + ' | muestras no fuego (0)');
    Map.addLayer(samples.filter(ee.Filter.eq('fire', 1))
                   .style({color: SAMPLE_COLORS.fire, pointSize: 3, width: 1, fillColor: '00000000'}),
                 {}, name + ' | muestras fuego (1)');
  }
  Map.centerObject(region, 8);

  var head = 'Tabla:    ' + name + '\n' +
             'Mes:      ' + current.year + '-' + (current.month < 10 ? '0' : '') + current.month + '\n' +
             'Sets de muestras (fecha de actualización del asset):\n' + setsText(current);
  if (!samples) { infoLabel.setValue(head + '\n\nElige un set de muestras para ver las muestras.'); return; }

  // Info liviana: se calcula solo para esta tabla
  infoLabel.setValue(head + '\n\nCargando info…');
  ee.Dictionary({
    nombre:   ee.Algorithms.If(region.size().gt(0), region.first().get(REGION_NAME_FIELD), 'REGIÓN NO ENCONTRADA'),
    images:   monthlyCollection(geom, current.year, current.month, thr).size(),
    samples:  samples.size(),
    fire:     samples.filter(ee.Filter.eq('fire', 1)).size(),
    noFire:   samples.filter(ee.Filter.eq('fire', 0)).size(),
    created:  samples.aggregate_array('created_at').distinct()
  }).evaluate(function (d, err) {
    if (current.set !== set) return;   // mientras tanto se eligió otro set
    if (err) { infoLabel.setValue(head + '\n\nError en la info: ' + err); return; }
    infoLabel.setValue(
      head + '\n\n' +
      'Región:   ' + current.region + ' – ' + d.nombre + '\n' +
      'Creado:   ' + (d.created.length ? d.created.join(', ') : '?') + '  (created_at de las geometrías)\n' +
      'Imágenes S2: ' + d.images + '\n' +
      'Muestras: ' + d.samples + '  (fuego: ' + d.fire + ' | no fuego: ' + d.noFire + ')'
    );
  });
}

function step(delta) {
  if (!current) return;
  var i = jobNames.indexOf(current.name) + delta;
  if (i < 0 || i >= jobNames.length) return;
  tableSelect.setValue(jobNames[i]);   // dispara loadJob
}

tableSelect.onChange(loadJob);
setSelect.onChange(function (i) {
  if (!current || i === null) return;
  current.set = current.sets[Number(i)];
  render();
});
prevBtn.onClick(function () { step(-1); });
nextBtn.onClick(function () { step(1); });
thrSlider.onChange(function () { if (current) render(); });
showSamples.onChange(function () { if (current) render(); });
showRegion.onChange(function () { if (current) render(); });

exportBtn.onClick(function () {
  if (!current) return;
  var region = regiones.filter(ee.Filter.eq(REGION_FIELD, current.region));
  var geom = region.geometry();
  var mm = (current.month < 10 ? '0' : '') + current.month;
  Export.image.toAsset({
    image: monthComposite(geom, current.year, current.month, thrSlider.getValue())
             .set('region', current.region, 'year', current.year, 'month', current.month,
                  'period_key', current.year + '_' + mm,
                  'cs_threshold', thrSlider.getValue())
             .toFloat(),
    description: 's2_' + METHOD + '_' + current.name,
    assetId: exportFolder + '/s2_' + METHOD + '_' + current.name,
    region: geom.bounds(),
    scale: SCALE,
    maxPixels: 1e13
  });
  infoLabel.setValue(infoLabel.getValue() + '\n\nTarea de exportación creada → pestaña Tasks y Run.');
});

// ---------------------------------------------------------------
// 5b. Exportar muestras con valores de banda a Drive (CSV)
//     Cada fila: propiedades originales de la muestra (incl. fire) +
//     las bandas de BAND_SET + tabla/región/año/mes + lon/lat
// ---------------------------------------------------------------
// Mosaico del mes de la muestra + el mismo mosaico N meses antes (bandas *_mN)
// y, opcionalmente, la diferencia actual - antes (d_*_mN)
function lagStack(job, geom, thr) {
  var base = monthComposite(geom, job.year, job.month, thr);
  var stack = base;
  var diffBands = bandsOut.concat(['nbr']);
  var allBands = diffBands.concat(['dayOfYear']);

  LAGS.forEach(function (lag) {
    var sfx = '_m' + lag;
    var d = ee.Date.fromYMD(job.year, job.month, 1).advance(-lag, 'month');
    var prev = monthComposite(geom, d.get('year'), d.get('month'), thr);

    stack = stack.addBands(prev.select(allBands, allBands.map(function (b) { return b + sfx; })));
    if (ADD_DELTAS) {
      stack = stack.addBands(
        base.select(diffBands).subtract(prev.select(diffBands))
            .rename(diffBands.map(function (b) { return 'd_' + b + sfx; })));
    }
  });
  return stack;
}

// 16 bandas del set v2. Del mes: valores del píxel MINNBR (*_qualityNBR)
// y el índice mínimo/máximo del mes. Antes: el año anterior, los 12 meses
// y los 3 meses previos al primer día del mes de la muestra.
// red, swir1 y swir2 _qualityNBR son solo para ver, no entran al RF.
function featureStack(job, geom, thr) {
  var start = ee.Date.fromYMD(job.year, job.month, 1);
  var prepare = function (img) { return addNbr(addIndices(img)); };

  var month = maskedCollection(geom, start, start.advance(1, 'month'), thr).map(prepare);
  var q = month.qualityMosaic('nbr');
  var quality = q.select(['red', 'nir', 'swir1', 'swir2', 'green'],
                         ['red_qualityNBR', 'nir_qualityNBR', 'swir1_qualityNBR', 'swir2_qualityNBR', 'green_qualityNBR'])
                 .multiply(0.01)
                 .addBands(q.select('NDMI').rename('NDMI_qualityNBR'));

  var inMonth = ee.Image.cat([
    month.select('NBR').min().rename('NBR_min'),
    month.select('NBR2').min().rename('NBR2_min'),
    month.select('AWEInsh').min().rename('AWEInsh_min'),
    month.select('BAI').max().rename('BAI_max')
  ]);

  var prevYear = maskedCollection(geom, ee.Date.fromYMD(job.year - 1, 1, 1), ee.Date.fromYMD(job.year, 1, 1), thr)
    .map(addIndices);
  var anterior = ee.Image.cat([
    prevYear.select('NDVI').median().rename('NDVI_mediana_anterior'),
    prevYear.select('NBR').min().rename('NBR_min_anterior')
  ]);

  var pre12 = maskedCollection(geom, start.advance(-12, 'month'), start, thr).map(addIndices)
    .select(['NDVI', 'NBR', 'MIRBI']).median()
    .rename(['NDVI_12m_pre', 'NBR_12m_pre', 'MIRBI_12m_pre']);

  var pre3 = maskedCollection(geom, start.advance(-3, 'month'), start, thr).map(addIndices)
    .select(['MIRBI', 'NBR']).median()
    .rename(['MIRBI_3m_pre', 'NBR_3m_pre']);

  return ee.Image.cat([quality, inMonth, anterior, pre12, pre3]);
}

// ---- v3: bandas del mosaico mensual y sus ventanas previas ----
function keyOf(year, month, shift) {
  var d = new Date(year, month - 1 + shift, 1);
  return d.getFullYear() + '_' + (d.getMonth() < 9 ? '0' : '') + (d.getMonth() + 1);
}

// Una banda del mosaico mensual exportado (reflectancia x100 como byte). Si ese mes no está exportado queda sin dato: el
// mosaico se une a una imagen vacía (enmascarada) en vez de preguntar con ee.Algorithms.If, que multiplicaba el tamaño del cálculo
function monthBand(collection, name, key) {
  var empty = ee.Image.constant(0).selfMask().rename(name).toFloat();
  var col = ee.ImageCollection(MOSAIC_BASE + collection).filter(ee.Filter.eq('period_key', key))
    .map(function (img) { return img.select([0], [name]).toFloat(); });      // mismo nombre y tipo que la imagen vacía
  return col.merge(ee.ImageCollection([empty])).mosaic();
}

// Las bandas del mosaico del mes (year, month) movido shift meses, reflectancia x100 en byte. Solo las que se piden:
// con 25 meses por muestra, cada banda de más agranda el cálculo
function monthSix(geom, year, month, shift, bands) {
  bands = bands || bandsOut;
  if (MOSAIC_SOURCE === 'assets') {
    var key = keyOf(year, month, shift);
    return ee.Image.cat(bands.map(function (n) { return monthBand(n, n, key); }));
  }
  var d = new Date(year, month - 1 + shift, 1);
  var start = ee.Date.fromYMD(d.getFullYear(), d.getMonth() + 1, 1);
  var collection = maskedCollection(geom, start, start.advance(1, 'month'), MOSAIC_CS).map(addNbr);
  return collection.qualityMosaic('nbr').select(bands).multiply(0.01).toByte().toFloat();
}

// Índices de un mosaico mensual sobre reflectancia 0-1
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

// Mismo redondeo del int16 que usa 01_export_monthly_mosaics.js, para que valgan igual que los exportados
function minMaxFromScenes(job, geom) {
  var start = ee.Date.fromYMD(job.year, job.month, 1);
  var idx = maskedCollection(geom, start, start.advance(1, 'month'), MOSAIC_CS).map(addIndices);
  return ee.Image.cat([
    idx.select('NBR2').min().multiply(10000).round().divide(10000).rename('NBR2_min'),
    idx.select('AWEInsh').min().multiply(1000).round().divide(1000).rename('AWEInsh_min'),
    idx.select('BAI').max().multiply(10).min(32767).round().divide(10).rename('BAI_max')
  ]);
}

// Índices (NDVI, NBR, NDMI, MIRBI) de los mosaicos exportados de esos meses, como UNA colección. Es lo más liviano para GEE:
// una sola colección filtrada por period_key y un solo map, en vez de un mosaico por mes y banda (100 en total). Un mes que no
// está exportado simplemente no aparece y la mediana o el mínimo lo ignoran. Cada banda es una colección con una imagen por mes.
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

function monthKeys(year, month, from, to) {      // los meses year-month + from ... year-month + to, como aaaa_mm
  var keys = [];
  for (var shift = from; shift <= to; shift++) keys.push(keyOf(year, month, shift));
  return keys;
}

// Imagen vacía (enmascarada) con las bandas de monthIndices: se une a las colecciones para que, si no hay ningún mes exportado,
// el resultado siga teniendo sus bandas (sin dato, -9999 en el CSV) en vez de perderlas
var NO_MONTH = 'ninguno';
function emptyMonth() {
  return ee.ImageCollection([ee.Image.constant([0, 0, 0, 0]).selfMask().rename(['NDVI', 'NBR', 'NDMI', 'MIRBI']).toFloat()
    .set('period_key', NO_MONTH)]);
}

// Las dos colecciones de índices mensuales: los 12 meses antes del mes de la muestra y enero a diciembre de year - 1
function windowCollections(job, geom) {
  var past, last;
  if (MOSAIC_SOURCE === 'assets') {
    // Los 12 meses antes del primer día del mes (los 3 últimos son la ventana corta) y enero a diciembre de year - 1
    past = exportedIndices(monthKeys(job.year, job.month, -12, -1));
    last = exportedIndices(monthKeys(job.year - 1, 1, 0, 11));
  } else {
    // 'scenes': un mosaico armado desde las escenas por mes (pesado: puede salir "Computed value is too large")
    var months = function (year, month, from, to) {
      var out = [];
      for (var shift = from; shift <= to; shift++) {
        var d = new Date(year, month - 1 + shift, 1);
        out.push(monthIndices(monthSix(geom, d.getFullYear(), d.getMonth() + 1, 0, ['red', 'nir', 'swir1', 'swir2']))
                   .set('period_key', keyOf(year, month, shift)));
      }
      return ee.ImageCollection.fromImages(out);
    };
    past = months(job.year, job.month, -12, -1);
    last = months(job.year - 1, 1, 0, 11);
  }
  return {past: past.merge(emptyMonth()), last: last.merge(emptyMonth())};
}

function windowBands(job, geom) {
  var cols = windowCollections(job, geom), past = cols.past, last = cols.last;
  var recent = past.filter(ee.Filter.inList('period_key', monthKeys(job.year, job.month, -3, -1).concat([NO_MONTH])));
  return ee.Image.cat([
    past.select(['NDVI', 'NBR', 'MIRBI']).median().rename(['NDVI_12m_pre', 'NBR_12m_pre', 'MIRBI_12m_pre']),
    recent.select(['MIRBI', 'NBR']).median().rename(['MIRBI_3m_pre', 'NBR_3m_pre']),
    last.select('NBR').min().rename('NBR_min_anterior'),
    last.select('NDVI').median().rename('NDVI_mediana_anterior')
  ]);
}

// Los bloques del resultado v3, por separado (así el diagnóstico puede probar cada uno)
function mosaicParts(job, geom) {
  var now = monthSix(geom, job.year, job.month, 0, ['green', 'red', 'nir', 'swir1', 'swir2']);
  var quality = now.select(['red', 'nir', 'swir1', 'swir2', 'green'],
                           ['red_qualityNBR', 'nir_qualityNBR', 'swir1_qualityNBR', 'swir2_qualityNBR', 'green_qualityNBR']);
  var nowIdx = monthIndices(now);
  var parts = {
    mes: ee.Image.cat([quality, nowIdx.select('NDMI').rename('NDMI_qualityNBR'), nowIdx.select('NBR').rename('NBR_min')]),
    ventanas: windowBands(job, geom)
  };
  if (MINMAX_SOURCE === 'exported') {
    var key = keyOf(job.year, job.month, 0);
    parts.minmax = ee.Image.cat(Object.keys(EXPORTED_MINMAX).map(function (name) {
      return monthBand(name.toLowerCase(), name, key).divide(EXPORTED_MINMAX[name]);
    }));
  } else if (MINMAX_SOURCE === 'scenes') {
    parts.minmax = minMaxFromScenes(job, geom);
  }
  return parts;
}

function mosaicStack(job, geom) {
  var parts = mosaicParts(job, geom);
  return ee.Image.cat(Object.keys(parts).map(function (name) { return parts[name]; }));
}

// Lo que se imprime en la Console con DEBUG = true
function debugReport(job, set, stack, sampled, geom) {
  var real = function (col) { return col.filter(ee.Filter.neq('period_key', NO_MONTH)); };
  var cols = windowCollections(job, geom);
  var table = ee.FeatureCollection(set.id);
  print('--- DEBUG ' + job.name + ' (set ' + set.sampleId + ') ---');
  print('Fuente de mosaicos: ' + MOSAIC_SOURCE + ' | min/max: ' + MINMAX_SOURCE + ' | píxel: ' + SCALE + ' m');
  print('Meses en la ventana de 12 antes de ' + job.year + '-' + job.month + ' (deben ser 12; con assets, solo los exportados):', real(cols.past).size());
  print('Meses del año anterior ' + (job.year - 1) + ' (deben ser 12; con assets, solo los exportados):', real(cols.last).size());
  print('period_key de la ventana de 12:', real(cols.past).aggregate_array('period_key'));
  print('period_key del año anterior:', real(cols.last).aggregate_array('period_key'));
  print('Bandas del resultado (deben ser 17 con min/max):', stack.bandNames());
  print('Muestras de la tabla:', table.size());
  // Las muestras son polígonos: cada uno da un píxel por cada SCALE m. Si el total es de millones, la tabla que se exporta
  // es demasiado grande ("Computed value is too large") aunque el cálculo de las bandas sea liviano
  print('Área de las muestras (km²):', table.geometry().area(1).divide(1e6));
  var perPolygon = ee.Image.constant(1).rename('n').reduceRegions({collection: table, reducer: ee.Reducer.count(), scale: SCALE});
  print('Píxeles en total (filas del CSV):', perPolygon.aggregate_sum('count'));
  print('Píxeles del polígono más grande:', perPolygon.aggregate_max('count'));
  print('Polígonos con más de 100000 píxeles:', perPolygon.filter(ee.Filter.gt('count', 100000)).size());
  // Cada bloque sobre una sola muestra: el que falle con "too large" es el que hay que aligerar
  var parts = mosaicParts(job, geom);
  Object.keys(parts).forEach(function (name) {
    print('Bloque «' + name + '» sobre la primera muestra:',
          parts[name].unmask(-9999).sampleRegions({collection: table.limit(1), scale: SCALE, tileScale: 8}));
  });
  print('Todo junto sobre la primera muestra:', sampled.limit(1));
}

// Los píxeles de las muestras con las bandas de comp, según SAMPLING
function samplePixels(table, comp) {
  if (SAMPLING === 'all') {
    return comp.sampleRegions({collection: table, scale: SCALE, geometries: true, tileScale: 8});
  }
  // La etiqueta de los polígonos como imagen (sin dato fuera de ellos; donde dos polígonos se solapan gana fuego)
  var fire = table.reduceToImage(['fire'], ee.Reducer.max()).rename('fire').toInt();
  return comp.addBands(fire).stratifiedSample({
    numPoints: 0, classBand: 'fire', region: table.geometry(), scale: SCALE, seed: SAMPLING_SEED,
    classValues: [0, 1], classPoints: [POINTS_PER_CLASS, POINTS_PER_CLASS], geometries: true, tileScale: 8
  });
}

function exportSamples(job, set, thr) {
  if (!exportDriveCheck.getValue() && !exportAssetCheck.getValue()) {
    print('No hay destino: marca Drive y/o Asset en el panel. No se creó ninguna tarea.');
    return;
  }
  // Límites de las muestras en vez del polígono completo de la región: la geometría
  // de la región es enorme en algunas regiones y se incrustaba una vez por mosaico ("value too large")
  var geom = ee.FeatureCollection(set.id).geometry().bounds();
  var mm = (job.month < 10 ? '0' : '') + job.month;
  // -9999 marca los píxeles enmascarados para no perder esos puntos
  var stack = BAND_SET === 'v3' ? mosaicStack(job, geom) :
              BAND_SET === 'v2' ? featureStack(job, geom, thr) : lagStack(job, geom, thr);
  var comp = stack.unmask(-9999);

  var raw = samplePixels(ee.FeatureCollection(set.id), comp);
  var sampled = raw.map(function (f) {
    var c = f.geometry().centroid(1).coordinates();
    return f.set({
      table: job.name,
      sample_id: set.sampleId,
      sample_updated: set.updated,   // fecha de actualización del asset de geometrías; created_at (columna original) se conserva también
      region: job.region,
      year: job.year,
      month: job.month,
      period_key: job.year + '_' + mm,
      method: METHOD,
      cs_threshold: BAND_SET === 'v3' ? MOSAIC_CS : thr,   // v3: el umbral con que se hicieron los mosaicos
      scale_m: SCALE,
      band_set: BAND_SET,
      lon: c.get(0),
      lat: c.get(1)
    });
  });

  if (DEBUG) debugReport(job, set, stack, sampled, geom);

  // Id del set y fecha de las geometrías en el nombre: samples_minnbr_0004_20261130_r01_..._2025_02
  var stamp = set.updated ? set.updated.replace(/-/g, '') + '_' : '';
  var fileName = 'samples_' + METHOD + '_' + set.sampleId + '_' + stamp + job.name;
  if (exportDriveCheck.getValue()) {
    Export.table.toDrive({
      collection: sampled,
      description: fileName,
      folder: driveFolder,
      fileNamePrefix: fileName,
      fileFormat: 'CSV'
    });
  }
  if (exportAssetCheck.getValue()) {
    Export.table.toAsset({
      collection: sampled,
      description: 'asset_' + fileName,
      assetId: samplesValuesFolder + '/' + fileName
    });
  }
}

exportSamplesBtn.onClick(function () {
  if (!current) return;
  if (!current.set) {
    infoLabel.setValue(infoLabel.getValue() + '\n\nElige primero un set de muestras.');
    return;
  }
  exportSamples(current, current.set, thrSlider.getValue());
  infoLabel.setValue(infoLabel.getValue() +
    '\n\nTarea de exportación de muestras creada → pestaña Tasks → Run.');
});

// Todas las tablas (cada año/mes, cada set de muestras) de la región elegida
exportRegionSamplesBtn.onClick(function () {
  if (!current) return;
  var thr = thrSlider.getValue();
  var lines = [];
  jobNames.forEach(function (n) {
    if (jobs[n].region !== current.region) return;
    jobs[n].sets.forEach(function (set) {
      exportSamples(jobs[n], set, thr);
      lines.push(n + '  id ' + set.sampleId + '  actualizado ' + (set.updated || '?'));
    });
  });
  print('Tareas de exportación de muestras, región ' + current.region + ' (' + lines.length + ', umbral ' + thr + '):', lines);
  infoLabel.setValue(infoLabel.getValue() +
    '\n\n' + lines.length + ' tareas de exportación de muestras creadas para la región ' + current.region +
    ' (umbral ' + thr + '). La lista está en la Console. Pestaña Tasks → Run en cada una.');
});

exportAllSamplesBtn.onClick(function () {
  if (jobNames.length === 0) return;
  var thr = thrSlider.getValue();
  var lines = [];
  jobNames.forEach(function (n) {
    jobs[n].sets.forEach(function (set) {
      exportSamples(jobs[n], set, thr);
      lines.push(n + '  id ' + set.sampleId + '  actualizado ' + (set.updated || '?'));
    });
  });
  // Cada tarea con la fecha de sus geometrías (fecha de actualización del asset; created_at es una columna de cada CSV)
  print('Tareas de exportación de muestras (' + lines.length + ', umbral ' + thr + '):', lines);
  infoLabel.setValue(infoLabel.getValue() +
    '\n\n' + lines.length + ' tareas de exportación de muestras creadas, una por set (umbral ' + thr +
    '). La lista con las fechas está en la Console. Pestaña Tasks → Run en cada una.');
});

// ---------------------------------------------------------------
// 5c. Exportar las regiones del monitor a Drive como GeoJSON
// ---------------------------------------------------------------
exportRegionsBtn.onClick(function () {
  Export.table.toDrive({
    collection: regiones,
    description: 'regiones_fuego_colombia_v1',
    folder: driveFolder,
    fileNamePrefix: 'regiones_fuego_colombia_v1',
    fileFormat: 'GeoJSON'
  });
  infoLabel.setValue(infoLabel.getValue() +
    '\n\nTarea de exportación del GeoJSON de regiones creada → pestaña Tasks → Run.');
});

// ---------------------------------------------------------------
// 6. Llenar la lista (solo del lado cliente, sin cálculos pesados)
// ---------------------------------------------------------------
findTables(samplesRoot, function (allTables) {
  allTables.forEach(function (t) {
    // SAMPLES_DELTAS está dentro de LIBRARY_SAMPLES: lo que se exporta ahí (muestras con valores de banda) no es una tabla de polígonos
    if (t.id.indexOf(samplesValuesFolder + '/') === 0) return;
    var n = shortName(t.id);
    var p = parseName(n);   // multi_* y otros patrones devuelven null
    if (p && sampleYears.indexOf(p.year) >= 0) {
      if (!jobs[n]) jobs[n] = {name: n, region: p.region, year: p.year, month: p.month, sets: [], set: null};
      jobs[n].sets.push({id: t.id, sampleId: sampleIdOf(t.id), updated: t.updated});
    }
  });
  jobNames = Object.keys(jobs).sort();
  jobNames.forEach(function (n) {
    jobs[n].sets.sort(function (a, b) { return a.sampleId < b.sampleId ? -1 : 1; });
  });

  // Las tablas con más de un set de muestras se marcan en la lista
  tableSelect.items().reset(jobNames.map(function (n) {
    var k = jobs[n].sets.length;
    return {label: n + (k > 1 ? '   [' + k + ' sets de muestras]' : ''), value: n};
  }));
  tableSelect.setPlaceholder('Elige una tabla de muestras (' + jobNames.length + ')');
  tableSelect.setDisabled(false);

  // Muestra todas las regiones hasta que se elija algo
  Map.addLayer(regiones.style({color: '00ffff', width: 2, fillColor: '00000000'}),
               {}, 'regiones fuego colombia');
});

Map.setCenter(-73.5, 4.5, 6);
