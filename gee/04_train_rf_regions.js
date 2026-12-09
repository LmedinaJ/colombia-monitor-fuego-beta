// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Entrenar un Random Forest por región en GEE
// Toma las muestras con valores de banda que exportó 03_samples_fromMosaic.js (SAMPLES_DELTAS), junta todos los meses y sets
// de cada región, valida con bloques espaciales y exporta el modelo entrenado (y una tabla con sus datos) a RF_MODELS.
//
// Un modelo por región: si la región 1 tiene los meses 2, 4 y 8, se entrena un solo modelo con los tres.
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
var SAMPLES_FOLDER = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES/SAMPLES_DELTAS';
var MODELS_FOLDER = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_MODELS';   // la carpeta tiene que existir

// Variables del modelo: «Las 13» del panel de entrenamiento (con los nombres de la lista del proyecto)
var VARIABLES = ['nir_qualityNBR', 'NBR_min_anterior', 'NDMI_qualityNBR', 'green_qualityNBR', 'NBR_min', 'NBR2_min',
                 'AWEInsh_min', 'BAI_max', 'NDVI_12m_pre', 'NBR_12m_pre', 'MIRBI_12m_pre', 'MIRBI_3m_pre', 'NBR_3m_pre'];

// Random Forest (los mismos valores que el modelo de scikit-learn del monitor: 100 árboles, 2 por hoja)
var RF = {numberOfTrees: 100, minLeafPopulation: 2, seed: 1};

// Validación espacial: las muestras se agrupan en bloques de BLOCK_DEG grados y cada bloque va entero a un pliegue,
// así los píxeles vecinos no quedan unos en el entrenamiento y otros en la prueba
var FOLDS = 5;
var BLOCK_DEG = 0.05;

// Qué se exporta a RF_MODELS; en el panel hay una casilla para cada uno (estos son sus valores iniciales). El modelo es el
// classifier entrenado; la información es una tabla con sus datos y la validación (calcularla entrena 5 modelos más, así que
// es lo más lento: si solo quieres el modelo, desmárcala).
var EXPORT_MODEL = true;
var EXPORT_INFO = true;

// Solo estas regiones (por ejemplo [1, 3, 23]); null = todas las que tengan muestras
var ONLY_REGIONS = null;

// Se agrega al nombre del modelo, por ejemplo '_v2': un asset no se puede reemplazar, así que para reentrenar una región
// hay que borrar el modelo o cambiar este sufijo
var NAME_SUFFIX = '';

// ---------------------------------------------------------------
// 2. Las muestras por región
// ---------------------------------------------------------------
// samples_minnbr_0001_20261112_r23_magdalena_medio_2025_09 -> {set: '0001', region: 23, mes: '2025-09'}
var NAME = /^samples_minnbr_(\d+)_(\d{8})_r(\d+)_(.+)_(\d{4})_(\d{2})$/;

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

// {region: {region, area, tables: [{id, mes, set}], months: ['2025-02', ...]}}
function groupByRegion(assets) {
  var groups = {};
  assets.forEach(function (a) {
    var id = a.id || a.name;
    var m = id.split('/').pop().match(NAME);
    if (a.type !== 'TABLE' || !m) return;
    var region = parseInt(m[3], 10);
    if (ONLY_REGIONS && ONLY_REGIONS.indexOf(region) < 0) return;
    var g = groups[region] || (groups[region] = {region: region, area: m[4], tables: [], months: []});
    var mes = m[5] + '-' + m[6];
    g.tables.push({id: id, mes: mes, set: m[1]});
    if (g.months.indexOf(mes) < 0) g.months.push(mes);
  });
  Object.keys(groups).forEach(function (r) { groups[r].months.sort(); });
  return groups;
}

function pad2(n) { return (n < 10 ? '0' : '') + n; }

// rf_r01_multi (varios meses) o rf_r01_2025-02 (uno solo), como el modelo de scikit-learn del monitor
function modelName(g) {
  return 'rf_r' + pad2(g.region) + '_' + (g.months.length === 1 ? g.months[0] : 'multi') + NAME_SUFFIX;
}

// Todas las tablas de la región juntas, con las variables, la etiqueta y el pliegue espacial de cada muestra
function addFold(f) {
  var bx = ee.Number(f.get('lon')).divide(BLOCK_DEG).floor();
  var by = ee.Number(f.get('lat')).divide(BLOCK_DEG).floor();
  return f.set('fold', bx.multiply(73856093).add(by.multiply(19349663)).abs().mod(FOLDS));
}

function regionSamples(g) {
  var tables = g.tables.map(function (t) { return ee.FeatureCollection(t.id); });
  return ee.FeatureCollection(tables).flatten()
    .select(VARIABLES.concat(['fire', 'lon', 'lat']), null, false)
    .map(addFold);
}

// ---------------------------------------------------------------
// 3. Modelo y validación
// ---------------------------------------------------------------
function newClassifier() {
  return ee.Classifier.smileRandomForest({
    numberOfTrees: RF.numberOfTrees, minLeafPopulation: RF.minLeafPopulation, seed: RF.seed
  });
}

function train(samples) {
  return newClassifier().train({features: samples, classProperty: 'fire', inputProperties: VARIABLES});
}

// Precisión, recall y f1 de la clase fuego a partir de tp, fp, fn y tn
function withMetrics(d) {
  d = ee.Dictionary(d);
  var tp = ee.Number(d.get('tp')), fp = ee.Number(d.get('fp')), fn = ee.Number(d.get('fn'));
  var precision = tp.divide(tp.add(fp).max(1));
  var recall = tp.divide(tp.add(fn).max(1));
  var f1 = precision.multiply(recall).multiply(2).divide(precision.add(recall).max(1e-9));
  return d.combine({precision: precision, recall: recall, f1: f1});
}

// Validación espacial: por cada pliegue se entrena con los demás y se clasifica ese. Devuelve los conteos y las métricas de cada
// pliegue y las del total (todas las predicciones juntas)
function crossValidate(samples) {
  var perFold = ee.List.sequence(0, FOLDS - 1).map(function (k) {
    var train_ = samples.filter(ee.Filter.neq('fold', k));
    var test = samples.filter(ee.Filter.eq('fold', k));
    var predicted = test.classify(train(train_), 'pred');
    var count = function (fire, pred) {
      return predicted.filter(ee.Filter.and(ee.Filter.eq('fire', fire), ee.Filter.eq('pred', pred))).size();
    };
    return ee.Dictionary({fold: k, n: test.size(), tp: count(1, 1), fp: count(0, 1), fn: count(1, 0), tn: count(0, 0)});
  });
  var sum = function (key) {
    return ee.Number(perFold.map(function (d) { return ee.Dictionary(d).get(key); }).reduce(ee.Reducer.sum()));
  };
  var total = withMetrics({n: sum('n'), tp: sum('tp'), fp: sum('fp'), fn: sum('fn'), tn: sum('tn')});
  return ee.Dictionary({por_pliegue: perFold.map(withMetrics), total: total});
}

// Los datos del modelo, como propiedades de un asset de tabla (junto al modelo en RF_MODELS)
function modelInfo(g, samples, cv) {
  var info = {
    modelo: modelName(g), region: g.region, area: g.area, meses: g.months.join(', '), tablas: g.tables.length,
    muestras: samples.size(), fuego: samples.filter(ee.Filter.eq('fire', 1)).size(),
    no_fuego: samples.filter(ee.Filter.eq('fire', 0)).size(), variables: VARIABLES.join(', '),
    arboles: RF.numberOfTrees, minimo_por_hoja: RF.minLeafPopulation, semilla: RF.seed,
    pliegues: FOLDS, bloque_grados: BLOCK_DEG, entrenado: new Date().toISOString()
  };
  var cvTotal = ee.Dictionary(cv.get('total'));
  // Una tabla de GEE no admite listas como propiedad: el f1 de cada pliegue va en su propia propiedad (cv_f1_pliegue_0, ...)
  var keys = [];
  for (var k = 0; k < FOLDS; k++) keys.push('cv_f1_pliegue_' + k);
  var f1PerFold = ee.Dictionary.fromLists(keys, ee.List(cv.get('por_pliegue')).map(function (d) { return ee.Dictionary(d).get('f1'); }));
  return ee.Dictionary(info).combine({
    cv_f1: cvTotal.get('f1'), cv_precision: cvTotal.get('precision'), cv_recall: cvTotal.get('recall')
  }).combine(f1PerFold);
}

// Crea las tareas de lo que esté marcado en el panel: el modelo (classifier) y/o su tabla de datos. Hay que ejecutarlas (Run) en
// la pestaña Tasks. Devuelve los nombres de las tareas creadas
function exportModel(g) {
  var name = modelName(g);
  var made = [];
  var samples = regionSamples(g);
  if (exportModelCheck.getValue()) {
    Export.classifier.toAsset({classifier: train(samples), description: name, assetId: MODELS_FOLDER + '/' + name});
    made.push(name);
  }
  if (exportInfoCheck.getValue()) {
    Export.table.toAsset({
      // GEE no exporta una feature sin geometría: se le pone un punto en Colombia (los datos están en las propiedades)
      collection: ee.FeatureCollection([ee.Feature(ee.Geometry.Point([-74, 4]), modelInfo(g, samples, crossValidate(samples)))]),
      description: name + '_info', assetId: MODELS_FOLDER + '/' + name + '_info'
    });
    made.push(name + '_info');
  }
  return made;
}

// ---------------------------------------------------------------
// 4. Interfaz
// ---------------------------------------------------------------
var groups = {};
var regionIds = [];
var current = null;

var panel = ui.Panel({style: {width: '360px', padding: '8px'}});
ui.root.insert(0, panel);
panel.add(ui.Label('Entrenar RF por región', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Cada región se entrena con todos sus meses y sets de muestras juntos.', {fontSize: '12px', color: '555555'}));

var regionSelect = ui.Select({placeholder: 'Cargando regiones…', style: {stretch: 'horizontal'}});
regionSelect.setDisabled(true);
var infoLabel = ui.Label('', {fontSize: '12px', whiteSpace: 'pre'});
var validateBtn = ui.Button({label: 'Validar (esta región, imprime en la Console)', style: {stretch: 'horizontal'}});
var exportBtn = ui.Button({label: 'Exportar modelo (esta región)', style: {stretch: 'horizontal'}});
var exportAllBtn = ui.Button({label: 'Exportar modelos (TODAS las regiones)', style: {stretch: 'horizontal'}});
panel.add(regionSelect);
panel.add(infoLabel);
panel.add(validateBtn);
panel.add(ui.Label('Exportar a RF_MODELS (lo que esté marcado):', {fontSize: '12px', color: '555555'}));
var exportModelCheck = ui.Checkbox('Modelo (classifier entrenado)', EXPORT_MODEL);
var exportInfoCheck = ui.Checkbox('Información (tabla con datos y validación)', EXPORT_INFO);
panel.add(exportModelCheck);
panel.add(exportInfoCheck);
panel.add(exportBtn);
panel.add(exportAllBtn);

function describe(g) {
  return 'Modelo:   ' + modelName(g) + '\n' +
         'Región:   ' + g.region + ' – ' + g.area + '\n' +
         'Meses:    ' + g.months.join(', ') + '\n' +
         'Tablas:   ' + g.tables.length + ' (sets ' + g.tables.map(function (t) { return t.set; })
           .filter(function (s, i, all) { return all.indexOf(s) === i; }).join(', ') + ')\n' +
         'Destino:  ' + MODELS_FOLDER + '/' + modelName(g);
}

regionSelect.onChange(function (region) {
  current = groups[region];
  if (!current) return;
  infoLabel.setValue(describe(current) + '\n\nCalculando muestras…');
  var samples = regionSamples(current);
  ee.Dictionary({n: samples.size(), fire: samples.filter(ee.Filter.eq('fire', 1)).size()}).evaluate(function (d, err) {
    if (current.region !== Number(region)) return;
    infoLabel.setValue(describe(current) + '\n' + (err ? 'Error: ' + err :
      'Muestras: ' + d.n + '  (fuego: ' + d.fire + ' | no fuego: ' + (d.n - d.fire) + ')'));
  });
});

validateBtn.onClick(function () {
  if (!current) return;
  print('--- Validación espacial: ' + modelName(current) + ' (' + FOLDS + ' pliegues, bloques de ' + BLOCK_DEG + '°) ---');
  print('Resultado (total = todas las predicciones juntas; por_pliegue = una fila por pliegue):', crossValidate(regionSamples(current)));
});

function nothingMarked() {
  if (exportModelCheck.getValue() || exportInfoCheck.getValue()) return false;
  infoLabel.setValue(infoLabel.getValue() + '\n\nMarca Modelo y/o Información: no se creó ninguna tarea.');
  return true;
}

exportBtn.onClick(function () {
  if (!current || nothingMarked()) return;
  var made = exportModel(current);
  infoLabel.setValue(infoLabel.getValue() + '\n\nTareas creadas: ' + made.join(', ') + ' → pestaña Tasks → Run.');
});

exportAllBtn.onClick(function () {
  if (nothingMarked()) return;
  var made = [];
  regionIds.forEach(function (r) { made = made.concat(exportModel(groups[r])); });
  print('Tareas creadas (' + made.length + '):', made);
  infoLabel.setValue(infoLabel.getValue() + '\n\n' + made.length + ' tareas creadas → pestaña Tasks → Run en cada una.');
});

// ---------------------------------------------------------------
// 5. Llenar la lista de regiones
// ---------------------------------------------------------------
listAll(SAMPLES_FOLDER, null, [], function (assets) {
  groups = groupByRegion(assets);
  regionIds = Object.keys(groups).map(Number).sort(function (a, b) { return a - b; });
  regionSelect.items().reset(regionIds.map(function (r) {
    var g = groups[r];
    return {label: 'r' + pad2(r) + ' ' + g.area + '  (' + g.months.length + ' meses, ' + g.tables.length + ' tablas)', value: r};
  }));
  regionSelect.setPlaceholder('Elige una región (' + regionIds.length + ')');
  regionSelect.setDisabled(false);
  print('Regiones con muestras en ' + SAMPLES_FOLDER + ':', regionIds);
});
