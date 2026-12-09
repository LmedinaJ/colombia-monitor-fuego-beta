// =================================================================
// MAPBIOMAS COLOMBIA – FUEGO | Visor de la clasificación de Random Forest (diaria o mensual)
// UI: elige una región (o todas, que es la opción por defecto) y un mes. Revisa qué datos hay ese mes y los carga:
//   - Si la región tiene clasificación DIARIA (la de 05_classify_region_month.js en modo diario o la de Colab): carga el fuego de cada
//     día, el acumulado del mes y el DÍA DE LA QUEMA (cada píxel con el color del primer día en que se detectó fuego), y una tabla
//     con las hectáreas del mes y de cada día.
//   - Si solo tiene clasificación MENSUAL (rf_monitor_fuego_monthly): carga solo la capa del fuego del mes, y una tabla por región con
//     el modelo y las hectáreas.
//   - Si no tiene ninguna, lo dice.
// Los mosaicos mensuales de Sentinel-2 (el del toolkit de fuego, si existe, y el Mosaico GEE) se cargan como referencia.
// Todas las capas se cargan siempre; se prenden y apagan desde el control de capas del mapa.
//
// Cada imagen tiene la banda fire (1 fuego, 0 no fuego, 255 sin dato) y las propiedades region, date, month, year y tag (diarias).
// =================================================================

// ---------------------------------------------------------------
// 1. Configuración
// ---------------------------------------------------------------
// Clasificación mensual (la exporta 05 en modo mensual): una imagen por región y mes, r01_2026-11
var MONTHLY = {name: 'rf_monitor_fuego_monthly',
               path: 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_MONTHLY/rf_monitor_fuego_monthly'};
// Clasificación diaria: la colección donde guardan la corrida de Python/Colab y 05 en modo diario, con el mismo formato (una imagen por
// región, tile y día, r01_18NVG_2026-11-28; propiedades region, month, date, tile, tag, model...). Si hay más de una clasificación
// ese mes (otro modelo o corrida), el menú «Clasificación» deja elegir por tag. Puede haber más fuentes: se usa la primera con imágenes.
var DAILY_SOURCES = [
  {name: 'rf_monitor_fuego', path: 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_DAILY/rf_monitor_fuego'}
];
var FIRE_COLOR = 'ff3b30';
var NO_DATA_COLOR = '9e9e9e';

// Mosaicos mensuales exportados por el toolkit de fuego (una colección por banda, imágenes con period_key aaaa_mm)
var MOSAIC_BASE = 'projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/';
var mosaicBands = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];

var regiones = ee.FeatureCollection('projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1');
var REGION_FIELD = 'region';
var REGION_NAME_FIELD = 'region_nam';
var ALL_REGIONS = 'all';      // valor de la opción «Todas las regiones»
var ALL_TAGS = '__all__';     // valor de la opción «Todas» en el menú de clasificación

// Mosaico GEE: igual que en 03_samples_fromMosaic.js
var QA_BAND = 'cs';
var DEFAULT_THRESHOLD = 0.40;
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var bandsIn = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];
var bandsOut = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
var visFalseColor = {bands: ['swir2', 'nir', 'red'], min: 3, max: 51, gamma: 1.15};

// Las hectáreas se calculan a esta escala con bestEffort, así que son aproximadas; bájala para más exactitud (es más lento)
var AREA_SCALE = 20;

// Paleta de fuego por mes: un color por día (del día 1 al último). Febrero trae 29 colores
var FIRE_PALETTES = {
  1:  'FDECEC F9E5E5 F5DEDE F0D7D7 ECD0D0 E8CACA E4C3C3 E0BCBC DBB5B5 D7AEAE D3A7A7 CFA0A0 CB9999 C69292 C28B8B BE8585 BA7E7E B67777 B17070 AD6969 A96262 A55B5B A15454 9C4D4D 984646 944040 903939 8C3232 872B2B 832424 7F1D1D',
  2:  'F3E5D0 EDDEC9 E6D7C3 E0D0BC DACAB5 D4C3AE CDBCA8 C7B5A1 C1AE9A BBA793 B4A08D AE9A86 A8937F A28C78 9B8572 957E6B 8F7764 89715D 826A57 7C6350 765C49 705542 694E3C 634735 5D412E 573A27 503321 4A2C1A 4A2C1A',
  3:  'E8F5E9 E1F0E2 DAEBDC D4E6D5 CDE1CE C6DCC8 BFD7C1 B8D2BA B1CDB3 ABC8AD A4C3A6 9DBE9F 96B999 8FB492 88AF8B 82AA85 7BA47E 749F77 6D9A70 66956A 5F9063 598B5C 528656 4B814F 447C48 3D7742 36723B 306D34 29682D 226327 1B5E20',
  4:  'FFF9C4 FFF6BF FFF3B9 FEF1B4 FEEEAE FEEBA9 FEE8A3 FEE59E FDE398 FDE093 FDDD8D FDDA88 FDD782 FCD57D FCD277 FCCF72 FCCC6C FBCA67 FBC761 FBC45C FBC156 FBBE51 FABC4B FAB946 FAB640 FAB33B FAB035 F9AE30 F9AB2A F9A825',
  5:  'FCE4EC F8DDE7 F4D6E2 F0CFDC EDC7D7 E9C0D2 E5B9CD E1B2C7 DDABC2 D9A4BD D59DB8 D196B2 CE8EAD CA87A8 C680A3 C2799E BE7298 BA6B93 B6648E B35C89 AF5583 AB4E7E A74779 A34074 9F396E 9B3269 972B64 94235F 901C59 8C1554 880E4F',
  6:  'E3F2FD DCECFA D4E6F7 CDE0F3 C5DAF0 BED5ED B7CFEA AFC9E7 A8C3E4 A1BDE0 99B7DD 92B1DA 8AABD7 83A5D4 7C9FD1 749ACD 6D94CA 668EC7 5E88C4 5782C1 4F7CBE 4876BA 4170B7 396AB4 3264B1 2B5FAE 2359AB 1C53A7 144DA4 0D47A1',
  7:  'F3E5F5 EDDEF2 E8D7EE E2D0EB DCC9E7 D7C2E4 D1BBE0 CCB4DD C6ADD9 C0A6D6 BB9FD2 B598CF AF91CB AA8AC8 A483C4 9F7DC1 9976BD 936FBA 8E68B6 8861B3 825AAF 7D53AC 774CA8 7145A5 6C3EA1 66379E 61309A 5B2997 552293 501B90 4A148C',
  8:  'FFF3E0 FEEED9 FDE8D1 FDE3CA FCDDC2 FBD8BB FAD3B3 F9CDAC F8C8A4 F8C29D F7BD95 F6B88E F5B286 F4AD7F F3A777 F3A270 F29D69 F19761 F0925A EF8C52 EE874B EE8243 ED7C3C EC7734 EB712D EA6C25 E9671E E96116 E85C0F E75607 E65100',
  9:  'E0F2F1 D8ECEB D1E7E5 C9E1DF C1DBD9 B9D6D2 B2D0CC AACAC6 A2C4C0 9ABFBA 93B9B4 8BB3AE 83AEA8 7CA8A2 74A29C 6C9D95 64978F 5D9189 558C83 4D867D 468077 3E7B71 36756B 2E6F65 27695F 1F6458 175E52 0F584C 085346 004D40',
  10: 'F5F5F5 EEEEEE E7E7E7 E0E0E0 D9D9D9 D2D2D2 CBCBCB C4C4C4 BCBCBC B5B5B5 AEAEAE A7A7A7 A0A0A0 999999 929292 8B8B8B 848484 7D7D7D 767676 6F6F6F 686868 616161 5A5A5A 525252 4B4B4B 444444 3D3D3D 363636 2F2F2F 282828 212121',
  11: 'F1F5DC ECF0D6 E6EBD0 E1E7CA DBE2C4 D6DDBE D1D8B8 CBD4B2 C6CFAC C1CAA6 BBC5A0 B6C19A B0BC94 ABB78E A6B288 A0AE83 9BA97D 96A477 909F71 8B9B6B 859665 80915F 7B8C59 758853 70834D 6B7E47 657941 60753B 5A7035 556B2F',
  12: 'FFF8E1 FBF3DA F7EFD2 F4EACB F0E6C3 ECE1BC E8DCB4 E4D8AD E1D3A5 DDCF9E D9CA96 D5C58F D1C187 CEBC80 CAB878 C6B371 C2AE69 BEAA62 BBA55A B7A153 B39C4B AF9744 AB933C A88E35 A48A2D A08526 9C801E 987C17 95770F 917308 8D6E00'
};

var firstYear = 2019;
var lastYear = 2026;

// Qué capas empiezan prendidas. Todas se cargan siempre; con true una empieza prendida
var SHOWN = {toolkit: false, gee: false, burnDay: true, accumulated: false, days: false, monthly: true, noData: false, region: true};

// ---------------------------------------------------------------
// 2. Mosaico Sentinel-2
// ---------------------------------------------------------------
function toolkitBand(name, key) {
  return ee.ImageCollection(MOSAIC_BASE + name).filter(ee.Filter.eq('period_key', key)).mosaic().select([0], [name]);
}

function toolkitMosaic(year, month) {
  var key = year + '_' + (month < 10 ? '0' : '') + month;
  return ee.Image.cat(mosaicBands.map(function (n) { return toolkitBand(n, key); }));
}

function addNbr(image) {
  var nbr = image.expression('( b("nir") - b("swir2") ) / ( b("nir") + b("swir2") )')
    .multiply(-1).add(1).multiply(1000).toInt16().rename('nbr');
  return image.addBands(nbr);
}

// Se busca con el rectángulo de la región: el polígono completo es muy pesado. Quien dibuja lo recorta con la máscara
function geeMosaic(geom, year, month, threshold) {
  var start = ee.Date.fromYMD(year, month, 1);
  var collection = s2.filterBounds(geom.bounds()).filterDate(start, start.advance(1, 'month'))
    .linkCollection(csPlus, [QA_BAND])
    .map(function (img) {
      return addNbr(img.updateMask(img.select(QA_BAND).gte(threshold)).select(bandsIn, bandsOut));
    });
  return collection.qualityMosaic('nbr').select(bandsOut).multiply(0.01);
}

// ---------------------------------------------------------------
// 3. Las clasificaciones
// ---------------------------------------------------------------
function monthFilter(col, year, month) {
  return col.filter(ee.Filter.and(ee.Filter.eq('year', year), ee.Filter.eq('month', month)));
}

// Imágenes mensuales de un mes, de una región o de todas
function monthlyImages(regionId, year, month) {
  var col = monthFilter(ee.ImageCollection(MONTHLY.path), year, month);
  return regionId === ALL_REGIONS ? col : col.filter(ee.Filter.eq('region', regionId));
}

// Imágenes diarias de una fuente, de un mes, de una región (o todas), y de una sola clasificación si se da el tag. Se filtra por fecha
// y no por la propiedad month, porque la colección de Colab no la tiene siempre
function dailyImages(path, regionId, year, month, tag) {
  var start = ee.Date.fromYMD(year, month, 1);
  var col = ee.ImageCollection(path).filterDate(start, start.advance(1, 'month'));
  if (regionId !== ALL_REGIONS) col = col.filter(ee.Filter.eq('region', regionId));
  return (tag && tag !== ALL_TAGS) ? col.filter(ee.Filter.eq('tag', tag)) : col;
}

function regionMask(regionId) {
  var fc = regionId === ALL_REGIONS ? regiones : regiones.filter(ee.Filter.eq(REGION_FIELD, regionId));
  return ee.Image().byte().paint(fc, 1);
}

function regionGeom(regionId) {
  return regionId === ALL_REGIONS ? regiones.geometry() : regiones.filter(ee.Filter.eq(REGION_FIELD, regionId)).geometry();
}

function regionText(regionId) { return regionId === ALL_REGIONS ? 'todas' : String(regionId); }

// Banda vacía, para cuando no hay imágenes (así las capas y el área no fallan)
function emptyBand(name) { return ee.Image.constant(0).updateMask(0).rename(name); }

// Fuego: 1 donde alguna imagen detectó fuego (un 255 de un tile o día no tapa el fuego de otro). Vacía si no hay imágenes
function fireOf(col) {
  return ee.Image(ee.Algorithms.If(col.size().gt(0),
    col.select('fire').map(function (img) { return img.eq(1); }).max().rename('fire'), emptyBand('fire')));
}

// La banda fire de las imágenes mensuales juntas, con sus 255 (sin dato)
function monthlyFire(col) {
  return ee.Image(ee.Algorithms.If(col.size().gt(0), col.select('fire').mosaic(), emptyBand('fire')));
}

function daysInMonth(year, month) { return new Date(Date.UTC(year, month, 0)).getUTCDate(); }

// Colores del mes, uno por día, recortados a los días que tiene ese mes ese año
function monthPalette(year, month) { return FIRE_PALETTES[month].split(' ').slice(0, daysInMonth(year, month)); }

// Color de un día 'aaaa-mm-dd'
function dayColor(day) {
  var p = day.split('-');
  return FIRE_PALETTES[Number(p[1])].split(' ')[Number(p[2]) - 1];
}

// Día del mes de una imagen diaria, solo donde detectó fuego
function fireDom(img) {
  var dom = ee.Date(img.get('system:time_start')).get('day');
  return ee.Image.constant(dom).rename('dom').toInt16().updateMask(img.select('fire').eq(1));
}

// El día de la quema: el primer día del mes con fuego en cada píxel. Vacía si no hay imágenes
function firstFireDay(col) {
  return ee.Image(ee.Algorithms.If(col.size().gt(0), col.map(fireDom).min().rename('dom'), emptyBand('dom')));
}

// Hectáreas de fuego dentro de la región
function fireHectares(fire, geom) {
  var ha = ee.Image.pixelArea().divide(10000);
  return ha.updateMask(fire.eq(1).unmask(0)).rename('ha')
    .reduceRegion({reducer: ee.Reducer.sum(), geometry: geom, scale: AREA_SCALE, maxPixels: 1e13, bestEffort: true, tileScale: 16})
    .get('ha');
}

// Tabla de la clasificación mensual: una fila por imagen (región, modelo, hectáreas y cómo se calculó)
function monthlyTable(col, withArea) {
  return col.map(function (img) {
    var ha = withArea ? fireHectares(img.select('fire'), img.geometry()) : null;
    return ee.Feature(null, {region: img.get('region'), model: img.get('model'), ha: ha, al_vuelo: img.get('mosaicos_al_vuelo'),
                             minmax_al_vuelo: img.get('minmax_al_vuelo')});
  });
}

// ---------------------------------------------------------------
// 4. Interfaz
// ---------------------------------------------------------------
// current: {regionId, year, month, geom, mask, toolkit, kind: 'daily' | 'monthly' | 'none', source, info, areaText}
var current = null;
var dateList = [];        // días del mes con clasificación diaria
var allRegionIds = [];    // todas las regiones del asset
var busy = false;         // mientras el script llena el menú de clasificación, sus cambios no dibujan ni vuelven a cargar
var request = 0;          // número de la última carga: las respuestas de cargas anteriores se ignoran

var panel = ui.Panel({style: {width: '420px', padding: '8px'}});
ui.root.insert(0, panel);
panel.add(ui.Label('Fuego – Random Forest diario y mensual', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Al abrir se carga el último mes que hay con clasificación, con todas las regiones.',
                   {fontSize: '12px', color: '555555'}));

var legendPanel = ui.Panel({style: {margin: '8px 0 0 0'}});
panel.add(legendPanel);

function monthLabel() { return current.year + '-' + (current.month < 10 ? '0' : '') + current.month; }

// Leyenda: con datos diarios, los colores del día de la quema; con datos mensuales, fuego y sin dato
function drawLegend() {
  legendPanel.clear();
  if (!current) return;
  if (current.kind === 'daily') {
    var pal = monthPalette(current.year, current.month);
    legendPanel.add(ui.Label('Día de la quema – ' + monthLabel(), {fontSize: '12px', fontWeight: 'bold', margin: '2px 0'}));
    legendPanel.add(ui.Panel(pal.map(function (c) {
      return ui.Label('', {backgroundColor: '#' + c, padding: '7px 4px', margin: '0'});
    }), ui.Panel.Layout.flow('horizontal')));
    legendPanel.add(ui.Label('día 1  →  día ' + pal.length, {fontSize: '11px', color: '555555', margin: '2px 0'}));
  } else if (current.kind === 'monthly') {
    legendPanel.add(ui.Panel([
      ui.Label('', {backgroundColor: '#' + FIRE_COLOR, padding: '7px', margin: '2px 6px 2px 0'}),
      ui.Label('Fuego del mes (fire = 1)', {fontSize: '11px', margin: '2px 12px 2px 0'}),
      ui.Label('', {backgroundColor: '#' + NO_DATA_COLOR, padding: '7px', margin: '2px 6px 2px 0'}),
      ui.Label('Sin dato (255)', {fontSize: '11px', margin: '2px 0'})
    ], ui.Panel.Layout.flow('horizontal')));
  }
}

var regionSelect = ui.Select({placeholder: 'Cargando regiones…', style: {stretch: 'horizontal'}});
regionSelect.setDisabled(true);
var yearItems = [];
for (var y = lastYear; y >= firstYear; y--) yearItems.push({label: String(y), value: y});
var monthItems = [];
for (var m = 1; m <= 12; m++) monthItems.push({label: (m < 10 ? '0' : '') + m, value: m});
var yearSelect = ui.Select({items: yearItems, value: lastYear, style: {stretch: 'horizontal'}});
var monthSelect = ui.Select({items: monthItems, value: 1, style: {stretch: 'horizontal'}});
var areaCheck = ui.Checkbox('Calcular las hectáreas de fuego', true);
var thrLabel = ui.Label('Umbral de Cloud Score+ (Mosaico GEE)', {fontSize: '12px'});
var thrSlider = ui.Slider({min: 0.30, max: 0.80, value: DEFAULT_THRESHOLD, step: 0.05, style: {stretch: 'horizontal'}});
var loadBtn = ui.Button({label: 'Cargar', style: {stretch: 'horizontal'}});
// Menú de clasificación: solo se ve cuando hay datos diarios con más de una clasificación (modelo) ese mes
var tagSelect = ui.Select({placeholder: 'Clasificación', style: {stretch: 'horizontal', shown: false}});
tagSelect.setDisabled(true);
var infoLabel = ui.Label('', {fontSize: '12px', whiteSpace: 'pre', fontFamily: 'monospace'});

panel.add(ui.Label('Región', {fontSize: '12px'}));
panel.add(regionSelect);
panel.add(ui.Panel([yearSelect, monthSelect], ui.Panel.Layout.flow('horizontal')));
panel.add(areaCheck);
panel.add(thrLabel);
panel.add(thrSlider);
panel.add(loadBtn);
panel.add(ui.Label('Clasificación', {fontSize: '12px', margin: '10px 0 0 0'}));
panel.add(tagSelect);
panel.add(infoLabel);

// ---------------------------------------------------------------
// 5. Dibujar
// ---------------------------------------------------------------
function currentDaily() {
  return dailyImages(current.source.path, current.regionId, current.year, current.month, tagSelect.getValue());
}

function draw() {
  if (!current) return;
  Map.layers().reset();
  var mask = current.mask;
  var label = monthLabel();
  if (current.toolkit) {
    Map.addLayer(toolkitMosaic(current.year, current.month).updateMask(mask), visFalseColor,
                 'Mosaico toolkit fuego ' + label, SHOWN.toolkit);
  }
  Map.addLayer(geeMosaic(current.geom, current.year, current.month, thrSlider.getValue()).updateMask(mask), visFalseColor,
               'Mosaico GEE ' + label, SHOWN.gee);

  if (current.kind === 'daily') {
    var col = currentDaily();
    // El acumulado del mes: 1 donde algún día detectó fuego
    Map.addLayer(fireOf(col).updateMask(mask).selfMask(), {palette: [FIRE_COLOR]}, 'Fuego acumulado ' + label, SHOWN.accumulated);
    // El día de la quema: cada píxel con el color del día en que se detectó por primera vez
    Map.addLayer(firstFireDay(col).updateMask(mask),
                 {min: 1, max: daysInMonth(current.year, current.month), palette: monthPalette(current.year, current.month)},
                 'Día de la quema ' + label + ' (color por día)', SHOWN.burnDay);
    // Cada día con su color. Apagadas no piden nada al servidor hasta que se prenden
    dateList.forEach(function (day) {
      Map.addLayer(fireOf(col.filter(ee.Filter.eq('date', day))).updateMask(mask).selfMask(), {palette: [dayColor(day)]},
                   'Fuego ' + day, SHOWN.days);
    });
  } else if (current.kind === 'monthly') {
    var fire = monthlyFire(monthlyImages(current.regionId, current.year, current.month));
    Map.addLayer(fire.updateMask(fire.eq(255)).selfMask(), {palette: [NO_DATA_COLOR]}, 'Sin dato ' + label, SHOWN.noData);
    Map.addLayer(fire.updateMask(fire.eq(1)).selfMask(), {palette: [FIRE_COLOR]}, 'Fuego del mes ' + label, SHOWN.monthly);
  }
  var outline = current.regionId === ALL_REGIONS ? regiones : ee.FeatureCollection([ee.Feature(current.geom)]);
  Map.addLayer(outline.style({color: '00ffff', width: 2, fillColor: '00000000'}), {}, 'región ' + regionText(current.regionId),
               SHOWN.region);
}

// ---------------------------------------------------------------
// 6. Cargar una región y un mes
// ---------------------------------------------------------------
function padLeft(s, n) { s = String(s); while (s.length < n) s = ' ' + s; return s; }
function padRight(s, n) { s = String(s); while (s.length < n) s += ' '; return s; }

function showInfo() {
  var text = current.info;
  if (current.kind === 'daily') text += '\nDías con clasificación: ' + dateList.length;
  if (current.areaText) text += '\n\n' + current.areaText;
  infoLabel.setValue(text);
}

// --- datos diarios: hectáreas del mes y de cada día ---
function computeDailyAreas() {
  var id = request;
  if (!dateList.length || !areaCheck.getValue()) { current.areaText = ''; showInfo(); return; }
  var col = currentDaily();
  var perDay = ee.Dictionary.fromLists(dateList, dateList.map(function (day) {
    return fireHectares(fireOf(col.filter(ee.Filter.eq('date', day))), current.geom);
  }));
  current.areaText = 'Calculando el área de fuego…';
  showInfo();
  ee.Dictionary({month: fireHectares(fireOf(col), current.geom), days: perDay}).evaluate(function (d, err) {
    if (id !== request) return;
    if (err) { current.areaText = 'Área de fuego: no se pudo calcular (' + err + ')'; showInfo(); return; }
    var lines = ['Área de fuego (ha)', padRight(monthLabel() + ' mes', 13) + padLeft(Math.round(d.month || 0), 10)];
    dateList.forEach(function (day) { lines.push(padRight(day, 13) + padLeft(Math.round(d.days[day] || 0), 10)); });
    current.areaText = lines.join('\n');
    showInfo();
  });
}

function loadDates() {
  var id = ++request;
  ee.Dictionary({dates: currentDaily().aggregate_array('date').distinct().sort(),
                 regions: currentDaily().aggregate_array('region').distinct()}).evaluate(function (d, err) {
    if (id !== request) return;
    if (err) { infoLabel.setValue('Error al leer las fechas: ' + err); return; }
    dateList = d.dates || [];
    var scope = current.regionId === ALL_REGIONS ? allRegionIds : [current.regionId];
    var missing = scope.filter(function (r) { return (d.regions || []).indexOf(r) < 0; });
    current.regionsText = missing.length ? 'Regiones sin clasificación este mes (' + missing.length + '): ' + missing.join(', ')
                                         : 'Todas las regiones tienen clasificación.';
    current.info += '\n' + current.regionsText;
    showInfo();
    drawLegend();
    draw();
    computeDailyAreas();
  });
}

function fillTags(tags, isAll) {
  var items = tags.map(function (t) { return {label: t, value: t}; });
  // Con todas las regiones cada una puede tener su modelo: por defecto se muestran todos
  if (isAll && tags.length > 1) items.unshift({label: 'Todas', value: ALL_TAGS});
  tagSelect.items().reset(items);
  tagSelect.setDisabled(tags.length < 2);
  tagSelect.style().set('shown', tags.length > 1);
  if (items.length) tagSelect.setValue(items[0].value, true);
}

// --- datos mensuales: una fila por región ---
function showMonthlyTable(rows, haKnown) {
  rows.sort(function (a, b) { return a.region - b.region; });
  var lines = [padRight('Región', 8) + padRight('Modelo', 17) + padLeft('ha fuego', 10) + padLeft('al vuelo', 10)];
  var total = 0;
  rows.forEach(function (r) {
    var onTheFly = r.al_vuelo ? String(r.al_vuelo).split(',').length : 0;
    total += r.ha || 0;
    lines.push(padRight('r' + (r.region < 10 ? '0' : '') + r.region, 8) + padRight(r.model || '?', 17) +
               padLeft(haKnown ? Math.round(r.ha || 0) : '-', 10) + padLeft(onTheFly + (r.minmax_al_vuelo ? '+mm' : ''), 10));
  });
  if (haKnown) lines.push(padRight('Total', 25) + padLeft(Math.round(total), 10));
  var found = rows.map(function (r) { return r.region; });
  var scope = current.regionId === ALL_REGIONS ? allRegionIds : [current.regionId];
  var missing = scope.filter(function (r) { return found.indexOf(r) < 0; });
  lines.push('');
  lines.push(missing.length ? 'Regiones sin clasificación este mes (' + missing.length + '): ' + missing.join(', ')
                            : 'Todas las regiones tienen clasificación.');
  lines.push('al vuelo: mosaicos mensuales calculados al vuelo (+mm: también los mínimos y máximos).');
  current.areaText = lines.join('\n');
  showInfo();
}

// Un sondeo de una colección: cuántas imágenes tiene ese mes y qué clasificaciones (tags). Si la colección no existe cuenta como vacía
function probe(col, withTags, done) {
  var request_ = {n: col.size()};
  if (withTags) request_.tags = col.aggregate_array('tag').distinct().sort();
  ee.Dictionary(request_).evaluate(function (d, err) { done(err ? {n: 0, tags: [], error: String(err)} : d); });
}

function loadMonth() {
  var regionId = regionSelect.getValue();
  if (regionId === null || regionId === undefined) return;
  var id = ++request;
  var isAll = regionId === ALL_REGIONS;
  var geom = regionGeom(regionId);
  var year = yearSelect.getValue(), month = monthSelect.getValue();
  current = {regionId: regionId, year: year, month: month, geom: geom, mask: regionMask(regionId), toolkit: false,
             kind: 'none', source: null, info: '', areaText: ''};
  if (isAll) Map.setCenter(-73.5, 4.5, 6); else Map.centerObject(geom, 8);
  dateList = [];
  infoLabel.setValue('Cargando…');
  tagSelect.setDisabled(true);
  tagSelect.style().set('shown', false);
  drawLegend();

  // Sondeos en paralelo: cada fuente diaria, la mensual y los datos de Sentinel-2
  var key = year + '_' + (month < 10 ? '0' : '') + month;
  var start = ee.Date.fromYMD(year, month, 1);
  var results = {}, pending = DAILY_SOURCES.length + 2;
  var finish = function () {
    if (--pending > 0 || id !== request) return;
    DAILY_SOURCES.forEach(function (src, i) { src.found = results['daily' + i]; });
    var daily = null;
    for (var i = 0; i < DAILY_SOURCES.length && !daily; i++) if (results['daily' + i].n > 0) daily = i;
    var s2info = results.base || {};
    current.toolkit = (s2info.toolkit || 0) > 0;
    current.kind = daily !== null ? 'daily' : (results.monthly.n > 0 ? 'monthly' : 'none');
    current.source = daily !== null ? DAILY_SOURCES[daily] : null;
    var lines = ['Región:  ' + regionText(regionId), 'Mes:     ' + monthLabel(),
                 'Imágenes Sentinel-2 del mes: ' + (s2info.s2images !== undefined ? s2info.s2images : '?'),
                 'Mosaico toolkit fuego: ' + (current.toolkit ? 'sí' : 'no hay de este mes'), ''];
    DAILY_SOURCES.forEach(function (src, i) {
      lines.push('Diaria «' + src.name + '»: ' + results['daily' + i].n + ' imágenes' +
                 (results['daily' + i].error ? ' (no se pudo leer la colección)' : ''));
    });
    lines.push('Mensual «' + MONTHLY.name + '»: ' + results.monthly.n + ' imágenes' +
               (results.monthly.error ? ' (no se pudo leer la colección)' : ''));
    lines.push('');
    lines.push(current.kind === 'daily' ? 'Se usan los datos DIARIOS de «' + current.source.name + '».' :
               current.kind === 'monthly' ? 'No hay datos diarios: se muestra solo la clasificación MENSUAL.' :
               'No hay clasificación diaria ni mensual de este mes' + (isAll ? '' : ' en esta región') + '.');
    current.info = lines.join('\n');
    showInfo();
    drawLegend();
    if (current.kind === 'daily') {
      busy = true;
      fillTags(results['daily' + daily].tags || [], isAll);
      busy = false;
      loadDates();
    } else if (current.kind === 'monthly') {
      draw();
      var withArea = areaCheck.getValue();
      current.areaText = withArea ? 'Calculando las hectáreas de fuego…' : '';
      showInfo();
      monthlyTable(monthlyImages(regionId, year, month), withArea).evaluate(function (fc, err2) {
        if (id !== request) return;
        if (err2) { current.areaText = 'No se pudo leer la tabla: ' + err2; showInfo(); return; }
        showMonthlyTable(fc.features.map(function (f) { return f.properties; }), withArea);
      });
    } else {
      draw();
    }
  };
  DAILY_SOURCES.forEach(function (src, i) {
    probe(dailyImages(src.path, regionId, year, month, null), true, function (d) { results['daily' + i] = d; finish(); });
  });
  probe(monthlyImages(regionId, year, month), false, function (d) { results.monthly = d; finish(); });
  ee.Dictionary({
    s2images: s2.filterBounds(geom.bounds()).filterDate(start, start.advance(1, 'month')).size(),
    toolkit: ee.ImageCollection(MOSAIC_BASE + 'red').filter(ee.Filter.eq('period_key', key)).size()
  }).evaluate(function (d, err) { results.base = err ? {} : d; finish(); });
}

loadBtn.onClick(loadMonth);
tagSelect.onChange(function () { if (!busy && current && current.kind === 'daily') loadDates(); });
thrSlider.onChange(function () { if (current) draw(); });

// ---------------------------------------------------------------
// 7. Llenar la lista de regiones y abrir en el último mes que hay
// ---------------------------------------------------------------
regiones.reduceColumns(ee.Reducer.toList(2), [REGION_FIELD, REGION_NAME_FIELD]).get('list').evaluate(function (list, err) {
  if (err) { print('Error al listar las regiones: ' + err); return; }
  list.sort(function (a, b) { return a[0] - b[0]; });
  allRegionIds = list.map(function (r) { return r[0]; });
  var items = list.map(function (r) { return {label: 'r' + (r[0] < 10 ? '0' : '') + r[0] + ' – ' + r[1], value: r[0]}; });
  items.unshift({label: 'Todas las regiones', value: ALL_REGIONS});
  regionSelect.items().reset(items);
  regionSelect.setPlaceholder('Elige una región (' + (items.length - 1) + ')');
  regionSelect.setDisabled(false);
  regionSelect.setValue(ALL_REGIONS, false);

  // El mes más reciente con clasificación en cualquiera de las colecciones; si ninguna se puede leer, se queda el mes por defecto
  var paths = DAILY_SOURCES.map(function (s) { return s.path; }).concat([MONTHLY.path]);
  var latest = null, pending = paths.length;
  paths.forEach(function (path) {
    ee.ImageCollection(path).aggregate_max('system:time_start').evaluate(function (t, err2) {
      if (!err2 && t && (latest === null || t > latest)) latest = t;
      if (--pending > 0) return;
      if (latest !== null) {
        var d = new Date(latest);
        yearSelect.setValue(d.getUTCFullYear(), false);
        monthSelect.setValue(d.getUTCMonth() + 1, false);
      } else {
        print('No se pudo leer ninguna colección de clasificación; se usa el mes por defecto.');
      }
      loadMonth();
    });
  });
});

Map.addLayer(regiones.style({color: '00ffff', width: 2, fillColor: '00000000'}), {}, 'regiones');

// Mapa base negro
Map.setOptions('Oscuro', {Oscuro: [
  {elementType: 'geometry', stylers: [{color: '#212121'}]},
  {elementType: 'labels.icon', stylers: [{visibility: 'off'}]},
  {elementType: 'labels.text.fill', stylers: [{color: '#757575'}]},
  {elementType: 'labels.text.stroke', stylers: [{color: '#212121'}]},
  {featureType: 'administrative', elementType: 'geometry', stylers: [{color: '#757575'}]},
  {featureType: 'poi', stylers: [{visibility: 'off'}]},
  {featureType: 'road', elementType: 'geometry.fill', stylers: [{color: '#2c2c2c'}]},
  {featureType: 'water', elementType: 'geometry', stylers: [{color: '#000000'}]}
]});
Map.setCenter(-73.5, 4.5, 6);
