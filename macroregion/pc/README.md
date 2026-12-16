# Entrenar y clasificar en tu PC

Dos comandos que hacen lo mismo que el cuaderno de Colab (`../colab/Monitor_Fuego_Macroregion.ipynb`) y usan su
mismo código, así que un modelo entrenado aquí sirve en el Colab y al revés:

- `entrenar.py` entrena y guarda un modelo de una macroregión: un bioma entero o un grupo de regiones de un mismo
  bioma.
- `clasificar.py` clasifica regiones y meses con un modelo guardado y sube cada mapa a GEE.

Conviene correrlos en el PC porque usan todos los núcleos del equipo y no se cortan a las 12 h, como el Colab gratuito.

## 1. Antes de empezar

- **Tu cuenta de Google tiene que estar en el grupo mapbiomas-net-fire@googlegroups.com** (como para el Colab) **o
  tener permiso de escritura en gs://mapbiomas-fire con tu propia cuenta**. Con el grupo, los comandos usan la cuenta
  de servicio del equipo para el bucket; sin él, el código usa tu propia cuenta.
- **Tu cuenta también tiene que poder leer gs://mapbiomas-fire** (rol Storage Object Viewer), porque GEE sube los
  mapas leyendo los tiles con tu cuenta.
- **Earth Engine:** tu cuenta necesita permiso de uso (rol Service Usage Consumer) en el proyecto
  `mapbiomas-fire-485203`, que es al que se cobran los cálculos, y permiso de escritura en los assets de
  `mapbiomas-colombia` (rol Earth Engine Resource Writer), que es donde se suben los mapas.
- **RAM:** clasificar pide poco. Entrenar pide más (sección 6): con 16 GB alcanza para todos los biomas, salvo quizá
  Caribe.

## 2. Instalar (una sola vez)

En Windows:

1. Instala **Python 3.12** desde https://www.python.org/downloads/. En el instalador, marca «Add python.exe to PATH».
2. Instala **Git** desde https://git-scm.com/download/win.
3. Instala la **CLI de Google Cloud** desde https://cloud.google.com/sdk/docs/install.
4. Abre una PowerShell nueva y corre, uno por uno:

```powershell
git clone https://github.com/LmedinaJ/colombia-monitor-fuego-beta.git
cd colombia-monitor-fuego-beta
py -3.12 -m venv $HOME\venv-fuego
& $HOME\venv-fuego\Scripts\Activate.ps1
python -m pip install -r macroregion\pc\requirements.txt
```

`venv-fuego` es un **entorno virtual**: una carpeta con su propio Python y sus librerías, en las versiones exactas de
`requirements.txt`. Va aparte del proyecto de Luis porque él usa otra versión de scikit-learn, y un modelo guardado
con una versión puede no leerse bien con otra.

- **Actívalo cada vez que abras una PowerShell nueva**, con la línea `Activate.ps1` de arriba.
- **Si PowerShell dice que no puede ejecutar scripts**, corre una vez
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a activarlo.
- **En Mac o Linux** es lo mismo, con `python3.12 -m venv ~/venv-fuego` y `source ~/venv-fuego/bin/activate`.

## 3. Autenticarte (una sola vez por equipo)

```powershell
earthengine authenticate
gcloud auth application-default login
```

Cada uno abre el navegador para que entres con tu cuenta de Google. El primero es para GEE y el segundo para el
bucket.

## 4. Comprobar que todo funciona (unos 5 a 10 min, no sube nada)

Desde la carpeta `colombia-monitor-fuego-beta`, con el entorno activado:

```powershell
python macroregion\pc\clasificar.py --modelo rf_macro_Orinoquia_20261215_r11-r13-r14-v1 --regiones 14 --meses 2026_10 --prueba
```

Tiene que terminar en «Prueba OK … No se subió nada.». Si falla, mira la sección 8.

## 5. Clasificar

```powershell
python macroregion\pc\clasificar.py --modelo NOMBRE_DEL_MODELO --regiones 11 13 14 --meses 2026_01 2026_02
```

- **Usa el modelo que te diga quien coordina la clasificación.** El comando no adivina cuál usar, para no tomar por
  error un modelo de prueba.
- **Recorre cada mes y, dentro de cada mes, cada región.** En un PC de 16 hilos va a ~1 s por tile: una región de
  ~1.000 tiles tarda unos 20 min, y las 31 regiones de un mes, unas 9 h.
- **Si se corta** (internet, un apagón), vuelve a correr el mismo comando: sigue donde iba.
- **Si la imagen ya está en GEE:**
  - hecha con el mismo modelo y el mismo umbral, la salta;
  - hecha con **otro** modelo, o con el mismo modelo pero **otro umbral**, también la salta, salvo que agregues
    `--reemplazar`.
- **Cada región y mes deja su log** en `macroregion\pc\registros\rNN_AAAA_MM.log`.
- **Al final imprime un resumen.** Si algo dice «falló», vuelve a correr el comando.

| Opción | Qué hace |
|---|---|
| `--umbral 0.6` | Usa otro umbral. Por defecto, el que se guardó con el modelo |
| `--hilos 8` | Cuántos núcleos usa. Por defecto, todos |
| `--reemplazar` | Pisa una imagen que ya está en GEE hecha con otro modelo o con otro umbral |
| `--prueba` | Clasifica ~25 km dentro de la primera región y mes, sin subir nada |
| `--proyecto mi-proyecto` | Usa otro proyecto de Cloud para llamar a GEE, si no tienes permiso en `mapbiomas-fire-485203` |

## 6. Entrenar

```powershell
python macroregion\pc\entrenar.py Orinoquia
python macroregion\pc\entrenar.py r11-r13-r14
python macroregion\pc\entrenar.py r01 --prueba
```

- **La zona** es un bioma (`Amazonia`, `Orinoquia`, `Andes`, `Valles_Andinos`, `Pacifico` o `Caribe`) o un grupo de
  regiones de un mismo bioma (`r11-r13-r14`).
- **Usa todo el fuego y todo el no fuego** de las muestras de la zona, en las versiones que el Colab marca por
  defecto: todas menos las excluidas en `colab/config/versiones.json`.
- **Primero extrae las tablas que aún no están en la biblioteca.** La primera vez que aparece una tabla nueva, eso
  puede tardar.
- **Guarda el modelo en `MODELS/`** con el umbral de mayor F1, e imprime su nombre, su F1 y su fuego perdido. Antes de
  clasificar con un modelo nuevo, avísale a quien coordina.
- **`--prueba`** lo guarda en `MODELS/_pruebas/`, que no aparece al clasificar. Sirve para ensayar.
- **`--hilos` es 4 por defecto**, por la RAM. Con más de 16 GB, puedes subirlo para los biomas chicos.

Lo que pide cada bioma con todas sus regiones (aproximado, medido en el PC del equipo):

| Bioma | Píxeles de muestra | RAM | Tiempo |
|---|---|---|---|
| Amazonía y Orinoquía | 2 a 5 millones | ~2 GB | 5 a 15 min |
| Pacífico | 5 millones | ~2 GB | ~10 min |
| Valles Andinos | 11 millones | ~3 GB | 20 a 30 min |
| Andes | 17 a 19 millones | 4 a 8 GB | 40 a 60 min |
| Caribe | 45 millones | 7 a 10 GB | 1 a 1,5 h |

## 7. Actualizar

Cuando haya arreglos en el repo:

```powershell
git pull
python -m pip install -r macroregion\pc\requirements.txt
```

## 8. Problemas comunes

| Mensaje | Qué hacer |
|---|---|
| «GEE no inicia … earthengine authenticate» | Corre `earthengine authenticate` (sección 3) |
| «No hay credenciales para el bucket … gcloud auth application-default login» | Corre ese comando (sección 3) |
| «No se puede leer el bucket mapbiomas-fire …» | Pide que te agreguen al grupo mapbiomas-net-fire@googlegroups.com |
| «GEE no podrá leer los tiles con tu cuenta» | Pide el rol Storage Object Viewer en gs://mapbiomas-fire |
| «No hay un modelo … Los que hay: …» | Revisa el nombre: el mensaje lista los que existen |
| «faltan N COG en el bucket» | Ese mes todavía no tiene todos sus mosaicos: avísale a quien coordina |
| `MemoryError` o `WinError 1450` al entrenar | Baja `--hilos`, por ejemplo a 2 |
| `UnicodeEncodeError` al guardar la salida en un archivo | Corre antes `$env:PYTHONUTF8=1` |

Algunos mensajes vienen del código del cuaderno y hablan de «celdas» o del «Colab»: en el PC, la celda equivale a volver a correr el comando, y «Reemplazar» es `--reemplazar`.
