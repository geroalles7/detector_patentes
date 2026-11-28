# Detector de patentes con YOLOv8

Proyecto de visión por computadora para detectar la ubicación de patentes completas en imágenes y videos. Usa Python, OpenCV y Ultralytics YOLO; no realiza OCR ni reconocimiento de caracteres.

## Requisitos

- Python 3.12 recomendado.
- Windows y PowerShell (los comandos de esta guía están escritos para PowerShell).
- Conexión a Internet para instalar dependencias y, si no están disponibles localmente, descargar los pesos iniciales `yolov8n.pt` y `yolov8s.pt`.
- El entrenamiento está configurado para CPU. No requiere CUDA.

## Obtener el proyecto

```powershell
git clone https://github.com/geroalles7/detector_patentes.git
cd detector_patentes
```

Crear un entorno virtual e instalar las dependencias:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea la activación del entorno, se puede ejecutar el Python del entorno directamente:

```powershell
.\.venv\Scripts\python.exe --version
```

## Preparar el dataset

El dataset no se incluye en Git. Descargá la exportación de Roboflow [License Plate Recognition](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e) y extraela en `datasets/license_plate_recognition/`. Debe quedar con esta estructura:

```text
datasets/
└── license_plate_recognition/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

El archivo `data.yaml` debe describir una clase (`License_Plate`) y los splits `train`, `valid` y `test`. Los scripts usan `datasets/license_plate_recognition/data.yaml`; no hace falta editar las rutas si se conserva esa ubicación.

La copia local revisada contiene 7.057 imágenes de entrenamiento, 2.048 de validación y 1.020 de prueba. La exportación informa licencia CC BY 4.0; conservá la atribución y los términos de la fuente al redistribuir el dataset.

## Entrenar YOLOv8n y YOLOv8s

Desde la carpeta raíz del proyecto:

```powershell
python entrenar.py
```

El script entrena las dos configuraciones en CPU, con imágenes de 640 píxeles, batch 8 y seed 42. En la versión actual ejecuta **1 época por modelo**; para un entrenamiento más largo, cambiá `epochs=1` en `entrenar.py` antes de ejecutarlo. Ultralytics muestra el progreso durante el entrenamiento y el script imprime la carpeta y las métricas finales disponibles.

Los resultados se guardan en directorios separados bajo `runs/detect/`, normalmente:

```text
runs/detect/yolov8n/weights/best.pt
runs/detect/yolov8s/weights/best.pt
```

Si ya existe un directorio de ejecución, Ultralytics crea otro con un sufijo para no sobrescribirlo. Usá la ruta que informa el script para los pasos siguientes.

## Probar una imagen

```powershell
python prueba_yolo.py `
  --modelo runs/detect/yolov8n/weights/best.pt `
  --imagen frame_600.jpg `
  --conf 0.25
```

Reemplazá `--imagen` por la ruta de otra imagen y `--modelo` por el `best.pt` que quieras probar, por ejemplo el de YOLOv8s. El programa muestra la imagen anotada, imprime coordenadas y confianza, y guarda la salida en una carpeta `runs/detect/prueba_imagen...`.

El valor de `--conf` debe estar entre 0 y 1. Por ejemplo, `--conf 0.40` exige una confianza mínima mayor.

## Procesar un video

```powershell
python procesar_video.py `
  --modelo runs/detect/yolov8n/weights/best.pt `
  --video video.mp4 `
  --conf 0.25 `
  --mostrar
```

`--mostrar` abre una ventana con los fotogramas; se puede omitir para procesar sin mostrarla. Si se muestra, la tecla `q` detiene el procesamiento. Por defecto, el video anotado se guarda bajo `runs/detect/videos/`. También se puede indicar otra ruta con `--salida ruta\salida.mp4`.

## Evaluar el conjunto de prueba

Después de entrenar, ejecutá:

```powershell
python evaluar_resultados.py
```

El script busca los `best.pt` de las ejecuciones YOLOv8n y YOLOv8s bajo `runs/detect/`, los evalúa con el split `test` y muestra Precision, Recall, mAP50 y mAP50-95. Agrega cada evaluación a `runs/detect/comparacion_test.csv` para comparar ejecuciones. Para elegir modelos manualmente:

```powershell
python evaluar_resultados.py --modelos `
  runs/detect/yolov8n/weights/best.pt `
  runs/detect/yolov8s/weights/best.pt
```

## Archivos ignorados por Git

`.gitignore` excluye el entorno virtual, el dataset, los pesos `.pt`, los videos y los resultados de `runs/`. Por eso, al clonar el repositorio hay que descargar el dataset por separado y entrenar los modelos (o proporcionar sus archivos `best.pt`) antes de ejecutar inferencia o evaluación.

Los pesos iniciales `yolov8n.pt` y `yolov8s.pt` se descargan automáticamente desde Ultralytics cuando hacen falta y hay conexión a Internet. Los `best.pt` entrenados son necesarios para probar imágenes, videos o evaluar.
