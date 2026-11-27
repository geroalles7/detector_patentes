
import cv2
import csv
import pytesseract
from ultralytics import YOLO

# Configurar Tesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Cargar el modelo YOLO
model = YOLO("modelos/alpr_26n.pt")

# Abrir el video
video = cv2.VideoCapture("video.mp4")

if not video.isOpened():
    raise FileNotFoundError("No se pudo abrir video.mp4")

# Obtener datos del video
fps = video.get(cv2.CAP_PROP_FPS)
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"FPS: {fps:.2f}")
print(f"Total de frames: {total_frames}")

# Crear el archivo CSV
with open(
    "detecciones.csv",
    "w",
    newline="",
    encoding="utf-8"
) as archivo_csv:

    writer = csv.writer(archivo_csv)

    writer.writerow([
        "frame",
        "tiempo_segundos",
        "patente",
        "confianza_yolo"
    ])

    numero_frame = 0

    while True:
        # Leer el siguiente frame
        ret, frame = video.read()

        if not ret:
            break

        # Detectar patentes en el frame
        results = model.predict(
            source=frame,
            imgsz=640,
            conf=0.25,
            verbose=False
        )

        for result in results:
            for box in result.boxes:

                # Coordenadas de la patente
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                # Recortar la patente
                plate = frame[y1:y2, x1:x2]

                if plate.size == 0:
                    continue

                # Convertir a escala de grises
                gray = cv2.cvtColor(
                    plate, cv2.COLOR_BGR2GRAY
                )

                # Ampliar la imagen
                enlarged = cv2.resize(
                    gray,
                    None,
                    fx=3,
                    fy=3,
                    interpolation=cv2.INTER_CUBIC
                )

                # Aplicar umbralización de Otsu
                _, binary = cv2.threshold(
                    enlarged,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                # Reconocer los caracteres
                config = (
                    "--psm 13 "
                    "-c tessedit_char_whitelist="
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
                )

                patente = pytesseract.image_to_string(
                    binary,
                    config=config
                ).strip()

                if not patente:
                    continue
                
                # Calcular el tiempo del video
                tiempo = numero_frame / fps

                # Confianza de la detección YOLO
                confianza = float(box.conf[0])

                # Guardar la detección
                writer.writerow([
                    numero_frame,
                    round(tiempo, 2),
                    patente,
                    round(confianza, 2)
                ])

        numero_frame += 1

        # Mostrar el progreso cada 100 frames
        if numero_frame % 100 == 0:
            print(
                f"Procesados {numero_frame} "
                f"de {total_frames} frames"
            )

# Cerrar el video
video.release()

print("Procesamiento terminado.")
print("Resultados guardados en detecciones.csv")
