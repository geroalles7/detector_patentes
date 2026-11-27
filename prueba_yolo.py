
import cv2
import pytesseract
from ultralytics import YOLO

# Configurar Tesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Cargar el modelo YOLO
model = YOLO("modelos/alpr_26n.pt")

# Cargar un frame del video
image = cv2.imread("frame_600.jpg")

if image is None:
    raise FileNotFoundError("No se pudo cargar frame_600.jpg")

# Detectar la patente
results = model.predict(
    source=image,
    imgsz=640,
    conf=0.25,
    verbose=False
)

for result in results:
    for box in result.boxes:

        # Obtener las coordenadas de la patente
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        # Recortar la patente
        plate = image[y1:y2, x1:x2]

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

        text = pytesseract.image_to_string(
            binary,
            config=config
        ).strip()

        # Mostrar el resultado
        confidence = float(box.conf[0])

        print(f"Confianza YOLO: {confidence:.2f}")
        print(f"Patente reconocida: {text!r}")

        # Dibujar la detección
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            text if text else "Sin lectura",
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Guardar las imágenes para revisarlas
        cv2.imwrite("patente_yolo.jpg", plate)
        cv2.imwrite("patente_yolo_otsu.jpg", binary)

# Guardar y mostrar el frame
cv2.imwrite("frame_yolo_ocr.jpg", image)

cv2.imshow("Deteccion y OCR", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
