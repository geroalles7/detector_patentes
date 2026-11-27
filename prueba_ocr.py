import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Cargar patente
image = cv2.imread("patente_original.jpg")

# Escala de grises
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Ampliar
gray = cv2.resize(
    gray,
    None,
    fx=3,
    fy=3,
    interpolation=cv2.INTER_CUBIC
)

# ROI
plate = gray[250:650, 30:1570]

# Binarización con Otsu
_, binary = cv2.threshold(
    plate,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# OCR
config = (
    "--psm 13 "
    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
)

texto = pytesseract.image_to_string(
    binary,
    config=config
)

print("Resultado:", repr(texto))

# Guardar imagen para inspeccionarla
cv2.imwrite("patente_otsu.jpg", binary)

cv2.imshow("Patente Otsu", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()