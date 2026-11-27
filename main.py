import cv2

video = cv2.VideoCapture("video.mp4")

frame_number = 600

video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

ret, frame = video.read()

if ret:

    # ROI de la patente
    plate = frame[1160:1390, 20:620]

    # Escala de grises
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    # Threshold fijo
    _, threshold = cv2.threshold(
        gray,
        150,
        255,
        cv2.THRESH_BINARY
    )

    # Guardar resultados
    cv2.imwrite("patente_original.jpg", plate)
    cv2.imwrite("patente_gris.jpg", gray)
    cv2.imwrite("patente_threshold.jpg", threshold)

    # Mostrar
    cv2.imshow("Original", plate)
    cv2.imshow("Gris", gray)
    cv2.imshow("Threshold", threshold)

    cv2.waitKey(0)

video.release()
cv2.destroyAllWindows()