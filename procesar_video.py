import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODELO_DEFAULT = BASE_DIR / "runs" / "detect" / "yolov8n" / "weights" / "best.pt"


def ruta_salida_unica(requested_path):
    requested_path.parent.mkdir(parents=True, exist_ok=True)
    if not requested_path.exists():
        return requested_path

    for number in range(2, 10000):
        candidate = requested_path.with_name(
            f"{requested_path.stem}_{number}{requested_path.suffix}"
        )
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"No se encontró un nombre de salida libre para {requested_path}")


def main():
    parser = argparse.ArgumentParser(description="Detecta patentes en un video.")
    parser.add_argument("--modelo", type=Path, default=MODELO_DEFAULT)
    parser.add_argument("--video", type=Path, required=True, help="Video de entrada")
    parser.add_argument("--salida", type=Path, help="Video de salida (MP4)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confianza mínima (0 a 1)")
    parser.add_argument("--mostrar", action="store_true", help="Mostrar los fotogramas")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf debe estar entre 0 y 1")
    if not args.modelo.is_file():
        parser.error(f"No se encontró el modelo: {args.modelo}")
    if not args.video.is_file():
        parser.error(f"No se encontró el video: {args.video}")

    model = YOLO(str(args.modelo))
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"El video no tiene dimensiones válidas: {args.video}")

    default_output = BASE_DIR / "runs" / "detect" / "videos" / f"{args.video.stem}_detectado.mp4"
    output_path = ruta_salida_unica(args.salida or default_output)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"No se pudo crear el video de salida: {output_path}")

    frame_number = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            results = model.predict(
                source=frame,
                imgsz=640,
                conf=args.conf,
                device="cpu",
                verbose=False,
            )
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{class_name} {confidence:.2f}",
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

            writer.write(frame)
            frame_number += 1
            if args.mostrar:
                cv2.imshow("Deteccion de patentes", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if frame_number % 100 == 0:
                print(f"Fotogramas procesados: {frame_number}")
    finally:
        capture.release()
        writer.release()
        if args.mostrar:
            cv2.destroyAllWindows()

    print(f"Video procesado guardado en: {output_path}")


if __name__ == "__main__":
    main()
