import argparse
from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODELO_DEFAULT = BASE_DIR / "runs" / "detect" / "yolov8n" / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser(description="Prueba la detección de patentes en una imagen.")
    parser.add_argument("--modelo", type=Path, default=MODELO_DEFAULT)
    parser.add_argument("--imagen", type=Path, required=True, help="Imagen a procesar")
    parser.add_argument("--conf", type=float, default=0.25, help="Confianza mínima (0 a 1)")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf debe estar entre 0 y 1")
    if not args.modelo.is_file():
        parser.error(f"No se encontró el modelo: {args.modelo}")
    if not args.imagen.is_file():
        parser.error(f"No se encontró la imagen: {args.imagen}")

    model = YOLO(str(args.modelo))
    results = model.predict(
        source=str(args.imagen),
        imgsz=640,
        conf=args.conf,
        device="cpu",
        show=True,
        show_labels=True,
        show_conf=True,
        save=True,
        project=str(BASE_DIR / "runs" / "detect"),
        name="prueba_imagen",
        exist_ok=False,
    )

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            print(
                f"Patente: ({x1}, {y1}, {x2}, {y2}), "
                f"confianza={confidence:.3f}"
            )
    print(f"Imagen anotada guardada en: {model.predictor.save_dir}")


if __name__ == "__main__":
    main()
