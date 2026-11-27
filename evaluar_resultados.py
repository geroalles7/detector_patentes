import argparse
import csv
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "datasets" / "license_plate_recognition" / "data.yaml"
RUNS_DIR = BASE_DIR / "runs" / "detect"
CSV_RESULTADOS = RUNS_DIR / "comparacion_test.csv"


def encontrar_modelos():
    found = []
    for prefix in ("yolov8n", "yolov8s"):
        found.extend(sorted(RUNS_DIR.glob(f"{prefix}*/weights/best.pt")))
    return found


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa modelos YOLO usando el split test del dataset."
    )
    parser.add_argument(
        "--modelos",
        type=Path,
        nargs="+",
        help="Uno o más archivos best.pt; por defecto busca YOLOv8n y YOLOv8s en runs/detect.",
    )
    args = parser.parse_args()

    if not DATASET.is_file():
        parser.error(f"No se encontró la configuración del dataset: {DATASET}")

    model_paths = args.modelos or encontrar_modelos()
    if not model_paths:
        parser.error("No se encontraron best.pt. Entrená los modelos o indicá --modelos.")
    for model_path in model_paths:
        if not model_path.is_file():
            parser.error(f"No se encontró el modelo: {model_path}")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CSV_RESULTADOS.parent.mkdir(parents=True, exist_ok=True)
    write_header = not CSV_RESULTADOS.exists()

    with CSV_RESULTADOS.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "fecha_evaluacion",
                "modelo",
                "precision",
                "recall",
                "mAP50",
                "mAP50-95",
            ],
        )
        if write_header:
            writer.writeheader()

        for model_path in model_paths:
            print(f"\nEvaluando en test: {model_path}")
            model = YOLO(str(model_path))
            metrics = model.val(
                data=str(DATASET),
                split="test",
                imgsz=640,
                batch=8,
                device="cpu",
                project=str(RUNS_DIR),
                name=f"test_{model_path.parent.parent.name}",
                exist_ok=False,
            )

            precision = float(metrics.box.mp)
            recall = float(metrics.box.mr)
            map50 = float(metrics.box.map50)
            map5095 = float(metrics.box.map)
            print(
                f"Precision={precision:.4f} | Recall={recall:.4f} | "
                f"mAP50={map50:.4f} | mAP50-95={map5095:.4f}"
            )
            writer.writerow(
                {
                    "fecha_evaluacion": datetime.now().isoformat(timespec="seconds"),
                    "modelo": str(model_path),
                    "precision": precision,
                    "recall": recall,
                    "mAP50": map50,
                    "mAP50-95": map5095,
                }
            )

    print(f"\nComparación guardada en: {CSV_RESULTADOS}")


if __name__ == "__main__":
    main()
