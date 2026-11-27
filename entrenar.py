import argparse
from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "datasets" / "license_plate_recognition" / "data.yaml"
RUNS_DIR = BASE_DIR / "runs" / "detect"

CONFIGURACIONES = [
    ("yolov8n", "yolov8n.pt"),
    ("yolov8s", "yolov8s.pt"),
]


def main():
    parser = argparse.ArgumentParser(
        description="Entrena YOLOv8n y YOLOv8s para detectar patentes."
    )
    parser.parse_args()

    if not DATASET.is_file():
        raise FileNotFoundError(f"No se encontró la configuración del dataset: {DATASET}")

    for nombre, modelo_inicial in CONFIGURACIONES:
        print(f"\nEntrenando {nombre} durante 1 épocas en CPU...")
        model = YOLO(modelo_inicial)
        model.train(
            data=str(DATASET),
            epochs=1,
            imgsz=640,
            batch=8,
            device="cpu",
            seed=42,
            project=str(RUNS_DIR),
            name=nombre,
            exist_ok=False,
        )
        print(f"Entrenamiento finalizado. Resultados: {model.trainer.save_dir}")
        for metric_name in (
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        ):
            value = model.trainer.metrics.get(metric_name)
            if value is not None:
                print(f"{metric_name}: {value:.4f}")

    print("\nFinalizaron las dos configuraciones YOLOv8.")


if __name__ == "__main__":
    main()
