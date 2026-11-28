
from pathlib import Path
from ultralytics import YOLO
import argparse
import time

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "runs" / "detect" / "yolov8s" / "weights" / "best.pt"
OUTPUT_DIR = BASE_DIR / "runs" / "tests_yolov8s"


def main():
    parser = argparse.ArgumentParser(
        description="Prueba del detector de patentes YOLOv8s"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Ruta del video que se desea procesar"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Umbral de confianza"
    )

    args = parser.parse_args()

    video_path = Path(args.video)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No existe el modelo: {MODEL_PATH}")

    if not video_path.exists():
        raise FileNotFoundError(f"No existe el video: {video_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    print(f"Modelo: {MODEL_PATH}")
    print(f"Video: {video_path}")
    print(f"Confianza mínima: {args.conf}")

    # Inicializar contadores
    total_frames = 0
    frames_with_detection = 0
    total_detections = 0
    total_inference_time = 0

    # Medir tiempo total de procesamiento
    start_time = time.perf_counter()

    results = model.predict(
        source=str(video_path),
        conf=args.conf,
        stream=True,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(OUTPUT_DIR),
        name=video_path.stem,
        exist_ok=True,
        verbose=False
    )

    for result in results:
        total_frames += 1

        detections = len(result.boxes)

        if detections > 0:
            frames_with_detection += 1

        total_detections += detections

        # Tiempo de inferencia del modelo (milisegundos a segundos)
        total_inference_time += result.speed["inference"] / 1000

    end_time = time.perf_counter()

    # Calcular tiempos
    total_processing_time = end_time - start_time

    average_inference_time = (
        total_inference_time / total_frames
        if total_frames > 0 else 0
    )

    average_processing_time = (
        total_processing_time / total_frames
        if total_frames > 0 else 0
    )

    fps = (
        total_frames / total_processing_time
        if total_processing_time > 0 else 0
    )

    # Mostrar resultados
    print("\n--- RESULTADOS ---")

    print(f"Fotogramas procesados: {total_frames}")
    print(f"Fotogramas con detecciones: {frames_with_detection}")
    print(f"Total de detecciones: {total_detections}")

    if total_frames > 0:
        porcentaje = frames_with_detection / total_frames * 100
        print(f"Porcentaje de frames con detección: {porcentaje:.2f}%")

    print("\n--- RENDIMIENTO ---")

    print(f"Tiempo total de procesamiento: {total_processing_time:.2f} segundos")
    print(f"Tiempo total de inferencia: {total_inference_time:.2f} segundos")
    print(
        f"Tiempo promedio de inferencia por frame: "
        f"{average_inference_time * 1000:.2f} ms"
    )
    print(
        f"Tiempo promedio total por frame: "
        f"{average_processing_time * 1000:.2f} ms"
    )
    print(f"FPS aproximados: {fps:.2f}")

    print(f"\nResultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
