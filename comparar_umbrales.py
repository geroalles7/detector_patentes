
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "yolov8n" / "weights" / "best.pt"
)

VIDEO_PATH = BASE_DIR / "videos" / "video_2.mp4"

OUTPUT_DIR = BASE_DIR / "runs" / "comparacion_umbrales"

# Umbrales que vamos a comparar
UMBRALES = [0.25, 0.40, 0.60]


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No existe el modelo: {MODEL_PATH}")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"No existe el video: {VIDEO_PATH}")

    model = YOLO(str(MODEL_PATH))

    resultados = []

    for umbral in UMBRALES:

        nombre = f"conf_{int(umbral * 100)}"

        print("\n" + "=" * 45)
        print(f"PROBANDO CONFIANZA: {umbral}")
        print("=" * 45)

        frames = 0
        frames_detectados = 0
        detecciones_totales = 0
        confianzas = []

        predictions = model.predict(
            source=str(VIDEO_PATH),
            conf=umbral,
            stream=True,
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(OUTPUT_DIR),
            name=nombre,
            exist_ok=True,
            verbose=False
        )

        for result in predictions:

            frames += 1

            cantidad = len(result.boxes)

            if cantidad > 0:
                frames_detectados += 1

            detecciones_totales += cantidad

            for box in result.boxes:
                confianzas.append(float(box.conf[0]))

        porcentaje = (
            frames_detectados / frames * 100
            if frames > 0 else 0
        )

        confianza_media = (
            sum(confianzas) / len(confianzas)
            if confianzas else 0
        )

        resultados.append({
            "umbral": umbral,
            "frames": frames,
            "frames_detectados": frames_detectados,
            "detecciones": detecciones_totales,
            "porcentaje": porcentaje,
            "confianza_media": confianza_media
        })

        print(f"Fotogramas procesados: {frames}")
        print(f"Fotogramas con detecciones: {frames_detectados}")
        print(f"Detecciones totales: {detecciones_totales}")
        print(f"Porcentaje de detección: {porcentaje:.2f}%")
        print(f"Confianza media: {confianza_media:.4f}")
        print(f"Video guardado en: {OUTPUT_DIR / nombre}")

    print("\n\n========== COMPARACIÓN FINAL ==========")

    print(
        f"{'Umbral':<12}"
        f"{'Frames detectados':<22}"
        f"{'Detecciones':<16}"
        f"{'Porcentaje':<14}"
    )

    for r in resultados:
        print(
            f"{r['umbral']:<12}"
            f"{r['frames_detectados']:<22}"
            f"{r['detecciones']:<16}"
            f"{r['porcentaje']:.2f}%"
        )

    print("\nExperimento finalizado.")


if __name__ == "__main__":
    main()
