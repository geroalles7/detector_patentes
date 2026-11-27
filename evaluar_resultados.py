
import csv
from collections import Counter

patente_correcta = "7772EM-2"

total = 0
correctas = 0
lecturas = Counter()

with open(
    "detecciones.csv",
    "r",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    reader = csv.DictReader(archivo)

    for fila in reader:
        patente = fila["patente"].strip().upper()

        total += 1
        lecturas[patente] += 1

        if patente == patente_correcta:
            correctas += 1

incorrectas = total - correctas

print("Evaluación del sistema")
print("----------------------")
print(f"Total de lecturas: {total}")
print(f"Lecturas correctas: {correctas}")
print(f"Lecturas incorrectas: {incorrectas}")

if total > 0:
    porcentaje = correctas / total * 100
    print(f"Porcentaje exacto: {porcentaje:.2f}%")

print("\nLas 5 lecturas más frecuentes:")
for patente, cantidad in lecturas.most_common(5):
    print(f"{patente!r}: {cantidad} veces")
