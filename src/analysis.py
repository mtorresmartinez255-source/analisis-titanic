from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET = BASE_DIR / "data" / "train.csv"
OUTPUTS = BASE_DIR / "outputs"

OUTPUTS.mkdir(exist_ok=True)

df = pd.read_csv(DATASET)

print("=" * 60)
print("ANALISIS DE PASAJEROS DEL TITANIC")
print("=" * 60)

print("\n=== DIMENSIONES DEL DATASET ===")
print("Pasajeros:", df.shape[0])
print("Columnas:", df.shape[1])

print("\n=== VARIABLES ===")
for columna in df.columns:
    print("-", columna)

print("\n=== TIPOS DE DATOS ===")
print(df.dtypes)

print("\n=== PRIMEROS CINCO REGISTROS ===")
print(df.head().to_string())

print("\n=== VALORES FALTANTES ===")
print(df.isna().sum())

print("\n=== PORCENTAJE DE VALORES FALTANTES ===")
print((df.isna().mean() * 100).round(2))

print("\n=== REGISTROS DUPLICADOS ===")
print(df.duplicated().sum())

print("\n=== ESTADISTICAS DESCRIPTIVAS ===")
print(df.describe().round(2).to_string())

print("\nExploracion inicial completada correctamente.")
