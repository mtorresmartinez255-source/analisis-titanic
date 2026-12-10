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

# Limpieza y preprocesamiento
print("\n" + "=" * 60)
print("LIMPIEZA Y PREPROCESAMIENTO")
print("=" * 60)

registros_originales = len(df)

# Eliminar duplicados exactos
duplicados = df.duplicated().sum()
df = df.drop_duplicates().copy()

# Tratamiento de edades faltantes
edades_faltantes = df["Age"].isna().sum()

df["AgeMissing"] = df["Age"].isna()

mediana_edad = df["Age"].median()

df["Age"] = df["Age"].fillna(mediana_edad)

# Tratamiento de cabinas desconocidas
cabinas_faltantes = df["Cabin"].isna().sum()

df["Cabin"] = df["Cabin"].fillna("Unknown")

# Tratamiento del puerto de embarque
embarques_faltantes = df["Embarked"].isna().sum()

puerto_frecuente = df["Embarked"].mode().iloc[0]

df["Embarked"] = df["Embarked"].fillna(
    puerto_frecuente
)

# Normalizacion de variables de texto
df["Sex"] = df["Sex"].str.strip().str.lower()
df["Embarked"] = df["Embarked"].str.strip().str.upper()
df["Name"] = df["Name"].str.strip()
df["Ticket"] = df["Ticket"].str.strip()

# Validacion de los datos
assert df["PassengerId"].is_unique
assert df["Survived"].isin([0, 1]).all()
assert df["Pclass"].isin([1, 2, 3]).all()
assert df["Age"].ge(0).all()
assert df["Fare"].ge(0).all()
assert df["SibSp"].ge(0).all()
assert df["Parch"].ge(0).all()

print("\n=== TRATAMIENTO REALIZADO ===")

print("Duplicados eliminados:", duplicados)
print("Edades completadas:", edades_faltantes)
print("Mediana utilizada:", mediana_edad)
print("Cabinas desconocidas:", cabinas_faltantes)
print("Puertos completados:", embarques_faltantes)
print("Puerto mas frecuente:", puerto_frecuente)

print("\n=== RESULTADOS DE LA LIMPIEZA ===")

print("Registros originales:", registros_originales)
print("Registros finales:", len(df))
print("Registros eliminados:", registros_originales - len(df))
print("Valores faltantes restantes:", df.isna().sum().sum())

print("\n=== VALORES FALTANTES POR VARIABLE ===")
print(df.isna().sum())

df.to_csv(
    OUTPUTS / "titanic_clean.csv",
    index=False
)

print("\nDataset limpio generado correctamente.")

# Creacion de nuevas variables
print("\n" + "=" * 60)
print("NUEVAS VARIABLES")
print("=" * 60)

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 60, float("inf")],
    labels=["Nino", "Joven", "Adulto", "Adulto mayor"],
    right=False
)

df["AgeGroup"] = df["AgeGroup"].cat.add_categories(
    ["Desconocida"]
)

df.loc[df["AgeMissing"], "AgeGroup"] = "Desconocida"

print("\n=== NUEVAS VARIABLES GENERADAS ===")

print(df[[
    "PassengerId",
    "Age",
    "FamilySize",
    "IsAlone",
    "AgeGroup"
]].head(10).to_string())

print("\n=== DISTRIBUCION POR EDAD ===")
print(df["AgeGroup"].value_counts())

print("\n=== PASAJEROS SOLOS Y ACOMPANADOS ===")
print(df["IsAlone"].value_counts())

df.to_csv(
    OUTPUTS / "titanic_processed.csv",
    index=False
)

print("\n" + "=" * 60)
print("ANALISIS ESTADISTICO DEL TITANIC")
print("=" * 60)

# Analisis 1: Supervivencia general
print("\n1. SUPERVIVENCIA GENERAL")

supervivientes = int(df["Survived"].sum())
no_supervivientes = len(df) - supervivientes
tasa_supervivencia = df["Survived"].mean() * 100

print("Supervivientes:", supervivientes)
print("No supervivientes:", no_supervivientes)
print(f"Tasa de supervivencia: {tasa_supervivencia:.2f}%")

# Analisis 2: Supervivencia por sexo
print("\n2. SUPERVIVENCIA POR SEXO")

supervivencia_sexo = df.groupby(
    "Sex"
)["Survived"].mean() * 100

print(supervivencia_sexo.round(2))

# Analisis 3: Supervivencia por clase
print("\n3. SUPERVIVENCIA POR CLASE")

supervivencia_clase = df.groupby(
    "Pclass"
)["Survived"].mean() * 100

print(supervivencia_clase.round(2))

# Analisis 4: Supervivencia por grupo de edad
print("\n4. SUPERVIVENCIA POR GRUPO DE EDAD")

supervivencia_edad = df.groupby(
    "AgeGroup",
    observed=True
)["Survived"].mean() * 100

print(supervivencia_edad.round(2))

# Analisis 5: Supervivencia segun acompanamiento
print("\n5. SUPERVIVENCIA VIAJANDO SOLO O ACOMPANADO")

supervivencia_familia = df.groupby(
    "IsAlone"
)["Survived"].mean() * 100

print("Acompanados:",
      round(supervivencia_familia.loc[0], 2), "%")

print("Solos:",
      round(supervivencia_familia.loc[1], 2), "%")

# Analisis 6: Tarifa y supervivencia
print("\n6. TARIFA PROMEDIO SEGUN SUPERVIVENCIA")

promedio_tarifa = df.groupby(
    "Survived"
)["Fare"].mean()

print("No supervivientes:",
      round(promedio_tarifa.loc[0], 2))

print("Supervivientes:",
      round(promedio_tarifa.loc[1], 2))

print("\nAnalisis estadistico completado correctamente.")

# Visualizaciones
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="darkgrid")

GRAFICAS = OUTPUTS / "graficas"
GRAFICAS.mkdir(exist_ok=True)

def guardar_grafica(nombre):
    plt.tight_layout()
    plt.savefig(GRAFICAS / nombre, dpi=180)
    plt.close()
    print(f"Grafica generada: {nombre}")

def grafica_barras(titulo, etiquetas, valores,
                   nombre, colores, porcentaje=True):

    fig, ax = plt.subplots(figsize=(10, 6))

    barras = ax.bar(
        etiquetas,
        valores,
        color=colores,
        width=0.6
    )

    ax.bar_label(
        barras,
        fmt="%.2f%%" if porcentaje else "%.2f",
        padding=5
    )

    ax.set_title(titulo, fontsize=16, fontweight="bold")

    if porcentaje:
        ax.set_ylabel("Supervivencia (%)")
        ax.set_ylim(0, 100)
    else:
        ax.set_ylabel("Tarifa promedio")
        ax.set_ylim(0, max(valores) * 1.25)

    guardar_grafica(nombre)

print("\n" + "=" * 60)
print("GENERACION DE VISUALIZACIONES")
print("=" * 60)

# Grafica 1: Supervivencia general
plt.figure(figsize=(8, 7))

plt.pie(
    [supervivientes, no_supervivientes],
    labels=["Supervivientes", "No supervivientes"],
    colors=["#0d9488", "#475569"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"edgecolor": "white", "width": 0.45}
)

plt.title(
    "Supervivencia general del Titanic",
    fontsize=16,
    fontweight="bold"
)

guardar_grafica("01_supervivencia_general.png")

# Grafica 2: Supervivencia por sexo
grafica_barras(
    "Supervivencia por sexo",
    ["Mujeres", "Hombres"],
    [
        supervivencia_sexo.loc["female"],
        supervivencia_sexo.loc["male"]
    ],
    "02_supervivencia_sexo.png",
    ["#0d9488", "#334155"]
)

# Grafica 3: Supervivencia por clase
grafica_barras(
    "Supervivencia por clase del pasajero",
    ["Primera", "Segunda", "Tercera"],
    supervivencia_clase.reindex([1, 2, 3]).values,
    "03_supervivencia_clase.png",
    ["#0f766e", "#0891b2", "#64748b"]
)

# Grafica 4: Supervivencia por edad
orden_edades = [
    "Nino", "Joven", "Adulto",
    "Adulto mayor", "Desconocida"
]

grafica_barras(
    "Supervivencia por grupo de edad",
    [
        "Ninos", "Jovenes", "Adultos",
        "Adultos mayores", "Desconocida"
    ],
    supervivencia_edad.reindex(orden_edades).values,
    "04_supervivencia_edad.png",
    ["#0d9488", "#0891b2", "#0369a1",
     "#475569", "#94a3b8"]
)

# Grafica 5: Supervivencia segun grupo familiar
grafica_barras(
    "Supervivencia segun grupo familiar",
    ["Con familiares", "Sin familiares"],
    supervivencia_familia.reindex([0, 1]).values,
    "05_supervivencia_familia.png",
    ["#0d9488", "#475569"]
)

# Grafica 6: Tarifa y supervivencia
grafica_barras(
    "Tarifa promedio segun supervivencia",
    ["No supervivientes", "Supervivientes"],
    promedio_tarifa.reindex([0, 1]).values,
    "06_tarifa_supervivencia.png",
    ["#475569", "#0d9488"],
    porcentaje=False
)

print("\nLas seis visualizaciones fueron generadas.")
