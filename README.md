# Análisis de pasajeros del Titanic

Proyecto de la asignatura Big Data.

## Objetivo

Analizar las características de los pasajeros del Titanic
e identificar patrones relacionados con la supervivencia.

## Dataset

Titanic - Machine Learning from Disaster.

Fuente:
https://www.kaggle.com/c/titanic/data

Se utiliza el archivo train.csv.

## Alcance

- Exploración de datos.
- Limpieza y preprocesamiento.
- Creación de nuevas variables.
- Análisis estadístico.
- Visualización de resultados.

No se utilizan modelos de Machine Learning.

## Ejecución

    python src/analysis.py

## Limpieza y preprocesamiento

El dataset presenta valores faltantes principalmente en las
variables Age, Cabin y Embarked.

### Tratamiento de valores faltantes

- Age: se sustituyen las edades faltantes por la mediana.
  Se conserva una variable llamada AgeMissing para identificar
  las edades estimadas.
- Cabin: los valores faltantes se clasifican como Unknown,
  evitando inventar números de cabina.
- Embarked: los valores faltantes se sustituyen por el puerto
  de embarque más frecuente.
- Duplicados: se identifican y eliminan las filas idénticas
  cuando existen.

También se normalizan las variables de texto y se valida que
las edades, tarifas, clases y valores de supervivencia sean
válidos.

El archivo original no se modifica.

### Limitaciones

Las edades estimadas no representan las edades reales de
los pasajeros. La sustitución puede afectar las estadísticas
relacionadas con la distribución de edades.
