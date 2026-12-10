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

## Nuevas variables

### FamilySize

Representa el tamaño del grupo familiar del pasajero.

FamilySize = SibSp + Parch + 1

### IsAlone

Identifica si el pasajero viajaba solo.

- 1: viajaba solo.
- 0: viajaba acompañado por familiares.

### AgeGroup

Clasifica a los pasajeros en grupos de edad:

- Niño: menor de 12 años.
- Joven: desde 12 hasta menos de 18 años.
- Adulto: desde 18 hasta menos de 60 años.
- Adulto mayor: 60 años o más.
- Desconocida: edad originalmente faltante.

Las edades estimadas no se consideran edades reales
para la clasificación por grupos.

## Análisis realizados

1. Porcentaje general de supervivencia.
2. Supervivencia según el sexo.
3. Supervivencia según la clase del pasajero.
4. Supervivencia según el grupo de edad.
5. Supervivencia viajando solo o acompañado por familiares.
6. Comparación de tarifas según la supervivencia.

Los resultados describen asociaciones estadísticas
y no necesariamente relaciones de causa y efecto.

## Visualizaciones

El proyecto genera seis gráficas:

1. Supervivencia general de los pasajeros.
2. Supervivencia según el sexo.
3. Supervivencia según la clase del pasajero.
4. Supervivencia por grupo de edad.
5. Supervivencia según el grupo familiar.
6. Tarifa promedio según la supervivencia.

Las gráficas se generan automáticamente en formato PNG
dentro del directorio outputs/graficas/.

La variable IsAlone identifica la ausencia de familiares
registrados en el dataset, pero no necesariamente significa
que el pasajero viajaba sin amigos u otros acompañantes.

## Requisitos

- Python 3.14.
- Git.
- Dependencias incluidas en requirements.txt.

## Instalación

    git clone https://github.com/mtorresmartinez255-source/analisis-titanic.git
    cd analisis-titanic
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Obtención del dataset

Descargar el archivo train.csv desde la fuente oficial:

https://www.kaggle.com/competitions/titanic/data

Es necesario aceptar las reglas de Kaggle para acceder al dataset.

Colocar el archivo descargado en data/train.csv.

El dataset original y los CSV procesados no se incluyen
en GitHub debido a que no se ha confirmado su permiso
de redistribución.

## Ejecución

    python src/analysis.py

## Resultados

| Indicador | Resultado |
| --- | ---: |
| Pasajeros analizados | 891 |
| Edades completadas | 177 |
| Cabinas desconocidas | 687 |
| Puertos completados | 2 |
| Supervivencia en primera clase | 62.96% |
| Supervivencia en segunda clase | 47.28% |
| Supervivencia en tercera clase | 24.24% |
| Supervivencia de niños | 57.35% |
| Supervivencia de jóvenes | 48.89% |
| Supervivencia de adultos | 38.61% |
| Supervivencia de adultos mayores | 26.92% |
| Supervivencia con familiares | 50.56% |
| Supervivencia sin familiares registrados | 30.35% |
| Tarifa promedio de supervivientes | 48.40 |
| Tarifa promedio de no supervivientes | 22.12 |

## Conclusiones

El análisis permitió identificar diferencias importantes
en la supervivencia de los pasajeros del Titanic.

Los pasajeros de primera clase presentaron un porcentaje
de supervivencia superior al de segunda y tercera clase.

Entre los grupos con edad conocida, los niños presentaron
el mayor porcentaje de supervivencia.

Los pasajeros con familiares registrados tuvieron un
porcentaje de supervivencia mayor que aquellos sin
familiares registrados.

También se observó que los supervivientes habían pagado,
en promedio, tarifas más altas.

Estas diferencias permiten identificar patrones, pero no
demuestran relaciones directas de causa y efecto.

El preprocesamiento permitió conservar los 891 registros
sin eliminar pasajeros por falta de información.

## Archivos generados

- outputs/titanic_clean.csv
- outputs/titanic_processed.csv
- outputs/graficas/01_supervivencia_general.png
- outputs/graficas/02_supervivencia_sexo.png
- outputs/graficas/03_supervivencia_clase.png
- outputs/graficas/04_supervivencia_edad.png
- outputs/graficas/05_supervivencia_familia.png
- outputs/graficas/06_tarifa_supervivencia.png

## Herramientas utilizadas

Python, Pandas, Matplotlib, Seaborn, Git y GitHub.

## Verificación del dataset

Para comprobar la integridad del archivo descargado,
ejecutar desde la carpeta principal:

    sha256sum -c data/SHA256SUMS

El resultado debe indicar que el archivo es correcto.
