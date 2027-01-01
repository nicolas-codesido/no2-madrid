# Predicción de NO₂ en Madrid

¿Se puede saber qué días habrá mala calidad del aire en cada zona de Madrid? Este proyecto predice el NO₂ hora a hora en las 5 zonas oficiales con datos abiertos, y avisa de los días malos.

**[Ver la app en línea](https://no2-madrid.streamlit.app/)**

[![App de NO₂ en Madrid](docs/app.png)](https://no2-madrid.streamlit.app/)

## Resultados en 2025

- **Detecta el 84 % de los días con mala calidad del aire.**
- **Acierta 7 de cada 10 avisos.** Avisar todos los días solo acertaría el 36 %.
- **Error medio de 6,08 µg/m³**, menos de la mitad que repetir la semana anterior (13,31).

El modelo se evalúa **semana a semana**: cada semana de 2025 se predice entrenando solo con lo anterior (2024 y las semanas de 2025 ya pasadas).

**Herramientas:** Python, pandas, statsmodels, scikit-learn, XGBoost, Plotly y Streamlit.

Trabajo final de Data Analytics (Neoland), diciembre de 2026.

## Limitaciones

- **Usa la meteorología medida, no la prevista.** Para avisar con antelación habría que usar la previsión del tiempo, y el error sería mayor.
- **Se queda corto en los picos.** Por eso el umbral del aviso está por debajo de 60 µg/m³, a cambio de más falsas alarmas.
- **La meteorología es una media de toda la ciudad**, no de cada zona.

<br>

## Datos

| Archivo | Contenido | Años |
|---|---|---|
| `aire_madrid_AAAA.csv` | Calidad del aire por estación, día y hora (H01–H24, validación V01–V24). Se usa MAGNITUD 8 = NO₂ | 2019–2025 |
| `meteo_madrid_AAAA.csv` | Meteorología horaria: 81 viento, 83 temperatura, 86 humedad, 87 presión, 89 precipitación | 2024–2025 |

- `data/limpio`: `no2_limpio.csv` (NO₂ por estación y hora) y `meteo_limpio.csv` (meteo media de Madrid por hora)
- `data/soporte`: `zonas.geojson` (contorno de las 5 zonas) y `prediccion_2025.csv` 
- La estación 55 (Noreste) no tiene datos en 2025: se quita en la limpieza (`01_limpieza_no2`)
- Presión: cada estación está a una altura distinta y mide un nivel distinto (de 939 a 950 hPa de media). Si falta una, la media de Madrid salta sin que cambie el tiempo → a cada estación se le quita su diferencia con la media (calculada solo con 2024)

Datos abiertos del Ayuntamiento de Madrid

<br>


## App

Streamlit (`app/app.py`). Lee `no2_limpio.csv`, `meteo_limpio.csv`, `prediccion_2025.csv` y `zonas.geojson`.

| Pestaña | Qué muestra |
|---|---|
| Previsión  | Zona, semana, día y hora de 2025: mapa con la calidad prevista, aviso del día, recomendación, NO₂ previsto y real, y el día hora a hora con el umbral del aviso |
| Confinamiento | Caída del NO₂ en 2020 frente a 2019: cifras, serie por fases y horas malas (estas dos se calculan solo en la app) |
| Análisis | Error medio, días malos avisados y avisos que aciertan en 2025. Previsto frente a real en una semana (días con aviso sombreados), qué pasa si se quita un dato y el aviso por días |
| Simulador | Eliges zona, época, tipo de día, hora, viento y tipo de clima y da el NO₂ simulado, su calidad y si pasa el umbral|

'¿Qué pasa si quitamos un dato?' entrena XGBoost en la app con el NO₂ medio de Madrid (media de todas las estaciones): aprende con 2024 y predice 2025 de una vez, no semana a semana, con y sin cada grupo de variables.

El simulador entrena en la app un XGBoost, pero una sola vez con todo 2024 y 2025. Cada opción se traduce a valores típicos de los datos: la época da el mes del medio y su humedad mediana; el tipo de tiempo, la presión y su cambio en 24 h (anticiclón y borrasca = el 10 % de horas con la presión más alta y más baja de esa época) y pone el viento en su valor típico (0,5 / 1 / 1,7 m/s).

<br>

## Ejecutar en local

```bash
git clone https://github.com/nicolas-codesido/no2-madrid.git
cd no2-madrid
pip install -r requirements.txt
streamlit run app/app.py
```

<br>

## Método

- **Zonas:** las 5 del protocolo de episodios de NO₂ del Ayuntamiento. El NO₂ de cada zona es la media de sus estaciones
- **Temperatura y humedad:** el modelo usa la humedad y no la temperatura, porque están muy relacionadas entre sí (Spearman −0,78 en el EDA)
- **Sin mirar 2025:** EDA, regresión lineal, elección del modelo y umbrales se deciden solo con 2024
- **Regresión lineal (OLS):** para entender qué influye. Errores HAC (Newey-West) porque las horas seguidas no son independientes; VIF < 3. No se valida: con el mes como categoría no puede predecir un mes que no ha visto. Se compara su error en 2025: MAE 8,09 frente a 6,08 del XGBoost
- **XGBoost:** para predecir, con profundidad 4 y 100 árboles. Se valida en las 39 semanas de abril a diciembre de 2024, cada una entrenando solo con lo anterior
- **Métricas:** MAE y RMSE para el NO₂ (por hora); Recall, Precision, F1 y AUC para el aviso (por día)
- **Aviso por día:** la previsión es por hora, pero se avisa por día y zona. Alguna hora con NO₂ real > 60
- **Umbral:** se elige en las 39 semanas de abril a diciembre de 2024: el que avisa de al menos el 80 % de los días malos con menos falsas alarmas. Centro 49, Sureste 52, Noreste 45, Suroeste 57 (por debajo de 60 porque el modelo se queda corto en los picos)

<br>

## Resultados por zona (test 2025)

Métricas del `05_modelo`: todo 2025 predicho semana a semana.

| Zona | MAE | RMSE | R² test | Recall | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Centro | 6,10 | 8,69 | 0,73 | 0,84 | 0,67 | 0,74 | 0,91 |
| Sureste | 6,77 | 9,66 | 0,76 | 0,88 | 0,74 | 0,80 | 0,93 |
| Noreste | 6,18 | 8,95 | 0,72 | 0,85 | 0,59 | 0,69 | 0,91 |
| Noroeste | 4,61 | 6,56 | 0,61 | — | — | — | — |
| Suroeste | 6,74 | 9,36 | 0,77 | 0,81 | 0,80 | 0,80 | 0,91 |
| **Todas · XGBoost** | **6,08** | **8,71** | — | **0,84** | **0,70** | **0,77** | **0,92** |

<br>

## Métricas

|  | Qué es | Buen valor |
|---|---|---|
| **MAE** | Error medio de la previsión, en µg/m³ | < 13,31 |
| **RMSE** | Como el MAE, pero castiga más los errores grandes | Siempre ≥ MAE: cuanto más cerca, menos errores grandes |
| **R²** | % de la variación del NO₂ que explica el modelo | > 0,7 |
| **Recall** | De los días malos reales, cuántos avisó | > 0,80 |
| **Precision** | De los avisos, cuántos eran días malos | > 0,36 |
| **F1** | Equilibrio entre Recall y Precision | > 0,7 |
| **AUC** | Capacidad de separar días malos de buenos | > 0,9 excelente · > 0,8 bueno · 0,5 = azar |

- **MAE 6,08 µg/m³:** es menos que la OLS (8,09) y que repetir la semana anterior (13,31). Con un NO₂ medio de 20–30 µg/m³, basta para saber en qué tramo de calidad estará el aire
- **RMSE 8,71:** los errores grandes se concentran en los picos, que es donde el modelo se queda corto. Por eso los umbrales del aviso están por debajo de 60
- **R² test 0,61–0,77:** el Noroeste tiene el R² más bajo pero el menor MAE, porque su NO₂ es bajo y varía poco
- **Recall 0,84:** de los 521 días malos de 2025 en las 4 zonas con aviso (cada zona cuenta por separado), el modelo avisó de 439 y se escaparon 82. Es la métrica prioritaria
- **Precision 0,70:** avisar todos los días solo acertaría el 36 %

<br>

## Evaluación de intervalos de predicción

Evalué un sistema alternativo de avisos mediante regresión cuantílica con XGBoost. Las bandas P10–P90 alcanzaron una cobertura horaria del 79,9 %, frente al 80 % esperado.

Sin embargo, a igualdad de recall, utilizar el límite superior como criterio de aviso generó entre un 31 % y un 33 % más de falsas alarmas en los dos escenarios retrospectivos evaluados. La validación temporal también favoreció al modelo puntual en precisión y F1, por lo que mantuve el sistema de umbrales por zona.

<br>

## Niveles de referencia: índice europeo (EEA)

NO₂ horario (µg/m³)

| NO₂ | Calidad del aire |
|---|---|
| 0 – 10 | Buena |
| 11 – 25 | Aceptable |
| 26 – 60 | Moderada |
| 61 – 100 | Mala |
| 101 – 150 | Muy mala |
| > 150 | Extremadamente mala |
