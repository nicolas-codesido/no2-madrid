# Predicción de NO₂ en Madrid

¿En qué zonas de Madrid se superan los 60 µg/m³ de NO₂ y qué días ocurre? Evalué predicciones horarias de 2025 en las cinco zonas oficiales de la ciudad.

**[Explorar el mapa y el simulador](https://no2-madrid.streamlit.app/)**

[![Mapa de NO₂ en Madrid](docs/app.png)](https://no2-madrid.streamlit.app/)

## Resultados de 2025

- **6,08 µg/m³ de error absoluto medio** con XGBoost, frente a 8,09 con regresión lineal y 13,31 al repetir la semana anterior.
- **439 de 521 episodios detectados (84 %)**. Cada día cuenta una vez por zona si alguna hora supera los 60 µg/m³.
- **7 de cada 10 avisos acertaron**. Avisar todos los días habría acertado el 36 %.

El error horario incluye las cinco zonas. Las métricas de avisos solo incluyen las cuatro con umbral definido. El Noroeste tiene previsiones horarias y queda fuera de los avisos.

**Alcance de la evaluación.** Utilicé meteorología observada y promediada para toda la ciudad. Para emitir avisos anticipados habría que usar previsiones meteorológicas, lo que podría aumentar el error. La aplicación permite explorar 2025.

## Cómo se evaluó el modelo

Usé 2024 para seleccionar las variables y ajustar los umbrales. En las 39 semanas de validación de abril a diciembre busqué detectar al menos el 80 % de los días con superaciones y minimizar las falsas alarmas. Como el modelo tiende a subestimar los picos, los umbrales de aviso quedaron por debajo de 60 µg/m³.

En 2025 repetí el entrenamiento cada semana con los datos anteriores a esa semana. El [notebook del modelo](notebooks/04_modelo.ipynb) recoge la validación y las métricas.

| Zona | MAE | RMSE | R² test | Recall | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Centro | 6,10 | 8,69 | 0,73 | 0,84 | 0,67 | 0,74 | 0,91 |
| Sureste | 6,77 | 9,66 | 0,76 | 0,88 | 0,74 | 0,80 | 0,93 |
| Noreste | 6,18 | 8,95 | 0,72 | 0,85 | 0,59 | 0,69 | 0,91 |
| Noroeste | 4,61 | 6,56 | 0,61 | — | — | — | — |
| Suroeste | 6,74 | 9,36 | 0,77 | 0,81 | 0,80 | 0,80 | 0,91 |
| **Todas · XGBoost** | **6,08** | **8,71** | — | **0,84** | **0,70** | **0,77** | **0,92** |

## Qué puedes explorar

- **Previsión por zona.** Compara el NO₂ previsto y medido por hora en el mapa y en la gráfica del día.
- **Análisis.** Revisa los avisos y el error semanal. Para medir qué aporta cada grupo de variables, la app entrena con 2024 y predice el promedio de Madrid para todo 2025 de una vez.
- **Simulador.** Cambia la zona, la hora, el viento y el tipo de tiempo. El modelo usa 2024 y 2025 completos y ofrece escenarios orientativos.
- **Confinamiento.** Compara las mismas fechas de 2019 y 2020 por fases y consulta los niveles de contaminación de otros años en el [análisis exploratorio](notebooks/03_eda.ipynb).

## Ejecutar en local

```bash
git clone https://github.com/nicolas-codesido/no2-madrid.git
cd no2-madrid
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

El repositorio incluye los [datos limpios](data/processed/), las [predicciones](data/support/prediccion_2025.csv) y los [límites de las zonas](data/support/zonas.geojson). La [interfaz](app/app.py) y los [cálculos](app/datos.py) se mantienen por separado.

## Datos y fuentes

- [Ayuntamiento de Madrid](https://datos.madrid.es). NO₂ horario por estación de 2019 a 2025 y meteorología de 2024 a 2025.
- Para reproducir la limpieza, sigue las [instrucciones de descarga](data/raw/README.md) y ejecuta los notebooks de [NO₂](notebooks/01_limpieza_no2.ipynb) y [meteorología](notebooks/02_limpieza_meteo.ipynb). La corrección de presión entre estaciones se calculó solo con 2024.
- [Índice europeo de calidad del aire](https://airindex.eea.europa.eu/AQI/index.html) para interpretar los niveles horarios de NO₂.

Proyecto final de Data Analytics en Neoland, diciembre de 2026.
