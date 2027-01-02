# Configuración común de los notebooks del proyecto final (NO₂ en Madrid)
# Se importa con:  from config import ruta_raw, ruta_limpio, zonas, estacion_zona, festivos, umbral_aviso, calidad_no2
# Si cambia algo (una ruta, una estación, un festivo), se cambia solo aquí

from pathlib import Path

import pandas as pd

# ---------- RUTAS ----------
# carpeta "proyecto": la que contiene a "notebooks" (donde está este archivo), así vale en cualquier ordenador
ruta_proyecto = str(Path(__file__).resolve().parent.parent)
ruta_raw = str(Path(ruta_proyecto) / "data" / "raw")           # CSV originales del Ayuntamiento
ruta_limpio = str(Path(ruta_proyecto) / "data" / "processed")     # no2_limpio.csv y meteo_limpio.csv
ruta_soporte = str(Path(ruta_proyecto) / "data" / "support")   # zonas y predicciones para el dashboard

# ---------- ZONAS ----------
# zonas oficiales del protocolo de episodios de NO₂ del Ayuntamiento (código de estación)
zonas = {
    "Centro":   [4, 8, 11, 35, 38, 39, 47, 48, 49, 50],   # interior M-30
    "Sureste":  [36, 40, 54],
    "Noreste":  [16, 27, 57, 59, 60],   # sin la 55: no tiene datos en 2025 (mismas estaciones en train y test)
    "Noroeste": [24, 58],
    "Suroeste": [17, 18, 56]
}

estacion_zona = {e: z for z, lista in zonas.items() for e in lista}   # código de estación → zona

# ---------- FESTIVOS ----------
# festivos de Madrid capital (nacionales, autonómicos y locales)
festivos = pd.to_datetime([
    "2024-01-01", "2024-01-06", "2024-03-28", "2024-03-29", "2024-05-01", "2024-05-02", "2024-05-15",
    "2024-07-25", "2024-08-15", "2024-10-12", "2024-11-01", "2024-11-09", "2024-12-06", "2024-12-25",
    "2025-01-01", "2025-01-06", "2025-04-17", "2025-04-18", "2025-05-01", "2025-05-02", "2025-05-15",
    "2025-07-25", "2025-08-15", "2025-11-01", "2025-11-10", "2025-12-06", "2025-12-08", "2025-12-25"
])

# ---------- CALIDAD DEL AIRE: ÍNDICE EUROPEO (EEA) ----------
# NO₂ horario (µg/m³), alineado con las guías de la OMS de 2021: https://airindex.eea.europa.eu/AQI/index.html
tramos_no2 = [10, 25, 60, 100, 150]                    # límite superior de cada tramo
calidades = ["Buena", "Aceptable", "Moderada", "Mala", "Muy mala", "Extremadamente mala"]

umbral_aviso = 60    # hora mala = calidad "Mala" o peor (más de 60 µg/m³)

def calidad_no2(no2):
    # NO₂ → calidad del aire según el índice europeo
    return pd.cut(no2, bins=[-float("inf")] + tramos_no2 + [float("inf")], labels=calidades)
