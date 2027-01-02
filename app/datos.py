"""Datos y modelos de la aplicación de NO₂ en Madrid."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

from config import (
    calidades, calidad_no2, estacion_zona, festivos, ruta_limpio, ruta_soporte, umbral_aviso,
)

# nombre de cada zona en zonas.geojson → nombre usado en los notebooks
zona_geojson = {
    "Interior de la M-30": "Centro",
    "Sureste": "Sureste",
    "Noreste": "Noreste",
    "Noroeste": "Noroeste",
    "Suroeste": "Suroeste",
}


# en la app no se muestra "Extremadamente mala" (más de 150): en 2025 no aparece nunca; si un valor pasara de 150,
# se ve como "Muy mala"
calidades_app = [c for c in calidades if c != "Extremadamente mala"]

@st.cache_data
def cargar_prediccion():
    # predicción 2025 del XGBoost (notebook 04): NO₂ real y previsto, aviso del día y calidad por zona y hora
    pred = pd.read_csv(Path(ruta_soporte) / "prediccion_2025.csv", parse_dates=["fecha_hora"])
    # semana como en el notebook 04: la 1 va del 1 de enero (miércoles) al domingo 5, y después de lunes a domingo (53 semanas)
    lunes_previo = pd.Timestamp("2024-12-30")   # lunes de la semana del 1 de enero
    pred["semana"] = (pred["fecha_hora"] - lunes_previo).dt.days // 7 + 1
    pred["dia"] = pred["fecha_hora"].dt.date
    pred["hora"] = pred["fecha_hora"].dt.hour
    # calidad como categoría ordenada (Buena < Aceptable < ... ) para ordenar y colorear bien
    for col in ["calidad_prevista", "calidad_real"]:
        pred[col] = pd.Categorical(pred[col].replace("Extremadamente mala", "Muy mala"), categories=calidades_app, ordered=True)
    return pred


@st.cache_data
def cargar_zonas():
    # contorno de las 5 zonas; se añade a cada una el nombre de los notebooks
    with open(Path(ruta_soporte) / "zonas.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    for zona in geo["features"]:
        zona["properties"]["zona"] = zona_geojson[zona["properties"]["DES_ZONA"]]
    return geo


@st.cache_data
def cargar_no2():
    # NO₂ por hora para la pestaña del confinamiento (2019–2025):
    # - de Madrid: media de todas las estaciones (como en la sección 7 del análisis exploratorio)
    # - de cada zona: media de sus estaciones (como el notebook 04), para la calidad del aire
    no2 = pd.read_csv(Path(ruta_limpio) / "no2_limpio.csv", parse_dates=["fecha_hora"])
    no2_madrid = no2.groupby("fecha_hora")["no2"].mean()
    no2_zonas = (no2.assign(zona=no2["ESTACION"].map(estacion_zona)).dropna(subset=["zona"])
                 .groupby(["fecha_hora", "zona"])["no2"].mean().reset_index())
    return no2_madrid, no2_zonas


@st.cache_data
def calcular_confinamiento(no2_madrid, no2_zonas):
    # serie diaria con media móvil de 7 días (suaviza los fines de semana); 2019 se mueve a las fechas de 2020
    diario = no2_madrid.resample("D").mean().rolling(7).mean()
    d2019 = diario[diario.index.year == 2019]
    d2019.index = d2019.index + pd.DateOffset(years=1)
    serie = pd.DataFrame({"2019": d2019, "2020": diario[diario.index.year == 2020]})

    # media del confinamiento estricto (15/03 al 03/05) en cada año
    estricto = pd.Series({a: no2_madrid.loc[f"{a}-03-15":f"{a}-05-03 23:00"].mean() for a in range(2019, 2024)})

    # caída de cada fase de 2020 frente a las mismas fechas de 2019
    fases = pd.DataFrame(
        [("Antes", "01-01", "03-14"), ("Confinamiento estricto", "03-15", "05-03"),
         ("Desescalada", "05-04", "06-20"), ("Nueva normalidad", "06-21", "07-31")],
        columns=["fase", "inicio", "fin"])
    fases["cambio"] = [
        (no2_madrid.loc[f"2020-{i}":f"2020-{f} 23:00"].mean() - no2_madrid.loc[f"2019-{i}":f"2019-{f} 23:00"].mean())
        / no2_madrid.loc[f"2019-{i}":f"2019-{f} 23:00"].mean()
        for i, f in zip(fases["inicio"], fases["fin"])]

    # calidad del aire (índice europeo) en esas fechas: % de horas de cada calidad, sumando las 5 zonas
    calidad = {}
    for a in [2019, 2020]:
        ventana = no2_zonas[no2_zonas["fecha_hora"].between(f"{a}-03-15", f"{a}-05-03 23:00")]
        calidad[a] = calidad_no2(ventana["no2"]).value_counts().reindex(calidades)
    calidad = pd.DataFrame(calidad).T                     # filas: año · columnas: calidad (nº de horas)
    calidad["Muy mala"] += calidad.pop("Extremadamente mala")   # más de 150 cuenta como "Muy mala" (calidades_app)
    return serie, estricto, calidad, fases


@st.cache_data
def cargar_meteo():
    # meteo media de Madrid por hora (2024–2025), la misma que usa el modelo del notebook 04
    return pd.read_csv(Path(ruta_limpio) / "meteo_limpio.csv", parse_dates=["fecha_hora"], index_col="fecha_hora")


# datos que usa el modelo, en palabras sencillas → columnas del XGBoost (notebook 04)
# (época del año, humedad y presión van juntas: por separado se solapan y apenas cambian el error; en una semana el mes no cambia)
grupos_datos = {"Viento": ["viento_vel", "viento_12h"], "Hora del día": ["hora"],
                "Día y festivos": ["dia_semana", "festivo"],
                "Época, humedad y presión": ["mes", "humedad", "presion", "presion_dif24"]}


VARIABLES = [
    "hora", "dia_semana", "mes", "festivo", "viento_vel",
    "presion", "presion_dif24", "viento_12h", "humedad",
]


def _datos_modelo(no2, meteo):
    """Alinea calendario y meteorología con las horas de la serie elegida."""
    meteo_h = meteo[["viento_vel", "presion", "humedad"]].asfreq("h").ffill()
    meteo_h["presion_dif24"] = meteo_h["presion"] - meteo_h["presion"].shift(24)
    meteo_h["viento_12h"] = meteo_h["viento_vel"].shift(1).rolling(12).mean()
    f = no2.index
    datos = pd.DataFrame({"hora": f.hour, "dia_semana": f.dayofweek, "mes": f.month,
                          "festivo": f.normalize().isin(festivos).astype(int)}, index=f).join(meteo_h)
    datos["no2"] = no2
    return datos.dropna()


def _entrenar(datos, columnas):
    modelo = XGBRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
    )
    return modelo.fit(datos[columnas], datos["no2"])


@st.cache_data
def calcular_sin_datos(no2_madrid, meteo, grupos):
    """Mide el efecto de omitir cada grupo al predecir 2025 con datos de 2024."""
    datos = _datos_modelo(no2_madrid.loc["2024":"2025"], meteo)
    train, test = datos.loc["2024"], datos.loc["2025"]

    def prever(columnas):
        modelo = _entrenar(train, columnas)
        return modelo.predict(test[columnas]).clip(0)

    previsiones = pd.DataFrame({"Real": test["no2"], "Con todos los datos": prever(VARIABLES)}, index=test.index)
    for nombre, quitar in grupos.items():
        previsiones[nombre] = prever([v for v in VARIABLES if v not in quitar])
    return previsiones


def por_dia(datos):
    # de horas a días, como en el notebook 04: un día es malo si tiene alguna hora de más de 60
    return (datos.assign(mala=datos["no2_real"] > umbral_aviso)
            .groupby(["zona", "dia"]).agg(malo=("mala", "any"), horas_malas=("mala", "sum"), aviso=("aviso_dia", "max")))


def metricas(datos, avisa):
    # métricas del test, como en el notebook 04: error del NO₂ (por hora) y, si la zona avisa, calidad del aviso (por día)
    real, previsto = datos["no2_real"], datos["no2_previsto"]
    error = real - previsto
    fila = {"MAE": error.abs().mean(),                                  # error medio en µg/m³
            "RMSE": (error ** 2).mean() ** 0.5}                         # castiga más los errores grandes (los picos)
    if avisa:
        dias = por_dia(datos)
        malo, aviso = dias["malo"], dias["aviso"] == 1                  # día malo de verdad / el modelo avisa ese día
        tp = (malo & aviso).sum()
        fila["Recall"] = tp / malo.sum() if malo.sum() else float("nan")       # de los días malos, cuántos se avisan
        fila["Precision"] = tp / aviso.sum() if aviso.sum() else float("nan")   # de los avisos, cuántos aciertan
        fila["Horas malas cubiertas"] = (dias.loc[aviso, "horas_malas"].sum() / dias["horas_malas"].sum()
                                         if dias["horas_malas"].sum() else float("nan"))   # horas malas dentro de un día avisado
        fila["% días malos"] = malo.mean()                              # referencia: lo que acertaría avisar todos los días
    return fila


@st.cache_resource
def sim_modelo(zona, _no2_zonas, _meteo):
    # XGBoost de la zona con los mismos parámetros y variables que el notebook 04, pero entrenado una sola vez
    # con todo 2024 y 2025 (no semana a semana): por eso es orientativo. Se entrena al elegir la zona y se guarda
    serie = (_no2_zonas[_no2_zonas["zona"] == zona].set_index("fecha_hora")["no2"]
             .asfreq("h").ffill().loc["2024":"2025"])
    return _entrenar(_datos_modelo(serie, _meteo), VARIABLES)


def sim_prever(modelo, filas):
    # filas: lista de dicts con las 9 variables → NO₂ simulado de cada una (sin negativos)
    return [max(float(v), 0.0) for v in modelo.predict(pd.DataFrame(filas)[VARIABLES])]


# opciones sencillas del simulador → valores que necesita el modelo
sim_epocas = {"Invierno": (1, [12, 1, 2]), "Primavera": (4, [3, 4, 5]),        # época → (mes que usa el modelo, meses de la época)
              "Verano": (7, [6, 7, 8]), "Otoño": (10, [9, 10, 11])}
sim_tipos_dia = {"Laborable": (1, 0), "Fin de semana": (6, 0), "Festivo": (1, 1)}   # → (día de la semana, festivo): martes, domingo, martes festivo
sim_tiempos = {"Anticiclón": 0.5, "Normal": 1.0, "Borrasca": 1.7}   # tipo de tiempo → viento típico (m/s): el anticiclón trae calma



@st.cache_data
def sim_tiempo_tipico(_meteo):
    # valores típicos de cada época en los datos de 2024–2025: humedad, y presión y cambio de presión de cada tipo de tiempo
    # (anticiclón = el 10 % de horas con la presión más alta de esa época; borrasca = el 10 % más baja)
    m = _meteo[["presion", "humedad"]].asfreq("h").ffill()
    m["presion_dif24"] = m["presion"] - m["presion"].shift(24)
    tipicos = {}
    for epoca, (_, meses_e) in sim_epocas.items():
        e = m[m.index.month.isin(meses_e)]
        alta, baja = e["presion"] >= e["presion"].quantile(0.9), e["presion"] <= e["presion"].quantile(0.1)
        tipicos[epoca] = {"humedad": e["humedad"].median(),
                          "Anticiclón": (e.loc[alta, "presion"].median(), e.loc[alta, "presion_dif24"].median()),
                          "Normal": (e["presion"].median(), e["presion_dif24"].median()),
                          "Borrasca": (e.loc[baja, "presion"].median(), e.loc[baja, "presion_dif24"].median())}
    return tipicos


@st.cache_data
def sim_extremos(zona, _modelo, _tipicos):
    # NO₂ simulado de todas las combinaciones de la zona (viento de 0,5 en 0,5 m/s) → la peor y la mejor
    filas = [{"epoca": epoca, "tipo_dia": tipo_dia, "tiempo": tiempo, "hora": hora, "dia_semana": dia, "mes": mes,
              "festivo": festivo, "viento_vel": v, "viento_12h": v, "presion": _tipicos[epoca][tiempo][0],
              "presion_dif24": _tipicos[epoca][tiempo][1], "humedad": _tipicos[epoca]["humedad"]}
             for epoca, (mes, _) in sim_epocas.items() for tipo_dia, (dia, festivo) in sim_tipos_dia.items()
             for tiempo in sim_tiempos for hora in range(24) for v in [x / 2 for x in range(7)]]
    tabla = pd.DataFrame(filas)
    # se ordena por lo que da el modelo sin cortar en 0: si no, hay muchos empates a 0 y saldría el primero de la lista
    tabla["bruto"] = _modelo.predict(tabla[VARIABLES])
    tabla["no2"] = tabla["bruto"].clip(lower=0)
    return tabla.loc[tabla["bruto"].idxmax()], tabla.loc[tabla["bruto"].idxmin()]
