"""Panel de NO₂ en Madrid. Ejecutar con streamlit run app/app.py."""

import math
import socket
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

notebooks = str(Path(__file__).resolve().parents[1] / "notebooks")
if notebooks not in sys.path:
    sys.path.append(notebooks)

from config import calidades, calidad_no2, umbral_aviso, zonas
from datos import (
    calcular_confinamiento, calcular_sin_datos, calidades_app, cargar_meteo,
    cargar_no2, cargar_prediccion, cargar_zonas, grupos_datos, metricas, por_dia,
    sim_epocas, sim_extremos, sim_modelo, sim_prever, sim_tiempo_tipico,
    sim_tiempos, sim_tipos_dia,
)

st.set_page_config(page_title="NO₂ en Madrid", page_icon="🌫️", layout="wide")
st.html("""
<style>
    [data-testid="stMainBlockContainer"] { padding-top: 3rem; }
    [class*="st-key-tarjeta"] { background: color-mix(in srgb, currentColor 4%, transparent); }
    [data-testid="stLayoutWrapper"]:has(> .st-key-cifras_prevision) { margin-top: auto; }
    .st-key-cifras_prevision .stElementContainer:has([data-testid="stCaptionContainer"]) {
        margin-top: -0.9rem;
    }
    .st-key-fuente_prevision [data-testid="stCaptionContainer"] {
        font-size: 0.8rem;
        padding-left: 18px;
    }
</style>
""")

oscuro = st.context.theme.type == "dark"
color_medida = "#fafafa" if oscuro else "#191919"
rejilla = "rgba(128,128,128,0.22)"
fondo_transparente = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis_gridcolor=rejilla, yaxis_gridcolor=rejilla,
)
# barra de arriba a la derecha de cada gráfico: solo descargar y pantalla completa (se quitan zoom, mover, etc.)
config_grafico = {"displaylogo": False, "modeBarButtonsToRemove": [
    "zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
    "hoverClosestCartesian", "hoverCompareCartesian", "toggleSpikelines",
    "pan", "zoomInMap", "zoomOutMap", "resetViewMap"]}

# colores de los gráficos: el año que se destaca en azul, el resto en gris
azul = "#257de0"
gris = "#8c8c8c"
gris_claro = "#c4c4c4"
gris_oscuro = "#4d4d4d"

# colores oficiales del índice europeo de calidad del aire (EEA), de Buena a Extremadamente mala
color_calidad = dict(zip(calidades, ["#50F0E6", "#50CCAA", "#F0E641", "#FF5050", "#960032", "#7D2181"]))


def con_transparencia(color, opacidad):
    # "#FF5050" → "rgba(255, 80, 80, opacidad)"
    return f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, {opacidad})"


# los mismos colores con algo de transparencia: el mapa deja ver las calles y la tarjeta queda más suave
opacidad_mapa, opacidad_tarjeta = 0.65, 0.75
color_mapa = {cal: con_transparencia(c, opacidad_mapa) for cal, c in color_calidad.items()}
color_tarjeta = {cal: con_transparencia(c, opacidad_tarjeta) for cal, c in color_calidad.items()}

# nombres en español para las fechas (así no depende del idioma del ordenador)
dias_semana = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def fecha_corta(f):
    # 2025-01-06 → "lunes 6 ene"
    return f"{dias_semana[f.weekday()]} {f.day} {meses[f.month - 1]}"


@st.cache_data(ttl=60)
def hay_internet():
    # el fondo del mapa se descarga de internet; sin conexión se usa un fondo liso
    try:
        socket.create_connection(("basemaps.cartocdn.com", 443), timeout=1.5).close()
        return True
    except OSError:
        return False


# fondo liso para el mapa sin conexión (estilo MapLibre sin nada que descargar), oscuro o claro según el tema
def fondo_liso(color):
    return {"version": 8, "sources": {}, "layers": [{"id": "fondo", "type": "background", "paint": {"background-color": color}}]}


def centro_poligono(lon, lat):
    # centro de gravedad de un polígono (fórmula del área): ahí se escribe el nombre de la zona
    area = cx = cy = 0
    for i in range(len(lon) - 1):
        cruz = lon[i] * lat[i + 1] - lon[i + 1] * lat[i]
        area += cruz
        cx += (lon[i] + lon[i + 1]) * cruz
        cy += (lat[i] + lat[i + 1]) * cruz
    return cx / (3 * area), cy / (3 * area)


# recomendaciones del índice europeo (EEA), resumidas: (población general, personas sensibles)
# fuente: https://airindex.eea.europa.eu/AQI · sensibles: asma, problemas de corazón o pulmón, niños y mayores
recomendaciones = {
    "Buena": ("Actividad normal al aire libre.",
              "Actividad normal al aire libre."),
    "Aceptable": ("Actividad normal al aire libre.",
                  "Actividad normal al aire libre."),
    "Moderada": ("Actividad normal al aire libre.",
                 "Reduce el ejercicio intenso si notas síntomas."),
    "Mala": ("Reduce el ejercicio intenso si notas síntomas.",
             "Reduce la actividad al aire libre."),
    "Muy mala": ("Reduce el ejercicio intenso si notas síntomas.",
                 "Reduce la actividad al aire libre."),
    "Extremadamente mala": ("Reduce la actividad al aire libre.",
                            "Evita la actividad al aire libre."),
}

# texto blanco sobre los colores oscuros del índice (Muy mala y Extremadamente mala), negro sobre el resto
texto_blanco = ["Muy mala", "Extremadamente mala"]


pred = cargar_prediccion()
geo = cargar_zonas()
no2_madrid, no2_zonas = cargar_no2()

def coma(valor, decimales=2):
    # número con coma decimal (6.08 → "6,08"); vacío → "—"
    return "—" if pd.isna(valor) else f"{valor:.{decimales}f}".replace(".", ",")


zonas_con_aviso = [z for z in zonas if pred.loc[pred["zona"] == z, "aviso_dia"].sum() > 0]   # el Noroeste no avisa
# umbral del aviso de cada zona: lo guarda el notebook 04 en el CSV (vacío en el Noroeste, que no avisa)
umbral_zona = pred.groupby("zona")["umbral_zona"].first().dropna().astype(int).to_dict()


# ---------- CABECERA ----------
st.title("NO₂ en Madrid")
st.caption(
    f"Previsión del NO₂ hora a hora en las 5 zonas oficiales de Madrid (2025) | "
    f"Hora mala = más de {umbral_aviso} µg/m³ (índice europeo: calidad \"Mala\" o peor)"
)

# la previsión por zona va primero: es la página principal
pestana_prevision, pestana_analisis, pestana_simulador, pestana_confinamiento = st.tabs(
    ["Previsión por zona", "Análisis", "Simulador", "Confinamiento"]
)

# ---------- PESTAÑA 4: CONFINAMIENTO (menos tráfico → menos NO₂) ----------
with pestana_confinamiento:
    serie, estricto, calidad, fases = calcular_confinamiento(no2_madrid, no2_zonas)
    caida = (estricto[2020] - estricto[2019]) / estricto[2019]
    media_2021_2023 = estricto.loc[2021:2023].mean()
    caida_2021_2023 = (estricto[2020] - media_2021_2023) / media_2021_2023

    st.subheader("Confinamiento: qué pasa con el NO₂ cuando casi no hay tráfico")

    # cifras clave: NO₂ medio de Madrid del 15/03 al 03/05, 2019 (año normal justo antes) frente a 2020
    # tarjeta: cifras clave
    with st.container(border=True, key="tarjeta_confinamiento_cifras"):
        c1, c2, c3 = st.columns(3)
        c1.metric("2019 (sin confinamiento)", f"{coma(estricto[2019], 1)} µg/m³")
        c2.metric("2020 (confinamiento)", f"{coma(estricto[2020], 1)} µg/m³")
        c3.metric("Caída", f"{caida:.0%}")
        st.caption("NO₂ medio de Madrid del 15 de marzo al 3 de mayo.")

    # gráfico 1: serie diaria 2019 y 2020 sobre las mismas fechas (de enero a julio: antes, durante y después)
    # tarjeta: serie diaria y hora punta
    with st.container(border=True, key="tarjeta_confinamiento_serie"):
        serie = serie.loc["2020-01-01":"2020-07-31"]
        fig = go.Figure()
        # cada fase sombreada (más oscuro el confinamiento) y, encima, su caída frente a 2019
        sombra = {"Antes": 0, "Confinamiento estricto": 0.45, "Desescalada": 0.25, "Nueva normalidad": 0.1}
        for _, f in fases.iterrows():
            x0, x1 = pd.Timestamp(f"2020-{f['inicio']}"), pd.Timestamp(f"2020-{f['fin']}") + pd.Timedelta(days=1)
            if sombra[f["fase"]]:
                fig.add_vrect(x0=x0, x1=x1, fillcolor=gris_claro, opacity=sombra[f["fase"]], line_width=0, layer="below")
            fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                               text=f"{f['fase']}<br><b>{f['cambio']:.0%}</b>".replace("-", "−"),
                               font=dict(size=13 if f["fase"] == "Confinamiento estricto" else 11))
        fig.add_scatter(x=serie.index, y=serie["2019"], name="2019", line=dict(color=gris, width=2))
        fig.add_scatter(x=serie.index, y=serie["2020"], name="2020", line=dict(color=azul, width=2.5))
        inicio_mes = pd.date_range("2020-01-01", "2020-07-01", freq="MS")
        fig.update_layout(separators=",.", **fondo_transparente,
            margin=dict(t=60, l=85, r=30),             # arriba: hueco para los nombres de las fases
            yaxis=dict(title="Concentración de NO₂ (µg/m³)", rangemode="tozero"),
            xaxis=dict(title="Tiempo (mes)", tickmode="array", tickvals=inicio_mes, ticktext=[meses[f.month - 1] for f in inicio_mes]),
            hovermode="x unified", legend=dict(orientation="h", y=-0.1, x=1, xanchor="right"), height=430,
        )
        fig.update_traces(hovertemplate="%{y:.1f} µg/m³")
        st.plotly_chart(fig, width="stretch", config=config_grafico)
        st.caption("Porcentaje: NO₂ medio de 2020 frente a las mismas fechas de 2019. 2020 ya iba algo por debajo antes "
                   "(cada año el tiempo es distinto), pero la caída se multiplica en el confinamiento.")

    # gráfico 2: calidad del aire (índice europeo) en esas fechas, 2019 frente a 2020
    # tarjeta: calidad del aire en esas fechas
    with st.container(border=True, key="tarjeta_confinamiento_calidad"):
        st.markdown("#### Calidad del aire del 15 de marzo al 3 de mayo")
        malas = calidad[["Mala", "Muy mala"]].sum(axis=1)       # horas Mala o peor
        k1, k2, _ = st.columns([1, 1, 1])
        k1.metric("Horas malas en 2019", f"{malas[2019]:.0f}")
        k2.metric("Horas malas en 2020", f"{malas[2020]:.0f}", f"{(malas[2020] - malas[2019]) / malas[2019]:.0%}",
                  delta_color="inverse")

        porcentaje = calidad.div(calidad.sum(axis=1), axis=0) * 100
        fig2 = go.Figure()
        for cal in calidades_app:
            if calidad[cal].sum() == 0:
                continue                                                         # calidades que no aparecen
            fig2.add_bar(
                y=["2019", "2020"], x=porcentaje[cal], name=cal, orientation="h",
                marker=dict(color=color_calidad[cal], line=dict(color="rgba(0,0,0,0)", width=0)),   # como las barras del aviso
                text=[f"{cal} ({v:.0f}%)" if v >= 6 else "" for v in porcentaje[cal]], textposition="inside",
                insidetextanchor="middle", textfont=dict(color="white" if cal in texto_blanco else "#191919", size=13),
                customdata=calidad[cal], hovertemplate=f"{cal} · %{{y}}: %{{x:.1f}} % (%{{customdata:.0f}} horas)<extra></extra>",
            )
        fig2.update_layout(separators=",.", **fondo_transparente,
            barmode="stack", xaxis=dict(title="Horas (%)", range=[0, 100], dtick=20, ticksuffix=" %"),
            yaxis=dict(autorange="reversed", ticksuffix="   "), height=260, margin=dict(t=10, b=10, l=20, r=20),
            bargap=0.35, legend=dict(orientation="h", y=-0.35, yanchor="top", traceorder="normal"),
        )
        st.plotly_chart(fig2, width="stretch", config=config_grafico)


# ---------- PESTAÑA 1: PREVISIÓN POR ZONA ----------
with pestana_prevision:
    # ---- selectores: zona, semana, día y hora en una fila ----
    s1, s2, s3, s4 = st.columns([1, 1.4, 1.2, 1.4])
    zona_elegida = s1.selectbox("Tu zona", list(zonas), key="salir_zona")

    semanas = pred.groupby("semana")["fecha_hora"].agg(["min", "max"])

    # al abrir la app: el mismo día y la misma hora que hoy, pero de 2025 (los datos del modelo son de 2025)
    ahora = datetime.now()
    hoy_2025 = date(2025, ahora.month, min(ahora.day, 28) if ahora.month == 2 else ahora.day)
    semana_hoy = pred.loc[pred["dia"] == hoy_2025, "semana"].iloc[0]
    semana = s2.selectbox(
        "Semana", semanas.index, index=list(semanas.index).index(semana_hoy), key="salir_semana",
        format_func=lambda w: f"Semana {w} · {semanas.loc[w, 'min'].day} {meses[semanas.loc[w, 'min'].month - 1]}"
                              f" – {semanas.loc[w, 'max'].day} {meses[semanas.loc[w, 'max'].month - 1]}",
    )

    dias = sorted(pred.loc[pred["semana"] == semana, "dia"].unique())
    dia = s3.selectbox("Día", dias, index=dias.index(hoy_2025) if hoy_2025 in dias else 0,
                       key="salir_dia", format_func=fecha_corta)

    def hora_desde_grafico():
        # clic en una hora del gráfico "Todo el día" (más abajo) → se mueve el selector "Hora"
        puntos = st.session_state["dia"].selection.points
        if puntos:
            st.session_state["salir_hora"] = int(puntos[0]["x"])

    hora = s4.select_slider("Hora", options=list(range(24)), value=ahora.hour, key="salir_hora",
                            format_func=lambda h: f"{h:02d}:00")

    del_dia = pred[pred["dia"] == dia]                   # las 5 zonas, las 24 horas del día elegido
    a_esa_hora = del_dia[del_dia["hora"] == hora].set_index("zona").loc[list(zonas)]
    fila = a_esa_hora.loc[zona_elegida]

    # tarjeta: mapa + recomendación
    with st.container(border=True, key="tarjeta_prevision_mapa"):
        col_mapa, col_consejo = st.columns([1.4, 1])

        # ---- mapa de las 5 zonas coloreado por la calidad prevista ----
        with col_mapa:
            # leyenda propia encima del mapa: los colores del índice, grandes y con la misma transparencia que el mapa
            # (la de plotly salía pequeña y solo con las calidades de esa hora)
            cuadros = "".join(
                f'<span style="display:inline-flex; align-items:center; margin:0 10px 6px 0; font-size:0.85rem">'
                f'<span style="width:18px; height:18px; border-radius:3px; background:{color_mapa[c]}; '
                f'border:1px solid rgba(0,0,0,0.25); margin-right:6px"></span>{c}</span>'
                for c in calidades_app)
            st.markdown(f'<div style="margin-bottom:4px">{cuadros}</div>',
                        unsafe_allow_html=True)

            mapa = go.Figure()
            # una capa por calidad: así cada color sale en la leyenda con su nombre
            for calidad in calidades:
                zonas_cal = a_esa_hora[a_esa_hora["calidad_prevista"] == calidad]
                if zonas_cal.empty:
                    continue
                mapa.add_choroplethmap(
                    geojson=geo, featureidkey="properties.zona", locations=zonas_cal.index,
                    z=[1] * len(zonas_cal), colorscale=[[0, color_calidad[calidad]], [1, color_calidad[calidad]]],
                    showscale=False, marker_opacity=opacidad_mapa, marker_line_width=1, marker_line_color="white",
                    name=calidad, showlegend=False,
                    customdata=zonas_cal[["no2_previsto"]].assign(calidad=calidad).values,
                    hovertemplate="<b>%{location}</b><br>NO₂ previsto: %{customdata[0]:.0f} µg/m³"
                                  "<br>Calidad: %{customdata[1]}<extra></extra>",
                )
            # borde negro en la zona elegida y nombre de cada zona en el centro
            for zona in geo["features"]:
                nombre = zona["properties"]["zona"]
                anillo = zona["geometry"]["coordinates"][0]          # contorno exterior del polígono
                lon, lat = zip(*[(p[0], p[1]) for p in anillo])
                if nombre == zona_elegida:
                    mapa.add_scattermap(lon=lon, lat=lat, mode="lines", line=dict(color="white", width=3),
                                        hoverinfo="skip", showlegend=False)
                c_lon, c_lat = centro_poligono(lon, lat)
                mapa.add_scattermap(lon=[c_lon], lat=[c_lat], mode="text", text=[nombre],
                                    textfont=dict(size=14, color="black"), hoverinfo="skip", showlegend=False)
            if hay_internet():
                fondo = "carto-darkmatter" if oscuro else "carto-positron"
            else:
                fondo = fondo_liso("#1b1b1b" if oscuro else "#ececec")
            mapa.update_layout(separators=",.", **fondo_transparente,
                map=dict(style=fondo, center=dict(lat=40.475, lon=-3.70), zoom=9.6),
                margin=dict(l=0, r=0, t=0, b=0), height=440,
            )
            st.plotly_chart(mapa, width="stretch", config=config_grafico, key="mapa")

        # ---- recomendación del índice europeo para la zona elegida ----
        with col_consejo:
            calidad_z = fila["calidad_prevista"]
            general, sensibles = recomendaciones[calidad_z]
            st.markdown(f"#### {zona_elegida} · {fecha_corta(dia)}, {hora:02d}:00")
            # aviso del modelo, por día: lo primero que se lee; solo sale si espera alguna hora mala ese día en la zona
            if zona_elegida in zonas_con_aviso and fila["aviso_dia"] == 1:
                st.markdown("**!\u2002<u style='text-underline-offset: 4px'>Aviso para este día</u>:** riesgo de alguna hora con aire malo",   # \u2002: espacio ancho tras la exclamación
                            unsafe_allow_html=True)   # <u>: subrayado
            # recuadro con el color de la calidad (colores oficiales del índice europeo), con un poco de transparencia
            color_texto = "white" if calidad_z in texto_blanco else "#191919"
            st.markdown(
                f"""<div style="background:{color_tarjeta[calidad_z]}; color:{color_texto}; border-radius:8px;
                                padding:14px 18px; margin-bottom:12px; line-height:1.5">
                    <div style="font-size:1.1rem; font-weight:700; margin-bottom:8px">Calidad prevista: {calidad_z.lower()}</div>
                    <div style="font-weight:700">Población general</div>
                    <div style="font-size:0.92rem; margin-bottom:6px">{general}</div>
                    <div style="font-weight:700">Personas sensibles</div>
                    <div style="font-size:0.92rem">{sensibles}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            with st.container(key="fuente_prevision"):
                st.caption("**Fuente:** índice europeo de calidad del aire (EEA)  \n"
                           "**Sensibles:** asma · corazón o pulmón · niños · mayores")

            with st.container(key="cifras_prevision"):
                m1, m2 = st.columns(2)
            m1.metric("NO₂ previsto", f"{fila['no2_previsto']:.0f} µg/m³")
            m1.caption(f"Calidad: {calidad_z.lower()}")
            m2.metric("NO₂ medido", f"{fila['no2_real']:.0f} µg/m³")
            m2.caption(f"Calidad: {fila['calidad_real'].lower()}")

    # ---- el día entero en tu zona: ¿a qué hora es mejor salir? ----
    # tarjeta: el día entero en tu zona
    with st.container(border=True, key="tarjeta_prevision_dia"):
        dia_zona = del_dia[del_dia["zona"] == zona_elegida].sort_values("hora")
        despierto = dia_zona[dia_zona["hora"].between(7, 23)]                    # horas en las que se suele salir
        mejores = despierto.nsmallest(3, "no2_previsto")["hora"].sort_values()
        st.markdown(f"**Todo el día en {zona_elegida}** · mejores horas para salir (de 7 a 23 h): "
                    + ", ".join(f"{h:02d}:00" for h in mejores))

        # escala de 0 a 80; solo si ese día algo pasa de 80, sube lo justo (de 10 en 10) para que no se corte nada
        maximo_dia = dia_zona[["no2_previsto", "no2_real"]].max().max()
        tope = 80 if maximo_dia <= 80 else math.ceil(maximo_dia * 1.05 / 10) * 10
        fig_dia = go.Figure()
        fig_dia.add_bar(
            x=dia_zona["hora"], y=dia_zona["no2_previsto"], name="Previsto", showlegend=False,   # el color va por calidad: se explica debajo
            marker_color=[color_calidad[c] for c in dia_zona["calidad_prevista"]],
            marker_line_color=["black" if h == hora else "rgba(0,0,0,0)" for h in dia_zona["hora"]],
            marker_line_width=2.5, customdata=dia_zona["calidad_prevista"],
            hovertemplate="%{x:02d}:00 · previsto %{y:.0f} µg/m³ (%{customdata})<extra></extra>",
        )
        # leyenda de las barras: una barra vacía solo para la leyenda (cada barra real lleva el color de su calidad)
        fig_dia.add_bar(x=[None], y=[None], name="Previsto (color = calidad del aire)", marker_color=gris)
        fig_dia.add_scatter(x=dia_zona["hora"], y=dia_zona["no2_real"], name="Real (medido)",
                            mode="lines+markers", line=dict(color=color_medida, width=2),
                            marker=dict(size=8, color=color_medida),
                            hovertemplate="%{x:02d}:00 · real %{y:.0f} µg/m³<extra></extra>")
        fig_dia.add_hline(y=umbral_aviso, line=dict(color=gris_oscuro, dash="dash", width=1))
        # si el umbral del aviso queda muy cerca de 60, una etiqueta va encima de su línea y la otra debajo (sin pisarse)
        cerca = zona_elegida in umbral_zona and umbral_aviso - umbral_zona[zona_elegida] < 8
        fig_dia.add_annotation(x=1, xref="paper", xanchor="left", y=umbral_aviso, showarrow=False,   # a la derecha, fuera de las barras
                               yanchor="bottom" if cerca else "middle",
                               text=f" {umbral_aviso}: Mala", font=dict(size=11, color=gris_oscuro))
        # segunda línea, de puntos: el umbral del aviso de la zona (el Noroeste no avisa, no la tiene)
        if zona_elegida in umbral_zona:
            u = umbral_zona[zona_elegida]
            fig_dia.add_hline(y=u, line=dict(color="#ec4647", dash="dot", width=1.5))
            fig_dia.add_annotation(x=1, xref="paper", xanchor="left", y=u, showarrow=False,
                                   yanchor="top" if cerca else "middle",
                                   text=f" {u}: aviso", font=dict(size=11, color="#ec4647"))
        fig_dia.update_layout(separators=",.", **fondo_transparente,
            xaxis=dict(tickmode="array", tickvals=list(range(24)), ticktext=[f"{h:02d}" for h in range(24)],
                       title="Tiempo (horas)", fixedrange=True),
            yaxis=dict(title="Concentración de NO₂ (µg/m³)", range=[0, tope], dtick=20, fixedrange=True),   # fixedrange: sin zoom que descoloque la escala
            legend=dict(orientation="h", y=1.12, x=1, xanchor="right"), height=340, bargap=0.25,
            barmode="overlay",                                       # la barra de la leyenda no desplaza las de verdad
            margin=dict(t=40, r=80, l=85), showlegend=True,       # derecha: hueco para "60: Mala"
        )
        # clic en una barra (o un punto): esa hora pasa al selector "Hora" de arriba; lo no elegido no se apaga
        fig_dia.update_traces(unselected=dict(marker=dict(opacity=1)))
        st.plotly_chart(fig_dia, width="stretch", config=config_grafico, key="dia",
                        on_select=hora_desde_grafico, selection_mode="points")


# ---------- PESTAÑA 2: ANÁLISIS ----------
with pestana_analisis:
    st.subheader("¿Cuánto acierta el modelo?")
    st.markdown("Todo 2025 se predijo **semana a semana**, entrenando cada semana solo con lo anterior. "
                "Aquí se compara lo previsto con lo que se midió.")

    # ---- 1. el resultado clave, en grande ----  (tarjeta)
    with st.container(border=True, key="tarjeta_analisis_resumen"):
        # todo 2025
        con_aviso = pred[pred["zona"].isin(zonas_con_aviso)]
        total = metricas(pred, avisa=False)
        total_aviso = metricas(con_aviso, avisa=True)
        k1, k2, k3 = st.columns(3)
        k1.metric("Error medio de la previsión", f"{coma(total['MAE'], 1)} µg/m³")
        k2.metric("Días malos avisados", f"{total_aviso['Recall']:.0%}" if pd.notna(total_aviso.get("Recall")) else "—")
        k3.metric("Avisos que aciertan", f"{total_aviso['Precision']:.0%}" if pd.notna(total_aviso.get("Precision")) else "—")

    # ---- por zona: el selector solo cambia lo de debajo ----  (tarjeta)
    with st.container(border=True, key="tarjeta_analisis_zona"):
        st.markdown("#### Previsto frente a real, hora a hora")
        z1, z2, _ = st.columns([1, 1.4, 1.6])
        zona_a = z1.selectbox("Zona", list(zonas), key="analisis_zona")
        datos_zona = pred[pred["zona"] == zona_a]                                 # todo 2025

        # semana para el gráfico hora a hora: por defecto, la de hoy pero en 2025 (semana_hoy, de la primera pestaña)
        # días malos de cada semana (alguna hora de más de 60): se cuenta igual que el aviso, por días
        malas_semana = (datos_zona.assign(mala=datos_zona["no2_real"] > umbral_aviso)
                        .groupby(["semana", "dia"])["mala"].any().groupby("semana").sum())
        # días con aviso de cada semana (las franjas rojas del gráfico): no tienen por qué coincidir con los días malos
        avisos_semana = datos_zona.groupby(["semana", "dia"])["aviso_dia"].max().groupby("semana").sum()
        texto_avisos = lambda w: (f" · {avisos_semana[w]} {'aviso' if avisos_semana[w] == 1 else 'avisos'}"
                                  if zona_a in zonas_con_aviso else "")
        semanas_a = list(malas_semana.index)
        semana_defecto = min(semanas_a, key=lambda w: abs(w - semana_hoy)) if semanas_a else None
        semana_a = z2.selectbox(
            "Semana", semanas_a, index=semanas_a.index(semana_defecto) if semanas_a else 0,
            key=f"analisis_semana_{zona_a}",
            format_func=lambda w: f"Semana {w} · {semanas.loc[w, 'min'].day} {meses[semanas.loc[w, 'min'].month - 1]}"
                                  f" – {semanas.loc[w, 'max'].day} {meses[semanas.loc[w, 'max'].month - 1]}"
                                  f" ({malas_semana[w]} {'día malo' if malas_semana[w] == 1 else 'días malos'}{texto_avisos(w)})",
        )

        # nota al elegir una zona sin aviso (el Noroeste), justo debajo del selector
        if zona_a not in zonas_con_aviso:
            st.info(f"El {zona_a} no tiene aviso: sus estaciones (Casa de Campo y El Pardo) están en zona de monte y "
                    "casi nunca tienen horas malas.")

        # ---- 3. real frente a previsto: una semana, hora a hora ----
        semana_datos = datos_zona[datos_zona["semana"] == semana_a].sort_values("fecha_hora")
        fig_rf = go.Figure()
        # días con aviso del modelo: franjas rojas suaves que cubren el día entero
        if zona_a in zonas_con_aviso:
            dias_aviso = pd.to_datetime(semana_datos.loc[semana_datos["aviso_dia"] == 1, "dia"].unique())
            for d in dias_aviso:
                fig_rf.add_vrect(x0=d - pd.Timedelta(minutes=30), x1=d + pd.Timedelta(hours=23, minutes=30),
                                 fillcolor="rgba(255, 80, 80, 0.18)", line_width=0, layer="below")
            fig_rf.add_scatter(x=[None], y=[None], mode="markers", name="Día con aviso",
                               marker=dict(symbol="square", size=12, color="rgba(255, 80, 80, 0.35)"))
        fig_rf.add_scatter(x=semana_datos["fecha_hora"], y=semana_datos["no2_real"], name="Real",
                           line=dict(color=gris, width=1.5))
        fig_rf.add_scatter(x=semana_datos["fecha_hora"], y=semana_datos["no2_previsto"], name="Previsto",
                           line=dict(color=azul, width=2))
        fig_rf.add_hline(y=umbral_aviso, line=dict(color=gris_oscuro, dash="dash", width=1),
                         annotation_text=f"{umbral_aviso}: calidad Mala", annotation_position="top left")
        # umbral del aviso de la zona, de puntos (como en "Todo el día"): si la previsión lo pasa, ese día avisa
        if zona_a in umbral_zona:
            fig_rf.add_hline(y=umbral_zona[zona_a], line=dict(color="#ec4647", dash="dot", width=1.5),
                             annotation_text=f"{umbral_zona[zona_a]}: aviso", annotation_position="bottom left",
                             annotation_font_color="#ec4647")
        dias_semana_a = pd.to_datetime(sorted(semana_datos["dia"].unique()))
        # separación entre días: una línea fina en cada medianoche (entre las 23:00 y las 00:00)
        for d in dias_semana_a[1:]:
            fig_rf.add_vline(x=d - pd.Timedelta(minutes=30), line=dict(color="rgba(128, 128, 128, 0.35)", width=1), layer="below")
        fig_rf.update_layout(separators=",.", **fondo_transparente,
            yaxis=dict(title="Concentración de NO₂ (µg/m³)", rangemode="tozero"), margin=dict(t=50, r=30, l=85),
            # cada fecha en el centro de su día (de 00:00 a 23:00), sin rejilla vertical: los días los separan las líneas de arriba
            xaxis=dict(type="date", title="Tiempo (horas)", tickmode="array", tickvals=dias_semana_a + pd.Timedelta(hours=11, minutes=30),
                       ticktext=[fecha_corta(d) for d in dias_semana_a], showgrid=False),
            hovermode="x unified", legend=dict(orientation="h", y=1.16, x=1, xanchor="right"), height=360,
        )
        fig_rf.update_traces(hovertemplate="%{y:.1f} µg/m³", selector=dict(mode="lines"))
        st.plotly_chart(fig_rf, width="stretch", config=config_grafico, key="real_previsto")

    # ---- ¿qué pasa si quitamos un dato? (debajo del gráfico hora a hora) ----
    meteo = cargar_meteo()

    with st.container(border=True, key="tarjeta_opcion_importancia"):
        st.markdown("#### ¿Qué pasa si quitamos un dato?")
        previsiones = calcular_sin_datos(no2_madrid, meteo, grupos_datos)   # los grupos van como argumento: si cambian, se recalcula
        error = {c: (previsiones[c] - previsiones["Real"]).abs().mean() for c in previsiones.columns if c != "Real"}

        quitado = st.pills("Quita un dato a la previsión", list(grupos_datos), default=None, key="dato_quitado",
                           label_visibility="collapsed")   # sin texto encima; por defecto ninguno, y se puede deseleccionar
        semana_p = semana_a       # la misma semana que se elige en "Previsto frente a real, hora a hora"

        # la cifra: sin dato elegido, solo el error con todos los datos; al quitar uno, error con todos → sin el dato (y cuánto sube)
        if quitado is None:
            st.markdown(f"**Error medio:** {coma(error['Con todos los datos'], 1)} µg/m³")
        else:
            diferencia = round(error[quitado] - error["Con todos los datos"], 1) + 0.0    # + 0.0: sin "-0,0"
            st.markdown(f"**Error medio:** {coma(error['Con todos los datos'], 1)} → **{coma(error[quitado], 1)} µg/m³** "
                        f"sin {quitado.lower()} "
                        f"({f'{diferencia:+.1f}'.replace('.', ',').replace('-', '−')})")

        # el gráfico sale siempre (medido + previsión con todo); al quitar un dato aparece su línea con el hueco sombreado
        semana_d = previsiones[((previsiones.index - pd.Timestamp("2024-12-30")).days // 7) + 1 == semana_p]
        fig_q = go.Figure()
        fig_q.add_scatter(x=semana_d.index, y=semana_d["Real"], name="NO₂ medido", line=dict(color=gris_claro, width=1.5))
        fig_q.add_scatter(x=semana_d.index, y=semana_d["Con todos los datos"], name="Previsión con todos los datos",
                          line=dict(color=azul, width=2.5))
        if quitado is not None:
            # la diferencia entre las dos previsiones, sombreada en coral: lo que se pierde sin ese dato
            fig_q.add_scatter(x=semana_d.index, y=semana_d[quitado], name=f"Previsión sin {quitado.lower()}",
                              line=dict(color="#f4845f", width=2.5), fill="tonexty", fillcolor="rgba(244, 132, 95, 0.25)")
        dias_q = pd.to_datetime(sorted({d.date() for d in semana_d.index}))
        fig_q.update_layout(separators=",.", **fondo_transparente,
            yaxis=dict(title="Concentración de NO₂ (µg/m³)", rangemode="tozero"),
            xaxis=dict(type="date", title="Tiempo (día)", tickmode="array", tickvals=dias_q, ticktext=[fecha_corta(d) for d in dias_q]),
            hovermode="x unified", legend=dict(orientation="h", y=1.16, x=1, xanchor="right", traceorder="normal"),
            height=280, margin=dict(t=40, b=10, r=30, l=85),
        )
        fig_q.update_traces(hovertemplate="%{y:.0f} µg/m³")
        st.plotly_chart(fig_q, width="stretch", config=config_grafico, key="sin_dato")
        st.caption("Error: lo que se equivoca de media la previsión en todo 2025, en µg/m³. "
                   "Cuanto más sube el error al quitar un dato, más importante es ese dato.")

    # ---- aviso: dos barras (días malos y avisos) en lugar de la matriz de confusión ----  (tarjeta)
    with st.container(border=True, key="tarjeta_analisis_aviso"):
        st.markdown(f"#### Aviso del día en {zona_a}")
        if zona_a in zonas_con_aviso:
            dias_zona = por_dia(datos_zona)
            mala, aviso = dias_zona["malo"], dias_zona["aviso"] == 1          # día malo de verdad / el modelo avisa ese día
            avisadas, sin_aviso = int((mala & aviso).sum()), int((mala & ~aviso).sum())
            falsas = int((~mala & aviso).sum())
            n_malas, n_avisos = avisadas + sin_aviso, avisadas + falsas

            def miles(n):
                return f"{n:,}".replace(",", ".")

            verde, rojo, ambar = "#00a888", "#ec4647", "#f2a600"
            filas_barra = ["Días malos", "Avisos"]
            trozos = [   # (fila, nombre, días, color)
                (filas_barra[0], "avisados", avisadas, verde), (filas_barra[0], "sin aviso", sin_aviso, rojo),
                (filas_barra[1], "aciertos", avisadas, verde), (filas_barra[1], "falsas alarmas", falsas, ambar),
            ]
            fig_av = go.Figure()
            for fila_b, nombre, n, color in trozos:
                base = n_malas if fila_b == filas_barra[0] else n_avisos
                pct = n / base if base else 0
                fig_av.add_bar(
                    y=[fila_b], x=[pct * 100], orientation="h", name=nombre, showlegend=False,
                    marker=dict(color=color, line=dict(color="rgba(0,0,0,0)", width=0)),
                    text=[f"{miles(n)} {nombre} ({pct:.0%})" if pct >= 0.08 else ""], textposition="inside",
                    insidetextanchor="middle", textfont=dict(color="white", size=13),
                    hovertemplate=f"{nombre}: {miles(n)} días ({pct:.0%})<extra></extra>",
                )
            fig_av.update_layout(separators=",.", **fondo_transparente, barmode="stack", height=240, margin=dict(t=10, b=10, l=20, r=20),
                                 xaxis=dict(title="Días (%)", range=[0, 100], dtick=20, ticksuffix=" %"),
                                 yaxis=dict(autorange="reversed", ticksuffix="   "),
                                 bargap=0.35)
            st.plotly_chart(fig_av, width="stretch", config=config_grafico, key="aviso_barras")
            rec = avisadas / n_malas if n_malas else float("nan")
            prec = avisadas / n_avisos if n_avisos else float("nan")
        else:
            st.info(f"El {zona_a} no avisa: en 2024 tuvo muy pocas horas malas para saber cuándo avisar "
                    "(solo tiene dos estaciones, en zonas verdes: Casa de Campo y El Pardo).")


# ---------- PESTAÑA 3: SIMULADOR DEL TIEMPO (ORIENTATIVO) ----------
def sim_viento_tipico():
    # al cambiar el tipo de tiempo, el viento se pone en su valor típico (luego se puede mover)
    st.session_state["sim_viento"] = sim_tiempos[st.session_state["sim_tiempo"]]

with pestana_simulador:
    st.subheader("Simulador del tiempo")
    meteo_sim = cargar_meteo()
    sim_tipicos = sim_tiempo_tipico(meteo_sim)

    # ---- controles: dónde y cuándo, la hora y el viento ----  (tarjeta)
    with st.container(border=True, key="tarjeta_simulador_controles"):
        c1, c2, c3 = st.columns(3)
        sim_zona = c1.selectbox("Zona", list(zonas), key="sim_zona")
        sim_epoca = c2.selectbox("Época", list(sim_epocas), key="sim_epoca")
        sim_tipo_dia = c3.selectbox("Tipo de día", list(sim_tipos_dia), key="sim_tipo_dia")
        h1, h2 = st.columns([2.5, 1])                                   # la hora ancha y el viento a su derecha
        sim_hora = h1.select_slider("Hora", options=list(range(24)), value=8, key="sim_hora", format_func=lambda h: f"{h:02d}:00")
        sim_viento = h2.select_slider("Viento de las últimas horas (m/s)", options=[round(v / 10, 1) for v in range(31)],
                                      value=1.0, key="sim_viento", format_func=lambda v: coma(v, 1))   # con coma, como el resto

    # ---- tipo de tiempo a la izquierda y resultado a la derecha: NO₂ simulado, calidad y umbral del aviso ----  (tarjeta)
    with st.container(border=True, key="tarjeta_simulador_resultado"):
        t1, t2 = st.columns([1.2, 2.6], vertical_alignment="center")
        sim_tiempo = t1.radio("Tipo de tiempo", list(sim_tiempos), index=1, horizontal=True, key="sim_tiempo",
                              on_change=sim_viento_tipico)
        sim_presion, sim_dif = sim_tipicos[sim_epoca][sim_tiempo]
        sim_humedad = sim_tipicos[sim_epoca]["humedad"]

        modelo_sim = sim_modelo(sim_zona, no2_zonas, meteo_sim)
        sim_mes = sim_epocas[sim_epoca][0]
        sim_dia, sim_festivo = sim_tipos_dia[sim_tipo_dia]
        sim_valores = {"hora": sim_hora, "dia_semana": sim_dia, "mes": sim_mes, "festivo": sim_festivo,
                       "viento_vel": sim_viento, "viento_12h": sim_viento,          # el mismo viento ahora y en las 12 h anteriores
                       "presion": sim_presion, "presion_dif24": sim_dif, "humedad": sim_humedad}
        sim_no2 = sim_prever(modelo_sim, [sim_valores])[0]
        sim_calidad = str(calidad_no2(pd.Series([sim_no2])).iloc[0])

        with t2:
            r1, r2 = st.columns([1, 1.6], vertical_alignment="center")
            # por debajo de 5, "< 5": en 2024–2025 casi nunca bajó de ahí y el modelo puede dar menos de 0
            r1.metric("NO₂ simulado", "< 5 µg/m³" if sim_no2 < 5 else f"{coma(sim_no2, 0)} µg/m³")
            color_texto_sim = "white" if sim_calidad in texto_blanco else "#191919"
            pasa_umbral = sim_zona in umbral_zona and sim_no2 > umbral_zona[sim_zona]      # el Noroeste no tiene aviso
            aviso_sim = (f"! Pasa el umbral del aviso de {sim_zona} ({umbral_zona[sim_zona]} µg/m³)." if pasa_umbral
                         else "&nbsp;")                                           # sin aviso, el hueco se queda reservado
            r2.markdown(
                f"""<div style="background:{color_tarjeta[sim_calidad]}; color:{color_texto_sim}; border-radius:8px;
                                padding:8px 18px 12px; line-height:1.5">
                    <div style="font-size:1.1rem; font-weight:700">Calidad simulada: {sim_calidad.lower()}</div>
                    <div style="font-size:0.92rem">{sim_zona} · {sim_tipo_dia.lower()} de {sim_epoca.lower()}, {sim_hora:02d}:00 · {sim_tiempo.lower()}</div><div style="font-size:0.92rem; font-weight:700; margin-top:4px">{aviso_sim}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ---- nota: la peor y la mejor combinación de la zona ----
    peor, mejor = sim_extremos(sim_zona, modelo_sim, sim_tipicos)
    # por debajo de 5 se pone "menos de 5": en 2024–2025 casi nunca bajó de ahí y el modelo puede dar menos de 0
    combinacion = lambda c: (f"{c['tipo_dia'].lower()} de {c['epoca'].lower()}, {c['hora']:02d}:00, {c['tiempo'].lower()} "
                             f"y viento {coma(c['viento_vel'], 1)} m/s → **{'menos de 5' if c['no2'] < 5 else coma(c['no2'], 0)} µg/m³**")
    st.caption(f"Peor combinación en {sim_zona}: {combinacion(peor)}  \n"
               f"Mejor combinación en {sim_zona}: {combinacion(mejor)}")
