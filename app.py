"""Dashboard · Intención de compra en sesiones de comercio electrónico.
Solemne III · Introducción a la Ciencia de Datos · Grupo 9.
"""
import json
import sys
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:          # el modelo necesita importar preparacion.py
    sys.path.insert(0, str(BASE))

st.set_page_config(page_title="Intención de compra · Grupo 9", layout="wide")

# ---------------------------------------------------------------------------
# Definiciones
# ---------------------------------------------------------------------------
CRITERIO_RECALL = 0.70
CRITERIO_PRECISION = 0.50

MESES = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MESES_ES = dict(zip(MESES, ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
                            "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]))
MESES_SIN_DATOS = {"Jan", "Apr"}
VISITANTES = {"Returning_Visitor": "Recurrente", "New_Visitor": "Nuevo", "Other": "Otro"}

# nombre: (etiqueta, tipo, mínimo, máximo lógico o None, valor por defecto, ayuda)
NUMERICAS = {
    "Administrative": ("Páginas administrativas", "int", 0, None, 2,
                       "N.º de páginas de cuenta o gestión visitadas en la sesión."),
    "Administrative_Duration": ("Tiempo en páginas administrativas (s)", "float", 0, None, 60.0,
                                "Segundos totales en páginas administrativas."),
    "Informational": ("Páginas informativas", "int", 0, None, 0,
                      "N.º de páginas informativas (contacto, ayuda, etc.)."),
    "Informational_Duration": ("Tiempo en páginas informativas (s)", "float", 0, None, 0.0,
                               "Segundos totales en páginas informativas."),
    "ProductRelated": ("Páginas de producto", "int", 0, None, 20,
                       "N.º de páginas de producto visitadas."),
    "ProductRelated_Duration": ("Tiempo en páginas de producto (s)", "float", 0, None, 600.0,
                                "Segundos totales en páginas de producto."),
    "BounceRates": ("Tasa de rebote promedio", "float", 0, 1, 0.01,
                    "Promedio de la tasa de rebote de las páginas visitadas (proporción 0–1)."),
    "ExitRates": ("Tasa de salida promedio", "float", 0, 1, 0.03,
                  "Promedio de la tasa de salida de las páginas visitadas (proporción 0–1)."),
    "PageValues": ("Valor de página promedio", "float", 0, None, 0.0,
                   "Valor promedio (Google Analytics) de las páginas visitadas antes de una transacción."),
    "SpecialDay": ("Cercanía a fecha especial", "float", 0, 1, 0.0,
                   "0 = lejos de una fecha especial; 1 = en la fecha (p. ej., Día de la Madre)."),
}
CODIGOS = {
    "OperatingSystems": ("Sistema operativo (código)", 2),
    "Browser": ("Navegador (código)", 2),
    "Region": ("Región (código)", 1),
    "TrafficType": ("Fuente de tráfico (código)", 2),
}
PARES_PAGINAS_DURACION = [("Administrative", "Administrative_Duration"),
                          ("Informational", "Informational_Duration"),
                          ("ProductRelated", "ProductRelated_Duration")]
COLUMNAS_MODELO = list(NUMERICAS) + ["Month"] + list(CODIGOS) + ["VisitorType", "Weekend"]


# ---------------------------------------------------------------------------
# Carga de datos y modelo
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_muestra():
    return pd.read_csv(BASE / "data" / "muestra_80.csv")


@st.cache_data
def cargar_metricas():
    return json.loads((BASE / "models" / "metricas.json").read_text(encoding="utf-8"))


@st.cache_data
def cargar_predicciones():
    return pd.read_csv(BASE / "models" / "predicciones_test.csv")


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE / "models" / "modelo.joblib")


@st.cache_data
def curva_umbral(pred: pd.DataFrame) -> pd.DataFrame:
    filas = []
    real = pred["revenue_real"].astype(bool).to_numpy()
    for u in np.round(np.arange(0.05, 0.951, 0.01), 2):
        filas.append({"umbral": u, **evaluar(real, pred["prob_compra"].to_numpy(), u)})
    return pd.DataFrame(filas)


def evaluar(real, prob, umbral):
    pred = prob >= umbral
    tp = int((pred & real).sum()); fp = int((pred & ~real).sum())
    fn = int((~pred & real).sum()); tn = int((~pred & ~real).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def pct(x):
    return f"{100 * x:.1f} %".replace(".", ",")


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def miles(n):
    return f"{int(n):,}".replace(",", ".")


# ---------------------------------------------------------------------------
# Validación (común al formulario y al CSV)
# ---------------------------------------------------------------------------
def a_booleano(valor):
    if isinstance(valor, (bool, np.bool_)):
        return bool(valor)
    texto = str(valor).strip().lower()
    if texto in {"true", "1", "si", "sí", "verdadero"}:
        return True
    if texto in {"false", "0", "no", "falso"}:
        return False
    return None


def normalizar_mes(valor):
    texto = str(valor).strip().lower()
    equivalencias = {m.lower(): m for m in MESES}
    equivalencias.update({"jun": "June", "june": "June"})
    return equivalencias.get(texto)


def validar(df: pd.DataFrame, rangos_vistos: dict, categorias_vistas: dict):
    """Devuelve (filas_validas, mensajes). Cada mensaje: fila, columna, tipo, detalle."""
    mensajes = []
    faltantes = [c for c in COLUMNAS_MODELO if c not in df.columns]
    if faltantes:
        mensajes.append({"fila": "—", "columna": ", ".join(faltantes), "tipo": "Error",
                         "detalle": "Faltan columnas obligatorias. Descargue la plantilla para ver el formato."})
        return pd.DataFrame(columns=COLUMNAS_MODELO), mensajes

    datos = df[COLUMNAS_MODELO].copy().reset_index(drop=True).astype(object)
    malas = set()

    def error(i, col, texto):
        mensajes.append({"fila": i + 1, "columna": col, "tipo": "Error", "detalle": texto})
        malas.add(i)

    def aviso(i, col, texto):
        mensajes.append({"fila": i + 1, "columna": col, "tipo": "Aviso", "detalle": texto})

    for col, (_, tipo, minimo, maximo, _, _) in NUMERICAS.items():
        valores = pd.to_numeric(datos[col], errors="coerce")
        for i, (original, v) in enumerate(zip(datos[col], valores)):
            if pd.isna(v):
                vacio = pd.isna(original) or str(original).strip() == ""
                error(i, col, "Valor vacío." if vacio else f"'{original}' no es un número.")
            elif v < minimo:
                error(i, col, f"No puede ser negativo (valor: {v}).")
            elif maximo is not None and v > maximo:
                error(i, col, f"Debe estar entre {minimo} y {maximo} (valor: {v}).")
            elif tipo == "int" and float(v) != int(v):
                error(i, col, f"Debe ser un número entero (valor: {v}).")
            elif v > rangos_vistos[col]:
                aviso(i, col, f"Supera el máximo observado en los datos ({num(rangos_vistos[col])}); "
                              "la predicción es menos confiable.")
        datos[col] = valores

    for paginas, duracion in PARES_PAGINAS_DURACION:
        for i in range(len(datos)):
            p, d = datos.at[i, paginas], datos.at[i, duracion]
            if pd.notna(p) and pd.notna(d) and p == 0 and d > 0:
                error(i, duracion, f"Hay tiempo registrado ({num(d, 0)} s) sin páginas visitadas en {paginas}.")

    for i, v in enumerate(datos["Month"]):
        mes = normalizar_mes(v)
        if mes is None:
            error(i, "Month", f"Mes no reconocido: '{v}'. Use Jan, Feb, …, June, …, Dec.")
        else:
            datos.at[i, "Month"] = mes
            if mes in MESES_SIN_DATOS:
                aviso(i, "Month", f"{mes}: no hay sesiones de este mes en los datos; el modelo no considera el mes.")

    for col in CODIGOS:
        valores = pd.to_numeric(datos[col], errors="coerce")
        for i, (original, v) in enumerate(zip(datos[col], valores)):
            if pd.isna(v) or v < 1 or float(v) != int(v):
                error(i, col, f"Debe ser un código entero positivo (valor: '{original}').")
            elif int(v) not in categorias_vistas[col]:
                aviso(i, col, f"Código {int(v)} no observado en los datos; el modelo no lo considera.")
        datos[col] = valores

    for i, v in enumerate(datos["VisitorType"]):
        if str(v).strip() not in VISITANTES:
            error(i, "VisitorType", f"Tipo no válido: '{v}'. Use Returning_Visitor, New_Visitor u Other.")

    for i, v in enumerate(datos["Weekend"]):
        b = a_booleano(v)
        if b is None:
            error(i, "Weekend", f"Use True/False o 1/0 (valor: '{v}').")
        else:
            datos.at[i, "Weekend"] = b

    validas = datos.drop(index=sorted(malas)).reset_index(drop=True)
    for col in CODIGOS:
        validas[col] = validas[col].astype(int)
    for col, (_, tipo, *_resto) in NUMERICAS.items():
        validas[col] = validas[col].astype(int if tipo == "int" else float)
    validas["Weekend"] = validas["Weekend"].astype(bool)
    validas["VisitorType"] = validas["VisitorType"].astype(str).str.strip()
    return validas, mensajes


def predecir(modelo, filas: pd.DataFrame, umbral: float) -> pd.DataFrame:
    prob = modelo.predict_proba(filas[COLUMNAS_MODELO])[:, 1]
    salida = filas.copy()
    salida["prob_compra"] = prob.round(4)
    salida["prediccion"] = np.where(prob >= umbral, "Compra", "No compra")
    salida["accion_sugerida"] = np.where(prob >= umbral, "Priorizar chat de retención", "Sin acción")
    return salida


# ---------------------------------------------------------------------------
# Carga con manejo de errores
# ---------------------------------------------------------------------------
try:
    muestra = cargar_muestra()
    metricas = cargar_metricas()
    predicciones = cargar_predicciones()
    modelo = cargar_modelo()
except Exception as e:  # la app no debe caerse si falta un archivo
    st.error(f"No se pudieron cargar los archivos del modelo o de los datos: {type(e).__name__}: {e}")
    st.stop()

RANGOS_VISTOS = {c: float(muestra[c].max()) for c in NUMERICAS}
CATEGORIAS_VISTAS = {c: set(muestra[c].unique().tolist()) for c in CODIGOS}
UMBRAL_MODELO = float(metricas.get("umbral_decision", 0.5))

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("¿Qué sesiones terminarán en compra?")
st.caption("Clasificación de sesiones de una tienda en línea para priorizar un chat de retención · "
           "Grupo 9 · Introducción a la Ciencia de Datos (USS)")
if metricas.get("provisorio"):
    st.warning("Versión de prueba: las cifras de desempeño corresponden a un modelo provisorio "
               "y serán reemplazadas por las del modelo final del grupo.")

tab_contexto, tab_desempeno, tab_exploracion, tab_prediccion = st.tabs(
    ["Contexto", "Desempeño del modelo", "Exploración de los datos", "Predecir una sesión"])

# ---------------------------------------------------------------------------
# 1. Contexto
# ---------------------------------------------------------------------------
with tab_contexto:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Problema y decisión")
        st.markdown(
            "- **Usuario:** jefe/a de marketing digital de la tienda en línea.\n"
            "- **Decisión:** qué sesiones priorizar para un chat de retención de capacidad limitada.\n"
            "- **Pregunta:** ¿es posible clasificar si una sesión terminará en compra a partir de sus "
            "métricas de navegación, el mes, la cercanía a fechas especiales y el tipo de visitante?\n"
            f"- **Criterio de éxito (definido antes de modelar):** recall ≥ {num(CRITERIO_RECALL)} y "
            f"precisión ≥ {num(CRITERIO_PRECISION)} para la clase *compra*, en el conjunto de prueba.")
        st.subheader("Cómo usar este panel")
        st.markdown(
            "1. **Desempeño del modelo:** métricas en datos no vistos y efecto del umbral de decisión.\n"
            "2. **Exploración de los datos:** tasa de compra por mes y segmento, y comparación de variables.\n"
            "3. **Predecir una sesión:** ingrese una sesión (formulario o CSV) y obtenga la probabilidad de compra.")
    with c2:
        st.subheader("Fuente de datos")
        st.markdown(
            "**Online Shoppers Purchasing Intention** · UCI Machine Learning Repository (id 468) · "
            "Sakar y Kastro (2018) · [DOI 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q) · CC BY 4.0.\n\n"
            "12.330 sesiones de un año, cada una de un usuario distinto. Se trabajó con una muestra "
            f"estratificada del 80 % ({miles(len(muestra))} sesiones, semilla 9).")
        st.subheader("Limitaciones")
        st.markdown(
            "- Las variables resumen la sesión **completa**; en uso real se decidiría con la sesión en curso.\n"
            "- Una sola tienda y un solo año; no hay sesiones de enero ni abril.\n"
            "- Sin información del cliente (historial, edad, ubicación precisa).")

# ---------------------------------------------------------------------------
# 2. Desempeño
# ---------------------------------------------------------------------------
with tab_desempeno:
    elegido, base = metricas["elegido"], metricas["linea_base"]
    nombre_modelo = str(metricas["modelo"]).split("{")[0].strip()
    st.subheader(f"Modelo elegido: {nombre_modelo}")
    st.caption(f"Métricas de la clase *compra* sobre el conjunto de prueba ({miles(metricas['n_prueba'])} sesiones "
               f"no usadas en el entrenamiento), con umbral de decisión {num(UMBRAL_MODELO)}. "
               "Bajo cada valor, diferencia con la línea base del grupo.")
    m1, m2, m3, m4 = st.columns(4)
    for col, clave, nombre in [(m1, "recall", "Recall"), (m2, "precision", "Precisión"),
                               (m3, "f1", "F1"), (m4, "pr_auc", "PR-AUC")]:
        diferencia = round(elegido[clave] - base[clave], 2) + 0.0
        col.metric(nombre, num(elegido[clave]), f"{diferencia:+.2f}".replace(".", ",").replace("+0,00", "0,00"),
                   delta_color="off" if diferencia == 0 else "normal")
    st.markdown(
        "**Cómo leerlas:** *recall* es la proporción de compradores reales que el modelo detecta; "
        "*precisión* es la proporción de sesiones señaladas que efectivamente compran; F1 resume ambas; "
        "PR-AUC mide el desempeño sin depender del umbral (una predicción al azar obtendría ≈ 0,16, "
        "la proporción de compras).")

    st.divider()
    st.subheader("Explore el umbral de decisión")
    umbral = st.slider("Umbral de probabilidad para señalar una sesión como «compra»",
                       min_value=0.05, max_value=0.95, value=UMBRAL_MODELO, step=0.01,
                       help="Umbral bajo: se detectan más compradores, pero el chat atiende más sesiones "
                            "que no compran. Umbral alto: lo contrario.")
    real = predicciones["revenue_real"].astype(bool).to_numpy()
    r = evaluar(real, predicciones["prob_compra"].to_numpy(), umbral)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall", num(r["recall"]))
    k2.metric("Precisión", num(r["precision"]))
    k3.metric("Sesiones señaladas", miles(r["tp"] + r["fp"]))
    cumple = r["recall"] >= CRITERIO_RECALL and r["precision"] >= CRITERIO_PRECISION
    k4.metric("¿Cumple el criterio?", "Sí" if cumple else "No")

    g1, g2 = st.columns(2)
    with g1:
        matriz = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        fig = px.imshow(matriz, text_auto=True, color_continuous_scale="Blues",
                        x=["Predicho: no compra", "Predicho: compra"],
                        y=["Real: no compra", "Real: compra"],
                        labels={"color": "N.º de sesiones"})
        fig.update_layout(title=f"Matriz de confusión (umbral {num(umbral)}) · n.º de sesiones",
                          xaxis_title="Predicción del modelo", yaxis_title="Resultado real",
                          height=380, margin=dict(t=60, b=20))
        fig.update_layout(separators=",.")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"De {r['tp'] + r['fn']} compradores reales, el modelo detecta {r['tp']} y omite {r['fn']}. "
                   f"Además señala {r['fp']} sesiones que no compran (uso de capacidad del chat sin retorno).")
    with g2:
        curva = curva_umbral(predicciones)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=curva["umbral"], y=curva["recall"], name="Recall", mode="lines",
                                  line=dict(color="#1f6fd1", width=3)))
        fig2.add_trace(go.Scatter(x=curva["umbral"], y=curva["precision"], name="Precisión", mode="lines",
                                  line=dict(color="#e07b00", width=3)))
        fig2.add_hline(y=CRITERIO_RECALL, line_dash="dot", annotation_text="Meta recall 0,70")
        fig2.add_hline(y=CRITERIO_PRECISION, line_dash="dot", annotation_text="Meta precisión 0,50",
                       annotation_position="bottom right")
        fig2.add_vline(x=umbral, line_dash="dash", line_color="gray")
        fig2.update_layout(title="Recall y precisión según el umbral (conjunto de prueba)",
                           xaxis_title="Umbral de decisión (probabilidad)", yaxis_title="Valor de la métrica (0–1)",
                           yaxis_range=[0, 1.02], height=380, margin=dict(t=60, b=20),
                           legend=dict(orientation="h", y=-0.2))
        fig2.update_layout(separators=",.")
        st.plotly_chart(fig2, width="stretch")
        st.caption("Subir el umbral aumenta la precisión y reduce el recall. El criterio se cumple solo "
                   "donde ambas curvas están sobre sus metas.")
    st.info("**Limitación:** estas cifras provienen de una muestra de una sola tienda y de sesiones completas. "
            "Antes de usar el modelo se requiere validarlo con datos recientes y medir su efecto en un piloto.")

# ---------------------------------------------------------------------------
# 3. Exploración
# ---------------------------------------------------------------------------
with tab_exploracion:
    f1c, f2c = st.columns(2)
    tipos = f1c.multiselect("Tipo de visitante", options=list(VISITANTES),
                            default=list(VISITANTES), format_func=VISITANTES.get)
    dia = f2c.radio("Día de la sesión", ["Todos", "Día de semana", "Fin de semana"], horizontal=True)

    filtro = muestra[muestra["VisitorType"].isin(tipos)]
    if dia != "Todos":
        filtro = filtro[filtro["Weekend"] == (dia == "Fin de semana")]

    if filtro.empty:
        st.warning("No hay sesiones con esa combinación de filtros. Seleccione al menos un tipo de visitante.")
    else:
        e1, e2, e3 = st.columns(3)
        e1.metric("Sesiones en el segmento", miles(len(filtro)))
        e2.metric("Tasa de compra del segmento", pct(filtro["Revenue"].mean()))
        e3.metric("Tasa de compra de toda la muestra", pct(muestra["Revenue"].mean()))

        por_mes = (filtro.groupby("Month")["Revenue"].agg(sesiones="size", compras="sum")
                   .reindex([m for m in MESES if m not in MESES_SIN_DATOS]).fillna(0))
        por_mes["tasa"] = np.where(por_mes["sesiones"] > 0, 100 * por_mes["compras"] / por_mes["sesiones"], 0)
        por_mes["mes"] = [MESES_ES[m] for m in por_mes.index]
        fig3 = px.bar(por_mes, x="mes", y="tasa", text=por_mes["tasa"].map(lambda v: f"{v:.1f}".replace(".", ",")),
                      hover_data={"sesiones": True, "compras": True, "mes": False},
                      labels={"mes": "Mes de la sesión", "tasa": "Tasa de compra (%)",
                              "sesiones": "Sesiones", "compras": "Compras"})
        fig3.update_layout(title="Tasa de compra por mes en el segmento seleccionado (%)",
                           height=380, margin=dict(t=60, b=20))
        fig3.update_layout(separators=",.")
        st.plotly_chart(fig3, width="stretch")
        st.caption("Enero y abril no aparecen porque el dataset no tiene sesiones de esos meses. "
                   "Pase el cursor sobre cada barra para ver el número de sesiones.")

        variable = st.selectbox("Variable a comparar entre sesiones con y sin compra",
                                options=list(NUMERICAS), format_func=lambda c: NUMERICAS[c][0])
        datos_box = filtro.assign(Resultado=np.where(filtro["Revenue"], "Compra", "No compra"))
        fig4 = px.box(datos_box, x="Resultado", y=variable, color="Resultado", points="outliers",
                      color_discrete_map={"No compra": "#7f8c9a", "Compra": "#1f6fd1"},
                      labels={variable: NUMERICAS[variable][0], "Resultado": "Resultado de la sesión"})
        fig4.update_layout(title=f"{NUMERICAS[variable][0]} según el resultado de la sesión",
                           showlegend=False, height=380, margin=dict(t=60, b=20))
        fig4.update_layout(separators=",.")
        st.plotly_chart(fig4, width="stretch")
        st.caption("Cada caja muestra la mediana (línea) y el rango intercuartílico; los bigotes llegan hasta "
                   "1,5 veces ese rango y los puntos son valores atípicos. Unidades: las del eje vertical.")

    st.divider()
    st.subheader("Hallazgo e implicación para la decisión")
    mensual = muestra.groupby("Month")["Revenue"].agg(["size", "sum", "mean"])
    nov, feb = mensual.loc["Nov"], mensual.loc["Feb"]
    st.markdown(
        f"**Hallazgo:** la tasa de compra varía fuertemente por mes: **{pct(nov['mean'])}** en noviembre "
        f"({miles(nov['sum'])} compras en {miles(nov['size'])} sesiones) frente a **{pct(feb['mean'])}** en febrero "
        f"({miles(feb['sum'])} compras en {miles(feb['size'])} sesiones), en la muestra de trabajo. En el conjunto "
        "completo las tasas son 25,4 % y 1,6 % (Cuaderno 00, sección 3). Febrero tiene pocas sesiones, por lo que "
        "su tasa es menos estable.\n\n"
        + "**Implicación:** la capacidad del chat de retención debería planificarse según la temporada, "
          "reforzándola en los meses de mayor conversión. Antes de aplicarlo se requiere un piloto "
          "(por ejemplo, una prueba A/B de 4 semanas) y validar con datos recientes de la tienda.")

# ---------------------------------------------------------------------------
# 4. Predicción
# ---------------------------------------------------------------------------
def mostrar_mensajes(mensajes):
    errores = [m for m in mensajes if m["tipo"] == "Error"]
    avisos = [m for m in mensajes if m["tipo"] == "Aviso"]
    if errores:
        st.error(f"Se encontraron {len(errores)} error(es). Corríjalos para obtener una predicción.")
    if avisos:
        st.warning(f"{len(avisos)} aviso(s): la predicción se calcula, pero conviene revisarlos.")
    if mensajes:
        st.dataframe(pd.DataFrame(mensajes), hide_index=True, width="stretch")


with tab_prediccion:
    st.caption(f"El modelo entrega la probabilidad de compra y la clasifica como «Compra» si es ≥ {num(UMBRAL_MODELO)} "
               "(umbral del modelo elegido).")
    modo = st.radio("Forma de ingreso", ["Formulario (una sesión)", "Archivo CSV (varias sesiones)"],
                    horizontal=True)

    if modo.startswith("Formulario"):
        with st.form("formulario"):
            st.markdown("**Navegación de la sesión**")
            columnas = st.columns(3)
            entrada = {}
            for i, (col, (etiqueta, tipo, _, _, defecto, ayuda)) in enumerate(NUMERICAS.items()):
                with columnas[i % 3]:
                    if tipo == "int":
                        entrada[col] = st.number_input(etiqueta, value=int(defecto), step=1, help=ayuda)
                    else:
                        es_tasa = col in ("BounceRates", "ExitRates", "SpecialDay")
                        entrada[col] = st.number_input(etiqueta, value=float(defecto),
                                                       step=0.001 if es_tasa else 1.0,
                                                       format="%.3f" if es_tasa else "%.1f", help=ayuda)
            st.markdown("**Contexto de la sesión**")
            columnas = st.columns(3)
            with columnas[0]:
                entrada["Month"] = st.selectbox("Mes", MESES, index=MESES.index("Nov"),
                                                format_func=lambda m: MESES_ES[m])
                entrada["VisitorType"] = st.selectbox("Tipo de visitante", list(VISITANTES),
                                                      format_func=VISITANTES.get)
            with columnas[1]:
                entrada["Weekend"] = st.checkbox("Sesión en fin de semana")
                for col in ["OperatingSystems", "Browser"]:
                    entrada[col] = st.number_input(CODIGOS[col][0], value=CODIGOS[col][1], step=1)
            with columnas[2]:
                for col in ["Region", "TrafficType"]:
                    entrada[col] = st.number_input(CODIGOS[col][0], value=CODIGOS[col][1], step=1)
            enviado = st.form_submit_button("Calcular probabilidad de compra", type="primary")

        if enviado:
            validas, mensajes = validar(pd.DataFrame([entrada]), RANGOS_VISTOS, CATEGORIAS_VISTAS)
            mostrar_mensajes(mensajes)
            if not validas.empty:
                try:
                    res = predecir(modelo, validas, UMBRAL_MODELO).iloc[0]
                    p1, p2 = st.columns(2)
                    p1.metric("Probabilidad de compra", pct(res["prob_compra"]))
                    p2.metric("Clase predicha", res["prediccion"])
                    if res["prediccion"] == "Compra":
                        st.success("Acción sugerida: **priorizar esta sesión** para el chat de retención.")
                    else:
                        st.info("Acción sugerida: no priorizar; la probabilidad está bajo el umbral.")
                except Exception as e:
                    st.error(f"No fue posible calcular la predicción: {type(e).__name__}: {e}")
    else:
        plantilla = muestra[COLUMNAS_MODELO].head(3)
        ejemplo_errores = plantilla.copy().astype(object)
        ejemplo_errores.loc[0, "BounceRates"] = 1.5
        ejemplo_errores.loc[1, "Month"] = "Mayo"
        ejemplo_errores.loc[2, "ProductRelated"] = ""
        d1, d2 = st.columns(2)
        d1.download_button("Descargar plantilla CSV (3 sesiones válidas)",
                           plantilla.to_csv(index=False).encode("utf-8"), "plantilla_sesiones.csv", "text/csv")
        d2.download_button("Descargar ejemplo con errores (para probar)",
                           ejemplo_errores.to_csv(index=False).encode("utf-8"), "ejemplo_con_errores.csv", "text/csv")
        archivo = st.file_uploader("Cargue un archivo CSV con las columnas de la plantilla", type=["csv"])
        if archivo is not None:
            try:
                texto = archivo.getvalue().decode("utf-8-sig")
                separador = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
                cargado = pd.read_csv(StringIO(texto), sep=separador, dtype=str, keep_default_na=False)
            except Exception as e:
                st.error(f"No se pudo leer el archivo como CSV: {type(e).__name__}. "
                         "Verifique que sea texto separado por comas.")
                cargado = None
            if cargado is not None:
                if cargado.empty:
                    st.error("El archivo no contiene filas de datos.")
                else:
                    validas, mensajes = validar(cargado, RANGOS_VISTOS, CATEGORIAS_VISTAS)
                    mostrar_mensajes(mensajes)
                    if not validas.empty:
                        try:
                            res = predecir(modelo, validas, UMBRAL_MODELO)
                            st.success(f"Predicción calculada para {len(res)} de {len(cargado)} sesiones.")
                            st.dataframe(res[["Month", "VisitorType", "ProductRelated", "PageValues",
                                              "prob_compra", "prediccion", "accion_sugerida"]],
                                         hide_index=True, width="stretch")
                            st.download_button("Descargar resultados", res.to_csv(index=False).encode("utf-8"),
                                               "predicciones.csv", "text/csv")
                        except Exception as e:
                            st.error(f"No fue posible calcular las predicciones: {type(e).__name__}: {e}")

st.divider()
st.caption("Fuente: Sakar, C. y Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine "
           "Learning Repository. Modelo y panel: Grupo 9, Solemne III, Introducción a la Ciencia de Datos.")
