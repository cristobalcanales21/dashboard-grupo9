# Dashboard · ¿Qué sesiones terminarán en compra?

**Solemne III · Introducción a la Ciencia de Datos (USS) · Grupo 9**

Aplicación Streamlit con gráficos Plotly que comunica el modelo de clasificación del grupo al **jefe/a de marketing digital** de una tienda en línea. Su objetivo es apoyar la decisión de **qué sesiones priorizar para un chat de retención**.

- **Aplicación publicada:** https://grupo9-intencion-compra.streamlit.app
- **Código:** https://github.com/cristobalcanales21/dashboard-grupo9
- **Datos:** Online Shoppers Purchasing Intention, UCI Machine Learning Repository (id 468), DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), licencia CC BY 4.0.

## Contenido del panel

| Pestaña | Qué muestra | Requisito |
|---|---|---|
| Contexto | Usuario, decisión, pregunta, criterio de éxito, fuente y limitaciones | 9.6 |
| Desempeño del modelo | Métricas del modelo elegido sobre el conjunto de prueba, comparación con la línea base, matriz de confusión y curva de recall/precisión. **Control:** deslizador de umbral de decisión | 9.2 · 9.6 |
| Exploración de los datos | Tasa de compra por mes y comparación de variables. **Controles:** tipo de visitante, día de la sesión y variable a comparar. Hallazgo y su implicación | 9.6 · 7 |
| Predecir una sesión | Formulario o carga de CSV que entrega la probabilidad de compra, la clase predicha y la acción sugerida. Valida las entradas y explica cada error | 9.3 · 9.4 |

## Ejecución local (requisito 9.5)

Se necesita Python 3.11 o superior.

```bash
# 1. Entrar a la carpeta de la aplicación
cd dashboard_grupo9

# 2. (Opcional) crear un entorno virtual
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate

# 3. Instalar las dependencias
pip install -r requirements.txt

# 4. Ejecutar
streamlit run app.py
```

La aplicación se abre en `http://localhost:8501`.

## Archivos

```
app.py                         aplicación
preparacion.py                 preprocesamiento del grupo (Rol 2). El modelo lo necesita para cargarse
requirements.txt               dependencias con versiones fijas
data/muestra_80.csv            muestra de trabajo (9.864 sesiones, semilla 9), usada en la exploración
models/modelo.joblib           Pipeline completo: variables nuevas, preprocesamiento y modelo
models/metricas.json           métricas sobre el conjunto de prueba
models/predicciones_test.csv   probabilidades sobre el conjunto de prueba (para el control de umbral)
entrenar_modelo_provisorio.py  solo para la versión de prueba; deja de usarse con el modelo final
```

## Formato del CSV para predicción

Las 17 columnas del dataset, sin `id_sesion` ni `Revenue`. Se puede descargar una plantilla desde la misma aplicación. Reglas que se validan:

- **Conteos de páginas:** enteros mayores o iguales a 0.
- **Duraciones (segundos) y `PageValues`:** mayores o iguales a 0.
- **Coherencia:** no se acepta una duración mayor que 0 si la cantidad de páginas de ese tipo es 0.
- **`BounceRates`, `ExitRates` y `SpecialDay`:** valores entre 0 y 1.
- **`Month`:** Jan, Feb, Mar, Apr, May, June, Jul, Aug, Sep, Oct, Nov o Dec.
- **`VisitorType`:** Returning_Visitor, New_Visitor u Other.
- **`Weekend`:** True/False o 1/0.
- **`OperatingSystems`, `Browser`, `Region` y `TrafficType`:** códigos enteros positivos.

Los valores fuera de lo observado en los datos generan un **aviso**: la predicción se calcula, pero se advierte que es menos confiable. Los valores imposibles generan un **error** y esa fila no se predice. El resto del archivo se procesa igual.

## Cambiar al modelo final del grupo

1. Reemplazar `models/modelo.joblib`, `models/metricas.json` y `models/predicciones_test.csv` por los que entregue el Rol 3. El aviso de "versión de prueba" desaparece solo.
2. En `requirements.txt`, cambiar `scikit-learn==…` por la versión indicada en `sklearn_version` dentro de `metricas.json`.
3. Si el Rol 2 actualizó `preparacion.py`, reemplazarlo también.
4. Ejecutar localmente y probar una predicción antes de publicar.

## Publicación en Streamlit Community Cloud (requisito 9.1)

1. Crear un repositorio **público** en GitHub y subir el contenido de esta carpeta, incluidas `data/` y `models/`.
2. En https://share.streamlit.io, iniciar sesión con GitHub y seleccionar **Create app** → repositorio → rama `main` → archivo `app.py`.
3. En **Advanced settings**, elegir Python 3.12 o 3.13.
4. Publicar y abrir la URL en una **ventana de incógnito** para confirmar que no pide credenciales.
5. **Mantenerla activa:** las aplicaciones gratuitas se suspenden tras varios días sin visitas. Abrir la URL cada 2 o 3 días hasta que se publiquen las notas.
