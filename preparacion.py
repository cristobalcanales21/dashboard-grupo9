import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


CATEGORICAS = [
    "Month", "VisitorType", "OperatingSystems",
    "Browser", "Region", "TrafficType",
]

NUMERICAS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]

COLUMNAS_LOG = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "PageValues"]

NUEVAS = [
    "total_paginas",
    "duracion_total_paginas",
    "segundos_por_pagina_producto",
]


def agregar_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia con tres variables calculadas por sesión."""
    datos = df.copy()

    datos["total_paginas"] = (
        datos["Administrative"] + datos["Informational"] + datos["ProductRelated"]
    )
    datos["duracion_total_paginas"] = (
        datos["Administrative_Duration"]
        + datos["Informational_Duration"]
        + datos["ProductRelated_Duration"]
    )

    paginas = datos["ProductRelated"].to_numpy(dtype=float)
    segundos = datos["ProductRelated_Duration"].to_numpy(dtype=float)
    datos["segundos_por_pagina_producto"] = np.divide(
        segundos, paginas, out=np.zeros_like(segundos), where=paginas > 0
    )
    return datos


def construir_preprocesador() -> ColumnTransformer:
    """Devuelve un preprocesador sin ajustar para las columnas originales y nuevas."""
    return ColumnTransformer(
        transformers=[
            ("numericas_log", Pipeline([
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("escalado", StandardScaler()),
            ]), COLUMNAS_LOG),
            ("otras_numericas", StandardScaler(), [
                col for col in NUMERICAS + NUEVAS if col not in COLUMNAS_LOG
            ]),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
            ("fin_de_semana", "passthrough", ["Weekend"]),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


if __name__ == "__main__":
    from pathlib import Path

    ruta_train = Path(__file__).resolve().parent / "data" / "train.csv"
    train = pd.read_csv(ruta_train)
    matriz = construir_preprocesador().fit_transform(agregar_variables(train))
    print("Dimensiones de entrenamiento transformado:", matriz.shape)
