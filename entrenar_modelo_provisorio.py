"""Modelo PROVISORIO del dashboard (grupo 9).

Sirve solo para construir y probar la aplicación mientras Diego (Rol 3) entrega el
modelo definitivo. Genera los 3 archivos con el formato acordado en el README del grupo:
    models/modelo.joblib, models/metricas.json, models/predicciones_test.csv
Cuando lleguen los archivos de Diego, se reemplazan y este script deja de usarse.

Uso:  python entrenar_modelo_provisorio.py --datos ruta/a/carpeta_con_train_y_test
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from preparacion import agregar_variables, construir_preprocesador

SEMILLA = 9
UMBRAL = 0.5
CARPETA_MODELOS = Path(__file__).resolve().parent / "models"


def armar(modelo):
    return Pipeline([
        ("variables", FunctionTransformer(agregar_variables)),
        ("prep", construir_preprocesador()),
        ("modelo", modelo),
    ])


def metricas(y_real, prob, umbral):
    pred = prob >= umbral
    return {
        "precision": round(float(precision_score(y_real, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_real, pred)), 4),
        "f1": round(float(f1_score(y_real, pred)), 4),
        "pr_auc": round(float(average_precision_score(y_real, prob)), 4),
    }


def main(carpeta_datos: Path):
    train = pd.read_csv(carpeta_datos / "train.csv")
    test = pd.read_csv(carpeta_datos / "test.csv")
    columnas = [c for c in train.columns if c not in ("id_sesion", "Revenue")]
    X_tr, y_tr = train[columnas], train["Revenue"].astype(bool)
    X_te, y_te = test[columnas], test["Revenue"].astype(bool)

    base = armar(DecisionTreeClassifier(max_depth=3, random_state=SEMILLA)).fit(X_tr, y_tr)
    elegido = armar(LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=SEMILLA)).fit(X_tr, y_tr)

    prob_base = base.predict_proba(X_te)[:, 1]
    prob = elegido.predict_proba(X_te)[:, 1]

    CARPETA_MODELOS.mkdir(exist_ok=True)
    joblib.dump(elegido, CARPETA_MODELOS / "modelo.joblib")
    resumen = {
        "modelo": "Regresión logística balanceada (PROVISORIO)",
        "provisorio": True,
        "sklearn_version": sklearn.__version__,
        "linea_base": metricas(y_te, prob_base, UMBRAL),
        "elegido": metricas(y_te, prob, UMBRAL),
        "matriz_confusion": confusion_matrix(y_te, prob >= UMBRAL).tolist(),
        "umbral_decision": UMBRAL,
        "n_prueba": int(len(test)),
    }
    (CARPETA_MODELOS / "metricas.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"id_sesion": test["id_sesion"], "revenue_real": y_te,
                  "prob_compra": prob.round(6)}).to_csv(
        CARPETA_MODELOS / "predicciones_test.csv", index=False)
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datos", type=Path, default=Path("data"))
    main(parser.parse_args().datos)
