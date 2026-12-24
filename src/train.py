"""Réplica en scikit-learn del experimento de Seminario I (ITLA).

Evalúa Random Forest frente a regresión logística para detectar fraude con
tarjetas de crédito, con el mismo protocolo del artículo:

- Muestra estratificada del 10 % de ``creditcard_2023.csv``.
- Validación cruzada estratificada de 10 pliegues.
- Preprocesamiento (imputación + estandarización) ajustado dentro de cada
  pliegue, solo con los datos de entrenamiento.
- Fraude (``Class = 1``) como clase positiva.

Uso:
    python src/train.py --data data/creditcard_2023.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET = "Class"
ID_COLUMN = "id"


def build_pipeline(model, feature_columns: list[str]) -> Pipeline:
    """Imputación por media + estandarización, ajustadas por pliegue."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_columns,
            )
        ]
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def evaluate(name: str, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Predicciones fuera de pliegue y métricas con fraude como positivo."""
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method="predict")
    y_score = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "auc_roc": roc_auc_score(y, y_score),
        "accuracy": accuracy_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "mcc": matthews_corrcoef(y, y_pred),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }
    print(f"\n{name}")
    for key, value in metrics.items():
        if key != "confusion_matrix":
            print(f"  {key:>10}: {value:.3f}")
    print(f"  confusion : TN={tn} FP={fp} FN={fn} TP={tp}")
    return {"metrics": metrics, "y_score": y_score}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/creditcard_2023.csv")
    parser.add_argument("--sample-frac", type=float, default=0.10)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"No se encontró {data_path}. Descarga creditcard_2023.csv desde "
            "Kaggle (doi:10.34740/KAGGLE/DSV/6492730) y colócalo en data/."
        )

    df = pd.read_csv(data_path)
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])

    # Muestra estratificada del 10 %, replicable.
    sample, _ = train_test_split(
        df,
        train_size=args.sample_frac,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )
    X = sample.drop(columns=[TARGET])
    y = sample[TARGET]
    print(
        f"Muestra: {len(sample):,} registros "
        f"({int((y == 0).sum()):,} legítimos, {int((y == 1).sum()):,} fraudes)"
    )

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_split=5,
            class_weight=None,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "logistic_regression": LogisticRegression(
            penalty="l2", C=1.0, max_iter=1000, random_state=RANDOM_STATE
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    plt.figure(figsize=(7, 6))
    for name, model in models.items():
        outcome = evaluate(name, build_pipeline(model, list(X.columns)), X, y)
        results[name] = outcome["metrics"]
        fpr, tpr, _ = roc_curve(y, outcome["y_score"])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['auc_roc']:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Azar")
    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Sensibilidad (tasa de verdaderos positivos)")
    plt.title("Curva ROC — predicciones combinadas de los 10 pliegues")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print(f"\nResultados guardados en {output_dir}/ (metrics.json, roc_curve.png)")


if __name__ == "__main__":
    main()
