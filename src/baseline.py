from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.constants import (
    ALL_FEATURES,
    ID_COL,
    MODEL_BASELINE,
    PREDICTION_COLS,
    PREDICTIONS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COL,
    TRAIN_PATH,
    VAL_PATH,
)

# Пока модуль src/metrics.py не реализован вторым участником, используем локальный расчёт
# с тем же контрактом compute_metrics(y_true, y_pred)
try:
    from src.metrics import compute_metrics
except ImportError:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }


VALIDATION_DIR: Path = RESULTS_DIR / "validation"


# Обучает базовый классификатор самого частого класса на обучающей выборке
def train_baseline(
    df_train: pd.DataFrame,
    features: list[str] | None = None,
    params: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
) -> DummyClassifier:
    if df_train.empty:
        raise ValueError("df_train не должен быть пустым")

    selected_features = ALL_FEATURES if features is None else features
    strategy = (params or {}).get("strategy", "most_frequent")

    # DummyClassifier не использует значения признаков,
    # но проверяет размерность матрицы X, поэтому передадим выбранные колонки явно
    model = DummyClassifier(strategy=strategy, random_state=random_state)
    model.fit(df_train[selected_features], df_train[TARGET_COL])
    return model


# Возвращает предсказания базовой модели для переданной таблицы
def predict_baseline(
    model: DummyClassifier,
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> np.ndarray:
    selected_features = ALL_FEATURES if features is None else features
    return model.predict(df[selected_features])


# Сохраняет предсказания в формате <модель>_<выборка>.csv
def save_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    split_name: str,
    output_dir: Path = PREDICTIONS_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{MODEL_BASELINE}_{split_name}.csv"

    pred_df = pd.DataFrame(
        {
            PREDICTION_COLS[0]: df[ID_COL].to_numpy(),
            PREDICTION_COLS[1]: df[TARGET_COL].to_numpy(),
            PREDICTION_COLS[2]: y_pred,
            PREDICTION_COLS[3]: MODEL_BASELINE,
        }
    )
    pred_df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


# Оценивает модель на указанной выборке и при необходимости сохраняет прогнозы
def evaluate_split(
    model: DummyClassifier,
    df: pd.DataFrame,
    split_name: str,
    features: list[str] | None = None,
    save_preds: bool = True,
) -> dict[str, Any]:
    y_true = df[TARGET_COL].to_numpy()
    y_pred = predict_baseline(model, df, features=features)

    if save_preds:
        save_predictions(df, y_pred, split_name)

    metrics = compute_metrics(y_true, y_pred)
    cm = metrics["confusion_matrix"]
    cm_list = cm.tolist() if hasattr(cm, "tolist") else cm

    return {
        "model": MODEL_BASELINE,
        "split": split_name,
        "n_samples": len(df),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "accuracy": float(metrics["accuracy"]),
        "confusion_matrix": str(cm_list),
    }


# Загружает train и val, обучает baseline и сохраняет прогнозы и метрики
def run_baseline_validation() -> pd.DataFrame:
    df_train = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(VAL_PATH, encoding="utf-8")

    model = train_baseline(
        df_train,
        features=ALL_FEATURES,
        params=None,
        random_state=RANDOM_STATE,
    )

    rows = [
        evaluate_split(model, df_train, "train", features=ALL_FEATURES),
        evaluate_split(model, df_val, "val", features=ALL_FEATURES),
    ]

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(VALIDATION_DIR / "baseline_metrics.csv", index=False, encoding="utf-8")
    return metrics_df


if __name__ == "__main__":
    results = run_baseline_validation()
    print(results.to_string(index=False, float_format="{:.4f}".format))
