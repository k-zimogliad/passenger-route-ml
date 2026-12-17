from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baseline import predict_baseline, train_baseline
from src.constants import (
    ABLATION_DROP_FEATURES,
    ALL_FEATURES,
    FIGURES_DIR,
    MODEL_BASELINE,
    RANDOM_STATE,
    REDUCED_FEATURES,
    RESULTS_DIR,
    TARGET_COL,
    TRAIN_PATH,
    VAL_PATH,
)

# Пока src/metrics.py не добавлен, используем compute_metrics из src/baseline.py
try:
    from src.metrics import compute_metrics
except ImportError:
    from src.baseline import compute_metrics

ABLATION_DIR: Path = RESULTS_DIR / "ablation"

TrainPredictRunner = Callable[
    [pd.DataFrame, pd.DataFrame, list[str], int],
    tuple[np.ndarray, np.ndarray],
]


def _normalize_cm(cm: Any) -> list[list[int]]:
    return cm.tolist() if hasattr(cm, "tolist") else cm


# Обучает baseline_majority на заданном наборе признаков и возвращает прогнозы для train и val
def baseline_train_predict(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    features: list[str],
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    model = train_baseline(df_train, features=features, random_state=random_state)
    y_pred_train = predict_baseline(model, df_train, features=features)
    y_pred_val = predict_baseline(model, df_val, features=features)
    return y_pred_train, y_pred_val


# Возвращает словарь доступных моделей для абляции
def get_default_runners() -> dict[str, TrainPredictRunner]:
    return {
        MODEL_BASELINE: baseline_train_predict,
    }


# Проводит абляцию признаков (полный и сокращённый наборы) на train и val
def run_ablation_for_model(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    model_name: str,
    runner: TrainPredictRunner,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feature_sets: list[tuple[str, list[str]]] = [
        ("full", ALL_FEATURES),
        ("reduced", REDUCED_FEATURES),
    ]

    y_true_train = df_train[TARGET_COL].to_numpy()
    y_true_val = df_val[TARGET_COL].to_numpy()

    detail_rows: list[dict[str, Any]] = []
    by_set: dict[str, dict[str, float]] = {}

    for set_name, features in feature_sets:
        y_pred_train, y_pred_val = runner(df_train, df_val, features, random_state)
        train_metrics = compute_metrics(y_true_train, y_pred_train)
        val_metrics = compute_metrics(y_true_val, y_pred_val)

        train_ba = float(train_metrics["balanced_accuracy"])
        val_ba = float(val_metrics["balanced_accuracy"])
        train_acc = float(train_metrics["accuracy"])
        val_acc = float(val_metrics["accuracy"])

        by_set[set_name] = {
            "val_ba": val_ba,
            "val_acc": val_acc,
        }

        detail_rows.append(
            {
                "model": model_name,
                "feature_set": set_name,
                "n_features": len(features),
                "features": ", ".join(features),
                "train_balanced_accuracy": train_ba,
                "val_balanced_accuracy": val_ba,
                "overfit_gap_ba": train_ba - val_ba,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "val_confusion_matrix": str(_normalize_cm(val_metrics["confusion_matrix"])),
            }
        )

    summary_row = {
        "model": model_name,
        "dropped_features": ", ".join(ABLATION_DROP_FEATURES),
        "full_val_ba": by_set["full"]["val_ba"],
        "reduced_val_ba": by_set["reduced"]["val_ba"],
        "delta_val_ba": by_set["reduced"]["val_ba"] - by_set["full"]["val_ba"],
        "full_val_acc": by_set["full"]["val_acc"],
        "reduced_val_acc": by_set["reduced"]["val_acc"],
        "delta_val_acc": by_set["reduced"]["val_acc"] - by_set["full"]["val_acc"],
    }
    return detail_rows, summary_row


# Строит график сравнения полного и сокращённого наборов признаков на val
def plot_ablation_results(metrics_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(metrics_df["model"].tolist()))

    full_vals = [
        float(
            metrics_df.loc[
                (metrics_df["model"] == m) & (metrics_df["feature_set"] == "full"),
                "val_balanced_accuracy",
            ].iloc[0]
        )
        for m in models
    ]
    reduced_vals = [
        float(
            metrics_df.loc[
                (metrics_df["model"] == m) & (metrics_df["feature_set"] == "reduced"),
                "val_balanced_accuracy",
            ].iloc[0]
        )
        for m in models
    ]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(models)), 4.5))
    bars_full = ax.bar(x - width / 2, full_vals, width, label="Полный набор (5 признаков)")
    bars_red = ax.bar(x + width / 2, reduced_vals, width, label="Без distance_m и briefing (3 признака)")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Balanced Accuracy (val)")
    ax.set_title("Абляция признаков на валидационной выборке")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    for bar in (*bars_full, *bars_red):
        height = bar.get_height()
        ax.annotate(
            f"{height:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# Запускает абляцию на train/val для переданных или доступных по умолчанию моделей
def run_ablation(
    runners: dict[str, TrainPredictRunner] | None = None,
    random_state: int = RANDOM_STATE,
    output_dir: Path = ABLATION_DIR,
    figure_path: Path = FIGURES_DIR / "p4_ablation_val.png",
) -> dict[str, pd.DataFrame]:
    active_runners = get_default_runners() if runners is None else runners
    if not active_runners:
        raise ValueError("Не передано ни одной модели для проведения абляции")

    df_train = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(VAL_PATH, encoding="utf-8")

    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_name, runner in active_runners.items():
        model_details, model_summary = run_ablation_for_model(
            df_train,
            df_val,
            model_name,
            runner,
            random_state=random_state,
        )
        detail_rows.extend(model_details)
        summary_rows.append(model_summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)

    metrics_df.to_csv(output_dir / "ablation_metrics.csv", index=False, encoding="utf-8")
    summary_df.to_csv(output_dir / "ablation_summary.csv", index=False, encoding="utf-8")
    plot_ablation_results(metrics_df, figure_path)

    return {
        "metrics_df": metrics_df,
        "summary_df": summary_df,
    }


if __name__ == "__main__":
    results = run_ablation()
    print("=== Детальные результаты абляции (train / val) ===")
    print(results["metrics_df"].to_string(index=False, float_format="{:.4f}".format))
    print()
    print("=== Сравнение full vs reduced на val ===")
    print(results["summary_df"].to_string(index=False, float_format="{:.4f}".format))
