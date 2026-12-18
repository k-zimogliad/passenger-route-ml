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
    MODEL_LOGREG,
    MODEL_TREE_D5,
    RANDOM_STATE,
    REDUCED_FEATURES,
    RESULTS_DIR,
    TARGET_COL,
    TRAIN_PATH,
    VAL_PATH,
)
from src.logreg import train_logreg
from src.trees import fit_preprocessor, train_tree, transform_features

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


# Обучает логистическую регрессию на заданном наборе признаков и возвращает прогнозы для train и val
def logreg_train_predict(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    features: list[str],
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    prep, model = train_logreg(
        df_train,
        features=features,
        params={"C": 1.0},
        random_state=random_state,
    )
    y_pred_train = (model.predict_proba(prep.transform(df_train))[:, 1] >= 0.5).astype(int)
    y_pred_val = (model.predict_proba(prep.transform(df_val))[:, 1] >= 0.5).astype(int)
    return y_pred_train, y_pred_val


# Обучает решающее дерево (по умолчанию выбранную конфигурацию tree_d5) и возвращает прогнозы
def tree_train_predict(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    features: list[str],
    random_state: int = RANDOM_STATE,
    max_depth: int | None = 5,
    min_samples_leaf: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    pre = fit_preprocessor(df_train, features)
    x_train = transform_features(pre, df_train)
    x_val = transform_features(pre, df_val)
    clf = train_tree(
        x_train,
        df_train[TARGET_COL].to_numpy(),
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    return clf.predict(x_train), clf.predict(x_val)


# Возвращает словарь доступных моделей для абляции
def get_default_runners() -> dict[str, TrainPredictRunner]:
    return {
        MODEL_BASELINE: baseline_train_predict,
        MODEL_LOGREG: logreg_train_predict,
        MODEL_TREE_D5: tree_train_predict,
    }


# Формирует наборы признаков для поочерёдного и совместного исключения
def build_ablation_feature_sets() -> list[tuple[str, list[str], str]]:
    feature_sets: list[tuple[str, list[str], str]] = [
        ("full", list(ALL_FEATURES), "none"),
    ]
    for col in ABLATION_DROP_FEATURES:
        feature_sets.append(
            (f"without_{col}", [f for f in ALL_FEATURES if f != col], col)
        )
    feature_sets.append(
        ("reduced", list(REDUCED_FEATURES), ", ".join(ABLATION_DROP_FEATURES))
    )
    return feature_sets


# Возвращает подписи наборов признаков для диаграммы абляции
def get_feature_set_labels() -> dict[str, str]:
    labels: dict[str, str] = {
        "full": f"Все признаки ({len(ALL_FEATURES)})",
    }
    for col in ABLATION_DROP_FEATURES:
        labels[f"without_{col}"] = f"Без {col} ({len(ALL_FEATURES) - 1})"
    reduced_desc = (
        "Без обоих"
        if len(ABLATION_DROP_FEATURES) == 2
        else f"Без {len(ABLATION_DROP_FEATURES)} призн."
    )
    labels["reduced"] = f"{reduced_desc} ({len(REDUCED_FEATURES)})"
    return labels


# Проводит абляцию признаков (полный набор, без каждого по отдельности и без обоих) на train и val
def run_ablation_for_model(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    model_name: str,
    runner: TrainPredictRunner,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feature_sets = build_ablation_feature_sets()

    y_true_train = df_train[TARGET_COL].to_numpy()
    y_true_val = df_val[TARGET_COL].to_numpy()

    detail_rows: list[dict[str, Any]] = []
    by_set: dict[str, dict[str, float]] = {}

    for set_name, features, dropped_label in feature_sets:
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
                "dropped_features": dropped_label,
                "n_features": len(features),
                "features": ", ".join(features),
                "train_balanced_accuracy": train_ba,
                "val_balanced_accuracy": val_ba,
                "delta_val_ba_vs_full": val_ba - by_set["full"]["val_ba"],
                "overfit_gap_ba": train_ba - val_ba,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "delta_val_acc_vs_full": val_acc - by_set["full"]["val_acc"],
                "val_confusion_matrix": str(_normalize_cm(val_metrics["confusion_matrix"])),
            }
        )

    summary_row: dict[str, Any] = {
        "model": model_name,
        "dropped_features": ", ".join(ABLATION_DROP_FEATURES),
        "full_val_ba": by_set["full"]["val_ba"],
    }
    for col in ABLATION_DROP_FEATURES:
        set_key = f"without_{col}"
        summary_row[f"{set_key}_val_ba"] = by_set[set_key]["val_ba"]
        summary_row[f"delta_{set_key}_val_ba"] = by_set[set_key]["val_ba"] - by_set["full"]["val_ba"]

    summary_row.update(
        {
            "reduced_val_ba": by_set["reduced"]["val_ba"],
            "delta_val_ba": by_set["reduced"]["val_ba"] - by_set["full"]["val_ba"],
            "full_val_acc": by_set["full"]["val_acc"],
            "reduced_val_acc": by_set["reduced"]["val_acc"],
            "delta_val_acc": by_set["reduced"]["val_acc"] - by_set["full"]["val_acc"],
        }
    )
    return detail_rows, summary_row


# Строит график сравнения наборов признаков при абляции на val
def plot_ablation_results(metrics_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(metrics_df["model"].tolist()))

    labels_map = get_feature_set_labels()
    present_sets = [
        set_name
        for set_name in labels_map
        if set_name in set(metrics_df["feature_set"].tolist())
    ]
    if not present_sets:
        present_sets = list(dict.fromkeys(metrics_df["feature_set"].tolist()))

    x = np.arange(len(models))
    group_width = 0.78
    bar_width = group_width / len(present_sets)
    offsets = (np.arange(len(present_sets)) - (len(present_sets) - 1) / 2) * bar_width

    fig, ax = plt.subplots(figsize=(max(7.6, 2.8 * len(models)), 4.9))
    all_bars: list[Any] = []

    for idx, set_name in enumerate(present_sets):
        vals = [
            float(
                metrics_df.loc[
                    (metrics_df["model"] == m) & (metrics_df["feature_set"] == set_name),
                    "val_balanced_accuracy",
                ].iloc[0]
            )
            for m in models
        ]
        bars = ax.bar(
            x + offsets[idx],
            vals,
            bar_width * 0.92,
            label=labels_map.get(set_name, set_name),
        )
        all_bars.extend(bars)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Сбалансированная точность")
    ax.set_title("Абляция признаков на валидационной выборке", pad=48)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )

    for bar in all_bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.3f}".replace(".", ","),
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
