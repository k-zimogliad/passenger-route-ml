import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baseline import predict_baseline, train_baseline
from src.constants import (
    ALL_FEATURES,
    DECK_VALUES,
    FIGURES_DIR,
    ID_AGE,
    ID_COL,
    ID_DECK,
    MODEL_BASELINE,
    MODEL_LOGREG,
    MODEL_TREE_D3,
    MODEL_TREE_D5,
    MODEL_TREE_DNONE,
    PREDICTION_COLS,
    PREDICTIONS_DIR,
    RANDOM_STATE,
    REDUCED_FEATURES,
    RESULTS_DIR,
    TARGET_COL,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from src.logreg import train_logreg
from src.trees import fit_preprocessor, train_tree, transform_features

# Пока src/metrics.py не добавлен участником 2, используем compute_metrics из src/baseline.py
try:
    from src.metrics import compute_metrics
except ImportError:
    from src.baseline import compute_metrics

VALIDATION_DIR: Path = RESULTS_DIR / "validation"
TEST_RESULTS_DIR: Path = RESULTS_DIR / "test"

# Приоритет моделей при равенстве balanced_accuracy на val в пределах 0.001
MODEL_TIEBREAK_PRIORITY: tuple[str, ...] = (
    MODEL_LOGREG,
    MODEL_TREE_D3,
    MODEL_TREE_D5,
    MODEL_TREE_DNONE,
    MODEL_BASELINE,
)


def _model_tiebreak_rank(model_name: str) -> int:
    for rank, prefix in enumerate(MODEL_TIEBREAK_PRIORITY):
        if model_name == prefix or model_name.startswith(f"{prefix}_"):
            return rank
    return len(MODEL_TIEBREAK_PRIORITY)


def _normalize_cm(cm: Any) -> list[list[int]]:
    return cm.tolist() if hasattr(cm, "tolist") else cm


def _build_metric_row(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    metrics = compute_metrics(y_true, y_pred)
    return {
        "model": model_name,
        "split": split_name,
        "n_samples": len(y_true),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "accuracy": float(metrics["accuracy"]),
        "confusion_matrix": str(_normalize_cm(metrics["confusion_matrix"])),
    }


# Собирает метрики по всем сохранённым CSV-прогнозам для указанных выборок
def collect_prediction_metrics(
    predictions_dir: Path = PREDICTIONS_DIR,
    splits: tuple[str, ...] = ("train", "val"),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for split_name in splits:
        for pred_path in sorted(predictions_dir.glob(f"*_{split_name}.csv")):
            pred_df = pd.read_csv(pred_path, encoding="utf-8")
            missing_cols = set(PREDICTION_COLS) - set(pred_df.columns)
            if missing_cols:
                raise ValueError(f"В файле {pred_path} отсутствуют колонки: {sorted(missing_cols)}")
            if pred_df.empty:
                continue

            model_name = str(pred_df["model"].iloc[0])
            rows.append(
                _build_metric_row(
                    model_name,
                    split_name,
                    pred_df["y_true"].to_numpy(),
                    pred_df["y_pred"].to_numpy(),
                )
            )

    if not rows:
        raise FileNotFoundError(
            f"Не найдены файлы прогнозов для выборок {splits} в {predictions_dir}"
        )

    return pd.DataFrame(rows)


# Формирует сводную таблицу моделей с разрывом train/val и приростом к baseline
def build_comparison_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    train_df = metrics_df[metrics_df["split"] == "train"].set_index("model")
    val_df = metrics_df[metrics_df["split"] == "val"].set_index("model")

    all_models = sorted(
        set(metrics_df["model"].unique()),
        key=lambda name: (
            -(float(val_df.loc[name, "balanced_accuracy"]) if name in val_df.index else -1.0),
            _model_tiebreak_rank(name),
            name,
        ),
    )

    baseline_val_ba = (
        float(val_df.loc[MODEL_BASELINE, "balanced_accuracy"])
        if MODEL_BASELINE in val_df.index
        else np.nan
    )

    rows: list[dict[str, Any]] = []
    for model_name in all_models:
        train_ba = (
            float(train_df.loc[model_name, "balanced_accuracy"])
            if model_name in train_df.index
            else np.nan
        )
        val_ba = (
            float(val_df.loc[model_name, "balanced_accuracy"])
            if model_name in val_df.index
            else np.nan
        )
        train_acc = (
            float(train_df.loc[model_name, "accuracy"])
            if model_name in train_df.index
            else np.nan
        )
        val_acc = (
            float(val_df.loc[model_name, "accuracy"])
            if model_name in val_df.index
            else np.nan
        )
        val_cm = (
            str(val_df.loc[model_name, "confusion_matrix"])
            if model_name in val_df.index
            else ""
        )

        overfit_gap = train_ba - val_ba if pd.notna(train_ba) and pd.notna(val_ba) else np.nan
        delta_baseline = (
            val_ba - baseline_val_ba
            if pd.notna(val_ba) and pd.notna(baseline_val_ba)
            else np.nan
        )

        rows.append(
            {
                "model": model_name,
                "train_balanced_accuracy": train_ba,
                "val_balanced_accuracy": val_ba,
                "overfit_gap_ba": overfit_gap,
                "delta_vs_baseline_val": delta_baseline,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "val_confusion_matrix": val_cm,
            }
        )

    return pd.DataFrame(rows)


# Выбирает финальную модель по balanced_accuracy на val с учётом правила равенства до 0.001
def select_best_model(
    comparison_df: pd.DataFrame,
    tolerance: float = 0.001,
) -> dict[str, Any]:
    valid = comparison_df.dropna(subset=["val_balanced_accuracy"])
    if valid.empty:
        raise ValueError("Нет моделей с рассчитанной метрикой на валидационной выборке")

    max_ba = float(valid["val_balanced_accuracy"].max())
    near_best = valid[max_ba - valid["val_balanced_accuracy"] <= tolerance].copy()
    near_best["tiebreak_rank"] = near_best["model"].map(_model_tiebreak_rank)
    near_best = near_best.sort_values(
        by=["tiebreak_rank", "val_balanced_accuracy", "model"],
        ascending=[True, False, True],
    )

    winner = near_best.iloc[0]
    candidates = near_best["model"].tolist()
    reason = (
        f"Максимум balanced_accuracy на val ({max_ba:.4f}); "
        f"выбрана '{winner['model']}' среди кандидатов в пределах {tolerance}: {candidates}"
    )

    return {
        "selected_model": str(winner["model"]),
        "val_balanced_accuracy": float(winner["val_balanced_accuracy"]),
        "max_val_balanced_accuracy": max_ba,
        "candidates_within_tolerance": candidates,
        "selection_reason": reason,
    }


# Оценивает ошибки модели отдельно по палубам и по наличию пропуска возраста
def analyze_errors_by_groups(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
    split_name: str,
) -> pd.DataFrame:
    if len(df) != len(y_pred):
        raise ValueError("Длина df и массива предсказаний y_pred должна совпадать")

    y_true_all = df[TARGET_COL].to_numpy()
    y_pred_arr = np.asarray(y_pred)

    group_masks: list[tuple[str, str, np.ndarray]] = []
    for deck_value in DECK_VALUES:
        group_masks.append(("deck", deck_value, (df[ID_DECK] == deck_value).to_numpy()))

    age_missing_mask = df[ID_AGE].isna().to_numpy()
    group_masks.append(("age_status", "known", ~age_missing_mask))
    group_masks.append(("age_status", "missing", age_missing_mask))

    rows: list[dict[str, Any]] = []
    for group_type, group_value, mask in group_masks:
        n_group = int(mask.sum())
        if n_group == 0:
            continue

        y_true_grp = y_true_all[mask]
        y_pred_grp = y_pred_arr[mask]
        metrics = compute_metrics(y_true_grp, y_pred_grp)
        cm_list = _normalize_cm(metrics["confusion_matrix"])
        acc = float(metrics["accuracy"])

        rows.append(
            {
                "model": model_name,
                "split": split_name,
                "group_type": group_type,
                "group_value": group_value,
                "n_samples": n_group,
                "positive_rate": float(np.mean(y_true_grp == 1)),
                "balanced_accuracy": float(metrics["balanced_accuracy"]),
                "accuracy": acc,
                "error_rate": 1.0 - acc,
                "confusion_matrix": str(cm_list),
            }
        )

    return pd.DataFrame(rows)


# Строит график качества модели по палубам и статусу пропуска возраста
def plot_group_errors(error_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_name = str(error_df["model"].iloc[0])
    split_name = str(error_df["split"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panels = [
        ("deck", "По палубам"),
        ("age_status", "По статусу возраста"),
    ]
    group_labels_ru = {
        "lower": "нижняя",
        "middle": "средняя",
        "upper": "верхняя",
        "known": "известен",
        "missing": "пропуск",
    }
    split_labels_ru = {
        "val": "валидация",
        "test": "тест",
    }

    for ax, (group_type, title) in zip(axes, panels):
        sub_df = error_df[error_df["group_type"] == group_type]
        x = np.arange(len(sub_df))
        width = 0.36

        bars_ba = ax.bar(
            x - width / 2,
            sub_df["balanced_accuracy"],
            width,
            label="Сбалансированная точность",
        )
        bars_acc = ax.bar(
            x + width / 2,
            sub_df["accuracy"],
            width,
            label="Общая точность",
        )

        labels = [
            f"{group_labels_ru.get(str(val), str(val))}\n(n={n})"
            for val, n in zip(sub_df["group_value"], sub_df["n_samples"])
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar in (*bars_ba, *bars_acc):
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

    axes[0].set_ylabel("Значение метрики")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    split_ru = split_labels_ru.get(split_name, split_name)
    fig.suptitle(f"Анализ ошибок по группам: {model_name} ({split_ru})", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _align_predictions(df: pd.DataFrame, pred_path: Path) -> np.ndarray:
    pred_df = pd.read_csv(pred_path, encoding="utf-8")
    merged = df[[ID_COL]].merge(pred_df[[ID_COL, "y_pred"]], on=ID_COL, how="left")
    if merged["y_pred"].isna().any():
        raise ValueError(f"Прогнозы в {pred_path} не покрывают все строки выборки")
    return merged["y_pred"].to_numpy()


# Выполняет сравнение моделей и анализ ошибок только на train и val без открытия test
def run_validation_evaluation() -> dict[str, Any]:
    df_val = pd.read_csv(VAL_PATH, encoding="utf-8")
    metrics_df = collect_prediction_metrics(PREDICTIONS_DIR, splits=("train", "val"))
    comparison_df = build_comparison_table(metrics_df)
    selection = select_best_model(comparison_df)

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(VALIDATION_DIR / "model_comparison.csv", index=False, encoding="utf-8")

    error_frames: list[pd.DataFrame] = []
    for model_name in comparison_df["model"]:
        val_pred_path = PREDICTIONS_DIR / f"{model_name}_val.csv"
        if not val_pred_path.exists():
            continue
        y_pred_val = _align_predictions(df_val, val_pred_path)
        error_frames.append(analyze_errors_by_groups(df_val, y_pred_val, model_name, "val"))

    error_df = pd.concat(error_frames, ignore_index=True) if error_frames else pd.DataFrame()
    if not error_df.empty:
        error_df.to_csv(VALIDATION_DIR / "val_error_analysis.csv", index=False, encoding="utf-8")
        selected_errors = error_df[error_df["model"] == selection["selected_model"]]
        if not selected_errors.empty:
            plot_group_errors(selected_errors, FIGURES_DIR / "p4_error_analysis_val.png")

    return {
        "comparison_df": comparison_df,
        "selection": selection,
        "error_df": error_df,
    }


# Обучает логистическую регрессию и возвращает прогнозы для итоговой выборки
def logreg_train_predict(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    features: list[str],
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    prep, model = train_logreg(
        df_train,
        features=features,
        params={"C": 1.0},
        random_state=random_state,
    )
    return (model.predict_proba(prep.transform(df_eval))[:, 1] >= 0.5).astype(int)


# Обучает решающее дерево и возвращает прогнозы для итоговой выборки
def tree_train_predict(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    features: list[str],
    random_state: int = RANDOM_STATE,
    max_depth: int | None = 5,
    min_samples_leaf: int = 5,
) -> np.ndarray:
    pre = fit_preprocessor(df_train, features)
    x_train = transform_features(pre, df_train)
    x_eval = transform_features(pre, df_eval)
    clf = train_tree(
        x_train,
        df_train[TARGET_COL].to_numpy(),
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    return clf.predict(x_eval)


DEFAULT_TEST_RUNNERS: dict[
    str,
    Callable[[pd.DataFrame, pd.DataFrame, list[str], int], np.ndarray],
] = {
    MODEL_LOGREG: logreg_train_predict,
    MODEL_TREE_D3: partial(tree_train_predict, max_depth=3),
    MODEL_TREE_D5: partial(tree_train_predict, max_depth=5),
    MODEL_TREE_DNONE: partial(tree_train_predict, max_depth=None),
}


# Запускает однократную итоговую оценку выбранной модели и baseline на test
# после переобучения на объединённой выборке train + val
def run_final_test_evaluation(
    selected_model_name: str,
    train_predict_fn: Callable[[pd.DataFrame, pd.DataFrame, list[str], int], np.ndarray] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    df_train = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(VAL_PATH, encoding="utf-8")
    df_test = pd.read_csv(TEST_PATH, encoding="utf-8")
    df_train_val = pd.concat([df_train, df_val], ignore_index=True)

    if train_predict_fn is None and selected_model_name != MODEL_BASELINE:
        train_predict_fn = DEFAULT_TEST_RUNNERS.get(selected_model_name)

    if selected_model_name != MODEL_BASELINE and train_predict_fn is None:
        raise ValueError(
            f"Для итоговой оценки модели '{selected_model_name}' нужно передать train_predict_fn"
        )

    baseline_model = train_baseline(
        df_train_val,
        features=ALL_FEATURES,
        random_state=random_state,
    )
    y_pred_baseline = predict_baseline(baseline_model, df_test, features=ALL_FEATURES)

    variants: list[tuple[str, np.ndarray]] = [
        (MODEL_BASELINE, y_pred_baseline),
    ]

    if train_predict_fn is not None:
        y_pred_full = train_predict_fn(df_train_val, df_test, ALL_FEATURES, random_state)
        y_pred_reduced = train_predict_fn(df_train_val, df_test, REDUCED_FEATURES, random_state)
        variants.extend(
            [
                (f"{selected_model_name}_full", y_pred_full),
                (f"{selected_model_name}_reduced", y_pred_reduced),
            ]
        )
    else:
        baseline_reduced = train_baseline(
            df_train_val,
            features=REDUCED_FEATURES,
            random_state=random_state,
        )
        variants.append(
            (
                f"{MODEL_BASELINE}_reduced",
                predict_baseline(baseline_reduced, df_test, features=REDUCED_FEATURES),
            )
        )

    y_true_test = df_test[TARGET_COL].to_numpy()
    test_rows: list[dict[str, Any]] = []
    error_frames: list[pd.DataFrame] = []

    for variant_name, y_pred in variants:
        pred_df = pd.DataFrame(
            {
                PREDICTION_COLS[0]: df_test[ID_COL].to_numpy(),
                PREDICTION_COLS[1]: y_true_test,
                PREDICTION_COLS[2]: y_pred,
                PREDICTION_COLS[3]: variant_name,
            }
        )
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(PREDICTIONS_DIR / f"{variant_name}_test.csv", index=False, encoding="utf-8")

        test_rows.append(
            _build_metric_row(variant_name, "test", y_true_test, y_pred)
        )
        error_frames.append(analyze_errors_by_groups(df_test, y_pred, variant_name, "test"))

    TEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_metrics_df = pd.DataFrame(test_rows)
    test_metrics_df.to_csv(TEST_RESULTS_DIR / "test_metrics.csv", index=False, encoding="utf-8")

    test_error_df = pd.concat(error_frames, ignore_index=True)
    test_error_df.to_csv(TEST_RESULTS_DIR / "test_error_analysis.csv", index=False, encoding="utf-8")

    primary_variant = f"{selected_model_name}_full" if train_predict_fn is not None else MODEL_BASELINE
    primary_errors = test_error_df[test_error_df["model"] == primary_variant]
    if not primary_errors.empty:
        plot_group_errors(primary_errors, FIGURES_DIR / "p4_error_analysis_test.png")

    return {
        "test_metrics_df": test_metrics_df,
        "test_error_df": test_error_df,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сравнение моделей на val и итоговая оценка на test",
    )
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="Запустить однократную итоговую оценку на test (только после фиксации выбора в EXPERIMENTS.md)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_BASELINE,
        help="Имя выбранной модели для --run-test",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.run_test:
        test_res = run_final_test_evaluation(args.model)
        print(test_res["test_metrics_df"].to_string(index=False, float_format="{:.4f}".format))
        print()
        print(test_res["test_error_df"].to_string(index=False, float_format="{:.4f}".format))
    else:
        val_res = run_validation_evaluation()
        print("=== Сравнение моделей (train / val) ===")
        print(val_res["comparison_df"].to_string(index=False, float_format="{:.4f}".format))
        print()
        print("Выбор по val:", val_res["selection"]["selection_reason"])
        if not val_res["error_df"].empty:
            print()
            print("=== Анализ ошибок по группам (val) ===")
            print(val_res["error_df"].to_string(index=False, float_format="{:.4f}".format))
